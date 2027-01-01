"""F.4.2.0 + F.4.2.1: trace-derived prefill-only packed probe, no scheduler.

One pinned T4 runtime; first test the 48-row Burst triple after a discarded
full Burst replay. Randomize remaining shape order and interleave all arms on
identical starting KV snapshots. Full continuations and CUDA bucket events
are separate from uninstrumented latency measurements.
"""
import argparse
from contextlib import contextmanager
from copy import copy
from pathlib import Path
import json
import math
import random
from statistics import median
from time import perf_counter
import traceback

from phase_e_tools import read_json,write_json,sha256,compare_tokens
from phase_f_tools import load_pinned
from src.execution.f42_policy import (ARMS,PRIMARY,TIMING_CASES,STRESS_SEEDS,S0_TARGET,
    timing_plans,numeric_plans,summarize)
from src.execution.hybrid_plan import first_mismatch
from tools import fixtures

DEFAULT_CANARY = Path("public-oracle.json")


def audit_mismatch_reasons(audit, inputs_sha256, canary_sha256):
    """Use the exact same provenance check in the notebook and CLI."""
    reasons=[]
    if not audit.get("complete"): reasons.append("audit incomplete")
    if not audit.get("exact"): reasons.append("audit not exact")
    if audit.get("decision")!="f42-prefill-only-packing": reasons.append("wrong branch decision")
    if audit.get("inputs_sha256")!=inputs_sha256: reasons.append("public-inputs fingerprint mismatch")
    if audit.get("canary_sha256")!=canary_sha256: reasons.append("public-oracle fingerprint mismatch")
    return reasons


def select_audit(project, *, inputs=None, canary=None):
    project=Path(project)
    inputs=Path(inputs) if inputs is not None else project/"public-inputs.json"
    canary=Path(canary) if canary is not None else project/DEFAULT_CANARY
    inputs_sha,canary_sha=sha256(inputs),sha256(canary)
    rejected=[]
    for path in sorted((project/"results").glob("phase_f41_audit_*.json"),reverse=True):
        reasons=audit_mismatch_reasons(read_json(path),inputs_sha,canary_sha)
        if not reasons:
            return path
        rejected.append(f"{path.name}: {', '.join(reasons)}")
    detail="; ".join(rejected) if rejected else "No phase_f41_audit_*.json files in results/"
    raise ValueError(f"No matching completed F.4.1 audit for {canary.name}. {detail}")


class CudaBuckets:
    """Diagnostic only: no per-layer sync; events resolved after one forward."""
    def __init__(self):
        self.events={}

    @contextmanager
    def __call__(self,name):
        import torch
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        start=perf_counter()
        try:
            yield
        finally:
            host_ms=(perf_counter()-start)*1000
            b.record()
            self.events.setdefault(name,[]).append((a,b,host_ms))

    def result(self):
        import torch
        torch.cuda.synchronize()
        return {k:dict(cuda_ms=sum(a.elapsed_time(b) for a,b,_ in pairs),
                       host_scope_ms=sum(host for _,_,host in pairs),
                       event_pairs=len(pairs)) for k,pairs in self.events.items()}


class Probe:
    def __init__(self,ctx,inputs,audit,by_id):
        import torch
        from src.phase_b_and_c import SimpleLeanExecutor
        from src.phase_f import PhaseFExecutor
        from src.execution.phase_f_config import Options
        from src.execution.fused_projections import FusionRuntime
        from src.execution.packed_prefill_executor import PackedPrefillExecutor
        self.torch,self.ctx,self.inputs,self.audit,self.by_id=torch,ctx,inputs,audit,by_id
        self.original=SimpleLeanExecutor(ctx,contiguous_fast_path=True,use_cuda_graph=True)
        self.selected=PhaseFExecutor(ctx,Options(selective_logits=True),FusionRuntime(ctx.target,"none"))
        self.cache=self.original.cache
        self.graph=self.original.graph_decoder
        assert self.selected.cache is self.cache and self.selected.graph_decoder is self.graph
        self.packed=PackedPrefillExecutor(ctx.target,self.cache)
        self.oracles={}

    def request(self,rid,slot):
        from src.static_request import StaticRequestState
        row=self.by_id[rid]
        return StaticRequestState(rid,0.,list(row["prompt_ids"]),row["output_tokens"],kv_slot_id=slot,
            prompt_tensor=self.torch.tensor([row["prompt_ids"]],dtype=self.torch.long,device=self.ctx.device))

    def oracle(self,rid):
        from tests.oracle import oracle_generate
        if rid not in self.oracles:
            r=self.by_id[rid]
            self.oracles[rid]=oracle_generate(self.ctx,r["prompt_ids"],r["output_tokens"])
        return self.oracles[rid]

    def pool(self):
        from src.prefix_cache import InReplayPrefixCache
        c=self.cache
        return InReplayPrefixCache(c.num_layers,c.num_kv_heads,c.head_dim,block_size=16,
                                   max_blocks=1152,dtype=c.dtype,device=c.device)

    def trace_pool(self,family,before_step):
        """Recreate published KV, not just lengths, from the first exact audit.

        Only prefill forwards are necessary; earlier decode tokens do not
        enter the prompt-only prefix pool. The trace supplies original chunks.
        """
        pool=self.pool()
        pending={}
        trace=self.audit["audit"][family][0]["stats"]["f41_prefill_rows"]
        for row in trace:
            if row["step"]>=before_step:
                break
            a=row["first"];rid=a["request_id"]
            if a["original_offset"]==0:
                assert rid not in pending
                r=self.request(rid,self.cache.allocate())
                blocks,hit=pool.match(r.prompt_ids)
                if hit!=a["prefix_hit"]:
                    raise ValueError(f"GPU prefix snapshot mismatch: {rid}")
                if hit:
                    pool.restore_to_slot(self.cache,r.kv_slot_id,blocks)
                    r.prefill_offset=hit
                pending[rid]=r
            else:
                r=pending[rid]
            assert r.prefill_offset==a["old_length"]
            self.original.prefill_chunk(r,a["chunk"])
            pool.insert_from_slot(self.cache,r.kv_slot_id,r.prompt_ids,r.prefill_offset)
            if r.prefill_done:
                self.cache.release(r.kv_slot_id)
                del pending[rid]
        # The named trace snapshots are between completed prior requests;
        # reject unexpected unfinished state rather than inventing a boundary.
        if pending:
            raise ValueError(f"Unexpected unfinished prior trace requests: {list(pending)}")
        return pool

    def append(self,arm,requests,chunks,profile=None):
        if arm!="packed-prefill":
            ex=self.original if arm=="separate-original" else self.selected
            return [ex.prefill_chunk(r,c) for r,c in zip(requests,chunks,strict=True)]
        out=self.packed.forward(requests,chunks,profile=profile)
        assert out.physical_rows==sum(chunks)
        assert out.attention_calls==len(requests)*self.cache.num_layers
        device_iter=iter(out.device_ids)
        for r,c,t in zip(requests,chunks,out.tokens,strict=True):
            r.prefill_offset+=c
            assert self.cache.get_seq_length(r.kv_slot_id)==r.prefill_offset
            if r.prefill_done:
                assert t is not None
                r.last_token=next(device_iter).reshape(1,1)
                r.prompt_tensor=None
            else:
                assert t is None
        return out.tokens

    def commit(self,r,token):
        assert type(token) is int and not r.is_finished and r.last_token is not None
        r.output_ids.append(token)
        r.emitted_count+=1
        assert self.cache.get_seq_length(r.kv_slot_id)==len(r.prompt_ids)+r.emitted_count-1

    def finish(self,requests,margins):
        # Identical standalone continuation for all arms; no Q5 speculation,
        # no reference IDs, no rechecks. Keep full budgets including EOS.
        for r in requests:
            while not r.prefill_done:
                token=self.original.prefill_chunk(r,min(128,r.remaining_prefill))
                if token is not None:
                    self.commit(r,token)
        while True:
            active=[r for r in requests if not r.is_finished]
            if not active:
                break
            ids,ms=self.graph.decode_batch(active,return_margins=True)
            for r,t,m in zip(active,ids,ms,strict=True):
                if isinstance(m,(float,int)) and math.isfinite(m):
                    margins[r.request_id][str(r.emitted_count)]=m
                else:
                    margins[r.request_id][str(r.emitted_count)]="nonfinite"
                self.commit(r,t)


class State:
    """Same actual valid KV, identical slots and prompt chunks for every arm."""
    def __init__(self,probe,plan):
        self.probe,self.plan=probe,plan
        torch,c=probe.torch,probe.cache
        c.reset(zero_buffers=True)
        probe.graph.reset_buffers()
        pool=(probe.trace_pool(plan["source"],plan["before_step"])
              if plan["source"] in ("burst","pressure") else None)
        assert not c.owned_slots
        # Deliberately noncontiguous and non-monotonic ownership is exercised.
        all_slots=[c.allocate() for _ in range(c.max_active)]
        slots=[all_slots[i] for i in (1,4,6)[:len(plan["segments"])]]
        for s in all_slots:
            if s not in slots:
                c.release(s)
        self.requests=[]
        self.chunks=[]
        self.prefix_hits={}
        for spec,s in zip(plan["segments"],slots,strict=True):
            r=probe.request(spec["request_id"],s)
            old=spec["old_length"]
            if pool is not None:
                blocks,hit=pool.match(r.prompt_ids)
                if hit!=old:
                    raise ValueError(f"Required same-snapshot hit {old}, got {hit} for {r.request_id}")
                if hit:
                    pool.restore_to_slot(c,s,blocks)
                    r.prefill_offset=hit
                self.prefix_hits[r.request_id]=hit
            else:
                # Already-owned primed prefix, not a simulated fresh cache hit.
                while r.prefill_offset<old:
                    token=probe.original.prefill_chunk(r,min(128,old-r.prefill_offset))
                    assert token is None
                self.prefix_hits[r.request_id]=0
            assert r.prefill_offset==old and c.get_seq_length(s)==old
            self.requests.append(r)
            self.chunks.append(spec["chunk"])
        del pool
        self.slots=set(slots)
        self.snapshots={r.kv_slot_id:(c.k_cache[:,r.kv_slot_id,:,:r.prefill_offset,:].clone(),
                                    c.v_cache[:,r.kv_slot_id,:,:r.prefill_offset,:].clone())
                        for r in self.requests}
        torch.cuda.synchronize()

    def restore(self):
        c=self.probe.cache
        assert not c.in_forward
        for slot in c.owned_slots-self.slots:
            c.release(slot)
        assert c.owned_slots==self.slots
        result=[]
        for r in self.requests:
            s,n=r.kv_slot_id,r.prefill_offset
            c.rollback(s,n)
            k,v=self.snapshots[s]
            c.k_cache[:,s,:,:n,:].copy_(k)
            c.v_cache[:,s,:,:n,:].copy_(v)
            cloned=copy(r)
            cloned.output_ids=[]
            result.append(cloned)
        return result

    def prefix_unchanged(self):
        c=self.probe.cache;torch=self.probe.torch
        return all(torch.equal(c.k_cache[:,s,:,:k.shape[2],:],k) and
                   torch.equal(c.v_cache[:,s,:,:v.shape[2],:],v)
                   for s,(k,v) in self.snapshots.items())

    def written(self,requests):
        c=self.probe.cache
        return {r.request_id:(c.k_cache[:,r.kv_slot_id,:,self.snapshots[r.kv_slot_id][0].shape[2]:r.prefill_offset,:].clone(),
                              c.v_cache[:,r.kv_slot_id,:,self.snapshots[r.kv_slot_id][1].shape[2]:r.prefill_offset,:].clone())
                for r in requests}

    def close(self):
        self.probe.cache.reset()
        self.snapshots.clear()


def profile_shape(probe,plan,args,rng):
    torch=probe.torch
    state=State(probe,plan)
    samples={a:dict(wall_ms=[],cuda_ms=[],incremental_peak_mib=[],predictions=[]) for a in ARMS}
    order=[]
    try:
        for _ in range(args.warmups):
            names=list(ARMS);rng.shuffle(names)
            for arm in names:
                reqs=state.restore()
                probe.append(arm,reqs,state.chunks)
            torch.cuda.synchronize()
        # Rotate a randomized starting order within blocks of three to avoid
        # giving any arm every cold or warm position.
        for i in range(args.repeats):
            if i%3==0:
                names=list(ARMS);rng.shuffle(names)
            trial_order=names[i%3:]+names[:i%3]
            order.append(trial_order)
            for arm in trial_order:
                reqs=state.restore()
                torch.cuda.synchronize()
                before=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                start=perf_counter()
                pred=probe.append(arm,reqs,state.chunks)
                b.record();b.synchronize()
                rec=samples[arm]
                rec["wall_ms"].append((perf_counter()-start)*1000)
                rec["cuda_ms"].append(a.elapsed_time(b))
                rec["incremental_peak_mib"].append((torch.cuda.max_memory_allocated()-before)/2**20)
                rec["predictions"].append(pred)
        for rec in samples.values():
            rec["wall_median_ms"]=median(rec["wall_ms"])
            rec["cuda_median_ms"]=median(rec["cuda_ms"])
            rec["repeat_predictions_agree"]=all(x==rec["predictions"][0] for x in rec["predictions"])
        # Events change launch timing; never mix instrumented breakdown into
        # the gain gate. Capture one separately warmed packed forward.
        reqs=state.restore()
        torch.cuda.synchronize()
        timer=CudaBuckets()
        start=perf_counter()
        probe.append("packed-prefill",reqs,state.chunks,profile=timer)
        torch.cuda.synchronize()
        profile_wall=(perf_counter()-start)*1000
        buckets=timer.result()
        row=dict(case_id=plan["case_id"],plan=plan,physical_rows=sum(state.chunks),
                 prefix_hits=state.prefix_hits,arms=samples,orders=order,
                 paired_gain_original_ms=median(a-b for a,b in zip(samples["separate-original"]["wall_ms"],
                                                                  samples["packed-prefill"]["wall_ms"],strict=True)),
                 paired_gain_selected_ms=median(a-b for a,b in zip(samples["separate-selected"]["wall_ms"],
                                                                  samples["packed-prefill"]["wall_ms"],strict=True)),
                 breakdown=buckets,instrumented_wall_ms=profile_wall,
                 attention_calls=len(state.chunks)*probe.cache.num_layers,
                 kv_append_pairs=len(state.chunks)*probe.cache.num_layers,
                 kv_slice_writes=2*len(state.chunks)*probe.cache.num_layers)
        print("TIMING",plan["case_id"],"M",row["physical_rows"],
              {k:round(v["wall_median_ms"],2) for k,v in samples.items()},
              "gain",round(row["paired_gain_original_ms"],2),flush=True)
        return row
    finally:
        state.close()


def numerical_case(probe,plan):
    torch,c=probe.torch,probe.cache
    ids=[s["request_id"] for s in plan["segments"]]
    if plan.get("donor_recipient"):
        ids.append(plan["donor_recipient"])
    expected={rid:probe.oracle(rid) for rid in ids}
    targets=[dict(t) for t in plan.get("targets",[])]
    if "s0" in ids:
        targets.append(dict(request_id="s0",offset=S0_TARGET[0],expected=S0_TARGET[1]))
    state=State(probe,plan)
    arms={}
    references=None
    try:
        for arm in ARMS:
            reqs=state.restore()
            packed_rounds=0
            rounds=plan.get("rounds",1)
            first_tokens=[]
            # Each requested packed round uses exactly the supplied chunk;
            # intermediate requests remain unfinished between rounds.
            for _ in range(rounds):
                pred=probe.append(arm,reqs,state.chunks)
                packed_rounds+=int(arm=="packed-prefill")
                first_tokens.append(pred)
                for r,t in zip(reqs,pred,strict=True):
                    if t is not None:
                        probe.commit(r,t)
            prefix_unchanged=state.prefix_unchanged()
            writes=state.written(reqs)
            finite=all(bool(torch.isfinite(x).all().item()) for pair in writes.values() for x in pair)
            ownership=(c.owned_slots==state.slots and not c.in_forward and
                       all(c.get_seq_length(r.kv_slot_id)==r.prefill_offset for r in reqs))
            if arm=="separate-original":
                references=writes
            delta={}
            for rid,pair in writes.items():
                v=[(x.float()-ref.float()).abs().amax().item()
                   for x,ref in zip(pair,references[rid],strict=True)]
                delta[rid]=dict(k_max_abs=v[0] if math.isfinite(v[0]) else "nonfinite",
                                v_max_abs=v[1] if math.isfinite(v[1]) else "nonfinite")
            del writes
            donor_hit=None
            if plan.get("donor_recipient"):
                # Publish from the completed group only, in FIFO order. The
                # recipient is a later request and not counted as packed work.
                pool=probe.pool()
                for r in reqs:
                    assert r.prefill_done
                    pool.insert_from_slot(c,r.kv_slot_id,r.prompt_ids,r.prefill_offset)
                recipient=probe.request(plan["donor_recipient"],c.allocate())
                blocks,donor_hit=pool.match(recipient.prompt_ids)
                assert donor_hit==128
                pool.restore_to_slot(c,recipient.kv_slot_id,blocks)
                recipient.prefill_offset=donor_hit
                reqs.append(recipient)
                del pool
            margins={r.request_id:{} for r in reqs}
            probe.finish(reqs,margins)
            actual={r.request_id:r.output_ids for r in reqs}
            mismatches={rid:m for rid in expected if (m:=first_mismatch(actual[rid],expected[rid])) is not None}
            finite &= all(m!="nonfinite" for trace in margins.values() for m in trace.values())
            finite &= all(bool(torch.isfinite(t[:,r.kv_slot_id,:,:c.get_seq_length(r.kv_slot_id),:]).all().item())
                          for r in reqs for t in (c.k_cache,c.v_cache))
            ownership &= (not c.in_forward and c.owned_slots=={r.kv_slot_id for r in reqs} and
                          all(c.get_seq_length(r.kv_slot_id)==len(r.prompt_ids)+r.output_tokens-1
                              for r in reqs))
            arms[arm]=dict(exact=not mismatches,mismatches=mismatches,token_ids=actual,
                           first_tokens=first_tokens,valid_prefix_unchanged=prefix_unchanged,
                           finite_kv=finite,ownership_ok=ownership,kv_max_abs_vs_original=delta,
                           actual_packed_rounds=packed_rounds,donor_recipient_prefix_hit=donor_hit,
                           target_margins={t["request_id"]+":"+str(t["offset"]):
                                           margins[t["request_id"]].get(str(t["offset"]))
                                           for t in targets})
            print("EXACT",plan["case_id"],arm,not mismatches,mismatches,flush=True)
        for t in targets:
            rid,offset,token=t["request_id"],t["offset"],t["expected"]
            t.update(oracle=expected[rid][offset],oracle_exact=expected[rid][offset]==token,
                     actual={a:arms[a]["token_ids"][rid][offset] for a in ARMS},
                     all_arms_exact=all(arms[a]["token_ids"][rid][offset]==token for a in ARMS),
                     packed_exposed=rid in [s["request_id"] for s in plan["segments"]] and
                                    arms["packed-prefill"]["actual_packed_rounds"]==rounds)
        idle_bonus=None
        if plan["case_id"]=="pressure-cold-256":
            # Actual sequential idle-start prefix behavior, separately labeled
            # (not one of the matched-snapshot timed arms).
            reqs=state.restore()
            pool=probe.pool()
            hits={}
            for r in reqs:
                blocks,hit=pool.match(r.prompt_ids)
                hits[r.request_id]=hit
                if hit:
                    pool.restore_to_slot(c,r.kv_slot_id,blocks)
                    r.prefill_offset=hit
                token=probe.original.prefill_chunk(r,r.remaining_prefill)
                pool.insert_from_slot(c,r.kv_slot_id,r.prompt_ids,r.prefill_offset)
                probe.commit(r,token)
            del pool
            probe.finish(reqs,{r.request_id:{} for r in reqs})
            actual={r.request_id:r.output_ids for r in reqs}
            mismatches={rid:m for rid in actual if (m:=first_mismatch(actual[rid],expected[rid])) is not None}
            idle_bonus=dict(prefix_hits=hits,token_ids=actual,exact=not mismatches,mismatches=mismatches)
            print("IDLE-START SEPARATE BONUS",hits,"exact",idle_bonus["exact"],flush=True)
        return dict(case_id=plan["case_id"],plan=plan,rounds=plan.get("rounds",1),targets=targets,
                    oracle=expected,arms=arms,idle_start_separate_bonus=idle_bonus)
    finally:
        state.close()


def run(args,report):
    from practice import run_replay
    from src.phase_d import make_phase_d
    from src.execution.phase_f_config import FROZEN
    from tests.oracle import oracle_generate
    from metrics import calculate_metrics
    import torch
    inputs=read_json(args.inputs);canary=read_json(args.canary)
    audit=read_json(args.audit)
    reasons=audit_mismatch_reasons(audit,sha256(args.inputs),sha256(args.canary))
    if reasons:
        raise ValueError(f"F.4.1 audit not compatible with {args.canary.name}: {', '.join(reasons)}")
    ctx,env=load_pinned(args)
    report["environment"]=env
    if env!=audit["environment"]:
        raise ValueError("Audit and probe pinned runtime differ")
    request=canary["request"]
    compare_tokens({request["request_id"]:oracle_generate(ctx,request["prompt_ids"],request["output_tokens"])},
                   {request["request_id"]:canary["expected_token_ids"]},"F.4.2 pinned canary")
    report["pinned_canary_exact"]=True
    by_id={r["request_id"]:r for rows in inputs.values() for r in rows}
    for seed in STRESS_SEEDS:
        for rows in fixtures(inputs,ctx.target.config.vocab_size,seed).values():
            for r in rows:
                rid=f"{seed}:{r['request_id']}"
                by_id[rid]=dict(r,request_id=rid)
    shapes=timing_plans(inputs,audit)
    numeric=[*shapes,*numeric_plans(by_id)]
    report["settings"]["numerical_case_ids"]=[p["case_id"] for p in numeric]
    report["settings"]["timing_case_ids"]=list(TIMING_CASES)
    report["settings"]["stress_seeds"]=list(STRESS_SEEDS)
    report["plans"]=numeric
    write_json(args.out,report)
    # Full workload warmup (not the driver's tiny built-in warmup) discarded
    # for selection. All timed shapes run in the same heated model runtime.
    print("DISCARDED full Burst warmup",flush=True)
    warm=run_replay(lambda x:make_phase_d(x,FROZEN),ctx,inputs["burst"],"burst")
    report["discarded_warmup_metrics"]=calculate_metrics(warm,inputs["burst"])
    report["discarded_warmup_complete"]=True
    del warm
    torch.cuda.synchronize()
    probe=Probe(ctx,inputs,audit,by_id)
    rng=random.Random(args.seed)
    tail=shapes[1:]
    rng.shuffle(tail)
    order=[shapes[0],*tail]
    assert order[0]["case_id"]==PRIMARY
    report["settings"]["shape_order"]=[p["case_id"] for p in order]
    for p in order:
        report["phase"]="timing"
        report["timing"].append(profile_shape(probe,p,args,rng))
        write_json(args.out,report)
    for p in numeric:
        report["phase"]="numerical"
        report["numerical"].append(numerical_case(probe,p))
        write_json(args.out,report)
    report["summary"]=summarize(report)
    report["complete"]=report["summary"]["complete"]
    report["phase"]="finished"
    print("SUMMARY",json.dumps(report["summary"],indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit",type=Path,required=True)
    ap.add_argument("--inputs",type=Path,default=Path("public-inputs.json"))
    ap.add_argument("--canary",type=Path,default=DEFAULT_CANARY,
                    help="Pinned model oracle (not the synthetic adapter-canary.json)")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--repeats",type=int,default=7)
    ap.add_argument("--warmups",type=int,default=3)
    ap.add_argument("--seed",type=int,default=42016)
    args=ap.parse_args()
    if args.repeats<5 or args.warmups<2:
        ap.error("Need at least five paired trials and two per-shape warmups")
    if args.out.exists():
        ap.error("Refusing to overwrite an existing result")
    report=dict(phase="starting",complete=False,pinned_canary_exact=False,
                discarded_warmup_complete=False,timing=[],numerical=[],
                fingerprints=dict(audit_sha256=sha256(args.audit),inputs_sha256=sha256(args.inputs),
                                  canary_sha256=sha256(args.canary)),
                settings=dict(repeats=args.repeats,warmups=args.warmups,seed=args.seed,
                    timing_note="Warmup replay discarded. Initial KV setup/restore and prefix publication excluded. "
                                "Three CUDA-event bucket diagnostics measured separately, not added to latency. "
                                "Full continuation uses ordinary Q1 with no rechecks."))
    write_json(args.out,report)
    try:
        run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        write_json(args.out,report)


if __name__=="__main__":
    main()
