"""F.4.3.0: standalone expansion probe, FIFO history and SDPA diagnostics.

Run on the pinned T4. All production forwards use pristine D.4.3's ordinary
executor. No scheduling changes, packing, recovery or contraction.
"""
import argparse
import gc
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import traceback

from phase_e_tools import read_json, write_json, sha256, compare_tokens
from phase_f_tools import load_pinned
from phase_f42_probe import audit_mismatch_reasons
from src.execution.f41_policy import STRESS_SEEDS, percentile
from src.execution.f43_policy import curve_shapes, historical_slot_audit, numeric_plans, summarize
from src.execution.hybrid_plan import first_mismatch
from tools import fixtures


def select_evidence(project, inputs=None, canary=None):
    project=Path(project)
    inputs=Path(inputs) if inputs is not None else project/'public-inputs.json'
    canary=Path(canary) if canary is not None else project/'public-oracle.json'
    input_sha,canary_sha=sha256(inputs),sha256(canary)
    audits={sha256(p):p for p in sorted((project/'results').glob('phase_f41_audit_*.json'),reverse=True)
            if not audit_mismatch_reasons(read_json(p),input_sha,canary_sha)}
    for p in sorted((project/'results').glob('phase_f42_probe_*.json'),reverse=True):
        r=read_json(p)
        fingerprint=r.get('fingerprints',{})
        audit=audits.get(fingerprint.get('audit_sha256'))
        if (audit is not None and r.get('complete') and fingerprint.get('inputs_sha256')==input_sha and
            fingerprint.get('canary_sha256')==canary_sha and
            r.get('summary',{}).get('decision')=='f43-adaptive-budget' and
            r['summary'].get('scheduler_authorized') is False):
            return audit,p
    raise ValueError('No complete matching F.4.2 NO-GO; check audit and public-oracle fingerprints')


def sample(call, restore, repeats, warmups):
    import torch
    for _ in range(warmups):
        restore(); call(); torch.cuda.synchronize()
    out=dict(wall_ms=[],cuda_ms=[],peak_mib=[],predictions=[])
    for _ in range(repeats):
        restore(); measure(call,out)
    return out


def measure(call, out):
    import torch
    torch.cuda.synchronize()
    before=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record(); start=perf_counter(); prediction=call(); b.record(); b.synchronize()
    out['wall_ms'].append((perf_counter()-start)*1000.)
    out['cuda_ms'].append(a.elapsed_time(b))
    out['peak_mib'].append((torch.cuda.max_memory_allocated()-before)/2**20)
    out['predictions'].append(prediction)


def annotate(row):
    return dict(row,wall_median_ms=median(row['wall_ms']),wall_p95_ms=percentile(row['wall_ms']),
                cuda_median_ms=median(row['cuda_ms']),peak_max_mib=max(row['peak_mib']))


class Standalone:
    def __init__(self,ctx,inputs,audit):
        import torch
        from src.phase_b_and_c import SimpleLeanExecutor
        self.torch,self.ctx,self.audit=torch,ctx,audit
        self.ex=SimpleLeanExecutor(ctx,contiguous_fast_path=True,use_cuda_graph=True)
        self.cache=self.ex.cache
        self.graph=self.ex.graph_decoder
        self.by_id={r['request_id']:r for rs in inputs.values() for r in rs}
        for seed in STRESS_SEEDS:
            for rs in fixtures(inputs,ctx.target.config.vocab_size,seed).values():
                for row in rs:
                    rid=f"{seed}:{row['request_id']}"
                    self.by_id[rid]=dict(row,request_id=rid)
        self.refs={}

    def request(self,row):
        from src.static_request import StaticRequestState
        ids=list(row['prompt_ids'])
        return StaticRequestState(row['request_id'],0.,ids,row['output_tokens'],kv_slot_id=self.cache.allocate(),
                                  prompt_tensor=self.torch.tensor([ids],dtype=self.torch.long,device=self.ctx.device))

    def reset(self):
        self.cache.reset(); self.graph.reset_buffers()

    def oracle(self,rid):
        from tests.oracle import oracle_generate
        if rid not in self.refs:
            row=self.by_id[rid]
            self.refs[rid]=oracle_generate(self.ctx,row['prompt_ids'],row['output_tokens'])
        return self.refs[rid]

    def pool(self):
        from src.prefix_cache import InReplayPrefixCache
        c=self.cache
        return InReplayPrefixCache(c.num_layers,c.num_kv_heads,c.head_dim,block_size=16,
                                   max_blocks=1152,dtype=c.dtype,device=c.device)

    def trace_prefix(self,rid,before_step,old):
        """Rebuild the original prompt-only prefix pool, no invented cache hit."""
        pool=self.pool(); pending={}; c=self.cache
        rows=self.audit['audit']['burst'][0]['stats']['f41_prefill_rows']
        for event in rows:
            if event['step']>=before_step: break
            p=event['first']; key=p['request_id']
            if p['original_offset']==0:
                r=self.request(self.by_id[key]); blocks,hit=pool.match(r.prompt_ids)
                assert hit==p['prefix_hit']
                if hit:
                    pool.restore_to_slot(c,r.kv_slot_id,blocks); r.prefill_offset=hit
                pending[key]=r
            else: r=pending[key]
            assert r.prefill_offset==p['old_length']
            self.ex.prefill_chunk(r,p['chunk'])
            pool.insert_from_slot(c,r.kv_slot_id,r.prompt_ids,r.prefill_offset)
            if r.prefill_done:
                c.release(r.kv_slot_id); del pending[key]
        assert not pending and not c.owned_slots
        r=self.request(self.by_id[rid]); blocks,hit=pool.match(r.prompt_ids)
        if hit!=old: raise ValueError(f'{rid}: expected prefix hit {old}, actual {hit}')
        pool.restore_to_slot(c,r.kv_slot_id,blocks); r.prefill_offset=hit
        del pool
        return r

    def staged(self,row,old=0,trace_step=None):
        self.reset()
        if trace_step is not None:
            r=self.trace_prefix(row['request_id'],trace_step,old)
        else:
            r=self.request(row)
            while r.prefill_offset<old:
                assert self.ex.prefill_chunk(r,min(128,old-r.prefill_offset)) is None
        return Snapshot(self,r)

    def synthetic(self,old,q,final):
        # Repeat public token IDs for an identical query in the cold/cached
        # diagnostic. Position/context differ intentionally, not query IDs.
        ids=self.by_id['b1']['prompt_ids']; needed=q+int(not final)
        prefix=(ids*((old+len(ids)-1)//len(ids)))[:old]
        query=(ids*((needed+len(ids)-1)//len(ids)))[:needed]
        return self.staged(dict(request_id='curve',prompt_ids=prefix+query,output_tokens=1),old)

    def continuation(self,r,token):
        ids=[]
        assert token is not None
        while True:
            ids.append(token); r.output_ids.append(token); r.emitted_count+=1
            assert self.cache.get_seq_length(r.kv_slot_id)==len(r.prompt_ids)+r.emitted_count-1
            if r.is_finished: return ids
            token=self.ex.decode_batch([r])[0]


class Snapshot:
    def __init__(self,probe,r):
        self.p,self.r=probe,r
        self.old=r.prefill_offset; self.slot=r.kv_slot_id; c=probe.cache
        self.prompt=r.prompt_tensor
        self.k=c.k_cache[:,self.slot,:,:self.old,:].clone()
        self.v=c.v_cache[:,self.slot,:,:self.old,:].clone()
        probe.torch.cuda.synchronize()

    def restore(self):
        p,r,c=self.p,self.r,self.p.cache
        assert c.owned_slots=={self.slot}
        c.rollback(self.slot,self.old)
        c.k_cache[:,self.slot,:,:self.old,:].copy_(self.k)
        c.v_cache[:,self.slot,:,:self.old,:].copy_(self.v)
        r.prefill_offset=self.old; r.prompt_tensor=self.prompt; r.last_token=None
        r.output_ids=[]; r.emitted_count=0
        return r

    def run(self,chunks):
        for i,q in enumerate(chunks):
            token=self.p.ex.prefill_chunk(self.r,q)
            if i<len(chunks)-1: assert token is None
        return token

    def valid(self):
        t,c,s,n=self.p.torch,self.p.cache,self.slot,self.old
        k=c.k_cache[:,s,:,:c.get_seq_length(s),:]; v=c.v_cache[:,s,:,:c.get_seq_length(s),:]
        return dict(prefix_unchanged=t.equal(k[:,:,:n,:],self.k) and t.equal(v[:,:,:n,:],self.v),
                    finite_kv=bool(t.isfinite(k).all().item() and t.isfinite(v).all().item()),
                    ownership_ok=c.owned_slots=={s})

    def close(self):
        self.p.cache.reset(); self.k=self.v=self.prompt=None


def profile_curve(probe,args,rng,checkpoint):
    order=curve_shapes(); rng.shuffle(order)
    rows=[]
    for old,q,final in order:
        state=probe.synthetic(old,q,final)
        try:
            row=annotate(sample(lambda:state.run([q]),state.restore,args.repeats,args.warmups))
            row.update(context=old,chunk=q,final=final)
            rows.append(row); checkpoint(rows)
            print('CURVE',old,q,'final' if final else 'intermediate',round(row['wall_median_ms'],2),flush=True)
        finally: state.close()
    return rows


def paired_merge(probe,plan,args,rng):
    state=probe.staged(probe.by_id[plan['request_id']],plan['old'],plan['before_step'])
    arms={'split':plan['control'],'merged':plan['expanded']}
    data={a:dict(wall_ms=[],cuda_ms=[],peak_mib=[],predictions=[]) for a in arms}; order=[]
    try:
        for i in range(args.warmups+args.repeats):
            names=list(arms)
            if i%2==0: rng.shuffle(names); first=names[:]
            else: names=first[::-1]
            if i>=args.warmups: order.append(names)
            for name in names:
                state.restore()
                if i<args.warmups:
                    state.run(arms[name]); probe.torch.cuda.synchronize()
                else: measure(lambda:state.run(arms[name]),data[name])
        row=dict(request_id=plan['request_id'],context=plan['old'],chunks=arms,trial_order=order,
                 arms={a:annotate(v) for a,v in data.items()})
        print('MERGE',plan['request_id'],{k:round(v['wall_median_ms'],2) for k,v in row['arms'].items()},flush=True)
        return row
    finally: state.close()


def numerical_case(probe,plan):
    rid=plan['request_id']; ref=probe.oracle(rid)
    state=probe.staged(probe.by_id[rid],plan['old'],plan.get('before_step'))
    arms={k:plan[k] for k in ('control','baseline_active','expanded') if k in plan}; results={}
    try:
        # De-duplicate identical schedules but retain explicitly named controls.
        done={}
        for name,qs in arms.items():
            key=tuple(qs)
            if key not in done:
                r=state.restore(); token=state.run(qs); valid=state.valid()
                out=probe.continuation(r,token); after=state.valid()
                done[key]=dict(chunks=qs,token_ids=out,exact=out==ref,first_mismatch=first_mismatch(out,ref),
                    **{k:valid[k] and after[k] for k in valid})
            results[name]=done[key]
        targets=[dict(t,oracle=ref[t['offset']],actual={k:v['token_ids'][t['offset']] for k,v in results.items()},
                      exact=ref[t['offset']]==t['expected'] and all(v['token_ids'][t['offset']]==t['expected'] for v in results.values()))
                 for t in plan['targets']]
        row=dict(case_id=plan['case_id'],request_id=rid,plan=plan,oracle=ref,arms=results,targets=targets,
                 changed_schedule=plan['control']!=plan['expanded'],actual_expansion=max(plan['expanded'])>256,
                 all_exact=all(v['exact'] for v in results.values()),
                 **{k:all(v[k] for v in results.values()) for k in ('prefix_unchanged','finite_kv','ownership_ok')})
        print('NUMERICAL',row['case_id'],row['all_exact'],{k:v['first_mismatch'] for k,v in results.items() if not v['exact']},flush=True)
        return row
    finally: state.close()


def sdpa_diagnostic(probe,old,final,args):
    """Profile the actual ordinary executor, without forcing a backend."""
    import torch
    import torch.nn.functional as F
    state=probe.synthetic(old,128,final); calls=[]; original=F.scaled_dot_product_attention
    def observe(*a,**kw):
        q,k,v=a[:3] if len(a)>=3 else (kw['query'],kw['key'],kw['value'])
        mask=kw.get('attn_mask',a[3] if len(a)>3 else None)
        causal=kw.get('is_causal',a[5] if len(a)>5 else False)
        calls.append(dict(query=list(q.shape),key=list(k.shape),mask_shape=None if mask is None else list(mask.shape),
                          mask_dtype=None if mask is None else str(mask.dtype),is_causal=bool(causal)))
        return original(*a,**kw)
    result=dict(context=old,chunk=128,final=final,complete=False)
    try:
        # Measure ordinary wall samples separately: profiler and Python hook
        # overhead are not treated as original latency.
        result['timing']=annotate(sample(lambda:state.run([128]),state.restore,args.repeats,args.warmups))
        state.restore(); torch.cuda.synchronize()
        with patch.object(F,'scaled_dot_product_attention',observe):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                state.run([128]); torch.cuda.synchronize()
        keywords=('scaled_dot_product','efficient_attention','flash_attention','attention_math','cudnn_attention','softmax','bmm','fmha','cutlass')
        ops=[dict(name=e.key,count=e.count,cpu_us=float(e.self_cpu_time_total),
                  device_us=float(getattr(e,'self_device_time_total',0.))) for e in prof.key_averages()
             if any(term in e.key.lower() for term in keywords)]
        kernels=sorted({e.name for e in prof.events() if 'cuda' in str(e.device_type).lower() and any(term in e.name.lower() for term in keywords)})
        names=' '.join(e['name'].lower() for e in ops)
        backend=('flash' if '_scaled_dot_product_flash_attention' in names else
                 'memory-efficient' if ('_scaled_dot_product_efficient_attention' in names or '_efficient_attention_forward' in names) else
                 'math' if '_scaled_dot_product_attention_math' in names else
                 'cudnn' if '_scaled_dot_product_cudnn_attention' in names else 'unresolved')
        result.update(calls=calls,ops=ops,cuda_kernel_names=kernels,backend=backend,
                      complete=bool(ops and backend!='unresolved'))
        print('SDPA',old,'final' if final else 'intermediate',backend,'calls',len(calls),
              'first',calls[0] if calls else None,flush=True)
    except Exception as e:
        result['error']=repr(e); print('SDPA DIAGNOSTIC ERROR',repr(e),flush=True)
    finally: state.close()
    return result


def reserves(probe,args):
    """Re-measure Q1 and prefix publication/restore in the warmed runtime."""
    t,c=probe.torch,probe.cache; q1=[]; prefix=[]
    for b in (1,2,4,8):
        for old in (128,832):
            probe.reset(); rs=[]; last=[]
            ids=(probe.by_id['b1']['prompt_ids']*2)[:old]
            for i in range(b):
                r=probe.request(dict(request_id=str(i),prompt_ids=ids,output_tokens=2))
                while not r.prefill_done: token=probe.ex.prefill_chunk(r,min(256,r.remaining_prefill))
                r.output_ids=[token]; r.emitted_count=1; rs.append(r); last.append(r.last_token)
            def restore():
                for r,tok in zip(rs,last): c.rollback(r.kv_slot_id,old); r.last_token=tok
            q1.append(dict(batch=b,context=old,**annotate(sample(lambda:probe.ex.decode_batch(rs),restore,args.repeats,args.warmups))))
    probe.reset(); pool=probe.pool(); ids=(probe.by_id['b1']['prompt_ids']*2)[:769]
    donor=probe.request(dict(request_id='donor',prompt_ids=ids,output_tokens=1))
    receiver=probe.request(dict(request_id='receiver',prompt_ids=ids,output_tokens=1))
    while donor.prefill_offset<768: assert probe.ex.prefill_chunk(donor,min(256,768-donor.prefill_offset)) is None
    def clear_pool():
        pool.children.clear(); pool.num_blocks=pool.inserted_blocks=0
    prefix.append(dict(operation='publish_768',**annotate(sample(lambda:pool.insert_from_slot(c,donor.kv_slot_id,ids,768),clear_pool,args.repeats,args.warmups))))
    blocks,hit=pool.match(ids); assert hit==768
    prefix.append(dict(operation='restore_768',**annotate(sample(lambda:pool.restore_to_slot(c,receiver.kv_slot_id,blocks),lambda:c.rollback(receiver.kv_slot_id,0),args.repeats,args.warmups))))
    probe.reset(); del pool
    return dict(q1=q1,prefix=prefix,q1_ms=max(r['wall_p95_ms'] for r in q1),
                prefix_ms=sum(r['wall_p95_ms'] for r in prefix))


def run(args,report):
    import torch
    from src.phase_d import make_phase_d
    from src.execution.phase_f_config import FROZEN
    from practice import run_replay
    from metrics import calculate_metrics
    from tests.oracle import oracle_generate
    inputs,canary,audit,prior=map(read_json,(args.inputs,args.canary,args.audit,args.prior))
    wanted=dict(audit_sha256=sha256(args.audit),inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    if (not audit.get('complete') or not audit.get('exact') or audit.get('decision')!='f42-prefill-only-packing' or
        audit.get('inputs_sha256')!=wanted['inputs_sha256'] or audit.get('canary_sha256')!=wanted['canary_sha256'] or
        not prior.get('complete') or prior.get('fingerprints')!=wanted or prior.get('summary',{}).get('decision')!='f43-adaptive-budget' or
        prior.get('summary',{}).get('scheduler_authorized') is not False):
        raise ValueError('F.4.1/F.4.2 evidence incompatible or incomplete')
    ctx,env=load_pinned(args); report['environment']=env
    if env!=audit['environment'] or env!=prior['environment']: raise ValueError('Pinned runtime mismatch')
    r=canary['request']
    compare_tokens({r['request_id']:oracle_generate(ctx,r['prompt_ids'],r['output_tokens'])},
                   {r['request_id']:canary['expected_token_ids']},'F.4.3 pinned canary')
    report['pinned_canary_exact']=True
    report['historical_slot_audit']=historical_slot_audit(audit,inputs)
    print('HISTORICAL SLOT AUDIT',json.dumps(report['historical_slot_audit']),flush=True)
    def checkpoint(): write_json(args.out,report)
    checkpoint()
    factory=lambda c:make_phase_d(c,FROZEN)
    warm=run_replay(factory,ctx,inputs['burst'],'burst')
    report['discarded_warmup_metrics']=calculate_metrics(warm,inputs['burst']); del warm
    report['discarded_warmup_complete']=True; checkpoint()
    rng=random.Random(args.seed)
    # Fresh baseline only (no candidate); A/A calibration belongs to a later pilot.
    report['phase']='fresh-baseline'; report['baseline']={'burst':[],'pressure':[]}
    for _ in range(args.baseline_trials):
        families=['burst','pressure']; rng.shuffle(families)
        for family in families:
            raw=run_replay(factory,ctx,inputs[family],family)
            ref=audit['audit'][family][0]['result']['token_ids']
            # Burst intentionally has no steady streams, so its official gap
            # metric is null. Preserve all-stream gap diagnostics rather than
            # interpreting null as permission for arbitrary stalls.
            worst={rid:max(b-a for a,b in zip(times,times[1:])) for rid,times in raw['commit_ms'].items() if len(times)>1}
            row=dict(metrics=calculate_metrics(raw,inputs[family]),exact=raw['token_ids']==ref,
                     all_stream_worst_gap_ms=worst,all_stream_p95_worst_gap_ms=percentile(list(worst.values())))
            report['baseline'][family].append(row); checkpoint(); print('BASELINE',family,row,flush=True)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    p=Standalone(ctx,inputs,audit); plans=numeric_plans(p.by_id)
    report['settings']['numerical_case_ids']=[r['case_id'] for r in plans]; report['plans']=plans
    report['phase']='merge-timing'
    for plan in [x for x in plans if x['source']=='trace']:
        report['merges'].append(paired_merge(p,plan,args,rng)); checkpoint()
    report['phase']='sdpa-diagnostic'
    order=[(old,final) for old in (0,16) for final in (False,True)]; rng.shuffle(order)
    for old,final in order:
        report['sdpa_diagnostic'].append(sdpa_diagnostic(p,old,final,args)); checkpoint()
    report['phase']='curve'
    def save_curve(rows): report['curve']=rows; checkpoint()
    profile_curve(p,args,rng,save_curve)
    report['phase']='reserves'; report['reserves']=reserves(p,args); checkpoint()
    report['phase']='numerical'
    for plan in plans:
        report['numerical'].append(numerical_case(p,plan)); checkpoint()
    report['summary']=summarize(report); report['complete']=report['summary']['complete']; report['phase']='finished'
    print('SUMMARY',json.dumps(report['summary'],indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True); parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    parser.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--warmups',type=int,default=2); parser.add_argument('--baseline-trials',type=int,default=3)
    parser.add_argument('--low-load-gap-ms',type=float,default=None,help='Explicit relaxed scenario for review only; never authorizes dispatch')
    parser.add_argument('--seed',type=int,default=43016); args=parser.parse_args()
    if args.repeats<5 or args.warmups<2 or args.baseline_trials<3: parser.error('Need >=5 trials, >=2 warmups, >=3 fresh baseline trials')
    if args.low_load_gap_ms is not None:
        import math
        if not math.isfinite(args.low_load_gap_ms) or args.low_load_gap_ms<=0: parser.error('Invalid low-load budget')
    if args.out.exists(): parser.error('Refusing to overwrite existing result')
    report=dict(phase='starting',complete=False,pinned_canary_exact=False,discarded_warmup_complete=False,
        fingerprints=dict(audit_sha256=sha256(args.audit),prior_sha256=sha256(args.prior),
                          inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary)),
        settings=dict(repeats=args.repeats,warmups=args.warmups,baseline_trials=args.baseline_trials,seed=args.seed,
                      low_load_gap_ms=args.low_load_gap_ms),curve=[],merges=[],sdpa_diagnostic=[],numerical=[])
    try: run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally: write_json(args.out,report)


if __name__=='__main__': main()
