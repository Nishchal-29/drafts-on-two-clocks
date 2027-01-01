"""Standalone F.3R diagnosis and validation on pinned Colab T4.

No oracle output enters a request or a repair. No scheduler integration.
Run diagnose first, inspect evidence, then explicitly run validate.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import copy
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import traceback
from unittest.mock import patch

from phase_e_tools import read_json, write_json, sha256
from phase_f_tools import load_pinned
from src.execution.f3r_plan import POLICIES, threshold, needs_repair, shape_grid, empirical_cost, gate
from src.execution.hybrid_plan import first_mismatch, representative_cases


def safe(x):
    return x if math.isfinite(x) else str(x)


def totals():
    return dict(checked_rows=0, checked_batches=0, repairs=0, repair_ms=0., mixed_steps=0,
                stage_a_rows=0, stage_a_ms=0., changed=0, nonfinite_margins=0,
                prefix_violations=0, stage_a_unresolved=0, hybrid_checked_rows=0,partition_checked_rows=0,
                history_checked_rows=0)


class Probe:
    def __init__(self, ctx, inputs):
        import torch
        from src.phase_b_and_c import SimpleLeanExecutor
        from src.phase_f import PhaseFExecutor
        from src.execution.phase_f_config import Options
        from src.execution.fused_projections import FusionRuntime
        from src.execution.hybrid_executor import HybridExecutor
        from src.static_request import StaticRequestState
        self.torch, self.ctx, self.Request = torch, ctx, StaticRequestState
        self.rows = [r for group in inputs.values() for r in group]
        self.by_id = {r['request_id']: r for r in self.rows}
        self.full = SimpleLeanExecutor(ctx, contiguous_fast_path=True, use_cuda_graph=True)
        self.selective = PhaseFExecutor(ctx, Options(selective_logits=True), FusionRuntime(ctx.target, 'none'))
        self.cache, self.graph = self.selective.cache, self.selective.graph_decoder
        assert self.full.cache is self.cache and self.full.graph_decoder is self.graph
        self.hybrid = HybridExecutor(ctx.target, self.cache)

    def tensor(self, ids):
        return self.torch.tensor([ids], dtype=self.torch.long, device=self.ctx.device)

    def new(self, row, slot):
        r = self.Request(row['request_id'], 0., list(row['prompt_ids']), row['output_tokens'],
                         kv_slot_id=slot, prompt_tensor=self.tensor(row['prompt_ids']))
        # Experimental metadata only; no change to scheduler/request class.
        r.hybrid_tainted = False
        r.partition_tainted = False
        return r

    def commit(self, r, ident):
        assert not r.is_finished and r.last_token is not None
        r.output_ids.append(int(ident)); r.emitted_count += 1
        assert self.cache.get_seq_length(r.kv_slot_id) == len(r.prompt_ids)+r.emitted_count-1

    def prefill(self, r, c, *, full=False, trace=False):
        ex = self.full if full else self.selective
        start = r.prefill_offset
        c = min(c, r.remaining_prefill)
        final = c == r.remaining_prefill
        # Canonical serial prefill uses chunks of 128 (including last remainder).
        if c != min(128, r.remaining_prefill) or start % 128:
            r.partition_tainted = True
        record = None
        if trace and final:
            ids = r.prompt_tensor[:, start:start+c]
            logits = (ex._forward(ids, [r.kv_slot_id]) if full
                      else ex._selected_forward(ids, r.kv_slot_id))[:, -1, :]
            r.prefill_offset += c; r.prompt_tensor = None
            r.last_token = logits.argmax(-1, keepdim=True)
            ident = int(r.last_token.item())
            record = self.logit_row(logits[0])
        else:
            ident = ex.prefill_chunk(r, c)
        if ident is not None:
            self.commit(r, ident)
        return record

    def logit_row(self, logits):
        t = self.torch
        v, i = t.topk(logits, 2)
        return dict(token=int(logits.argmax().item()), top2_ids=i.tolist(),
                    top2_logits=[safe(x) for x in v.float().tolist()], margin=safe(float((v[0].float()-v[1].float()).item())))

    def appended(self, req, offset):
        n = self.cache.get_seq_length(req.kv_slot_id)
        start = 0 if offset == 0 else n-1
        return tuple(x[:, req.kv_slot_id, :, start:n, :].clone() for x in (self.cache.k_cache, self.cache.v_cache))

    def kv_delta(self, kv, ref):
        out = {}
        for k, a, b in zip(('k','v'), kv, ref, strict=True):
            delta = (a.float()-b.float()).abs().flatten(1)
            out[k] = dict(max_abs=[safe(x) for x in delta.amax(1).tolist()],
                          mean_abs=[safe(x) for x in delta.mean(1).tolist()])
        return out

    def oracle(self, row, trace=False):
        # Identical to tests/oracle.py, optionally retain *diagnostic* writes.
        model = self.ctx.target
        cache = None
        for start in range(0, len(row['prompt_ids']), 128):
            out = model(input_ids=self.tensor(row['prompt_ids'][start:start+128]), past_key_values=cache,
                        use_cache=True, return_dict=True)
            cache = out.past_key_values
        ids, traces, writes = [], [], []
        for offset in range(row['output_tokens']):
            logits = out.logits[0,-1,:]
            token = logits.argmax().reshape(1,1)
            ids.append(int(token.item()))
            if trace:
                traces.append(dict(offset=offset, **self.logit_row(logits)))
                start = 0 if offset == 0 else cache.get_seq_length()-1
                writes.append(tuple(self.torch.stack([getattr(l, k)[0,:,start:,:] for l in cache.layers])
                                    for k in ('keys','values')))
            if offset+1 < row['output_tokens']:
                out = model(input_ids=token, past_key_values=cache, use_cache=True, return_dict=True)
                cache = out.past_key_values
        return ids, traces, writes

    def state(self, pre_row, dec_rows, old, *, history=0, noncontiguous=False, donor=None):
        self.cache.reset(zero_buffers=True); self.graph.reset_buffers()
        owned = [self.cache.allocate() for _ in range(self.cache.max_active)]
        b = len(dec_rows)
        ps = owned[1] if noncontiguous else owned[b]
        ds = ([s for s in owned[::2]+owned[1::2] if s != ps][:b] if noncontiguous else owned[:b])
        for s in owned:
            if s not in ds and s != ps: self.cache.release(s)
        dec = [self.new(r,s) for r,s in zip(dec_rows,ds,strict=True)]
        for r in dec:
            while not r.prefill_done: self.prefill(r,128)
        for _ in range(history):
            active = [r for r in dec if r.remaining_output > 1]
            for r,t in zip(active,self.graph.decode_batch(active),strict=True): self.commit(r,t)
        pre = self.new(pre_row,ps)
        if donor is not None:
            from src.prefix_cache import InReplayPrefixCache
            assert pre_row['prompt_ids'][:old] == donor['prompt_ids'][:old] and old % 16 == 0
            donated = self.new(donor,ps)
            while donated.prefill_offset < old: self.prefill(donated,min(128,old-donated.prefill_offset))
            pool = InReplayPrefixCache(self.cache.num_layers,self.cache.num_kv_heads,self.cache.head_dim,
                                       block_size=16,max_blocks=old//16,dtype=self.cache.dtype,device=self.cache.device)
            pool.insert_from_slot(self.cache,ps,donor['prompt_ids'],old)
            self.cache.rollback(ps,0); blocks,matched=pool.match(pre.prompt_ids)
            assert matched == old
            pool.restore_to_slot(self.cache,ps,blocks); pre.prefill_offset=old
            pre.partition_tainted = donated.partition_tainted
        else:
            while pre.prefill_offset < old: self.prefill(pre,min(128,old-pre.prefill_offset))
        return dec,pre

    def clone(self, r):
        x = copy(r); x.output_ids = list(r.output_ids)
        return x

    def snapshot(self, dec, pre):
        return {r.kv_slot_id: (self.cache.get_seq_length(r.kv_slot_id), self.cache.k_cache[:,r.kv_slot_id].clone(),
                               self.cache.v_cache[:,r.kv_slot_id].clone()) for r in [*dec,pre]}

    def restore(self, dec, pre, snap):
        # Validation may rebuild/copy a full slot, so restore values, not only lengths.
        for s,(n,k,v) in snap.items():
            self.cache.seq_lens[s] = n
            self.cache.k_cache[:,s].copy_(k); self.cache.v_cache[:,s].copy_(v)
        return [self.clone(r) for r in dec],self.clone(pre)

    def repair(self, r, predicted, stats, events, margin):
        offset = len(r.output_ids)
        self.torch.cuda.synchronize(); start=perf_counter()
        corrected,_ = self.selective._serial_verify(r, [])
        self.torch.cuda.synchronize(); elapsed=(perf_counter()-start)*1000
        r.hybrid_tainted = r.partition_tainted = False
        # KV is authoritative for this position. The original F.3R drops the
        # dynamic cache; a separate persistent-monitor pilot may retain it.
        if not self.keep_reference_cache(r):
            r.reference_cache = r.reference_token = None; r.reference_count = 0
        stats['repairs'] += 1; stats['repair_ms'] += elapsed; stats['changed'] += int(corrected[0] != predicted)
        events.append(dict(request_id=r.request_id,offset=offset,margin=safe(margin),fast=predicted,
                           serial=corrected[0],wall_ms=elapsed))
        return corrected[0]

    def keep_reference_cache(self, r):
        return False

    def guard_limit(self, policy):
        return threshold(policy)

    def guard_flags(self, dec, policy):
        return [r.hybrid_tainted or r.partition_tainted for r in dec]

    def decode(self, dec, policy, stats, events, trace=None, audit=False):
        limit = self.guard_limit(policy)
        flagged = self.guard_flags(dec,policy)
        check = limit is not None and any(flagged)
        if check or audit:
            ids,margins=self.graph.decode_batch(dec,return_margins=True)
            stats['nonfinite_margins']+=sum(not math.isfinite(m) for m in margins)
        else:
            ids=self.graph.decode_batch(dec); margins=[float('inf')]*len(dec)
        if check:
            stats['checked_batches'] += 1; stats['checked_rows'] += sum(flagged)
            stats['hybrid_checked_rows']+=sum(r.hybrid_tainted for r in dec)
            stats['partition_checked_rows']+=sum(r.partition_tainted for r in dec)
            stats['history_checked_rows']+=sum(f and not (r.hybrid_tainted or r.partition_tainted) for f,r in zip(flagged,dec,strict=True))
        # Graph logits must be read before any other forward/replay.
        if trace is not None:
            for r in dec: trace(r,self.logit_row(self.graph.static_logits[r.kv_slot_id]))
        for i,r in enumerate(dec):
            ident=ids[i]
            if needs_repair(flagged[i],margins[i],limit): ident=self.repair(r,ident,stats,events,margins[i])
            self.commit(r,ident)

    def mixed(self, dec, pre, c, *, hybrid, policy='raw', stats=None, events=None, full=False,audit=False):
        stats = totals() if stats is None else stats
        events = [] if events is None else events
        stats['mixed_steps'] += 1
        if not hybrid:
            self.decode(dec,policy,stats,events,audit=audit)
            logit=self.prefill(pre,c,full=full,trace=audit)
            if logit is not None: stats['nonfinite_margins']+=int(not isinstance(logit['margin'],(int,float)))
            return
        old=[self.cache.get_seq_length(r.kv_slot_id) for r in dec]
        prefixes={}
        if audit:
            for s in self.cache.owned_slots:
                n=self.cache.get_seq_length(s)
                prefixes[s]=(n,self.cache.k_cache[:,s,:,:n,:].clone(),self.cache.v_cache[:,s,:,:n,:].clone())
        out=self.hybrid.forward(dec,pre,c,pad_to_8=False)
        stats['nonfinite_margins']+=sum(not math.isfinite(m) for m in out.decode_margins)
        if out.prefill_margin is not None: stats['nonfinite_margins']+=int(not math.isfinite(out.prefill_margin))
        if audit:
            stats['prefix_violations']+=sum(not (self.torch.equal(self.cache.k_cache[:,s,:,:n,:],k) and
                                                self.torch.equal(self.cache.v_cache[:,s,:,:n,:],v)) for s,(n,k,v) in prefixes.items())
        ids=list(out.decode_ids); tokens=[out.device_ids[i:i+1].reshape(1,1) for i in range(len(dec))]
        if policy.startswith('stage-a'):
            risky=[i for i,m in enumerate(out.decode_margins) if not math.isfinite(m) or m<=.125]
            if risky:
                self.torch.cuda.synchronize(); start=perf_counter()
                for i in risky: self.cache.rollback(dec[i].kv_slot_id,old[i])
                from src.speculative.verification import q1_resolves
                new,margins=self.graph.decode_batch([dec[i] for i in risky],return_margins=True)
                self.torch.cuda.synchronize(); stats['stage_a_ms']+=(perf_counter()-start)*1000
                stats['stage_a_rows']+=len(risky)
                for i,t,m in zip(risky,new,margins,strict=True):
                    stats['stage_a_unresolved']+=int(not q1_resolves(ids[i],t,m,.125))
                    ids[i]=t; tokens[i]=dec[i].last_token
        for r,t,token in zip(dec,ids,tokens,strict=True):
            r.hybrid_tainted=True; r.last_token=token; self.commit(r,t)
        pre.hybrid_tainted=True
        pre.prefill_offset+=min(c,pre.remaining_prefill)
        if out.prefill_id is not None:
            pre.prompt_tensor=None; pre.last_token=out.device_ids[len(dec):len(dec)+1].reshape(1,1)
            self.commit(pre,out.prefill_id)

    def continuation(self, dec, pre, c, *, hybrid, policy, expected, consecutive=True, packed_cap=None):
        stats,events=totals(),[]; shapes=[]; max_consecutive=0; run=0; unresolved=[]; finite=True; invariants=True
        try:
            while not pre.prefill_done:
                active=[r for r in dec if not r.is_finished]
                actual=min(c,pre.remaining_prefill)
                if active and (consecutive or not shapes):
                    # Explicitly requesting a cap on a separate arm allows a
                    # same-partition diagnostic control; ordinary validation
                    # remains unchanged because its cap defaults to None.
                    if packed_cap is not None:
                        from src.execution.f3r_next_plan import bounded_chunk
                        actual=bounded_chunk(len(active),pre.remaining_prefill,c,packed_cap)
                    shapes.append([len(active),actual,actual==pre.remaining_prefill]); run+=1
                    self.mixed(active,pre,actual,hybrid=hybrid,policy=policy,stats=stats,events=events,audit=True)
                    max_consecutive=max(max_consecutive,run)
                else:
                    logit=self.prefill(pre,c if consecutive else 256,trace=True); run=0
                    if logit is not None: stats['nonfinite_margins']+=int(not isinstance(logit['margin'],(int,float)))
            while True:
                active=[r for r in [*dec,pre] if not r.is_finished]
                if not active: break
                self.decode(active,policy,stats,events,audit=True)
        except RuntimeError as exc:
            # Do not disguise an already-emitted mismatch as a successful repair.
            if 'previously committed token' not in str(exc): raise
            unresolved.append(str(exc))
        outputs={r.request_id:r.output_ids for r in [*dec,pre]}
        mismatches={k:m for k,v in outputs.items() if (m:=first_mismatch(v,expected[k])) is not None}
        for r in [*dec,pre]:
            n=self.cache.get_seq_length(r.kv_slot_id)
            finite &= all(bool(self.torch.isfinite(x[:,r.kv_slot_id,:,:n,:]).all().item()) for x in (self.cache.k_cache,self.cache.v_cache))
            invariants &= n == (len(r.prompt_ids)+r.emitted_count-1 if r.prefill_done and r.emitted_count else r.prefill_offset)
        if stats['stage_a_unresolved']: unresolved.append(f"{stats['stage_a_unresolved']} unresolved Stage A rows")
        return dict(exact=not mismatches and not unresolved, mismatches=mismatches, unresolved=unresolved,
                    finite=finite and not stats['nonfinite_margins'],invariants=invariants and not stats['prefix_violations'],stats=stats,events=events,shapes=shapes,
                    max_consecutive=max_consecutive,outputs=outputs)

    def select_rows(self,b,index,excluded):
        candidates=[r for r in self.rows if r['request_id']!=excluded and r['output_tokens']>=4]
        pivot=index*5%len(candidates)
        return (candidates[pivot:]+candidates[:pivot])[:b]


def diagnose(probe, inputs, args, report):
    t=probe.torch; s0=probe.by_id['s0']
    expected, trace, ref_writes = probe.oracle(s0,trace=True)
    report['oracle_s0']=dict(tokens=expected,trace=trace)
    print('ORACLE s0@15:',trace[15],flush=True)
    for row in trace: print('ORACLE',row,flush=True)
    report['matrix']=[dict(name='A-oracle-128-serial',exact=True,trace=trace,tokens=expected)]
    plans=representative_cases(inputs,20)

    def run_case(name,chunk,full=False,hybrid=False, decode_s0=False):
        plan=plans[11 if decode_s0 else 4]; i=11 if decode_s0 else 4
        pre_row=probe.by_id[plan['request_id']]
        dec_rows=probe.select_rows(plan['batch'],i,pre_row['request_id'])
        # Exact F.3 initial histories: capture s0 at the first token onward.
        dec,pre=probe.state(pre_row,dec_rows,plan['old_length'],history=0,noncontiguous=plan['noncontiguous'],
                            donor=probe.by_id.get(plan['donor_id']))
        r=next(x for x in [*dec,pre] if x.request_id=='s0')
        rows=[]
        def capture(req,logit):
            if req.request_id!='s0': return
            offset=len(req.output_ids)
            kv=probe.appended(req,offset)
            # Compare only while inputs before this prediction still agree.
            delta=probe.kv_delta(kv,ref_writes[offset]) if req.output_ids==expected[:offset] else None
            rows.append(dict(offset=offset,**logit,kv_delta=delta))
        if decode_s0:
            # Recreate initial s0 prefill logits separately with identical 128-token shape.
            # State() already emitted token 0 so use an identically shaped fresh call for its trace.
            initial_output=r.output_ids[0]
            # Dynamic oracle is NOT used as a substitute logit trace. Recompute actual static prefill.
            probe.cache.rollback(r.kv_slot_id,0); r.prefill_offset=r.emitted_count=0; r.output_ids=[]
            r.prompt_tensor=probe.tensor(r.prompt_ids); r.last_token=None
            logit=probe.prefill(r,128,trace=True)
            rows.append(dict(offset=0,**logit,kv_delta=probe.kv_delta(probe.appended(r,0),ref_writes[0])))
            assert r.output_ids[0]==initial_output
        for _ in range(i%3):
            probe.decode([x for x in dec if x.remaining_output>1],'raw',totals(),[],trace=capture)
        if hybrid:
            lm=[]
            handle=probe.ctx.target.lm_head.register_forward_hook(lambda m,a,o:lm.append(o.detach().clone()))
            try: probe.mixed(dec,pre,chunk,hybrid=True)
            finally: handle.remove()
            if decode_s0:
                index=dec.index(r); offset=len(r.output_ids)-1; logit=probe.logit_row(lm[-1][0,index])
                delta=probe.kv_delta(probe.appended(r,offset),ref_writes[offset]) if r.output_ids[:-1]==expected[:offset] else None
                rows.append(dict(offset=offset,**logit,kv_delta=delta))
        else:
            probe.decode(dec,'raw',totals(),[],trace=capture)
            logit=probe.prefill(pre,chunk,full=full,trace=True)
            if logit is not None and r is pre:
                rows.append(dict(offset=0,**logit,kv_delta=probe.kv_delta(probe.appended(r,0),ref_writes[0])))
        while not pre.prefill_done:
            logit=probe.prefill(pre,256 if hybrid or decode_s0 else chunk,full=full,trace=True)
            if logit is not None and r is pre:
                rows.append(dict(offset=0,**logit,kv_delta=probe.kv_delta(probe.appended(r,0),ref_writes[0])))
        while any(not x.is_finished for x in [*dec,pre]):
            probe.decode([x for x in [*dec,pre] if not x.is_finished],'raw',totals(),[],trace=capture)
        assert len(rows)==s0['output_tokens'], (name,len(rows))
        mismatch=first_mismatch(r.output_ids,expected)
        result=dict(name=name,exact=mismatch is None,mismatch=mismatch,trace=rows,tokens=r.output_ids)
        print('MATRIX',name,'exact',result['exact'],'s0@15', {k:v for k,v in rows[15].items() if k!='kv_delta'},flush=True)
        report['matrix'].append(result)

    # B-E share the drift-05 companion/slot/history; F reproduces both historical mixed contexts.
    for name,c,full in [('B-ordinary-128',128,True),('C-ordinary-64+64',64,True),
                        ('D-selective-128',128,False),('E-selective-64+64',64,False)]:
        run_case(name,c,full=full)
    run_case('F-hybrid-prefill-64+64',64,hybrid=True)
    run_case('F-hybrid-decode-drift12',128,hybrid=True,decode_s0=True)
    run_case('control-decode-drift12',128,decode_s0=True)
    report['knife_edge_observed']=isinstance(trace[15]['margin'],(int,float)) and trace[15]['margin']<=.0625
    write_json(args.out,report)
    report['profiles']=profile_cliff(probe,args)


def timed(t, fn):
    t.cuda.synchronize(); t.cuda.reset_peak_memory_stats(); base=t.cuda.memory_allocated()
    a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
    a.record(); start=perf_counter(); result=fn(); b.record(); b.synchronize()
    return result,dict(wall_ms=(perf_counter()-start)*1000,cuda_ms=a.elapsed_time(b),
                       incremental_peak_mib=(t.cuda.max_memory_allocated()-base)/2**20)


def profile_ops(probe, fn):
    """Event attribution on uncaptured execution only; independent profiler for SDPA backend."""
    t=probe.torch; events=defaultdict(list); pending={}; shapes=[]; model=probe.ctx.target
    def before(name):
        def hook(mod, args):
            e=t.cuda.Event(enable_timing=True); e.record(); pending[id(mod)]=e
        return hook
    def after(name):
        def hook(mod,args,out):
            e=t.cuda.Event(enable_timing=True); e.record(); events[name].append((pending.pop(id(mod)),e))
        return hook
    modules=[]
    for l in model.model.layers:
        modules.extend([(getattr(l.self_attn,n),'qkv') for n in ('q_proj','k_proj','v_proj')])
        modules.extend([(l.self_attn.o_proj,'o_projection'),(l.mlp,'mlp'),(l.input_layernorm,'norm'),(l.post_attention_layernorm,'norm')])
    modules.extend([(model.model.rotary_emb,'rotary'),(model.model.norm,'norm'),(model.lm_head,'lm_head')])
    original=t.nn.functional.scaled_dot_product_attention
    def sdpa(q,k,v,*a,**kw):
        mask=kw.get('attn_mask',a[0] if a else None)
        label='sdpa_decode' if q.shape[-2]==1 else 'sdpa_prefill'
        shapes.append(dict(q=list(q.shape),k=list(k.shape),mask_dtype=str(mask.dtype) if mask is not None else None,
                           is_causal=kw.get('is_causal',False)))
        start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        start.record(); out=original(q,k,v,*a,**kw); end.record(); events[label].append((start,end)); return out
    with ExitStack() as stack:
        for mod,label in modules:
            stack.callback(mod.register_forward_pre_hook(before(label)).remove)
            stack.callback(mod.register_forward_hook(after(label)).remove)
        stack.enter_context(patch.object(t.nn.functional,'scaled_dot_product_attention',sdpa))
        _, measured=timed(t,fn)
    breakdown={k:sum(a.elapsed_time(b) for a,b in v) for k,v in events.items()}
    return dict(instrumented=measured,event_ms=breakdown,sdpa_calls=shapes,
                unattributed_cuda_ms=measured['cuda_ms']-sum(breakdown.values()))


def profiler_operators(probe, fn):
    t=probe.torch
    try:
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA],
                                record_shapes=True,profile_memory=True) as prof:
            fn(); t.cuda.synchronize()
        ops=[]
        for e in prof.key_averages():
            k=e.key
            if any(s in k.lower() for s in ('attention','sdpa','copy','clone','contiguous','index','scatter','gemm','linear','mm','cat')):
                ops.append(dict(operator=k,count=e.count,self_device_ms=getattr(e,'self_device_time_total',0.)/1000,
                                self_cpu_ms=e.self_cpu_time_total/1000,self_device_memory=getattr(e,'self_device_memory_usage',0)))
        return dict(available=True,operators=ops,sdpa_backend_ops=[x['operator'] for x in ops if '_scaled_dot_product' in x['operator']])
    except Exception as exc:
        return dict(available=False,error=repr(exc))


def profile_cliff(probe,args):
    profiles=[]; t=probe.torch
    # Same actual prompt, same initial KV, same decode rows for compared arms.
    pre=probe.by_id['p0']
    for b,c,old,noncontig in [(4,128,128,False),(4,256,0,False),(4,256,128,False),
                             (4,256,128,True),(1,256,128,False),(7,256,128,False)]:
        dec,p=probe.state(pre,probe.select_rows(b,2,pre['request_id']),old,history=1,noncontiguous=noncontig)
        snap=probe.snapshot(dec,p)
        def reset(): return probe.restore(dec,p,snap)
        def call(method,d,r):
            if method=='prefill_only': probe.prefill(r,c)
            else: probe.mixed(d,r,c,hybrid=method=='hybrid')
        row=dict(batch=b,chunk=c,old=old,noncontiguous=noncontig,methods={})
        for method in ('prefill_only','separate','hybrid'):
            d,r=reset(); call(method,d,r); samples=[]
            for _ in range(args.repeats):
                d,r=reset(); _, sample=timed(t,lambda:call(method,d,r));samples.append(sample)
            d,r=reset(); event=profile_ops(probe,lambda:call(method,d,r))
            # Operator profiling only for the key prefill/hybrid comparison; graph replays
            # are intentionally not attributed to eager module hooks.
            ops=None
            if b==4 and c==256 and method!='separate':
                d,r=reset(); ops=profiler_operators(probe,lambda:call(method,d,r))
            row['methods'][method]=dict(samples=samples,median_wall_ms=median(x['wall_ms'] for x in samples),
                                        event_breakdown=event,operators=ops)
        profiles.append(row)
        print('PROFILE',b,c,old,noncontig,{k:round(v['median_wall_ms'],2) for k,v in row['methods'].items()},flush=True)
    return profiles


def validation_plans(probe, inputs):
    # All 56 logical shapes (including B=3/5/6); actual unmodified prompts.
    # Intermediate arms allocate enough remaining tokens for consecutive steps.
    plans=[]
    for i,(b,c,final) in enumerate(shape_grid()):
        candidates=[r for r in probe.rows if len(r['prompt_ids']) >= (c if final else 2*c)]
        row=candidates[i%len(candidates)]
        old=len(row['prompt_ids'])-c if final else min(128,len(row['prompt_ids'])-2*c)
        assert old>=0
        plans.append(dict(case_id=f'shape-{b}-{c}-{int(final)}',request_id=row['request_id'],batch=b,chunk=c,
                          old_length=old,final=final,noncontiguous=bool(i%2),index=i,history=i%3,donor_id=None,consecutive=True))
    # Keep the exact original single-mix regression contexts, including real prefix donor.
    historical=representative_cases(inputs,20)
    for i in (4,11): plans.append(dict(**historical[i],index=i,history=i%3,consecutive=False))
    return plans


def matched_sweep(probe,args,report):
    t=probe.torch; rows=[]; margin_samples=[]
    for b in range(1,8):
        decoder_rows=probe.select_rows(b,3+b,'p0')
        source=probe.by_id['p0']; reference=None
        for c in (32,64,128,256):
            for final in (False,True):
                # Only timing prompts are truncated, never full-budget evidence.
                old=128; n=old+c+(0 if final else 64)
                pre_row={**source,'request_id':f'timing-{b}-{c}-{int(final)}','prompt_ids':source['prompt_ids'][:n]}
                dec,pre=probe.state(pre_row,decoder_rows,old,history=1)
                snap=probe.snapshot(dec,pre)
                signature=[(r.request_id,r.kv_slot_id,list(r.output_ids),probe.cache.get_seq_length(r.kv_slot_id)) for r in dec]
                if reference is None:
                    reference=(signature,{r.kv_slot_id:(snap[r.kv_slot_id][1][:,:,:snap[r.kv_slot_id][0],:].clone(),
                                                         snap[r.kv_slot_id][2][:,:,:snap[r.kv_slot_id][0],:].clone()) for r in dec})
                matched=signature==reference[0] and all(t.equal(snap[s][1][:,:,:snap[s][0],:],kv[0]) and
                                                          t.equal(snap[s][2][:,:,:snap[s][0],:],kv[1]) for s,kv in reference[1].items())
                methods=['ordinary','selective','hybrid','q1','q1_margins']
                samples={m:[] for m in methods}; predictions={m:[] for m in methods}
                def call(method,d,p):
                    if method.startswith('q1'):
                        return probe.graph.decode_batch(d,return_margins=method=='q1_margins')
                    probe.mixed(d,p,c,hybrid=method=='hybrid',full=method=='ordinary')
                    return [r.output_ids[-1] for r in d],p.output_ids[-1] if p.output_ids else None
                for _ in range(args.warmups):
                    for m in methods:
                        d,p=probe.restore(dec,pre,snap);call(m,d,p)
                for rep in range(args.repeats):
                    pivot=(rep+b+c+int(final))%len(methods); order=methods[pivot:]+methods[:pivot]
                    if rep%2: order=list(reversed(order))
                    for m in order:
                        d,p=probe.restore(dec,pre,snap)
                        pred,sample=timed(t,lambda:call(m,d,p));samples[m].append(sample);predictions[m].append(pred)
                gain=median(a['wall_ms']-z['wall_ms'] for a,z in zip(samples['selective'],samples['hybrid'],strict=True))
                margin_gain=median(z['wall_ms']-a['wall_ms'] for a,z in zip(samples['q1'],samples['q1_margins'],strict=True))
                margin_samples.append(margin_gain)
                row=dict(shape=[b,c,final],matched_states=bool(matched),decode_signature=signature,
                         agrees=predictions['selective']==predictions['ordinary']==predictions['hybrid'],
                         paired_gain_ms=gain,margin_batch_delta_ms=margin_gain,samples=samples,
                         medians={m:median(x['wall_ms'] for x in samples[m]) for m in methods})
                rows.append(row); report['shape_rows']=rows; write_json(args.out,report)
                print('MATCHED SHAPE',row['shape'],'matched',matched,'gain',round(gain,2),'agree',row['agrees'],flush=True)
        del reference
    return max(0.,median(margin_samples))


def validate(probe,inputs,args,report):
    from tests.oracle import oracle_generate
    expected={r['request_id']:oracle_generate(probe.ctx,r['prompt_ids'],r['output_tokens']) for r in probe.rows}
    plans=validation_plans(probe,inputs); report['case_ids']=[p['case_id'] for p in plans]
    report['cases']=[]; report['shape_rows']=[]; aggregate={p:totals() for p in POLICIES}
    for plan in plans:
        pre_row=probe.by_id[plan['request_id']]
        dec_rows=probe.select_rows(plan['batch'],plan['index'],pre_row['request_id'])
        dec,pre=probe.state(pre_row,dec_rows,plan['old_length'],history=plan['history'],
                            noncontiguous=plan['noncontiguous'],donor=probe.by_id.get(plan['donor_id']))
        snap=probe.snapshot(dec,pre); item=dict(**plan,complete=False,policies={},controls={})
        def arm(hybrid,policy):
            d,p=probe.restore(dec,pre,snap)
            return probe.continuation(d,p,plan['chunk'],hybrid=hybrid,policy=policy,expected=expected,
                                      consecutive=plan['consecutive'])
        for policy in ('raw','downstream-0625','downstream-125'):
            item['controls'][policy]=arm(False,policy)
        for policy in POLICIES:
            r=arm(True,policy)
            control=item['controls']['downstream-125' if policy.startswith('stage-a') else policy]
            r['control_exact']=control['exact'] and control['finite'] and control['invariants']
            item['policies'][policy]=r
            for k in aggregate[policy]: aggregate[policy][k]+=r['stats'][k]
        item['complete']=True;report['cases'].append(item);write_json(args.out,report)
        print('VALIDATE',plan['case_id'],{p:(v['exact'],v['control_exact'],v['stats']['repairs'],v['mismatches'])
                                            for p,v in item['policies'].items()},flush=True)
        del snap
    margin_ms=matched_sweep(probe,args,report)
    report['margin_batch_overhead_ms']=margin_ms
    report['empirical']={p:empirical_cost(stats,margin_ms) for p,stats in aggregate.items()}
    report['aggregate_stats']=aggregate
    for row in report['shape_rows']:
        row['estimated_guarded_ms']={p:row['medians']['hybrid']+cost['overhead_per_mixed_ms']
                                     for p,cost in report['empirical'].items() if cost['overhead_per_mixed_ms'] is not None}
        row['estimated_guarded_gain_ms']={p:row['paired_gain_ms']-cost['overhead_per_mixed_ms']
                                           for p,cost in report['empirical'].items() if cost['overhead_per_mixed_ms'] is not None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('diagnose','validate'),required=True)
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    p.add_argument('--out',type=Path)
    p.add_argument('--diagnosis',type=Path,default=Path('results/phase_f3r_diagnosis.json'))
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmups',type=int,default=1)
    args=p.parse_args()
    args.out=args.out or Path('results')/('phase_f3r_diagnosis.json' if args.stage=='diagnose' else 'phase_f3r_validation.json')
    if args.out.resolve().parent!=Path('results').resolve() or not args.out.name.startswith('phase_f3r_') or args.repeats<3 or args.warmups<1:
        p.error('Use results/phase_f3r_* with >=3 repeats and >=1 warmup')
    fingerprints=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    if args.stage=='validate':
        diagnosis=read_json(args.diagnosis)
        if (diagnosis.get('stage')!='diagnose' or not diagnosis.get('complete') or not diagnosis.get('canary_exact')
                or diagnosis.get('fingerprints')!=fingerprints or args.out.resolve()==args.diagnosis.resolve()):
            p.error('Run and inspect a complete matching diagnosis first; do not overwrite it')
    report=dict(stage=args.stage,complete=False,canary_exact=False,fingerprints=fingerprints,
                settings=dict(repeats=args.repeats,warmups=args.warmups,padding=False,thresholds=[.0625,.125],
                              note='Experimental evidence only; no scheduler promotion. Repair rate and overhead are empirical.'))
    if args.stage=='validate': report['diagnosis_sha256']=sha256(args.diagnosis)
    write_json(args.out,report)
    try:
        import torch
        from tests.oracle import oracle_generate
        ctx,env=load_pinned(args);report['environment']=env
        canary=read_json(args.canary);req=canary['request']
        assert oracle_generate(ctx,req['prompt_ids'],req['output_tokens'])==canary['expected_token_ids']
        report['canary_exact']=True
        inputs=read_json(args.inputs)
        with torch.inference_mode():
            probe=Probe(ctx,inputs)
            if args.stage=='diagnose': diagnose(probe,inputs,args,report)
            else: validate(probe,inputs,args,report)
        report['complete']=True
        if args.stage=='validate':
            report['decision']=gate(report)
            print('DECISION',json.dumps(report['decision']),flush=True)
        write_json(args.out,report)
        print('Saved',args.out,flush=True)
    except Exception as exc:
        report['complete']=False;report['error']=dict(message=repr(exc),traceback=traceback.format_exc())
        write_json(args.out,report);raise


if __name__=='__main__': main()
