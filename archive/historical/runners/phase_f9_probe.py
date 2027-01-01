"""Matched real-state probes inside untimed F.7-style audit replays.

Snapshot/restore all physical KV, lengths and request tokens outside each
timed interval. Only the original forward is used for scheduler commits.
"""
from time import perf_counter
import torch
from src.speculative.numerics import top_two_margin
from src.execution.f9_policy import name,probe_order

class ShadowProbe:
    def __init__(self,bank,pairs=4):
        self.bank=bank; self.pairs=pairs; self.records={}; self.family=None
    def wants(self,kind,key):
        r=self.records.get(name(kind,key),{})
        # Up to one real state per benchmark workload per key.
        return not any(s['workload']==self.family for s in r.get('states',[]))
    def _probe(self,kind,key,cache,refs,reference,candidate,owned,*,ignore_dummy=False,meta=None):
        if not self.wants(kind,key): return
        torch.cuda.synchronize()
        base_k=cache.k_cache.clone(); base_v=cache.v_cache.clone()
        lengths=list(cache.seq_lens); tokens=[r.last_token for r in refs]
        def restore():
            cache.k_cache.copy_(base_k); cache.v_cache.copy_(base_v); cache.seq_lens[:]=lengths
            for r,t in zip(refs,tokens,strict=True): r.last_token=t
            torch.cuda.synchronize()
        def call(fn):
            restore()
            a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
            started=perf_counter(); a.record(); out=fn(); b.record(); b.synchronize()
            return out,dict(wall_ms=(perf_counter()-started)*1000,event_ms=a.elapsed_time(b))
        # Compare every written/untouched position; dummy row outputs are
        # deliberately ignored only at the original physical sentinel 839.
        region=lambda t:t[...,:-1,:] if ignore_dummy else t
        record=dict(workload=self.family,**(meta or {}),exact_tokens=True,exact_kv=True,
                    exact_margins=True,logical_lengths=True,output_owned=True,pairs=[])
        try:
            ro,_=call(reference); rk=region(cache.k_cache).clone(); rv=region(cache.v_cache).clone()
            expected_lengths=list(cache.seq_lens)
            co,_=call(candidate)
            record['exact_tokens']=co[0]==ro[0]
            record['exact_margins']=co[1]==ro[1]
            record['exact_kv']=bool(torch.equal(region(cache.k_cache),rk) and torch.equal(region(cache.v_cache),rv))
            record['logical_lengths']=cache.seq_lens==expected_lengths
            record['output_owned']=owned(co)
            # Keep the first output alive through all subsequent graph replays.
            saved=[t.clone() for t in co[2]]
            for i in range(self.pairs):
                pair=dict(order=list(probe_order(i))); values={}
                for a in pair['order']:
                    values[a],pair[a]=call(reference if a=='reference' else candidate)
                ref,got=values['reference'],values['candidate']
                record['exact_tokens'] &= ref[0]==got[0]
                record['exact_margins'] &= ref[1]==got[1]
                record['output_owned'] &= owned(got)
                record['pairs'].append(pair)
            record['output_owned'] &= all(bool(torch.equal(t,s)) for t,s in zip(co[2],saved,strict=True))
        finally:
            restore()
        self.records.setdefault(name(kind,key),dict(kind=kind,key=key,states=[]))['states'].append(record)
        print('F9 MATCHED',kind,key,self.family,{k:v for k,v in record.items() if k.startswith('exact')},flush=True)
    @torch.inference_mode()
    def q1(self,key,executor,requests):
        graph=self.bank.q1[key]; ref=executor.frozen_decoder
        # Compare owned device tokens as well as the host list.
        def invoke(g):
            ids=g.decode_batch(requests)
            return ids,None,[r.last_token for r in requests]
        self._probe('q1',key,executor.cache,requests,lambda:invoke(ref),lambda:invoke(graph),
            lambda o:all(t.untyped_storage().data_ptr()!=graph.static_next_tokens.untyped_storage().data_ptr()
                         for t in o[2]),ignore_dummy=True,
            meta=dict(slots=[r.kv_slot_id for r in requests],old_lengths=[executor.cache.seq_lens[r.kv_slot_id] for r in requests]))
    @torch.inference_mode()
    def verification(self,key,executor,rows,slots):
        graph=self.bank.verify[key]
        def reference():
            inp=torch.tensor(rows,dtype=torch.long,device=executor.device)
            logits=executor._forward(inp,slots)
            pred=logits.argmax(dim=-1); margins=top_two_margin(logits).tolist()
            return pred.tolist(),margins,[pred]
        def candidate():
            pred,ids,margins,_=graph.replay(rows,slots,guarded=True)
            return ids,margins,[pred]
        self._probe('verify',list(key),executor.cache,[],reference,candidate,
            lambda o:o[2][0].untyped_storage().data_ptr()!=graph.predictions.untyped_storage().data_ptr(),
            meta=dict(slots=list(slots),old_lengths=[executor.cache.seq_lens[s] for s in slots]))


@torch.inference_mode()
def replay_fixed_arrivals(ctx,family,requests,audit,refs,short,bank,costs,shadow):
    """Replay recorded admission steps, not wall-clock arrivals during probes.

    Snapshot comparisons can take seconds and must not change the queue or
    generate a different verification shape. Cooldown is step-based.
    """
    from src.phase_f9 import make_phase_f9
    from src.execution.f9_policy import AUDIT
    engine=make_phase_f9(ctx,AUDIT,short=short,bank=None,costs=costs)
    engine.executor.shadow=shadow; shadow.family=family
    by_id={r['request_id']:r for r in requests}; tokens={k:[] for k in by_id}
    seen=set()
    for ids in audit['stats']['f9_arrival_steps']:
        if seen.intersection(ids): raise RuntimeError('Repeated arrival in F.9 audit')
        seen.update(ids)
        arrivals=[{**by_id[rid],'arrival_ms':audit['result']['scheduled_arrival_ms'][rid]} for rid in ids]
        engine.step(arrivals,lambda rid,t:tokens[rid].append(t))
    torch.cuda.synchronize()
    if engine.has_work or tokens!=refs or seen!=set(by_id):
        raise RuntimeError('Fixed-arrival probe no longer matches pinned control')
    observed=engine.get_stats()
    for key in ('f9_q1_events','f9_verify_events','f9_arrival_steps'):
        if observed[key]!=audit['stats'][key]: raise RuntimeError(f'Fixed-arrival trace changed: {key}')
    return dict(exact=True,steps=len(observed['f9_arrival_steps']),q1_calls=len(observed['f9_q1_events']),
                verify_calls=len(observed['f9_verify_events']))
