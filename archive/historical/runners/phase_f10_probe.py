"""F.10 fixed-arrival matched-state probes; scheduler commits only reference work."""
import torch
from phase_f9_probe import ShadowProbe
from src.execution.f9_policy import verify_key
from src.execution.f10_policy import AUDIT,group_key,extent_key,label,risk_rows
from src.phase_f10 import make_phase_f10

class MultiStateProbe(ShadowProbe):
    """At most two distinct states per workload/key, matched across extents."""
    def wants(self,kind,key):
        from src.execution.f9_policy import name
        states=self.records.get(name(kind,key),{}).get('states',[])
        return sum(s['workload']==self.family for s in states)<2

class F10Probe:
    def __init__(self,bank,plan,pairs,*,coverage=None):
        self.bank=bank;self.plan=plan;self.inner=MultiStateProbe(bank,pairs);self.coverage=coverage
    @property
    def records(self):
        out={}
        for r in self.inner.records.values():
            r=dict(r)
            if isinstance(r['key'],str) and r['key'].startswith('group:'):
                r['kind']='group';r['key']=list(map(int,r['key'].split(':')[1:]))
            out[label(r['kind'],r['key'])]=r
        return out
    def _q(self,kind,key,executor,requests,ref,graph):
        raw=key if kind=='q1' else label('group',key)
        if kind=='q1':
            # Prefer two different batch occupancy bands rather than adjacent
            # offsets of a single request state.
            from src.execution.f9_policy import name
            states=self.inner.records.get(name('q1',raw),{}).get('states',[])
            if any(x['workload']==self.inner.family and (len(x['slots'])<=4)==(len(requests)<=4) for x in states):return
        def invoke(g):
            ids=g.decode_batch(requests)
            return ids,None,[r.last_token for r in requests]
        self.inner._probe('q1',raw,executor.cache,requests,lambda:invoke(ref),lambda:invoke(graph),
            lambda o:all(t.untyped_storage().data_ptr()!=graph.static_next_tokens.untyped_storage().data_ptr() for t in o[2]),
            ignore_dummy=True,meta=dict(slots=[r.kv_slot_id for r in requests],
                old_lengths=[executor.cache.seq_lens[r.kv_slot_id] for r in requests]))
    def q1(self,executor,requests):
        lengths=[executor.cache.get_seq_length(r.kv_slot_id) for r in requests];m=max(lengths)
        if self.coverage is None:
            for k in self.plan['q1_keys']:
                if (k in (544,576) and 512<=m<k) or (k==800 and 576<=m<800):
                    self._q('q1',k,executor,requests,executor.frozen_decoder,self.bank.q1[k])
        else:
            key=group_key(lengths)
            if key is not None and list(key) in self.plan['group_keys']:
                uniform=extent_key(lengths,self.coverage['q1_keys'])
                ref=self.bank.q1.get(uniform,executor.frozen_decoder)
                self._q('group',key,executor,requests,ref,self.bank.groups[key])
    def verify(self,executor,rows,slots):
        if self.coverage is not None:return
        key=verify_key(slots,[executor.cache.get_seq_length(s) for s in slots],len(rows[0]))
        if list(key) in self.plan['verify_keys']:
            self.inner.verification(key,executor,rows,slots)

@torch.inference_mode()
def fixed_replay(ctx,f,requests,archived,refs,short,costs,shadow=None,*,variant=AUDIT,bank=None):
    """Retain the archived admission sequence so probing cannot shift shapes."""
    engine=make_phase_f10(ctx,variant,short=short,bank=bank,costs=costs,trace=True)
    engine.executor.f10_shadow=shadow
    if shadow:shadow.inner.family=f
    by_id={r['request_id']:r for r in requests};tokens={k:[] for k in by_id};seen=set()
    for ids in archived['stats']['f9_arrival_steps']:
        if seen.intersection(ids):raise RuntimeError('Repeated arrival in archived trace')
        seen.update(ids)
        arrivals=[{**by_id[rid],'arrival_ms':archived['result']['scheduled_arrival_ms'][rid]} for rid in ids]
        engine.step(arrivals,lambda rid,t:tokens[rid].append(t))
    torch.cuda.synchronize()
    if engine.has_work or tokens!=refs or seen!=set(by_id):
        raise RuntimeError(f'Fixed-arrival trace is inexact: {f}')
    stats=engine.get_stats()
    # Route labels differ by design; all scheduling decisions must remain aligned.
    fields=('slots','old_lengths','request_ids','offsets')
    for k in ('f9_q1_events','f9_verify_events'):
        keys=fields if k=='f9_q1_events' else (*fields,'key','committed_lengths')
        shape=lambda e:[e[x] for x in keys]
        if list(map(shape,stats[k]))!=list(map(shape,archived['stats'][k])):
            raise RuntimeError(f'Fixed-arrival execution trajectory changed: {f}/{k}')
    return dict(exact=True,steps=stats['steps'],
        q1_calls=len(stats['f9_q1_events']),verify_calls=len(stats['f9_verify_events']),
        risks=risk_rows(stats['f9_verify_events'],stats['f10_decision_trace']),
        graph_risks=risk_rows(stats['f9_verify_events'],stats['f10_decision_trace'],graph_only=True),
        verify_events=stats['f9_verify_events'],decision_trace=stats['f10_decision_trace'])
