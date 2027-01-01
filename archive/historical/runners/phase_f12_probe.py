"""Small matched proof on F.11-folded KV; only nine closure shapes."""
import json
import torch
from phase_f11_probe import F11Probe
from src.execution.f9_policy import verify_key,name
from src.execution.f10_policy import risk_rows
from src.execution.f11_policy import ordinary_route
from src.execution.f12_policy import BASE,CANDIDATE,RECOVERY
from src.phase_f12 import make_phase_f12

class ClosureProbe(F11Probe):
    def __init__(self,runtime,pairs=4):
        self.verify_keys=set(map(tuple,runtime.plan['added_verify']))
        super().__init__(runtime.decode.view(runtime.plan['verify']),runtime.short,runtime.graphs,
                         dict(prefills=runtime.plan['added_prefills'],routes=[]),pairs)
    def wants(self,kind,key):
        if kind!='verify':return super().wants(kind,key)
        states=self.records.get(name(kind,key),{}).get('states',[])
        return sum(s['workload']==self.family for s in states)<2
    def q1(self,*args):pass
    def verify(self,executor,rows,slots):
        key=verify_key(slots,[executor.cache.get_seq_length(s) for s in slots],len(rows[0]))
        if key not in self.verify_keys:return
        self.pairs=self.minimum
        self.verification(key,executor,rows,slots)
    @property
    def evidence(self):
        return {(r['key'] if r['kind']=='q1' else name('verify',r['key'])):r for r in self.records.values()}

@torch.inference_mode()
def fixed_replay(ctx,f,requests,archive,refs,runtime,costs,shadow=None,*,stress_reference=None):
    """Replay exact archived arrival steps, with no probe time influencing them.
    New graph flags are allowed ONLY for the admitted verification keys.
    """
    variant=BASE if shadow is not None else CANDIDATE
    engine=make_phase_f12(ctx,variant,runtime=runtime,costs=costs,trace=True)
    ex=engine.executor;ex.f10_shadow=ex.f11_shadow=shadow
    if shadow is not None:shadow.family=f
    by_id={r['request_id']:r for r in requests};tokens={k:[] for k in by_id};seen=set()
    for ids in archive['stats']['f9_arrival_steps']:
        if seen.intersection(ids):raise RuntimeError('Repeated archived arrival')
        seen.update(ids)
        arrivals=[{**by_id[rid],'arrival_ms':archive['result']['scheduled_arrival_ms'][rid]} for rid in ids]
        engine.step(arrivals,lambda rid,t:tokens[rid].append(t))
    torch.cuda.synchronize()
    if engine.has_work or tokens!=refs or seen!=set(by_id):
        # reset before the next engine; never continue after a CUDA error
        ex.cache.reset(zero_buffers=True)
        return dict(exact=False,checks={'completion_and_tokens':False},tokens=tokens)
    stats=engine.get_stats();previous=archive['stats']
    fields=('slots','old_lengths','request_ids','offsets')
    def trajectory(k,keys):
        return json.loads(json.dumps([[e[x] for x in keys] for e in stats[k]]))==[[e[x] for x in keys] for e in previous[k]]
    recovery={k:stats[k]-previous[k] for k in RECOVERY}
    # Compare actual near-boundary decisions ignoring only the expected change
    # in dispatch metadata. Token, margin, Stage A result and commit must agree.
    risk=lambda s:[{k:v for k,v in r.items() if k!='graph'} for r in risk_rows(s['f9_verify_events'],s['f10_decision_trace'])]
    _,bank=runtime.view(variant)
    q1_fields=(*fields,'route') if stress_reference is not None else (*fields,'route','f11_route','f11_folded')
    guard_reference=stress_reference or previous
    guard_reference={'f9_verify_events':guard_reference['verify_events'],'f10_decision_trace':guard_reference['decision_trace']} if stress_reference is not None else guard_reference
    checks=dict(completion_and_tokens=True,q1_trajectory=trajectory('f9_q1_events',q1_fields),
        verify_trajectory=trajectory('f9_verify_events',(*fields,'key','committed_lengths')),
        verify_dispatch=all(e['graph']==(tuple(e['key']) in bank.verify) for e in stats['f9_verify_events']),
        guarded_decisions=json.loads(json.dumps(risk(stats)))==risk(guard_reference),recovery_nonregression=all(x<=0 for x in recovery.values()),
        same_steps=stats['steps']==previous['steps'],
        folded_routes=all(e['f11_route']==ordinary_route(e['old_lengths'],bank.q1,bank.groups) and
            e['f11_folded']==runtime.plan['folded'].get(e['f11_route']) for e in stats['f9_q1_events']))
    if stress_reference is not None:
        checks['same_folded_stress_count']=stats['f11_folded_calls']==stress_reference['folded_calls']
    result=dict(exact=all(checks.values()),checks=checks,steps=stats['steps'],recovery_deltas=recovery,
        q1_calls=len(stats['f9_q1_events']),verify_calls=len(stats['f9_verify_events']),folded_calls=stats['f11_folded_calls'],
        verify_events=stats['f9_verify_events'],decision_trace=stats['f10_decision_trace'],
        graph_risks=risk_rows(stats['f9_verify_events'],stats['f10_decision_trace'],graph_only=True))
    ex.cache.reset(zero_buffers=True)
    return result
