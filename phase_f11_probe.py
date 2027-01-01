"""Real-state matched probes. Timing never changes the archived admission trace."""
import torch
from phase_f9_probe import ShadowProbe
from src.execution.f11_policy import CRITICAL,prefill_key,choices_for,ordinary_route,probe_name
from src.execution.f10_policy import route,risk_rows
from src.phase_f11 import make_phase_f11

class F11Probe(ShadowProbe):
    def __init__(self,bank,prefills,graphs,plan,pairs):
        super().__init__(bank,pairs)
        self.prefills,self.graphs,self.plan=prefills,graphs,plan
        self.minimum=pairs
    @property
    def evidence(self):
        return {r['key']:r for r in self.records.values()}
    def wants(self,kind,key):
        # One state per workload per route; different slots/active occupancy
        # from independent workloads. Critical prefill gets every paired trial.
        return super().wants(kind,key)
    def prefill(self,executor,request,chunk_size):
        old=request.prefill_offset;q=min(chunk_size,request.remaining_prefill)
        key=(old,q,q==request.remaining_prefill);name=prefill_key(key)
        if list(key) not in self.plan['prefills'] or not self.wants('q1',name):return
        slot=request.kv_slot_id
        ids=(request.prompt_tensor[:,old:old+q] if request.prompt_tensor is not None else
            torch.tensor([request.prompt_ids[old:old+q]],dtype=torch.long,device=executor.device))
        def reference():
            if key[2]:
                token=executor._selected_forward(ids,slot)[:,-1,:].argmax(dim=-1,keepdim=True)
                return int(token.item()),None,[token]
            cache=executor.cache;cache.begin_forward([slot],q)
            try:
                mask=None if old==0 else cache.build_attention_mask()
                executor.model.model(input_ids=ids,position_ids=cache.write_positions,
                    attention_mask={'full_attention':mask},past_key_values=executor.adapter,use_cache=True,return_dict=True)
                cache.end_forward()
            except BaseException:
                cache.abort_forward();raise
            return None,None,[]
        def candidate():
            token=self.prefills.replay(ids,slot,key)
            return (int(token.item()),None,[token]) if key[2] else (None,None,[])
        self.pairs=max(self.minimum,8) if key==CRITICAL else self.minimum
        self._probe('q1',name,executor.cache,[request],reference,candidate,
            lambda o:all(t.untyped_storage().data_ptr()!=self.prefills.token.untyped_storage().data_ptr() for t in o[2]),
            meta=dict(slots=[slot],old_lengths=[old],request_ids=[request.request_id],shape=list(key)))
    def q1(self,executor,requests):
        lengths=[executor.cache.get_seq_length(r.kv_slot_id) for r in requests]
        k=ordinary_route(lengths,self.bank.q1,self.bank.groups)
        if k not in self.plan['routes']:return
        kind,key=route(lengths,self.bank.q1,self.bank.groups)
        ref=self.bank.groups[key] if kind=='group' else self.bank.q1[key] if kind=='q1' else executor.frozen_decoder
        self.pairs=self.minimum
        for c in choices_for(k):
            graph=self.graphs[c]
            def invoke(g):
                ids=g.decode_batch(requests)
                return ids,None,[r.last_token for r in requests]
            self._probe('q1',probe_name(k,c),executor.cache,requests,lambda:invoke(ref),lambda:invoke(graph),
                lambda o:all(t.untyped_storage().data_ptr()!=graph.static_next_tokens.untyped_storage().data_ptr() for t in o[2]),
                ignore_dummy=True,meta=dict(slots=[r.kv_slot_id for r in requests],old_lengths=lengths,
                request_ids=[r.request_id for r in requests],offsets=[r.emitted_count for r in requests]))
    def verify(self,*args):pass

@torch.inference_mode()
def fixed_replay(ctx,f,requests,archive,refs,short,bank,costs,shadow=None,*,graphs=None,selection=None):
    engine=make_phase_f11(ctx,'probe-reference' if shadow else 'stress',short=short,bank=bank,costs=costs,graphs=graphs or {},selection=selection or {},trace=True)
    ex=engine.executor;ex.f10_shadow=ex.f11_shadow=shadow
    if shadow:shadow.family=f
    by_id={r['request_id']:r for r in requests};tokens={k:[] for k in by_id};seen=set()
    for ids in archive['stats']['f9_arrival_steps']:
        if seen.intersection(ids):raise RuntimeError('Repeated archived arrival')
        seen.update(ids)
        arrivals=[{**by_id[rid],'arrival_ms':archive['result']['scheduled_arrival_ms'][rid]} for rid in ids]
        engine.step(arrivals,lambda rid,t:tokens[rid].append(t))
    torch.cuda.synchronize()
    if engine.has_work or tokens!=refs or seen!=set(by_id):
        if shadow:raise RuntimeError(f'Inexact F.10 control {f}')
        return dict(exact=False,error='Inexact fixed stress continuation',tokens=tokens)
    stats=engine.get_stats()
    fields=('slots','old_lengths','request_ids','offsets')
    for k in ('f9_q1_events','f9_verify_events'):
        keys=fields if k=='f9_q1_events' else (*fields,'key','committed_lengths','graph')
        shape=lambda e:[e[x] for x in keys]
        if list(map(shape,stats[k]))!=list(map(shape,archive['stats'][k])):
            if shadow:raise RuntimeError(f'Changed fixed trajectory {f}/{k}')
            return dict(exact=False,error=f'Changed stress trajectory: {k}')
    recovery={k:stats[k]-archive['stats'][k] for k in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls')}
    return dict(exact=True,steps=stats['steps'],q1_calls=len(stats['f9_q1_events']),verify_calls=len(stats['f9_verify_events']),
                recovery_deltas=recovery,
                verify_events=stats['f9_verify_events'],decision_trace=stats['f10_decision_trace'],
                graph_risks=risk_rows(stats['f9_verify_events'],stats['f10_decision_trace'],graph_only=True),
                folded_calls=stats['f11_folded_calls'])
