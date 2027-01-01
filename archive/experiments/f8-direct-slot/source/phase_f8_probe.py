"""Matched-state F.8 three-arm probe, every physical slot bitwise checked."""
import random
from time import perf_counter

from src.execution.f8_policy import PROBE_ARMS, probe_order


def probe_direct(ctx,dynamic,direct,plan,seed,trial_count=6):
    import torch
    from phase_f6_executor import GraphPrefillExecutor
    from src.phase_f import PhaseFExecutor
    from src.static_request import StaticRequestState
    from src.execution.phase_f_config import Options
    from src.execution.fused_projections import FusionRuntime

    opts=Options(selective_logits=True); fusion=FusionRuntime(ctx.target,'none')
    engines=dict(eager=PhaseFExecutor(ctx,opts,fusion),
                 dynamic=GraphPrefillExecutor(ctx,opts,fusion,dynamic),
                 direct=GraphPrefillExecutor(ctx,opts,fusion,direct))
    cache=direct.cache
    assert dynamic.cache is cache and all(ex.cache is cache for ex in engines.values())
    rng=random.Random(seed)
    results={tuple(k):dict(key=k,checks=[],timings=[]) for k in plan['keys']}
    # Rotate shape and slot order to avoid systematic clock/thermal bias.
    cases=[(tuple(k),slot) for k in plan['keys'] for slot in plan['slots']]
    rng.shuffle(cases)
    timing_slots={}
    for key in results:
        slots=list(plan['slots']); rng.shuffle(slots)
        timing_slots[key]=[slots[i%len(slots)] for i in range(trial_count)]

    for key,slot in cases:
        old,q,final=key; end=old+q; result=results[key]
        allocated=[cache.allocate() for _ in plan['slots']]
        if sorted(allocated)!=list(plan['slots']):
            raise RuntimeError('Probe requires every physical slot')
        state=None
        try:
            cache.k_cache.fill_(.375); cache.v_cache.fill_(-.375)
            cache.k_cache[:,slot].fill_(.25); cache.v_cache[:,slot].fill_(-.25)
            ids=[rng.randrange(200,min(40000,ctx.target.config.vocab_size)) for _ in range(end+int(not final))]
            tensor=torch.tensor([ids],dtype=torch.long,device=ctx.device)
            state=StaticRequestState('probe',0.,ids,2,kv_slot_id=slot)
            state.prompt_tensor=tensor
            while state.prefill_offset<old:
                engines['eager'].prefill_chunk(state,min(128,old-state.prefill_offset))
            base_k=cache.k_cache[:,slot].clone(); base_v=cache.v_cache[:,slot].clone()
            alternate=tensor.clone()
            alternate[:,old:end].add_(1)
            torch.cuda.synchronize()

            def reset(prompt=tensor):
                cache.rollback(slot,old)
                cache.k_cache[:,slot].copy_(base_k)
                cache.v_cache[:,slot].copy_(base_v)
                state.prefill_offset=old
                state.prompt_tensor=prompt
                state.last_token=None

            def neighbors_ok():
                return all(bool((cache.k_cache[:,other]==.375).all().item()) and
                           bool((cache.v_cache[:,other]==-.375).all().item()) and
                           cache.seq_lens[other]==0 for other in allocated if other!=slot)

            reset()
            ref_token=engines['eager'].prefill_chunk(state,q)
            ref_k=cache.k_cache[:,slot].clone(); ref_v=cache.v_cache[:,slot].clone()
            if not neighbors_ok(): raise RuntimeError('Eager reference wrote a neighbor')
            row=dict(slot=slot)
            # Compare complete live slot, including original prefix and unused
            # suffix. A second replay with different inputs proves that the
            # returned output is not a view into a mutable bank output buffer.
            checks_order=['dynamic','direct']
            if rng.randrange(2): checks_order.reverse()
            for a in checks_order:
                reset(); got=engines[a].prefill_chunk(state,q)
                bank=dynamic if a=='dynamic' else direct
                owned=state.last_token
                check=dict(exact_token=got==ref_token,
                    exact_k=bool(torch.equal(cache.k_cache[:,slot],ref_k)),
                    exact_v=bool(torch.equal(cache.v_cache[:,slot],ref_v)),
                    neighbors_unchanged=neighbors_ok(),logical_length=cache.seq_lens[slot]==end,
                    output_owned=not final or (owned is not None and owned.data_ptr()!=bank.token.data_ptr()))
                reset(alternate); engines[a].prefill_chunk(state,q)
                check['output_survives_reuse']=not final or (owned is not None and int(owned.item())==got)
                check['neighbors_unchanged'] &= neighbors_ok()
                row[a]=check
            result['checks'].append(row)

            for i,target_slot in enumerate(timing_slots[key]):
                if target_slot!=slot: continue
                order=probe_order(i)
                trial=dict(index=i,slot=slot,order=order)
                for a in order:
                    reset(); torch.cuda.synchronize()
                    begin=torch.cuda.Event(enable_timing=True); stop=torch.cuda.Event(enable_timing=True)
                    started=perf_counter(); begin.record()
                    token=engines[a].prefill_chunk(state,q)
                    stop.record(); stop.synchronize()
                    trial[a]=dict(wall_ms=(perf_counter()-started)*1000,
                        cuda_event_ms=begin.elapsed_time(stop),token=token)
                result['timings'].append(trial)
            print('DIRECT SLOT CHECK',key,'slot',slot,
                  {a:all(row[a].values()) for a in ('dynamic','direct')},flush=True)
        finally:
            for s in allocated:
                cache.release(s)
    cache.reset(zero_buffers=True); torch.cuda.synchronize()
    for row in results.values():
        row['checks'].sort(key=lambda c:c['slot'])
        row['timings'].sort(key=lambda t:t['index'])
    return list(results.values())
