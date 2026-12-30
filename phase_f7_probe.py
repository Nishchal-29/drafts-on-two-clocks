"""Matched-state shape selection; preserve historical F.6 code and hashes."""
import random
from statistics import median
from time import perf_counter

def probe_candidates(ctx,bank,keys,seed,trial_count=5):
    """Matched-state eager/graph prefill, exact entire slot + neighbor check.

    Different slots and prompts on two passes through a shuffled key order
    exercise pool reuse, staging overwrite, and final output lifetime.
    Every candidate shape collects multiple timed pairs.
    """
    import torch
    from src.static_request import StaticRequestState
    from src.execution.phase_f_config import Options
    from src.execution.fused_projections import FusionRuntime
    from src.phase_f import PhaseFExecutor
    from phase_f6_executor import GraphPrefillExecutor
    opts=Options(selective_logits=True); fusion=FusionRuntime(ctx.target,'none')
    eager=PhaseFExecutor(ctx,opts,fusion)
    graphed=GraphPrefillExecutor(ctx,opts,fusion,bank)
    cache=bank.cache
    assert eager.cache is cache and graphed.cache is cache
    rng=random.Random(seed); results={k:dict(key=list(k),exact=True,checks=[],timings=[]) for k in keys}
    for pass_index in range(2):
        order=list(keys); rng.shuffle(order)
        for key in order:
            old,q,final=key; end=old+q; row=results[key]
            # Use a different owned slot on the second pass. Neighbor slot
            # must survive every kernel, including a graph in another shape.
            first=cache.allocate(); second=cache.allocate()
            slot,neighbor=(first,second) if pass_index==0 else (second,first)
            ids=[rng.randrange(200, min(40000,ctx.target.config.vocab_size)) for _ in range(end+int(not final))]
            state=StaticRequestState('probe',0.,ids,2,kv_slot_id=slot)
            state.prompt_tensor=torch.tensor([ids],dtype=torch.long,device=ctx.device)
            tensor=state.prompt_tensor
            try:
                # Establish a real, identical prefix with ordinary arithmetic.
                while state.prefill_offset<old:
                    eager.prefill_chunk(state,min(128,old-state.prefill_offset))
                cache.k_cache[:,neighbor].fill_(.375); cache.v_cache[:,neighbor].fill_(-.375)
                # Sentinel after the valid extent catches writes past end.
                cache.k_cache[:,slot,:,end:,:].fill_(.25); cache.v_cache[:,slot,:,end:,:].fill_(-.25)
                torch.cuda.synchronize()
                def call(ex):
                    cache.rollback(slot,old); state.prefill_offset=old; state.prompt_tensor=tensor; state.last_token=None
                    return ex.prefill_chunk(state,q)
                ref_token=call(eager)
                ref_k=cache.k_cache[:,slot].clone(); ref_v=cache.v_cache[:,slot].clone()
                got_token=call(graphed)
                # Verify whole slot, including prefix and unused suffix, and
                # stable token tensor (another graph will overwrite bank.token).
                checks=dict(slot=slot,neighbor=neighbor,exact_token=ref_token==got_token,
                    exact_k=bool(torch.equal(cache.k_cache[:,slot],ref_k)),
                    exact_v=bool(torch.equal(cache.v_cache[:,slot],ref_v)),
                    neighbor_k_unchanged=bool((cache.k_cache[:,neighbor]==.375).all().item()),
                    neighbor_v_unchanged=bool((cache.v_cache[:,neighbor]==-.375).all().item()),
                    logical_length=cache.seq_lens[slot]==end,
                    output_owned=not final or state.last_token.data_ptr()!=bank.token.data_ptr())
                row['checks'].append(checks)
                row['exact'] &= all(v for k,v in checks.items() if k not in ('slot','neighbor'))
                del ref_k,ref_v
                if pass_index==1:
                    for i in range(trial_count):
                        arms=('eager','graph') if i%2==0 else ('graph','eager')
                        pair=dict(order=list(arms))
                        for name in arms:
                            ex=eager if name=='eager' else graphed
                            torch.cuda.synchronize()
                            start_event=torch.cuda.Event(enable_timing=True); stop_event=torch.cuda.Event(enable_timing=True)
                            started=perf_counter(); start_event.record()
                            token=call(ex)
                            stop_event.record(); stop_event.synchronize()
                            pair[name]=dict(wall_ms=(perf_counter()-started)*1000,
                                           cuda_event_ms=start_event.elapsed_time(stop_event),token=token)
                        row['timings'].append(pair)
                        row['exact'] &= pair['eager']['token']==pair['graph']['token']
            finally:
                cache.release(slot); cache.release(neighbor)
            print('PREFILL GRAPH CHECK',key,'pass',pass_index,'exact',row['exact'],flush=True)
    cache.reset(zero_buffers=True)
    for row in results.values():
        if row['timings']:
            row['median_paired_wall_gain_ms']=median(p['eager']['wall_ms']-p['graph']['wall_ms'] for p in row['timings'])
            row['median_paired_cuda_event_gain_ms']=median(p['eager']['cuda_event_ms']-p['graph']['cuda_event_ms'] for p in row['timings'])
            for name in ('eager','graph'):
                row[f'{name}_median_wall_ms']=median(p[name]['wall_ms'] for p in row['timings'])
                row[f'{name}_median_cuda_event_ms']=median(p[name]['cuda_event_ms'] for p in row['timings'])
    return list(results.values())

