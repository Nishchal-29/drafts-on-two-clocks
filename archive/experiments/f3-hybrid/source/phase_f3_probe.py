"""F.3.1 + F.3.3: single-runtime hybrid drift and paired shape microbenchmark.

No scheduler, no oracle tokens used as inputs, no writes to frozen results.
Run on the pinned Colab T4, not a local CPU. See phase_f_3.ipynb.
"""
import argparse
from copy import copy
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import traceback

from phase_e_tools import read_json, write_json, sha256, compare_tokens
from phase_f_tools import load_pinned
from src.execution.hybrid_plan import (BATCHES, CHUNKS, MODES, MARGIN, MIN_GAIN_MS, shape_grid,
    representative_cases, first_mismatch, numeric_summary, crossover)


def finite_value(x):
    return x if math.isfinite(x) else str(x)


def report_rows(report):
    """Small, notebook-friendly tables, including failures and empty reports."""
    return [{k:r.get(k) for k in ('batch','chunk','final','mode','physical_rows','separate_full_ms',
            'separate_selective_ms','hybrid_ms','guarded_ms','raw_gain_vs_selective_ms',
            'guarded_gain_vs_selective_ms','raw_gain_vs_full_ms','guarded_gain_vs_full_ms','raw_agrees','guarded_agrees',
            'full_and_selective_agree','prefill_kv_max_abs','decode_kv_max_abs','recheck_rows','unresolved_rows',
            'peak_allocated_mib','incremental_peak_mib','selective_incremental_peak_mib')}
            for r in report.get('shape_rows',[])]


def drift_rows(report):
    out=[]
    for c in report.get('drift_cases',[]):
        for mode in MODES:
            for policy in ('raw','guarded'):
                record=c.get(mode,{}).get(policy,{})
                if record:
                    out.append(dict(case_id=c['case_id'],request_id=c['request_id'],batch=c['batch'],
                        chunk=c['chunk'],final=c['final'],old_length=c['old_length'],prefix_hit_tokens=c.get('prefix_hit_tokens'),
                        mode=mode,policy=policy,control_exact=c['separate']['all_exact'],
                        **{k:record.get(k) for k in ('all_exact','prefill_exact','decode_exact','initial_decode_agrees',
                            'initial_prefill_agrees','prefill_kv_max_abs','decode_kv_max_abs','minimum_decode_margin',
                            'prefill_margin','recheck_rows','unresolved_rows','prefix_unchanged','mismatches')}))
    return out


def run(args):
    import torch
    from src.phase_b_and_c import SimpleLeanExecutor
    from src.phase_f import PhaseFExecutor
    from src.execution.phase_f_config import Options
    from src.execution.fused_projections import FusionRuntime
    from src.execution.hybrid_executor import HybridExecutor
    from src.static_request import StaticRequestState
    from src.prefix_cache import InReplayPrefixCache
    from src.speculative.numerics import top_two_margin
    from src.speculative.verification import q1_resolves
    from tests.oracle import oracle_generate

    inputs=read_json(args.inputs)
    actual_rows=[r for group in inputs.values() for r in group]
    by_id={r['request_id']:r for r in actual_rows}
    if len(by_id)!=len(actual_rows):
        raise ValueError('Public request IDs must be unique')
    plans=representative_cases(inputs,args.prompts)
    report=dict(settings=dict(prompts=args.prompts,repeats=args.repeats,warmups=args.warmups,
                     batches=list(BATCHES),chunks=list(CHUNKS),modes=list(MODES),margin=MARGIN,
                     min_gain_ms=MIN_GAIN_MS,drift_case_ids=[p['case_id'] for p in plans],
                     budget_note='Generate every requested output token, including EOS, per benchmark contract.',
                     timing_note='One target/graph runtime; rotate and reverse method order; reset outside timer. '
                                 'Guarded time includes actual low-margin Stage A; no prefix insertion timed. '
                                 'Absolute peak includes diagnostic initial-KV snapshots; incremental peak subtracts live allocation at start.'),
                fingerprints=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary)),
                complete=False,pinned_canary_exact=False,shape_rows=[],drift_cases=[])
    write_json(args.out,report)
    try:
        ctx,env=load_pinned(args)
        report['environment']=env
        canary=read_json(args.canary)
        oracle=canary['request']
        got=oracle_generate(ctx,oracle['prompt_ids'],oracle['output_tokens'])
        compare_tokens({oracle['request_id']:got},{oracle['request_id']:canary['expected_token_ids']},'F3 pinned canary')
        report['pinned_canary_exact']=True
        write_json(args.out,report)
        # Build the unmodified serial oracle before any probe forward. Only
        # offline comparison reads these token IDs, not setup/continuation.
        expected={}
        for r in actual_rows:
            expected[r['request_id']]=oracle_generate(ctx,r['prompt_ids'],r['output_tokens'])
            print('Pristine oracle:',r['request_id'],len(expected[r['request_id']]),flush=True)
        report['oracle_token_ids']=expected
        write_json(args.out,report)

        # The two separate controls share exactly the same Q1 graph/cache.
        # Do not call prepare_fusion (it marks model layouts immutable).
        full=SimpleLeanExecutor(ctx,contiguous_fast_path=True,use_cuda_graph=True)
        selective=PhaseFExecutor(ctx,Options(selective_logits=True),FusionRuntime(ctx.target,'none'))
        cache=selective.cache
        graph=selective.graph_decoder
        assert full.cache is cache and full.graph_decoder is graph
        hybrid=HybridExecutor(ctx.target,cache)

        def new_request(row,slot):
            return StaticRequestState(row['request_id'],0.,list(row['prompt_ids']),row['output_tokens'],
                                      kv_slot_id=slot,prompt_tensor=torch.tensor([row['prompt_ids']],dtype=torch.long,device=ctx.device))

        def clone_request(r):
            result=copy(r)
            result.output_ids=list(r.output_ids)
            return result

        def commit(r,token,device_token=None):
            assert type(token) is int and not r.is_finished
            if device_token is not None:
                r.last_token=device_token.reshape(1,1)
            assert r.last_token is not None
            r.output_ids.append(token)
            r.emitted_count+=1
            assert cache.get_seq_length(r.kv_slot_id)==len(r.prompt_ids)+r.emitted_count-1

        def prefill_to(r,end):
            while r.prefill_offset<end:
                token=selective.prefill_chunk(r,min(128,end-r.prefill_offset))
                if token is not None:
                    commit(r,token)
            assert cache.get_seq_length(r.kv_slot_id)==end

        def select_decoders(b,index,excluded):
            # Prefer diverse prompt lengths and fresh histories, not oracle
            # predictions or IDs chosen by correctness. Deterministic rotation.
            candidates=[r for r in actual_rows if r['request_id']!=excluded and r['output_tokens']>=4]
            pivot=(index*5)%len(candidates)
            return (candidates[pivot:]+candidates[:pivot])[:b]

        class State:
            """Identical initial valid KV and real greedy histories for all arms."""
            def __init__(self,pre_row,b,old,chunk,index,noncontiguous=False,donor=None,snapshot=False):
                cache.reset(zero_buffers=True)
                graph.reset_buffers()
                owned=[cache.allocate() for _ in range(cache.max_active)]
                if noncontiguous:
                    self.pre_slot=owned[1]
                    ds=[s for s in owned[::2]+owned[1::2] if s!=self.pre_slot][:b]
                else:
                    ds=owned[:b]
                    self.pre_slot=owned[b]
                for s in owned:
                    if s not in ds and s!=self.pre_slot: cache.release(s)
                self.pre=new_request(pre_row,self.pre_slot)
                self.dec=[new_request(r,s) for r,s in zip(select_decoders(b,index,pre_row['request_id']),ds,strict=True)]
                for r in self.dec:
                    prefill_to(r,len(r.prompt_ids))
                # Consume actual model outputs to create nontrivial decode
                # histories. No reference token IDs enter the request state.
                for j in range(index%3):
                    active=[r for r in self.dec if not r.is_finished and r.remaining_output>1]
                    for r,t in zip(active,graph.decode_batch(active),strict=True): commit(r,t)
                self.prefix_hit_tokens=0
                if donor is not None:
                    assert old and donor['prompt_ids'][:old]==pre_row['prompt_ids'][:old]
                    donated=new_request(donor,self.pre_slot)
                    prefill_to(donated,old)
                    pool=InReplayPrefixCache(cache.num_layers,cache.num_kv_heads,cache.head_dim,
                               block_size=16,max_blocks=old//16,dtype=cache.dtype,device=cache.device)
                    pool.insert_from_slot(cache,self.pre_slot,donor['prompt_ids'],old)
                    cache.rollback(self.pre_slot,0)
                    blocks,matched=pool.match(self.pre.prompt_ids)
                    assert matched==old
                    pool.restore_to_slot(cache,self.pre_slot,blocks)
                    self.pre.prefill_offset=old
                    self.prefix_hit_tokens=matched
                else:
                    prefill_to(self.pre,old)
                self.chunk=chunk
                self.initial_lengths={r.kv_slot_id:cache.get_seq_length(r.kv_slot_id) for r in [*self.dec,self.pre]}
                self.snapshots={}
                if snapshot:
                    self.snapshots={s:(cache.k_cache[:,s,:,:n,:].clone(),cache.v_cache[:,s,:,:n,:].clone())
                                    for s,n in self.initial_lengths.items()}
                torch.cuda.synchronize()

            def restore(self):
                # Only appended KV is mutated. In drift cases restore actual
                # snapshots too, so no preceding experiment can leak history.
                for s,n in self.initial_lengths.items():
                    cache.rollback(s,n)
                    if s in self.snapshots:
                        k,v=self.snapshots[s]
                        cache.k_cache[:,s,:,:n,:].copy_(k)
                        cache.v_cache[:,s,:,:n,:].copy_(v)
                return [clone_request(r) for r in self.dec], clone_request(self.pre)

            def prefix_unchanged(self):
                return all(torch.equal(cache.k_cache[:,s,:,:n,:],self.snapshots[s][0]) and
                           torch.equal(cache.v_cache[:,s,:,:n,:],self.snapshots[s][1])
                           for s,n in self.initial_lengths.items() if s in self.snapshots)

            def writes(self):
                # One vectorized gather across decode slots, one contiguous
                # slice for prefill; retain only written rows for comparison.
                slots=torch.tensor([r.kv_slot_id for r in self.dec],device=ctx.device,dtype=torch.long)
                pos=torch.tensor([self.initial_lengths[r.kv_slot_id] for r in self.dec],device=ctx.device,dtype=torch.long)
                start=self.initial_lengths[self.pre_slot]
                end=start+self.chunk
                def read(x):
                    dec=x.permute(0,1,3,2,4)[:,slots,pos,:,:].clone()
                    pre=x[:,self.pre_slot,:,start:end,:].clone()
                    return dec,pre
                dk,pk=read(cache.k_cache);dv,pv=read(cache.v_cache)
                return dict(decode_k=dk,decode_v=dv,prefill_k=pk,prefill_v=pv)

        def diff(writes,reference):
            result={}
            for key,x in writes.items():
                delta=(x.float()-reference[key].float()).abs().flatten(1)
                maximum=delta.amax(1).tolist()
                means=delta.mean(1).tolist()
                result[key]=dict(layer_max_abs=[finite_value(v) for v in maximum],
                                 layer_mean_abs=[finite_value(v) for v in means],
                                 max_abs=finite_value(max(maximum)) if all(math.isfinite(v) for v in maximum) else 'nonfinite',
                                 mean_abs=finite_value(sum(means)/len(means)))
            for group in ('decode','prefill'):
                values=[result[group+'_'+kv]['max_abs'] for kv in ('k','v')]
                result[group+'_kv_max_abs']=max(values) if all(isinstance(v,(int,float)) for v in values) else 'nonfinite'
            return result

        def separate(dec,pre,chunk,*,use_full=False,diagnostic=False):
            ex=full if use_full else selective
            if diagnostic:
                ids,margins=graph.decode_batch(dec,return_margins=True)
            else:
                ids=graph.decode_batch(dec)
                margins=[]
            for r,t in zip(dec,ids,strict=True): commit(r,t)
            final=pre.remaining_prefill<=chunk
            pm=None
            if diagnostic and final and not use_full:
                start=pre.prefill_offset
                x=pre.prompt_tensor[:,start:start+chunk]
                logits=selective._selected_forward(x,pre.kv_slot_id)[:,0,:]
                pre.prefill_offset+=x.shape[1]
                pre.last_token=logits.argmax(-1,keepdim=True)
                token=int(pre.last_token.item()); pm=float(top_two_margin(logits).item())
                pre.prompt_tensor=None
            else:
                token=ex.prefill_chunk(pre,chunk)
            if token is not None: commit(pre,token)
            return dict(decode_ids=ids,prefill_id=token,decode_margins=margins,prefill_margin=pm,
                        recheck_rows=0,unresolved_rows=[],recheck_ms=0.)

        def packed(dec,pre,chunk,mode,guarded):
            old=[cache.get_seq_length(r.kv_slot_id) for r in dec]
            out=hybrid.forward(dec,pre,chunk,pad_to_8=mode=='pad_to_8')
            ids=list(out.decode_ids)
            tokens=[out.device_ids[i:i+1] for i in range(len(dec))]
            risky=[i for i,m in enumerate(out.decode_margins) if not math.isfinite(m) or m<=MARGIN]
            unresolved=[]; rechecks=[]; recheck_ms=0.
            if guarded and risky:
                start=perf_counter()
                for i in risky: cache.rollback(dec[i].kv_slot_id,old[i])
                new,margins=graph.decode_batch([dec[i] for i in risky],return_margins=True)
                for i,t,m in zip(risky,new,margins,strict=True):
                    if not q1_resolves(ids[i],t,m,MARGIN): unresolved.append(dec[i].request_id)
                    rechecks.append(dict(request_id=dec[i].request_id,fast=ids[i],q1=t,
                                         margin=finite_value(m),fast_margin=finite_value(out.decode_margins[i])))
                    ids[i]=t; tokens[i]=dec[i].last_token
                recheck_ms=(perf_counter()-start)*1000
            for r,t,dev in zip(dec,ids,tokens,strict=True): commit(r,t,dev)
            pre.prefill_offset+=min(chunk,pre.remaining_prefill)
            if out.prefill_id is not None:
                pre.prompt_tensor=None
                commit(pre,out.prefill_id,out.device_ids[len(dec):len(dec)+1])
            return dict(decode_ids=ids,raw_decode_ids=out.decode_ids,prefill_id=out.prefill_id,
                        decode_margins=out.decode_margins,prefill_margin=out.prefill_margin,
                        risky_rows=len(risky),recheck_rows=len(rechecks),rechecks=rechecks,
                        unresolved_rows=unresolved,recheck_ms=recheck_ms,
                        physical_rows=out.physical_rows,real_rows=out.real_rows)

        def pred_equal(a,b):
            return a['decode_ids']==b['decode_ids'] and a['prefill_id']==b['prefill_id']

        def finite_margins(a):
            return all(math.isfinite(m) for m in a['decode_margins']) and (a['prefill_margin'] is None or math.isfinite(a['prefill_margin']))

        def continue_greedy(dec,pre):
            # All later steps use ordinary lean prefill and Q1 graph, never
            # teacher forcing, speculation, or oracle inputs. No EOS stop.
            while not pre.prefill_done:
                token=selective.prefill_chunk(pre,256)
                if token is not None: commit(pre,token)
            rows=[*dec,pre]
            while True:
                active=[r for r in rows if not r.is_finished]
                if not active: break
                for r,t in zip(active,graph.decode_batch(active),strict=True): commit(r,t)
            return {r.request_id:list(r.output_ids) for r in rows}

        def continuation_result(dec,pre,step,unchanged,kv=None,ref=None):
            outputs=continue_greedy(dec,pre)
            mismatches={rid:error for rid,tokens in outputs.items() if (error:=first_mismatch(tokens,expected[rid])) is not None}
            record=dict(all_exact=not mismatches,exact_request_fraction=(len(outputs)-len(mismatches))/len(outputs),prefill_exact=pre.request_id not in mismatches,
                        decode_exact=all(r.request_id not in mismatches for r in dec),
                        token_ids=outputs,mismatches=mismatches,prefix_unchanged=unchanged,
                        initial_decode_ids=step['decode_ids'],initial_prefill_id=step['prefill_id'],
                        decode_margins=[finite_value(m) for m in step['decode_margins']],
                        minimum_decode_margin=finite_value(min(step['decode_margins'])) if step['decode_margins'] else None,
                        prefill_margin=finite_value(step['prefill_margin']) if step['prefill_margin'] is not None else None,
                        finite_margins=finite_margins(step),recheck_rows=step['recheck_rows'],
                        unresolved_rows=step['unresolved_rows'],recheck_ms=step['recheck_ms'],rechecks=step.get('rechecks',[]),
                        raw_decode_ids=step.get('raw_decode_ids',step['decode_ids']))
            # Compare first mixed-step predictions separately from the full
            # continuation, and store per-layer K and V delta diagnostics.
            if ref is not None:
                record.update(initial_decode_agrees=step['decode_ids']==ref['decode_ids'],
                              initial_prefill_agrees=step['prefill_id']==ref['prefill_id'])
            if kv is not None:
                record.update(kv)
            return record

        # 20 representative full-budget numerical cases, independent of timing.
        for i,plan in enumerate(plans):
            print('DRIFT',plan,flush=True)
            row=by_id[plan['request_id']]
            state=State(row,plan['batch'],plan['old_length'],plan['chunk'],i,plan['noncontiguous'],
                        by_id.get(plan['donor_id']),snapshot=True)
            dec,pre=state.restore()
            baseline=separate(dec,pre,state.chunk,diagnostic=True)
            ref_writes=state.writes()
            record={**plan,'prefix_hit_tokens':state.prefix_hit_tokens,'decode_request_ids':[r.request_id for r in dec],
                    'initial_decode_histories':{r.request_id:r.output_ids for r in state.dec},'complete':False,
                    'separate':continuation_result(dec,pre,baseline,state.prefix_unchanged())}
            for mode in MODES:
                dec,pre=state.restore()
                step=packed(dec,pre,state.chunk,mode,False)
                kv=diff(state.writes(),ref_writes)
                raw=continuation_result(dec,pre,step,state.prefix_unchanged(),kv,baseline)
                if step['risky_rows']:
                    dec,pre=state.restore()
                    guarded_step=packed(dec,pre,state.chunk,mode,True)
                    guarded=continuation_result(dec,pre,guarded_step,state.prefix_unchanged(),diff(state.writes(),ref_writes),baseline)
                else:
                    guarded={**raw,'recheck_rows':0,'unresolved_rows':[],'recheck_ms':0.,'rechecks':[]}
                record[mode]=dict(raw=raw,guarded=guarded)
                print(mode, 'raw exact:',raw['all_exact'],'stage A exact:',guarded['all_exact'],
                      'prefill KV max:',raw['prefill_kv_max_abs'],'decode KV max:',raw['decode_kv_max_abs'],
                      'first errors:',raw['mismatches'],'stage A rows:',guarded['recheck_rows'],flush=True)
            record['complete']=True
            report['drift_cases'].append(record)
            report['numerical']=numeric_summary(report)
            write_json(args.out,report)
            del state,ref_writes
        print('Numerical gate:',json.dumps(numeric_summary(report)),flush=True)

        # Paired shape sweep, every arm runs on the same cache/graph/model.
        # Drift samples are untimed and all warmups/reset/fixture prep excluded.
        # Interleave the two controls among candidate calls, then rotate and
        # reverse by repeat (rather than measuring a whole mode in isolation).
        methods=['separate_selective','unpadded','pad_to_8','separate_full','unpadded_stage_a','pad_to_8_stage_a']
        long_prompts=[r for r in actual_rows if len(r['prompt_ids'])>=512]
        for i,(b,c,final) in enumerate(shape_grid()):
            src=long_prompts[i%len(long_prompts)]
            old=128
            n=old+c+(0 if final else 64)
            row={**src,'request_id':f'shape-{i:02d}','prompt_ids':src['prompt_ids'][:n]}
            assert len(row['prompt_ids'])==n
            state=State(row,b,old,c,i,False,snapshot=True)
            def one(method,diagnostic=False):
                dec,pre=state.restore()
                if method.startswith('separate'):
                    return separate(dec,pre,c,use_full=method=='separate_full',diagnostic=diagnostic)
                return packed(dec,pre,c,method.removesuffix('_stage_a'),method.endswith('_stage_a'))
            # Warm each method. Restore+sync always outside timed region.
            for _ in range(args.warmups):
                for method in methods: one(method)
            samples={m:[] for m in methods}
            trial_orders=[]
            for rep in range(args.repeats):
                pivot=(rep+i)%len(methods)
                order=methods[pivot:]+methods[:pivot]
                if rep%2: order=list(reversed(order))
                trial_orders.append(order)
                for method in order:
                    dec,pre=state.restore()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    allocated_before=torch.cuda.memory_allocated()
                    start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
                    start_event.record();start=perf_counter()
                    if method.startswith('separate'):
                        result=separate(dec,pre,c,use_full=method=='separate_full')
                    else:
                        result=packed(dec,pre,c,method.removesuffix('_stage_a'),method.endswith('_stage_a'))
                    end_event.record();end_event.synchronize()
                    wall=(perf_counter()-start)*1000
                    # Record JSON-safe raw predictions plus actual low-margin recheck cost.
                    samples[method].append(dict(wall_ms=wall,cuda_ms=start_event.elapsed_time(end_event),
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                         incremental_peak_mib=(torch.cuda.max_memory_allocated()-allocated_before)/2**20,
                         decode_ids=result['decode_ids'],prefill_id=result['prefill_id'],
                         recheck_rows=result['recheck_rows'],unresolved_rows=result['unresolved_rows'],
                         recheck_ms=result['recheck_ms']))
            base=one('separate_selective',True);ref_writes=state.writes()
            for mode in MODES:
                raw=one(mode,True);kv=diff(state.writes(),ref_writes)
                unchanged=state.prefix_unchanged()
                guarded=one(mode+'_stage_a',True)
                guard_kv=diff(state.writes(),ref_writes)
                unresolved=sorted(set(guarded['unresolved_rows']).union(*(x['unresolved_rows'] for x in samples[mode+'_stage_a'])))
                med=lambda m:median(x['wall_ms'] for x in samples[m])
                gain=lambda baseline,m:median(a['wall_ms']-b['wall_ms'] for a,b in zip(samples[baseline],samples[m],strict=True))
                agree=lambda m:all(pred_equal(a,b) for a,b in zip(samples['separate_selective'],samples[m],strict=True))
                out=dict(batch=b,chunk=c,final=final,mode=mode,context=old,layout='contiguous',
                         physical_rows=raw['physical_rows'],complete=True,separate_full_ms=med('separate_full'),
                         separate_selective_ms=med('separate_selective'),hybrid_ms=med(mode),guarded_ms=med(mode+'_stage_a'),
                         raw_gain_vs_selective_ms=gain('separate_selective',mode),
                         guarded_gain_vs_selective_ms=gain('separate_selective',mode+'_stage_a'),
                         raw_gain_vs_full_ms=gain('separate_full',mode),guarded_gain_vs_full_ms=gain('separate_full',mode+'_stage_a'),
                         raw_agrees=pred_equal(raw,base) and agree(mode) and unchanged and all(isinstance(kv[g+'_kv_max_abs'],(int,float)) for g in ('decode','prefill')),
                         guarded_agrees=pred_equal(guarded,base) and agree(mode+'_stage_a') and state.prefix_unchanged() and all(isinstance(guard_kv[g+'_kv_max_abs'],(int,float)) for g in ('decode','prefill')),
                         full_and_selective_agree=agree('separate_full'),finite_margins=finite_margins(raw) and finite_margins(guarded),
                         recheck_rows=guarded['recheck_rows'],unresolved_rows=unresolved,
                         guarded_prefill_kv_max_abs=guard_kv['prefill_kv_max_abs'],guarded_decode_kv_max_abs=guard_kv['decode_kv_max_abs'],
                         peak_allocated_mib=max(x['peak_allocated_mib'] for x in samples[mode]),
                         guarded_peak_allocated_mib=max(x['peak_allocated_mib'] for x in samples[mode+'_stage_a']),
                         incremental_peak_mib=max(x['incremental_peak_mib'] for x in samples[mode]),
                         selective_incremental_peak_mib=max(x['incremental_peak_mib'] for x in samples['separate_selective']),
                         decode_margins=[finite_value(x) for x in raw['decode_margins']],
                         separate_decode_margins=[finite_value(x) for x in base['decode_margins']],
                         separate_prefill_margin=finite_value(base['prefill_margin']) if base['prefill_margin'] is not None else None,
                         prefill_margin=finite_value(raw['prefill_margin']) if raw['prefill_margin'] is not None else None,
                         samples={m:samples[m] for m in ('separate_full','separate_selective',mode,mode+'_stage_a')},
                         trial_orders=trial_orders,**kv)
                report['shape_rows'].append(out)
                print('SHAPE',json.dumps({k:v for k,v in out.items() if k not in ('samples','trial_orders','decode_k','decode_v','prefill_k','prefill_v')}),flush=True)
            write_json(args.out,report)
            del state,ref_writes
        report['complete']=True
        report['decision']=crossover(report)
        write_json(args.out,report)
        print('Decision:',json.dumps({k:v for k,v in report['decision'].items() if k!='rows'}),flush=True)
        print('Eligible shapes:',[r for r in report['decision']['rows'] if r['eligible']],flush=True)
        return 0  # A measured numerical/performance no-go is not a runtime error.
    except Exception as exc:
        report['complete']=False
        report['error']=dict(message=repr(exc),traceback=traceback.format_exc())
        write_json(args.out,report)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    p.add_argument('--out',type=Path,default=Path('results/phase_f3_probe.json'))
    p.add_argument('--prompts',type=int,default=20)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--warmups',type=int,default=1)
    args=p.parse_args()
    if not 15<=args.prompts<=20 or args.repeats<3 or args.warmups<1:
        p.error('Require 15..20 prompts, at least 3 repetitions and 1 warmup')
    if args.out.resolve().parent!=Path('results').resolve() or not args.out.name.startswith('phase_f3_'):
        p.error('Use a separate results/phase_f3_* file; frozen data must not be overwritten')
    return run(args)

if __name__=='__main__': raise SystemExit(main())
