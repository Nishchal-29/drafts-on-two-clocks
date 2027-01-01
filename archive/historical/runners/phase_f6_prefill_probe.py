"""F.6: pre-capture, qualify, and directly benchmark exact-shape prefill graphs.

Reuse the hash-verified F.5S serial references; no new oracle mining, affinity
diagnostics, or baseline-only calibration blocker. Default is a single run.
"""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter, sleep
import traceback

from phase_e_tools import read_json, sha256, write_json
from phase_f41_tools import digest
from phase_f5_tools import replay
from phase_f5_requalify import gpu_telemetry
from phase_f5s_benchmark import HostWindow, configure_threads
from phase_f5s_qualify import (ROOT, fingerprints as f5s_fingerprints, make_cases, validate_numerical)
from phase_f_tools import load_pinned
from phase_f6_policy import (ARMS, CANONICAL, FROZEN, GRAPH, GRAPH_A, GRAPH_B, FAMILIES,
    benchmark_summary, capture_plan, numerical_gate, order_for_round, shape_name)
from src.execution.f5r_audit import instrument, finish
from src.execution.f5r_policy import exact_trial
from src.execution.f5s_policy import canonical_trace_checks, mismatch_details


NEW_SRC = 'src/execution/prefill_graph.py'
F6_FILES = (NEW_SRC, 'phase_f6_executor.py', 'phase_f6_policy.py', 'phase_f6_prefill_probe.py',
             'phase_f5s_benchmark.py')


def prior_fingerprints(inputs,canary,root=ROOT):
    # The older F.5S fingerprint includes every src/**/*.py. F.6 adds exactly
    # one independent source; exclude ONLY that new module from the historical
    # comparison. Every existing source, fixture and oracle hash is still
    # verified by the unchanged F.5S validator. Its old contract is not edited.
    fp=f5s_fingerprints(inputs,canary,root)
    files=dict(fp['source']['files'])
    files.pop(NEW_SRC,None)
    return {**fp,'source':dict(files=files,sha256=digest(files))}


def f6_fingerprints(inputs,canary,root=ROOT):
    return dict(prior=prior_fingerprints(inputs,canary,root),
                new_sources={name:sha256(Path(root)/name) for name in F6_FILES})


def select_f5s(project=ROOT):
    project=Path(project); inputs=project/'public-inputs.json'; canary=project/'public-oracle.json'
    fp=prior_fingerprints(inputs,canary,project); inp,can=read_json(inputs),read_json(canary)
    for path in sorted((project/'results').glob('phase_f5s_numerical_*.json'),reverse=True):
        try:
            n=read_json(path); cases=make_cases(n['vocab_size'],inp,can)
            validate_numerical(path,fp,n['environment'],cases,can)
            return path
        except (KeyError,ValueError,TypeError,IndexError,OSError):
            continue
    raise ValueError('No exact compatible historical F.5S numerical checkpoint')


def verifier_audit():
    from src.speculative.policy import D4_GRAPH_MIN_BATCH, D43_COOLDOWN
    return dict(frozen_variant=D43_COOLDOWN,graph_min_batch=D4_GRAPH_MIN_BATCH.get(D43_COOLDOWN),
        existing_graph_physical_shape=[8,5,848],frozen_eager_shape='variable B, Q, actual max KV length; 840-slot allocation',
        decision='retain-eager-verification',
        reason=('D.4.3 intentionally selects eager verification; D.4 graph6/8 pilots were mixed/regressive. '
                'The old graph changes B/Q/KV extent and is not an exact-shape execution-only substitution.'),
        historical_evidence='results/phase_d4_pilot.json')


def probe_shapes(ctx,bank,keys,seed,trial_count=5):
    """Matched-state eager/graph prefill, exact entire slot + neighbor check.

    Different slots and prompts on two passes through a shuffled key order
    exercise pool reuse, staging overwrite, and final output lifetime.
    Only the requested shapes collect multiple timed pairs.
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
    detailed={(0,128),(128,128),(16,256),(272,240)}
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
                if pass_index==1 and (old,q) in detailed:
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


def run_one(ctx,label,requests,refs,variant,bank,cooldown,*,numerical=False):
    import torch
    from phase_f6_executor import make_phase_f6
    from phase_f5s_benchmark import host_valid
    window=HostWindow(); telemetry={}
    def before():
        torch.cuda.synchronize(); telemetry['before']=gpu_telemetry(); window.begin()
    def after():
        window.finish(completed=True); torch.cuda.synchronize(); telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    def factory(c,v,*,cold_arm=None):
        return make_phase_f6(c,v,bank=bank,cold_arm=cold_arm)
    try:
        row=replay(ctx,label,requests,refs,variant,None,engine_factory=factory,selective_logits=variant==GRAPH,
            before_timed=before,after_timed=after,factory_transform=instrument if numerical else None,
            audit_result=finish if numerical else None,capture_failure=True)
        row.update(gpu_telemetry=telemetry,host_timing=window.data)
        stats=row['stats']; errors=row['errors']
        if not host_valid(row): errors.append(dict(telemetry_invariant='host_window_complete'))
        if variant==GRAPH and stats:
            checks=dict(prefill_dispatch=stats['prefill_graph_calls']+stats['prefill_graph_fallback_calls']==stats['prefill_calls'],
                graph_event_count=len(stats['prefill_graph_events'])==stats['prefill_graph_calls'],
                no_graph_verification=stats['graph_verify_calls']==0,
                selective_logits=stats['final_prefill_calls']==stats['final_prefill_logit_rows']==len(requests))
            if numerical:
                audit=row.get('audit') or {}
                checks['audit_complete']=bool(audit.get('complete'))
                if checks['audit_complete']:
                    checks.update(canonical_trace_checks(audit,requests,stats))
                    expected=Counter(shape_name((p['old'],p['chunk'],p['final'])) for p in audit['prefills']
                                     if bank.supports((p['old'],p['chunk'],p['final'])))
                    checks['all_captured_shapes_used']=dict(expected)==stats['prefill_graph_shape_hits']
                    # Trace real graph exposure, not inferred solely by ID.
                    used=Counter((p['request_id'],p['old'],p['chunk'],p['final']) for p in stats['prefill_graph_events'])
                    expected_events=Counter((p['request_id'],p['old'],p['chunk'],p['final']) for p in audit['prefills']
                                            if bank.supports((p['old'],p['chunk'],p['final'])))
                    checks['graph_events_match_actual_prefills']=used==expected_events
                row['canonical_checks']=checks
            errors.extend(dict(telemetry_invariant=k) for k,ok in checks.items() if not ok)
        elif variant==CANONICAL and stats:
            if (stats.get('final_prefill_calls')!=len(requests) or
                stats.get('final_prefill_logits_avoided')!=0 or
                stats.get('phase_f_options',{}).get('selective_logits') is not False):
                errors.append(dict(telemetry_invariant='canonical_reference_logits'))
        if numerical:
            row['mismatch_details']=mismatch_details(errors,row.get('audit') or {})
        row['exact']=not errors
        return row
    finally:
        window.finish(completed=False)
        torch.cuda.synchronize()
        sleep(cooldown)


def tie_results(prior,rows,refs):
    results=[]
    for target in prior['oracle_tie_audit']:
        rid,offset,seed=target['request_id'],target['offset'],target['seed']
        labels=['pressure'] if seed is None else [label for label in refs if label.endswith(f'-seed{seed}') and rid in refs[label]]
        if len(labels)!=1: raise ValueError(f'Ambiguous tie target: {target}')
        label=labels[0]; row=rows[label]; stats=row.get('stats',{}); audit=row.get('audit') or {}
        actual=row.get('result',{}).get('token_ids',{}).get(rid,[])
        restores=[r for r in audit.get('prefix_restores',[]) if r['request_id']==rid]
        donors={d for r in restores for d in r['donors']}
        results.append(dict(workload=label,request_id=rid,offset=offset,expected=target['expected'],
            actual=actual[offset] if offset<len(actual) else None,
            exact=offset<len(actual) and actual[offset]==target['expected'],
            graph_prefills=[p for p in stats.get('prefill_graph_events',[]) if p['request_id']==rid],
            graph_donor_prefills=[p for p in stats.get('prefill_graph_events',[]) if p['request_id'] in donors],
            prefix_hit_tokens=sum(r['tokens'] for r in restores)))
    return results


def numerical_digest(report):
    # All evidence comes from actual replay and matched-shape probe, with
    # JSON roundtrip to canonicalize integer histogram keys.
    fields=('fingerprints','f5s_checkpoint_sha256','environment','case_sha256','capture_plan','probe','numerical','numerical_gate','tie_results')
    return digest(json.loads(json.dumps({k:report[k] for k in fields},allow_nan=False)))


def validate_f6_qualification(path,report,refs):
    n=read_json(path)
    for key in ('fingerprints','f5s_checkpoint_sha256','environment','case_sha256','capture_plan'):
        if n.get(key)!=report[key]: raise ValueError(f'F.6 qualification mismatch: {key}')
    if n.get('numerical_sha256')!=numerical_digest(n): raise ValueError('F.6 numerical evidence digest changed')
    if (sorted(tuple(p['key']) for p in n['probe'])!=sorted(tuple(k) for k in report['capture_plan']['keys']) or
        any(len(p.get('checks',[]))!=2 for p in n['probe'])):
        raise ValueError('F.6 matched-shape probe matrix is incomplete')
    gate=numerical_gate(n['numerical'],refs,n['probe'])
    if (gate!=n['numerical_gate'] or not gate['passed'] or len(n['tie_results'])!=20 or
        not all(t['exact'] for t in n['tie_results']) or n['tie_results']!=tie_results(report,n['numerical'],refs)):
        raise ValueError('F.6 exactness gate not passed')
    return n


def run(args,report):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    from src.execution.prefill_graph import PrefillGraphBank
    ctx,env=load_pinned(args); report['environment']=env
    inp,can=read_json(args.inputs),read_json(args.canary)
    cases=make_cases(ctx.target.config.vocab_size,inp,can); report['case_sha256']=digest(cases)
    prior,_=validate_numerical(args.f5s,report['fingerprints']['prior'],env,cases,can)
    refs=prior['oracle_token_ids']; report['oracle_sha256']=prior['oracle_sha256']
    report['oracle_regenerated']=False; report['oracle_tie_audit']=prior['oracle_tie_audit']
    plan=capture_plan(prior); report['capture_plan']=plan
    print('VERIFY AUDIT',json.dumps(report['verify_audit']),flush=True)
    print('CAPTURE PLAN',len(plan['keys']),'shapes', {f:plan['exposure'][f] for f in FAMILIES},flush=True)
    checkpoint=lambda:write_json(args.out,report)
    if args.stage=='benchmark':
        n=validate_f6_qualification(args.qualification,report,refs)
        for key in ('probe','numerical','numerical_gate','numerical_sha256','tie_results'): report[key]=n[key]
        report['qualification_sha256']=sha256(args.qualification)
    report['phase']='capture'; checkpoint()
    cache,_=get_shared_graph_runtime(ctx.target,max_active=ctx.max_active,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    keys=[tuple(k) for k in plan['keys']]
    bank=PrefillGraphBank(ctx.target,cache,keys)
    try:
        report.update(graph_memory=bank.memory,captures=bank.capture_rows); checkpoint()
        if args.stage!='benchmark':
            report['phase']='matched-shape-probe'
            report['probe']=probe_shapes(ctx,bank,keys,args.seed,args.probe_trials); checkpoint()
            if not all(r['exact'] for r in report['probe']):
                report.update(phase='finished',complete=True,decision='blocked-graph-kv-or-token-drift'); return
            report['phase']='numerical'; rows=report['numerical']={}
            for label,requests in cases.items():
                row=run_one(ctx,label,requests,refs[label],GRAPH,bank,args.cooldown_s,numerical=True)
                rows[label]=row; checkpoint()
            report['tie_results']=tie_results(prior,rows,refs)
            gate=numerical_gate(rows,refs,report['probe']); report['numerical_gate']=gate
            report['numerical_sha256']=numerical_digest(report); checkpoint()
            print('NUMERICAL GATE',json.dumps(gate,indent=2),flush=True)
            passed=gate['passed'] and len(report['tie_results'])==20 and all(t['exact'] for t in report['tie_results'])
            if not passed or args.stage=='numerical':
                report.update(phase='finished',complete=True,decision='benchmark-ready' if passed else 'blocked-numerical'); return
        # Warm up each variant/workload once, after capture and correctness.
        # Capture is never included in replay TTFT; startup cost is separate.
        report['phase']='discarded-warmups'; report['warmups']={}
        for label in FAMILIES:
            report['warmups'][label]={}
            for v in (FROZEN,CANONICAL,GRAPH):
                row=run_one(ctx,label,cases[label],refs[label],v,bank,args.cooldown_s)
                report['warmups'][label][v]=row
                if not exact_trial(row,refs[label]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup'); return
            checkpoint()
        report['phase']='benchmark'; groups=report['rounds']={f:[] for f in FAMILIES}
        rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES); rng.shuffle(families)
            for label in families:
                order=order_for_round(i); arms={}
                print('BENCHMARK',label,'round',i+1,order,flush=True)
                for arm in order:
                    variant=GRAPH if arm in (GRAPH_A,GRAPH_B) else arm
                    arms[arm]=run_one(ctx,label,cases[label],refs[label],variant,bank,args.cooldown_s)
                groups[label].append(dict(order=order,arms=arms)); checkpoint()
        resident=bank.memory['resident_allocated_mib']; slack=max(0.,bank.memory['resident_reserved_mib']-resident)
        summary=benchmark_summary(groups,refs,resident,slack)
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:
        bank.close(); gc.collect(); torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark'),default='all')
    p.add_argument('--f5s',type=Path); p.add_argument('--qualification',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json')
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8); p.add_argument('--probe-trials',type=int,default=5)
    p.add_argument('--cooldown-s',type=float,default=1.5); p.add_argument('--seed',type=int,default=60016)
    args=p.parse_args()
    if args.trials<8 or args.trials%4 or args.probe_trials<3 or not 1.5<=args.cooldown_s<=10:
        p.error('Require >=8 balanced trials, >=3 probe pairs, cooldown 1.5-10 s')
    if (args.stage=='benchmark')!=(args.qualification is not None): p.error('--qualification required only in benchmark stage')
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    if args.f5s is None: args.f5s=select_f5s(ROOT)
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,
                fingerprints=f6_fingerprints(args.inputs,args.canary),f5s_checkpoint_sha256=sha256(args.f5s),
                verify_audit=verifier_audit(),settings=dict(trials=args.trials,probe_trials=args.probe_trials,
                    cooldown_s=args.cooldown_s,seed=args.seed))
    try:
        report['thread_controls']=configure_threads(); run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally:
        write_json(args.out,report)


if __name__=='__main__': main()
