"""Release-only numerical and three-trial public validation of the actual adapter.
Run at repository root: python -m benchmark.public_submission --stage all
No oracle generation; the independently verified archival references are used
only by the checker after engine output. No research shape/profiling sweeps.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from phase_e_tools import (CheckedEngine, TrackedFactory, check_fresh_engine,
    validate_trial, validate_practice, compare_tokens, check_environment,
    read_json, write_json, sha256, require, print_summary, VARIANTS, WORKLOADS)
from src.execution.f12_frozen_config import OPTIMIZED, ABLATION, OPTIONS, TARGET_REVISION
from src.execution.f12_policy import coverage, full_coverage, RECOVERY
import submission

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'benchmark/release_reference.json'
MANIFEST = ROOT/'results/f12_freeze_manifest.json'
INPUTS = ROOT/'public-inputs.json'
CANARY = ROOT/'public-oracle.json'


def verified_reference():
    manifest = read_json(MANIFEST)
    require(manifest['status']=='adapter-integrated-awaiting-t4-validation', 'Unexpected release manifest')
    for name, digest in manifest['files'].items():
        require(sha256(ROOT/name)==digest, f'Release source/evidence changed: {name}')
    ref = read_json(REFERENCE)
    require(ref['fixture_sha256']==sha256(INPUTS) and ref['canary_sha256']==sha256(CANARY), 'Pinned public fixture changed')
    require(len(ref['cases'])==25 and len(ref['fixed'])==3 and len(ref['ties'])==20, 'Incomplete reference')
    inputs = read_json(INPUTS)
    canary=read_json(CANARY); request=canary['request']
    require(ref['cases']['canary']['requests']==[request] and ref['cases']['canary']['expected']=={request['request_id']:canary['expected_token_ids']},'Pinned canary reference differs')
    for f in WORKLOADS:
        require(ref['cases'][f]['requests']==inputs[f], f'{f}: public fixture differs from pinned reference')
    return ref, sha256(MANIFEST)


def setup(ref):
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k]='1'
    import torch
    import transformers
    from src.model import load_context, TARGET_REVISION as revision
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, 'Select one Colab Tesla T4')
    require(torch.cuda.get_device_capability(0)==(7,5) and torch.cuda.get_device_name(0).endswith('T4'), 'Tesla T4 required')
    env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),transformers=transformers.__version__,target_revision=revision)
    require(env==ref['environment'] and revision==TARGET_REVISION,'Pinned environment mismatch')
    check_environment(env,read_json(CANARY))
    ctx=load_context()
    return ctx,env


def gpu_snapshot():
    import torch
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return dict(device_free_mib=free/2**20,device_total_mib=total/2**20,
        allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def check_stats(stats,variant,requests,ref=None,*,known_coverage=False):
    if variant=='baseline':
        return
    expected=OPTIMIZED if variant=='optimized' else ABLATION
    require(stats['release_variant']==expected,'Adapter variant changed')
    inv=stats['release_inventory']
    require((inv['prefill'],inv['verify'],inv['folded'],inv['graph_count'],inv['legacy_q1'],inv['legacy_groups'])==(24,30,3,57,0,0),'Physical graph inventory mismatch')
    for k,v in OPTIONS.items():
        require(k in stats and stats[k]==v, f'Frozen option changed: {k}')
    require(stats['temporal_mode']=='cooldown' and stats['speculation_mode']=='local' and stats['prefill_aware'] and stats['early_emit']
        and not stats['defer_recheck_prefill'] and stats['defer_readmitted_recheck_prefill'] and not stats['f7_budgeted'], 'Frozen scheduler changed')
    require(stats['phase_f_options']==dict(selective_logits=True,batched_prefix=True,emit_before_copy=False,fusion='none'),'Frozen F.1/F.7 options changed')
    require(stats['final_prefill_calls']==stats['final_prefill_logit_rows']==len(requests),'Selective logits invariant failed')
    c=coverage(stats)
    require(c['prefill_graph_calls']+stats['prefill_graph_fallback_calls']==c['prefill_calls'],'Prefill dispatch accounting')
    require(c['verify_graph_calls']+stats['f9_actual_eager_verify_calls']==c['verify_calls'],'Verify dispatch accounting')
    require(len(stats['f9_verify_events'])==c['verify_calls'] and len(stats['f9_q1_events'])==c['q1_calls'],'Graph event accounting')
    if variant=='ablation':
        # Eager verify changes wall time; release ordering can naturally change.
        # Isolate the dispatch policy, not force identical live batch trajectories.
        require(c['verify_graph_calls']==0 and not any(e['graph'] for e in stats['f9_verify_events']),'Ablation used verification graph')
        if known_coverage:
            require(c['verify_calls']>0 and c['prefill_graph_calls']>0 and c['q1_optimized']>0, 'Ablation did not exercise the intended mechanisms')
    elif known_coverage:
        require(full_coverage(c),'Known workload lost complete graph coverage')
    if ref is not None:
        require(all(stats[k]<=ref['recovery'][k] for k in RECOVERY),'Recovery regression')


def replay(ctx,variant,requests,expected,label,cooldown,*,known_coverage=False,ref=None):
    import torch
    from practice import run_replay
    from src.baseline import BaselineEngine
    from src.execution.f12_runtime import clear_frozen_runtime,runtime_info
    from src.cuda_graph_decoder import clear_shared_graph_runtimes
    family='pressure' if label.startswith('pressure') else 'burst'
    if variant=='baseline':
        clear_frozen_runtime()
        clear_shared_graph_runtimes(ctx.target)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    before=gpu_snapshot(); timing={}; original_gc=gc.isenabled()
    def build(c):
        engine=BaselineEngine(c) if variant=='baseline' else submission.make_engine(c,variant)
        if tracked.created==1:
            torch.cuda.synchronize()
            timing['before']=gpu_snapshot()
            timing['owner_before']=runtime_info()
            gc.collect(); gc.disable()
            timing['wall_start']=time.perf_counter();timing['cpu_start']=time.process_time()
        return engine
    tracked=TrackedFactory(build)
    try:
        result=run_replay(tracked,ctx,requests,family)
        timing['wall_ms']=(time.perf_counter()-timing.pop('wall_start'))*1000
        timing['cpu_ms']=(time.process_time()-timing.pop('cpu_start'))*1000
        timing['owner_after']=runtime_info()
        if variant!='baseline':
            require(timing['owner_after']==timing['owner_before'],'Runtime changed/captured during timed replay')
        timing['after']=gpu_snapshot()
        engine=tracked.finish()
        stats=engine.get_stats() if hasattr(engine,'get_stats') else {}
        del engine
        metrics=validate_trial(result,requests,family,f'{label}/{variant}')
        compare_tokens(result['token_ids'],expected,f'{label}/{variant}')
        check_stats(stats,variant,requests,ref,known_coverage=known_coverage)
        metrics['exact_request_fraction']=1.
        metrics['peak_reserved_mib']=timing['after']['peak_reserved_mib']
        row=dict(exact=True,result=result,stats=stats,metrics=metrics,host_timing=timing,device_before_factory=before)
        print(label,variant,'EXACT',json.dumps({k:metrics.get(k) for k in ('p95_ttft_ms','p95_worst_gap_ms','makespan_ms','peak_allocated_mib')}),flush=True)
        return row
    finally:
        if original_gc:gc.enable()
        else:gc.disable()
        time.sleep(cooldown)


def fixed_replay(ctx,label,record,fixed):
    import torch
    engine=submission.make_engine(ctx,'optimized'); check_fresh_engine(engine)
    checker=CheckedEngine(engine)
    by_id={r['request_id']:r for r in record['requests']}; tokens={rid:[] for rid in by_id}
    for ids in fixed['arrival_steps']:
        arrivals=[dict(request_id=rid,arrival_ms=fixed['scheduled'][rid],prompt_ids=by_id[rid]['prompt_ids'],output_tokens=by_id[rid]['output_tokens']) for rid in ids]
        checker.step(arrivals,lambda rid,t:tokens[rid].append(t))
    torch.cuda.synchronize(); checker.check_complete(); compare_tokens(tokens,record['expected'],label+'/fixed')
    stats=engine.get_stats(); check_stats(stats,'optimized',record['requests'],fixed)
    require(stats['steps']==fixed['steps'] and stats['f11_folded_calls']==fixed['folded_calls'],'Fixed trajectory changed')
    require(json.loads(json.dumps(stats['f9_verify_events']))==fixed['verify_events'],'Fixed verify trajectory changed')
    print(label,'FIXED EXACT',flush=True)
    return dict(exact=True,tokens=tokens,verify_events=stats['f9_verify_events'],recovery={k:stats[k] for k in RECOVERY},steps=stats['steps'],folded_calls=stats['f11_folded_calls'])


def numerical(args,ref,digest):
    ctx,env=setup(ref)
    report=dict(complete=False,stage='numerical',environment=env,manifest_sha256=digest,workloads={},fixed={},ties=[])
    try:
        for name,case in ref['cases'].items():
            report['workloads'][name]=replay(ctx,'optimized',case['requests'],case['expected'],name,args.cooldown_s,
                known_coverage=name in ('burst','pressure','cold-no-prefix'),ref=case)
            write_json(args.qualification,report)
        for name,fixed in ref['fixed'].items():
            report['fixed'][name]=fixed_replay(ctx,name,ref['cases'][name],fixed)
            write_json(args.qualification,report)
        for tie in ref['ties']:
            value=report['workloads'][tie['workload']]['result']['token_ids'][tie['request_id']][tie['offset']]
            require(value==tie['expected'],'Tie target failed')
            report['ties'].append(dict(workload=tie['workload'],request_id=tie['request_id'],offset=tie['offset'],expected=tie['expected'],actual=value,exact=True))
        report.update(complete=True,passed=True)
        write_json(args.qualification,report)
        print('INTEGRATION NUMERICAL PASS: 25 workloads, 20 ties, 3 fixed trajectories',flush=True)
    except BaseException as exc:
        report.update(complete=False,passed=False,error=str(exc),traceback=traceback.format_exc())
        write_json(args.qualification,report);raise


def validate_qualification(path,ref,digest):
    q=read_json(path)
    require(q.get('complete') and q.get('passed') and q['manifest_sha256']==digest and q['environment']==ref['environment'],'Integrated numerical checkpoint not qualified/current')
    require(set(q['workloads'])==set(ref['cases']) and set(q['fixed'])==set(ref['fixed']) and len(q['ties'])==20,'Missing integration cases')
    for f,r in q['workloads'].items():
        c=ref['cases'][f];require(r['exact'],'Failed integration case');compare_tokens(r['result']['token_ids'],c['expected'],f)
        check_stats(r['stats'],'optimized',c['requests'],c,known_coverage=f in ('burst','pressure','cold-no-prefix'))
    for f,r in q['fixed'].items():
        require(r['exact'] and r['steps']==ref['fixed'][f]['steps'] and r['folded_calls']==ref['fixed'][f]['folded_calls'] and all(r['recovery'][k]<=ref['fixed'][f]['recovery'][k] for k in RECOVERY),'Failed fixed case')
        compare_tokens(r['tokens'],ref['cases'][f]['expected'],f+'/fixed')
        require(r['verify_events']==ref['fixed'][f]['verify_events'],'Fixed verification events differ')
    expected=[(t['workload'],t['request_id'],t['offset'],t['expected']) for t in ref['ties']]
    require([(t['workload'],t['request_id'],t['offset'],t['actual']) for t in q['ties'] if t['exact']]==expected,'Failed tie targets')
    return q


def timing_review(rows,ref,workloads=None):
    """Descriptive release guard; prior separately timed arms are not paired A/B."""
    checks=[]
    for family in WORKLOADS:
        current=next(r for r in rows if r['workload']==family and r['variant']=='optimized')
        historical=next(r for r in ref['public_metrics'] if r['workload']==family and r['variant']==OPTIMIZED)
        d43=next(r for r in ref['public_metrics'] if r['workload']==family and r['variant']=='phase-d43-cooldown')
        keys=['makespan_ms','p95_ttft_ms']+(['p95_worst_gap_ms'] if family=='pressure' else [])
        for k in keys:
            band=ref['prior_aa'][f'{family}:{k}']['band_ms']
            limit=historical[k]+max(.05*historical[k],band)
            checks.append(dict(workload=family,metric=k,current=current[k],previous=historical[k],d43=d43[k],review_limit=limit,passed=current[k]<=limit))
        checks.append(dict(workload=family,metric='peak_allocated_mib',current=current['peak_allocated_mib'],review_limit=d43['peak_allocated_mib']+32,passed=current['peak_allocated_mib']<=d43['peak_allocated_mib']+32))
        if workloads is not None:
            from statistics import median
            reserved=median(r['metrics']['peak_reserved_mib'] for r in workloads[family]['optimized'])
            checks.append(dict(workload=family,metric='peak_reserved_mib',current=reserved,review_limit=d43['peak_reserved_mib']+32,passed=reserved<=d43['peak_reserved_mib']+32))
        if family=='pressure':checks.append(dict(workload=family,metric='pressure_gap_goal',current=current['p95_worst_gap_ms'],review_limit=85,passed=current['p95_worst_gap_ms']<=85))
    return dict(passed=all(c['passed'] for c in checks),checks=checks,note='Cross-session descriptive limits, not a new paired speedup qualification.')


def benchmark(args,ref,digest):
    validate_qualification(args.qualification,ref,digest)
    ctx,env=setup(ref)
    inputs=read_json(INPUTS);canary=read_json(CANARY)
    report=dict(environment=env,workloads={f:{v:dict(trials=[]) for v in VARIANTS} for f in WORKLOADS})
    diagnostic=dict(stage='benchmark',complete=False,manifest_sha256=digest,qualification_sha256=sha256(args.qualification),environment=env,
        settings=dict(trials=3,optimized=OPTIMIZED,ablation=ABLATION,optimized_options=dict(OPTIONS),input_sha256=sha256(INPUTS),canary_sha256=sha256(CANARY)),
        canary={},oracle_token_ids={f:ref['cases'][f]['expected'] for f in WORKLOADS},workloads={f:{v:[] for v in VARIANTS} for f in WORKLOADS})
    partial=args.diagnostics.with_name(args.diagnostics.stem+'.partial.json')
    try:
        case=ref['cases']['canary']
        for v in VARIANTS:
            r=replay(ctx,v,case['requests'],case['expected'],'canary',args.cooldown_s)
            diagnostic['canary'][v]=r['exact']
        for f in WORKLOADS:
            case=ref['cases'][f]; order=list(VARIANTS if f=='burst' else reversed(VARIANTS))
            for i in range(3):
                for v in order[i:]+order[:i]:
                    r=replay(ctx,v,inputs[f],case['expected'],f,args.cooldown_s,known_coverage=True,ref=case if v=='optimized' else None)
                    report['workloads'][f][v]['trials'].append(r['result']);diagnostic['workloads'][f][v].append(r)
                    write_json(partial,dict(practice=report,diagnostics=diagnostic))
        rows=validate_practice(report,inputs,canary,diagnostic['oracle_token_ids'])
        diagnostic['summary']=rows; diagnostic['timing_review']=timing_review(rows,ref,diagnostic['workloads'])
        raw=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode('utf-8')
        diagnostic.update(complete=True,exact_replays=18,practice_sha256=hashlib.sha256(raw).hexdigest(),
            release_ready=diagnostic['timing_review']['passed'])
        if not diagnostic['release_ready']:
            candidate=args.diagnostics.with_name(args.diagnostics.stem+'.practice_candidate.json')
            candidate.write_bytes(raw);diagnostic['candidate_path']=str(candidate)
            write_json(args.diagnostics,diagnostic)
            print_summary(rows);print('18/18 EXACT, timing review required; official practice.json unchanged:',candidate,flush=True)
            return
        temp=args.out.with_name(args.out.name+'.tmp');temp.parent.mkdir(parents=True,exist_ok=True);temp.write_bytes(raw)
        write_json(args.diagnostics,diagnostic);temp.replace(args.out);partial.unlink(missing_ok=True)
        print_summary(rows);print('RELEASE VALIDATION PASS; 18/18 exact:',args.out,flush=True)
    except BaseException as exc:
        diagnostic.update(complete=False,error=str(exc),traceback=traceback.format_exc())
        write_json(partial,dict(practice=report,diagnostics=diagnostic));raise


def validate_output(args,ref,digest):
    validate_qualification(args.qualification,ref,digest)
    d=read_json(args.diagnostics);require(d['complete'] and d['release_ready'] and d['manifest_sha256']==digest and d['qualification_sha256']==sha256(args.qualification) and d['practice_sha256']==sha256(args.out),'Official result is not the validated release')
    raw=read_json(args.out);inputs=read_json(INPUTS)
    rows=validate_practice(raw,inputs,read_json(CANARY),{f:ref['cases'][f]['expected'] for f in WORKLOADS})
    require(d['exact_replays']==18 and set(d['canary'])==set(VARIANTS) and all(d['canary'].values()),'Missing validated canary/replays')
    for f in WORKLOADS:
        for v in VARIANTS:
            records=d['workloads'][f][v];trials=raw['workloads'][f][v]['trials']
            require(len(records)==len(trials)==3,'Missing release diagnostics')
            for record,trial in zip(records,trials):
                require(record['exact'] and record['result']==trial,'Diagnostics disagree with raw trial')
                check_stats(record['stats'],v,inputs[f],ref['cases'][f] if v=='optimized' else None,known_coverage=True)
    require(timing_review(rows,ref,d['workloads'])==d['timing_review'],'Timing review mismatch')
    print_summary(rows);print('Validated 18/18 official F.12 replays',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark','validate'),default='all')
    p.add_argument('--qualification',type=Path,default=ROOT/'results/f12_integration_numerical.json')
    p.add_argument('--out',type=Path,default=ROOT/'results/practice.json')
    p.add_argument('--diagnostics',type=Path,default=ROOT/'results/f12_submission_diagnostics.json')
    p.add_argument('--cooldown-s',type=float,default=1.5)
    args=p.parse_args(argv)
    paths=(args.qualification,args.out,args.diagnostics)
    require(len({x.resolve() for x in paths})==3 and all(x.resolve().is_relative_to((ROOT/'results').resolve()) for x in paths),'Use three distinct paths under results/')
    require(1.5<=args.cooldown_s<=10,'Cooldown must be 1.5-10 seconds')
    if args.stage in ('all','numerical'):require(not args.qualification.exists(),'Numerical evidence exists; use --stage benchmark or fresh --qualification')
    if args.stage in ('all','benchmark'):
        require(not args.diagnostics.exists(),'Diagnostics evidence exists; choose fresh --diagnostics')
        if args.out.exists():
            snapshot=read_json(ROOT/'archive/pre_f12_freeze_manifest.json')
            require(args.out.resolve()==(ROOT/'results/practice.json').resolve() and snapshot['files'].get('results/practice.json')==sha256(args.out),'Refusing to replace existing non-historical evidence; use a fresh --out')
    ref,digest=verified_reference()
    if args.stage=='all':
        # Separate model processes; no numerical run heat/host state in benchmark process.
        for stage in ('numerical','benchmark'):
            subprocess.run([sys.executable,'-u','-m','benchmark.public_submission','--stage',stage,'--qualification',str(args.qualification),
                '--out',str(args.out),'--diagnostics',str(args.diagnostics),'--cooldown-s',str(args.cooldown_s)],cwd=ROOT,check=True)
    elif args.stage=='numerical':numerical(args,ref,digest)
    elif args.stage=='benchmark':benchmark(args,ref,digest)
    else:validate_output(args,ref,digest)


if __name__=='__main__':main()
