"""Final public-only milestone benchmark. No experimental math or submission changes.

One isolated subprocess per arm by default: one graph-bank capture, discarded
public warmups, three fresh-state timed trials per public workload. The optional
rounds schedule rotates isolated arm processes across the three trial rounds.
All historical proofs are validated before any CUDA initialization.
"""
import argparse
import csv
import gc
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from phase_e_tools import read_json, write_json, sha256, validate_trial, TrackedFactory
from phase_f41_tools import digest
from phase_f12_qualify import (ROOT, HISTORY, select_history, fingerprint,
    validate_qualification, make_plan, memory_summary, benchmark_summary)
from src.execution.f12_policy import BASE as F11, CANDIDATE as F12, full_coverage, coverage

PUBLIC = ('burst','pressure')
TRIALS = 3
D43 = 'phase-d43-cooldown'
# Chronological display order, NOT assumed monotonic gains. Earlier tradeoffs
# and exact selection bridges are labelled rather than claimed promoted.
MILESTONES = (
    ('v0','Baseline','Serial FIFO, canonical 128-token prefill','reference'),
    ('v2','A: batched','Static KV and continuous batching','milestone'),
    ('lean-256-512','B: two-tier','Lean prefill, 256/512 chunks','milestone'),
    ('bplus-fast','B+: fast','Prompt prestaging and contiguous KV','milestone'),
    ('bplus-graph','B+: Q1 graph','CUDA Graph decode; historical tradeoff','milestone'),
    ('phase-c','C: prefix','Prefix cache without graph decode','milestone'),
    ('phase-c-graph','C: prefix + graph','Prefix cache and Q1 graph','milestone'),
    ('phase-d-ngram-local','D: local n-gram','Verify-only 0.125 guard, Q1-serial fallback; Burst win, Pressure tradeoff','tradeoff'),
    (D43,'D.4.3','Frozen cooldown + early emit + guarded speculation','frozen-reference'),
    ('phase-f1-logits','F.1 logits','Selective final-prefill logits; exact stress track','milestone'),
    ('phase-f5s-canonical-logits','F.5S canonical','Canonical cold chunking + selective logits; correctness bridge','bridge'),
    ('phase-f6-graph-logits','F.6 prefill graphs','First exact prefill graph bank; unpromoted timing bridge','bridge'),
    ('phase-f7-selective-graph','F.7 short graphs','Selective prefill captures + batched prefix; unpromoted','milestone'),
    ('phase-f9-combined','F.9 verify graphs','Exact verification graphs + shorter Q1; unpromoted','milestone'),
    ('phase-f10-grouped','F.10 grouped','Additional exact verify and grouped Q1; unpromoted','milestone'),
    (F11,'F.11 folded','Folded GQA and selected large prefills; A/A failed','milestone'),
    (F12,'F.12 complete','Qualified complete graph coverage + compact bank','qualified'),
)
REGISTRY = {v:dict(label=l,change=c,status=s) for v,l,c,s in MILESTONES}
BRIDGES = tuple(v for v,l,c,s in MILESTONES if s=='bridge')
METRICS = ('p95_ttft_ms','p95_worst_gap_ms','makespan_ms','output_tokens_per_second','peak_allocated_mib','peak_reserved_mib')
SEED=120027


def locate(name):
    # Old reports record Colab absolute paths. Resolve only their exact basename
    # in the current results directory and check their content hashes.
    p=ROOT/'results'/str(name).replace('\\','/').split('/')[-1]
    if not p.is_file():raise ValueError(f'Missing evidence: {p}')
    return p


def verified_manifest(f12_path=None):
    """Replay archived validations on CPU, choose no new graph shapes."""
    choices=[Path(f12_path).resolve()] if f12_path else sorted((ROOT/'results').glob('phase_f12_all_*Z.json'),reverse=True)
    errors=[]
    for path in choices:
        try:
            n=read_json(path)
            if not n.get('complete') or not n.get('summary',{}).get('qualified') or n.get('candidate')!=F12:
                raise ValueError('Need completed, qualified F.12 all-stage report')
            prior_paths={k:locate(n['history_paths'][k]) for k in HISTORY}
            paths,prior,f7,n10,n11,n9,cases,_,fp=select_history(ROOT,**{k+'_path':p for k,p in prior_paths.items()})
            expected=dict(fingerprints=fingerprint(fp),history_sha256={k:sha256(p) for k,p in zip(HISTORY,paths)},
                environment=n11['environment'],case_sha256=digest(cases),plan=make_plan(n11,n9))
            n=validate_qualification(path,expected,prior,n10,n11,n9)
            proof=locate(n['qualification_path'])
            if sha256(proof)!=n['qualification_sha256']:raise ValueError('F.12 checkpoint hash mismatch')
            check=validate_qualification(proof,expected,prior,n10,n11,n9)
            if check['numerical_sha256']!=n['numerical_sha256']:raise ValueError('Numerical proof differs')
            files={k:dict(path=str(p),sha256=sha256(p)) for k,p in zip(HISTORY,paths)}
            files['f12']=dict(path=str(path),sha256=sha256(path));files['f12_numerical']=dict(path=str(proof),sha256=sha256(proof))
            for variant,w in n['memory_workers'].items():
                p=locate(w['path'])
                if sha256(p)!=w['sha256']:raise ValueError(f'Memory worker hash mismatch: {variant}')
                files['memory:'+variant]=dict(path=str(p),sha256=sha256(p))
            refs=prior['oracle_token_ids']
            mem=memory_summary(n['standalone_memory_replays'],refs,n['bank_residency_snapshots'])
            summary=benchmark_summary(n['rounds'],refs,mem,F12,n['gate'])
            if mem!=n['standalone_memory'] or summary!=n['summary'] or not summary['qualified']:
                raise ValueError('F.12 memory or benchmark summary does not reproduce')
            inputs=read_json(ROOT/'public-inputs.json')
            if set(inputs)!=set(PUBLIC) or any(inputs[f]!=cases[f] for f in PUBLIC):raise ValueError('Public inputs changed')
            f6=read_json(prior_paths['f6'])
            if n9['candidate']!='phase-f9-combined' or n10['candidate']!='phase-f10-grouped':
                raise ValueError('Unexpected historical candidate selection')
            # Engine constructors receive plans/cost estimates only. Oracle IDs
            # are passed solely to the checker AFTER a replay returns.
            return dict(environment=n['environment'],evidence=files,fixture_sha256=sha256(ROOT/'public-inputs.json'),
                canary_sha256=sha256(ROOT/'public-oracle.json'),runner_sha256=sha256(Path(__file__)),
                public_oracle={f:refs[f] for f in PUBLIC},public_case_sha256=digest(inputs),f12_plan=n['plan'],
                f6_keys=f6['capture_plan']['keys'],short_keys=f7['selection']['keys'],costs_ms=f7['selection']['costs_ms'],
                f9_selection={k:n9['selection'][k] for k in ('q1_keys','verify_keys')},
                f10_selection=n10['selections'][n10['candidate']],
                f12_previous_gate=dict(qualified=True,numerical_sha256=n['numerical_sha256']))
        except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:errors.append(f'{path.name}: {exc}')
    raise ValueError(f'No compatible qualified F.12 proof: {errors}')


class ArmRuntime:
    """Own exactly the selected historical arm's graph bank, never a union."""
    def __init__(self,ctx,variant,plan):
        self.ctx,self.variant=ctx,variant
        self.short=None;self.decode=None;self.runtime=None
        self.inventory=dict(prefill=0,verify=0,legacy_q1=0,legacy_groups=0,folded=0,graph_count=0)
        self.costs=plan['costs_ms']
        try:
            self.factory=self.prepare(ctx,variant,plan)
        except BaseException:
            self.close();raise

    def prepare(self,ctx,v,p):
        if v=='v0':
            from src.baseline import BaselineEngine
            return BaselineEngine
        if v=='v2':
            from src.static_engine import make_v2
            return make_v2
        if v in ('lean-256-512','bplus-fast','bplus-graph','phase-c','phase-c-graph'):
            from src.phase_b_and_c import make_simple
            return lambda c:make_simple(c,v)
        if v=='phase-d-ngram-local':
            from src.phase_d import make_phase_d
            return lambda c:make_phase_d(c,v,max_draft=4,min_batch_drafts=2,
                logit_margin=.125,guard_scope='verify',guard_fallback='q1-serial')
        if v==D43:
            from src.phase_d import make_phase_d
            # Explicit fixed historical definition, independent of future adapter freeze.
            return lambda c:make_phase_d(c,D43,max_draft=4,min_batch_drafts=2,
                logit_margin=.125,guard_scope='verify',guard_fallback='q1-serial',
                graph_min_batch=None,min_draft_coverage=.35)
        if v=='phase-f1-logits':
            from src.phase_f import make_phase_f
            return lambda c:make_phase_f(c,v)
        if v=='phase-f5s-canonical-logits':
            from src.phase_f5s import make_phase_f5s
            return lambda c:make_phase_f5s(c,v)
        import torch
        from src.cuda_graph_decoder import get_shared_graph_runtime
        cache,_=get_shared_graph_runtime(ctx.target,max_active=8,max_seq_len=840,
            dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
        model=ctx.target
        if v in (F11,F12):
            from src.execution.f12_graph_bank import RuntimeBank
            from src.phase_f12 import make_phase_f12
            self.runtime=RuntimeBank(model,cache,p['f12_plan'],compact=v==F12)
            self.inventory=self.runtime.inventory()
            return lambda c:make_phase_f12(c,v,runtime=self.runtime,costs=self.costs)
        if v=='phase-f6-graph-logits':
            from phase_f6_executor import make_phase_f6
            from src.execution.prefill_graph import PrefillGraphBank
            self.short=PrefillGraphBank(model,cache,list(map(tuple,p['f6_keys'])))
            factory=lambda c:make_phase_f6(c,v,bank=self.short)
        else:
            from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
            self.short=SelectivePrefillGraphBank(model,cache,list(map(tuple,p['short_keys'])))
            if v=='phase-f7-selective-graph':
                from src.phase_f7 import make_phase_f7
                factory=lambda c:make_phase_f7(c,v,bank=self.short,reference_bank=None,costs=self.costs)
            elif v=='phase-f9-combined':
                from src.phase_f9 import make_phase_f9
                from src.execution.exact_verify_graph import SharedDecodeBank
                s=p['f9_selection'];self.decode=SharedDecodeBank(model,cache,self.short,s['q1_keys'],s['verify_keys'])
                factory=lambda c:make_phase_f9(c,v,short=self.short,bank=self.decode,costs=self.costs)
            elif v=='phase-f10-grouped':
                from src.phase_f10 import make_phase_f10
                from src.execution.grouped_decode_graph import ExtendedDecodeBank
                s=p['f10_selection'];self.decode=ExtendedDecodeBank(model,cache,self.short,s['q1_keys'],s['verify_keys'],s['group_keys'])
                factory=lambda c:make_phase_f10(c,v,short=self.short,bank=self.decode,costs=self.costs)
            else:raise ValueError(f'Unknown arm {v}')
        self.inventory.update(prefill=len(self.short.graphs),verify=len(getattr(self.decode,'verify',{})),
            legacy_q1=len(getattr(self.decode,'q1',{})),legacy_groups=len(getattr(self.decode,'groups',{})))
        self.inventory['graph_count']=sum(self.inventory[k] for k in ('prefill','verify','legacy_q1','legacy_groups','folded'))
        return factory

    def close(self):
        if self.runtime is not None:self.runtime.close();self.runtime=None
        if self.decode is not None:self.decode.close();self.decode=None
        if self.short is not None:self.short.close();self.short=None


def snapshot():
    import torch
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return dict(device_free_mib=free/2**20,device_total_mib=total/2**20,
        allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20)


def replay(ctx,arm,requests,expected,variant,family,cooldown):
    import torch
    from practice import run_replay
    from phase_f5s_benchmark import HostWindow,host_valid
    from phase_f5_requalify import gpu_telemetry
    from phase_d_tools import telemetry_errors,PHASE_D_VARIANTS
    from tools import mismatches
    window=HostWindow();telemetry={}
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    def build(c):
        engine=arm.factory(c)
        if tracked.created==1:
            torch.cuda.synchronize();telemetry['before']=gpu_telemetry();window.begin()
        return engine
    tracked=TrackedFactory(build)
    try:
        result=run_replay(tracked,ctx,requests,family)
        window.finish(completed=True);torch.cuda.synchronize()
        telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        engine=tracked.finish()
        stats=engine.get_stats() if hasattr(engine,'get_stats') else {}
        del engine
        metrics=validate_trial(result,requests,family,f'{variant}/{family}')
        metrics['peak_reserved_mib']=telemetry['peak_reserved_mib']
        errors=mismatches(result['token_ids'],expected)
        if variant in PHASE_D_VARIANTS or variant.startswith('phase-f'):
            errors.extend(telemetry_errors(variant if variant in PHASE_D_VARIANTS else D43,stats,result['token_ids']))
        if variant.startswith('phase-f'):
            if not (stats.get('final_prefill_calls')==stats.get('final_prefill_logit_rows')==len(requests)):
                errors.append(dict(telemetry_invariant='selective final logits'))
        row=dict(result=result,stats=stats,metrics=metrics,errors=errors,host_timing=window.data,gpu_telemetry=telemetry)
        if not host_valid(row):errors.append(dict(telemetry_invariant='host window'))
        if variant==F12:
            row['coverage']=coverage(stats)
            if not (stats['guard_scope']=='verify' and stats['guard_fallback']=='q1-serial'):
                errors.append(dict(telemetry_invariant='frozen Stage A'))
        row['exact']=not errors
        print('FINAL PUBLIC',variant,family,'exact',row['exact'],metrics,flush=True)
        if errors:print('First error:',errors[0],flush=True)
        return row
    finally:
        window.finish(completed=False);tracked.latest=None
        torch.cuda.synchronize();time.sleep(cooldown)


def worker(args):
    from phase_f5s_benchmark import configure_threads
    report=dict(variant=args.worker,complete=False,warmups={},trials={f:[] for f in PUBLIC},trial_indices=args.indices)
    runtime=None
    try:
        p=read_json(args.manifest)
        if digest(p)!=args.manifest_digest or sha256(Path(__file__))!=p['runner_sha256']:
            raise ValueError('Manifest/runner fingerprint mismatch')
        if sha256(ROOT/'public-inputs.json')!=p['fixture_sha256'] or sha256(ROOT/'public-oracle.json')!=p['canary_sha256']:
            raise ValueError('Public fixture hash changed')
        report['thread_controls']=configure_threads()
        import torch
        from phase_f_tools import load_pinned
        ctx,env=load_pinned(args)
        if env!=p['environment']:raise ValueError('Environment mismatch')
        requests=read_json(ROOT/'public-inputs.json')
        if digest(requests)!=p['public_case_sha256']:raise ValueError('Fixture digest mismatch')
        report['environment']=env
        report['device_before_arm']=snapshot()
        started=time.perf_counter()
        # Do not give token references/evidence to engine dispatch.
        config={k:p[k] for k in ('f12_plan','f6_keys','short_keys','costs_ms','f9_selection','f10_selection')}
        runtime=ArmRuntime(ctx,args.worker,config)
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        report['capture_wall_ms']=(time.perf_counter()-started)*1000
        report['inventory']=runtime.inventory
        report['device_after_capture']=snapshot()
        if args.worker==F12 and runtime.inventory['graph_count']!=p['f12_plan']['expected_capture_count']:
            raise ValueError('Incorrect F.12 runtime inventory')
        if args.worker==F11 and runtime.inventory['graph_count']!=53:raise ValueError('Incorrect independent F.11 inventory')
        for f in (PUBLIC if args.indices[0]%2==0 else PUBLIC[::-1]):
            row=replay(ctx,runtime,requests[f],p['public_oracle'][f],args.worker,f,args.cooldown_s)
            report['warmups'][f]=row;write_json(args.out,report)
            if not row['exact']:raise RuntimeError(f'Inexact warmup {args.worker}/{f}')
        report['device_after_warmups']=snapshot()
        for i in args.indices:
            for f in (PUBLIC if i%2==0 else PUBLIC[::-1]):
                print(f'TIMED {args.worker} / {f} / trial {i+1}/{TRIALS}',flush=True)
                row=replay(ctx,runtime,requests[f],p['public_oracle'][f],args.worker,f,args.cooldown_s)
                row['trial']=i+1;report['trials'][f].append(row);write_json(args.out,report)
        report['complete']=all(len(report['trials'][f])==len(args.indices) for f in PUBLIC)
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        try:
            if runtime is not None:runtime.close()
        finally:write_json(args.out,report)


def summarize(rows,variants,refs,requests):
    """Median of the three exact attempts, never substitute historical values."""
    out=[];complete=True;all_exact=True
    for f in PUBLIC:
        prev=None;baseline=None;by_variant={}
        for v in variants:
            rr=rows[f][v]
            valid=len(rr)==TRIALS and {x.get('trial') for x in rr}=={1,2,3}
            exact=valid and all(r.get('exact') and not r.get('errors') and r.get('result',{}).get('token_ids')==refs[f] for r in rr)
            if exact:
                try:
                    for r in rr:
                        measured=validate_trial(r['result'],requests[f],f,f'{v}/{f}/offline')
                        if any(r['metrics'].get(k)!=x for k,x in measured.items()):
                            raise ValueError('Metric recomputation mismatch')
                except (ValueError,KeyError,TypeError):exact=False
            complete &= valid;all_exact &= exact
            m={}
            if exact:
                for k in METRICS:
                    vals=[r['metrics'][k] for r in rr if r['metrics'].get(k) is not None]
                    m[k]=statistics.median(vals) if len(vals)==TRIALS else None
                    m[k+'_min']=min(vals) if len(vals)==TRIALS else None
                    m[k+'_max']=max(vals) if len(vals)==TRIALS else None
            row=dict(workload=f,variant=v,**REGISTRY[v],trials=len(rr),exact=bool(exact),**m)
            by_variant[v]=row
            if v=='v0' and exact:baseline=row
            out.append(row)
        # Ratios of independent medians, not paired or significance claims.
        for v in variants:
            row=by_variant[v];ref=by_variant.get(D43)
            row['previous_variant']=prev['variant'] if prev else None
            for suffix,r in (('vs_baseline',baseline),('vs_previous',prev),('vs_d43',ref)):
                for k in ('p95_ttft_ms','p95_worst_gap_ms','makespan_ms','output_tokens_per_second'):
                    a=r.get(k) if r and r['exact'] else None;b=row.get(k)
                    if a is None or b is None or a<=0:gain=None
                    else:gain=100*((b-a) if k=='output_tokens_per_second' else (a-b))/a
                    row[k+'_'+suffix+'_pct']=gain
            # Do not silently skip an inexact step in adjacent comparisons.
            prev=row
    return dict(complete=bool(complete),all_exact=bool(all_exact),promotion=False,table=out,
        comparison_note='Ratios of fresh three-trial medians; positive percent is improvement, no statistical promotion claim.')


def schedule(variants,seed,mode):
    order=list(variants);random.Random(seed).shuffle(order)
    if mode=='blocks':return [(v,list(range(TRIALS))) for v in order]
    jobs=[]
    for i in range(TRIALS):
        shift=(i*max(1,len(order)//TRIALS))%len(order)
        jobs.extend((v,[i]) for v in order[shift:]+order[:shift])
    return jobs


def main(args):
    p=verified_manifest(args.f12)
    variants=list(REGISTRY) if not args.no_bridges else [v for v in REGISTRY if v not in BRIDGES]
    if args.variants:variants=[v for v in REGISTRY if v in args.variants]
    jobs=schedule(variants,args.seed,args.schedule)
    report=dict(stage='final-public-benchmark',complete=False,auto_promoted=False,manifest=p,
        settings=dict(trials=TRIALS,workloads=list(PUBLIC),variants=variants,schedule=args.schedule,
            seed=args.seed,cooldown_s=args.cooldown_s,measured_replays=2*TRIALS*len(variants)),
        registry={v:REGISTRY[v] for v in variants},worker_order=[dict(variant=v,indices=i) for v,i in jobs],
        workloads={f:{v:[] for v in variants} for f in PUBLIC},workers=[])
    print('Validated F.12; final public benchmark:',report['settings'],flush=True)
    print('Worker order:',report['worker_order'],flush=True)
    write_json(args.out,report)
    with tempfile.TemporaryDirectory(prefix='final-public-') as folder:
        manifest=Path(folder)/'manifest.json';write_json(manifest,p)
        for j,(v,indices) in enumerate(jobs):
            out=Path(folder)/f'worker-{j}.json'
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',v,'--manifest',str(manifest),
                 '--manifest-digest',digest(p),'--out',str(out),'--cooldown-s',str(args.cooldown_s),'--indices',*map(str,indices)]
            print('ARM',j+1,'/',len(jobs),v,'rounds',[i+1 for i in indices],flush=True)
            rc=subprocess.run(cmd,cwd=ROOT).returncode
            w=read_json(out) if out.exists() else dict(variant=v,complete=False,error='Worker did not write evidence')
            w['returncode']=rc
            for f in PUBLIC:report['workloads'][f][v].extend(w.get('trials',{}).get(f,[]))
            # Keep raw trials once, not twice.
            report['workers'].append({k:x for k,x in w.items() if k!='trials'})
            write_json(args.out,report)
    report['summary']=summarize(report['workloads'],variants,p['public_oracle'],read_json(ROOT/'public-inputs.json'))
    try:
        source_ok=(all(sha256(x['path'])==x['sha256'] for x in p['evidence'].values()) and
                   digest(verified_manifest(p['evidence']['f12']['path']))==digest(p))
    except (ValueError,KeyError,OSError):source_ok=False
    report['historical_evidence_unchanged']=source_ok
    report['complete']=report['summary']['complete'] and source_ok and all(w['returncode']==0 and w['complete'] for w in report['workers'])
    report['f12_public_coverage_observed']=all(full_coverage(r['coverage']) for f in PUBLIC
        for r in report['workloads'][f][F12] if 'coverage' in r) and all(
        len(report['workloads'][f][F12])==TRIALS and all('coverage' in r for r in report['workloads'][f][F12]) for f in PUBLIC)
    report['decision']='ready-for-freeze-review' if report['complete'] and report['summary']['all_exact'] else 'incomplete-or-inexact-review-required'
    write_json(args.out,report)
    table=report['summary']['table'];csv_path=args.out.with_suffix('.csv')
    cols=list(dict.fromkeys(k for r in table for k in r))
    with csv_path.open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(table)
    for r in table:print(r['workload'],r['variant'],r['exact'],{k:r.get(k) for k in METRICS},flush=True)
    print('FINAL',report['decision'],args.out,csv_path,flush=True)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--f12',type=Path)
    p.add_argument('--cooldown-s',type=float,default=1.5);p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--schedule',choices=('blocks','rounds'),default='blocks')
    p.add_argument('--no-bridges',action='store_true')
    p.add_argument('--variants',nargs='+',choices=tuple(REGISTRY))
    p.add_argument('--worker',choices=tuple(REGISTRY),help=argparse.SUPPRESS)
    p.add_argument('--manifest',type=Path,help=argparse.SUPPRESS);p.add_argument('--manifest-digest',help=argparse.SUPPRESS)
    p.add_argument('--indices',type=int,nargs='+',help=argparse.SUPPRESS)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json',help=argparse.SUPPRESS)
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json',help=argparse.SUPPRESS)
    a=p.parse_args(argv);a.out=a.out.resolve()
    if a.out.exists() or (not a.worker and a.out.with_suffix('.csv').exists()):p.error('Refusing to overwrite evidence')
    if not 1.5<=a.cooldown_s<=10:p.error('Cooldown must be 1.5-10 seconds')
    if a.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or a.canary.resolve()!=(ROOT/'public-oracle.json').resolve():p.error('Pinned public fixtures only')
    if a.worker and (not a.manifest or not a.manifest_digest or not a.indices or len(set(a.indices))!=len(a.indices) or not set(a.indices)<=set(range(TRIALS))):p.error('Invalid worker arguments')
    if not a.worker and (a.manifest or a.manifest_digest or a.indices):p.error('Worker-only arguments')
    if a.variants and (len(set(a.variants))!=len(a.variants) or not {'v0',D43,F12}<=set(a.variants)):
        p.error('Use unique arms including baseline, D43, F12')
    return a

if __name__=='__main__':
    args=parse_args()
    if args.worker:worker(args)
    else:main(args)
