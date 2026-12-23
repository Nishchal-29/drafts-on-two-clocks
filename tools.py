"""T4 benchmark and stress gates for simplified Phase B. Run from project root."""
import argparse
import gc
import json
import random
import statistics
from pathlib import Path

VARIANTS = ("v0", "v2", "control", "safe-b", "lean-256", "lean-256-512", "bplus-fast", "bplus-graph", "phase-c", "phase-c-graph")

def save(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def mismatches(actual,expected):
    errors=[]
    for rid,ref in expected.items():
        got=actual.get(rid,[])
        if got != ref:
            p=next((i for i,(x,y) in enumerate(zip(got,ref)) if x!=y),min(len(got),len(ref)))
            errors.append(dict(request_id=rid,position_zero_based=p,
                got=got[p] if p<len(got) else None, expected=ref[p] if p<len(ref) else None,
                got_len=len(got),expected_len=len(ref)))
    for rid in actual.keys()-expected.keys(): errors.append(dict(unexpected_id=rid))
    return errors


def summarize(path):
    data=json.loads(Path(path).read_text())
    keys=('p95_ttft_ms','p95_worst_gap_ms','makespan_ms','output_tokens_per_second','peak_allocated_mib')
    for family,groups in data['workloads'].items():
        print('\n'+family.upper())
        ref=groups.get('v2',{}).get('metrics',[])
        for name,g in groups.items():
            ms=g['metrics']; row={}
            complete=len(ms)==data['settings']['trials'] and len(g['errors'])==len(ms)
            exact=complete and not g.get('exceptions') and not any(g['errors']) and all(m['exact_request_fraction']==1 for m in ms)
            if not ms:
                print(name,'NO COMPLETED TRIALS',g['errors']);continue
            for k in keys:
                vals=[m[k] for m in ms if m.get(k) is not None]
                if vals: row[k]=round(statistics.median(vals),2)
            primary='p95_ttft_ms' if family.startswith('burst') else 'p95_worst_gap_ms'
            row['worst_trial_primary_ms']=round(max(m[primary] for m in ms),2)
            if ref and all(m.get(primary) is not None for m in ref):
                row['primary_speedup_vs_v2']=round(statistics.median(m[primary] for m in ref)/statistics.median(m[primary] for m in ms),3)
            row['all_exact']=exact;row['trials']=len(ms)
            print(name,json.dumps(row))
            for k in ('prefill_calls','decode_calls', 'graph_decode_calls', 'mean_decode_batch_size','lm_head_calls_avoided','readmissions', 'prefix_hit_requests', 'prefix_hit_tokens'):
                vals=[s[k] for s in g['internal_stats'] if k in s]
                if vals: print(' ',k,statistics.median(vals))
            if any(g['errors']): print('  errors:',[x for x in g['errors'] if x][:2])
            if g.get('exceptions'): print('  exceptions:',g['exceptions'])


def fixtures(inputs, vocab, seed):
    rng=random.Random(seed)
    # Real tokenizer-ID sequences from existing public inputs for diversity;
    # random IDs add stress. None of these test details reach the engine.
    source=[r['prompt_ids'] for group in inputs.values() for r in group]
    def prompt(n,i):
        if i%3==0: return [rng.randrange(min(10000,vocab)) for _ in range(n)]
        if i%3==1: return [17+i%30]*n
        ids=source[i%len(source)]; start=rng.randrange(len(ids))
        return [ids[(start+j)%len(ids)] for j in range(n)]
    lengths=[1,127,129,257,768,33,511,640,15,128,256,384,17,767,512,63,65,1,129,255,513,768,128,64]
    budgets=[1,8,12,7,64,12,8,4,2,16,3,7,1,5,11,3,9,1,6,4,8,3,12,2]
    burst=[dict(request_id=f'x-{i*37+9}',arrival_ms=0 if i<12 else rng.randrange(0,701),
                prompt_ids=prompt(n,i),output_tokens=b) for i,(n,b) in enumerate(zip(lengths,budgets))]
    pressure=[]
    # Vary decode composition and KV padding. Four steady streams.
    for i,n in enumerate([128,129,257,63]):
        pressure.append(dict(request_id=f'y-{i*17+3}',arrival_ms=0,prompt_ids=prompt(n,i+1),output_tokens=[48,64,16,24][i],steady=True))
    for i,n in enumerate([768,257,1,640,511,128,768,129,33,512]):
        pressure.append(dict(request_id=f'z-{i*29+5}',arrival_ms=[0,0,37,37,101,140,180,180,250,500][i],
             prompt_ids=prompt(n,i+4),output_tokens=1+i%8,steady=False))
    return {'burst':burst,'pressure':pressure}


def execute(args):
    import torch
    import transformers
    from src.model import load_context,TARGET_REVISION
    from src.baseline import BaselineEngine
    from src.static_engine import make_v2
    from src.phase_b_and_c import make_simple
    from tests.oracle import oracle_generate
    from practice import run_replay
    from metrics import calculate_metrics
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert torch.cuda.get_device_name(0).endswith('T4')
    assert torch.cuda.get_device_capability(0)==(7,5)
    assert str(torch.__version__)=='2.12.0+cu126'
    assert transformers.__version__=='5.15.1'
    ctx=load_context()
    assert next(ctx.target.parameters()).dtype==torch.float16
    inputs=json.loads(Path('public-inputs.json').read_text())
    def factory(name,c):
        if name=='v0': return BaselineEngine(c)
        if name=='v2': return make_v2(c)
        return make_simple(c,name)
    def clear():
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize() # outside replay only
    settings={'trials':args.trials,'variants':args.variants,'command':args.command,'seed':args.seed}
    report={'environment':{'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
                'transformers':transformers.__version__,'target_revision':TARGET_REVISION},
                'settings':settings,'workloads':{}}
    if args.command=='bench': cases=[('',inputs)]
    else: cases=[(f'-seed{s}',fixtures(inputs,ctx.target.config.vocab_size,s)) for s in args.seed]
    failed=False
    for suffix,case in cases:
        for family in ('burst','pressure'):
            requests=case[family]
            expected={r['request_id']:oracle_generate(ctx,r['prompt_ids'],r['output_tokens']) for r in requests}
            groups={n:{'trials':[],'metrics':[],'internal_stats':[],'errors':[],'exceptions':[]} for n in args.variants}
            report['workloads'][family+suffix]=groups
            # Rotate order each trial, reverse initial order between workload families.
            names=args.variants[:] if family=='burst' else args.variants[::-1]
            for i in range(args.trials):
                shift=i%len(names)
                for name in names[shift:]+names[:shift]:
                    clear();latest={};g=groups[name]
                    def tracked(c):
                        latest.clear() # release warmup before allocating measured cache
                        e=factory(name,c);latest['engine']=e;return e
                    print(f'{family}{suffix} {name} trial {i+1}/{args.trials}',flush=True)
                    try:
                        result=run_replay(factory=tracked,context=ctx,requests=requests,workload=family)
                        e=latest.pop('engine')
                        stats=e.get_stats() if hasattr(e,'get_stats') else {}
                        del e
                        errors=mismatches(result['token_ids'],expected)
                        m=calculate_metrics(result,requests)
                        m['exact_request_fraction']=sum(result['token_ids'].get(rid)==ref for rid,ref in expected.items())/len(expected)
                        g['trials'].append(result);g['metrics'].append(m);g['internal_stats'].append(stats);g['errors'].append(errors)
                        print(json.dumps(m),flush=True)
                        if errors:
                            failed=True;print('FIRST MISMATCH:',errors[0],flush=True)
                    except Exception as exc:
                        failed=True;g['exceptions'].append({'trial':i+1,'error':repr(exc)})
                        print('REPLAY FAILED:',repr(exc),flush=True)
                    finally:
                        latest.clear();save(args.out,report)
                    # Keep the other variants running so one mismatch cannot erase their results.
                    if failed and args.fail_fast: raise SystemExit('Correctness/runtime gate failed; partial results saved.')
    summarize(args.out)
    if failed: raise SystemExit('At least one trial failed. Results retained; do not promote failed variants.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('bench','stress','summary'))
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=['v2', 'control', 'safe-b', 'lean-256', 'lean-256-512', 'bplus-fast', 'phase-c', 'phase-c-graph'])
    p.add_argument('--trials',type=int,default=None)
    p.add_argument('--seed',nargs='+',type=int,default=[729,1931])
    p.add_argument('--out',default='results/phase_b_simple.json')
    p.add_argument('--fail-fast',action='store_true')
    a=p.parse_args()
    if a.command=='summary': summarize(a.out);return
    a.trials=a.trials if a.trials is not None else (3 if a.command=='bench' else 1)
    if a.trials<1 or len(set(a.variants))!=len(a.variants): p.error('Positive trial count and unique variants required')
    execute(a)

if __name__=='__main__':main()