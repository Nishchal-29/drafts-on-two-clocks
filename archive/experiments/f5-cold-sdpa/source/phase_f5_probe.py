"""F.5.0 cold GQA attention probe. No production or scheduler changes."""
import argparse
import gc
import json
from pathlib import Path
import random
import traceback

from phase_e_tools import read_json,write_json,sha256,compare_tokens
from phase_f_tools import load_pinned
from phase_f43_probe import Standalone,measure,annotate,select_evidence
from src.execution.cold_sdpa import ARMS,ORIGINAL,cold_eligible,cold_sdpa_scope
from src.execution.f5_policy import CHUNKS,target_cases,schedule,probe_summary
from src.execution.hybrid_plan import first_mismatch


def select_prior(project, inputs=None, canary=None):
    project=Path(project)
    inputs=Path(inputs) if inputs is not None else project/'public-inputs.json'
    canary=Path(canary) if canary is not None else project/'public-oracle.json'
    audit,prior=select_evidence(project,inputs,canary)
    required=dict(audit_sha256=sha256(audit),prior_sha256=sha256(prior),inputs_sha256=sha256(inputs),canary_sha256=sha256(canary))
    for path in sorted((project/'results').glob('phase_f43_probe_*.json'),reverse=True):
        r=read_json(path)
        if r.get('complete') and r.get('fingerprints')==required and r.get('summary',{}).get('decision') in ('f5-numerical-no-go','f5-insufficient-upside') and r['summary'].get('scheduler_authorized') is False:
            return path
    raise ValueError('No complete compatible F.4.3 NO-GO with matching public-oracle provenance')


def cold_forward(probe,state,arm,q,capture=False):
    if not cold_eligible(state.r.prefill_offset,q):
        return state.run([q]),dict(calls=0,changed_calls=0,layouts=[])
    if arm==ORIGINAL and not capture:
        return state.run([q]),dict(calls=0,changed_calls=0,layouts=[])
    with cold_sdpa_scope(arm,q,expected_layers=probe.cache.num_layers,capture=capture) as info:
        token=state.run([q])
    return token,info


def numerical_case(p,rid,targets,cap=128):
    """Identical fixed schedule on all arms; first cold chunk alone changes.

    The pristine independent oracle uses 128-token chunks. Additional
    256/512 schedules are optional direct tests of actual production caps;
    original-arm drift is reported separately, not mistaken for a new flip.
    """
    t=p.torch; ref=p.oracle(rid); row=p.by_id[rid]; qs=schedule(len(row['prompt_ids']),cap)
    state=p.staged(row); records={}; original_kv=None
    try:
        for arm in ARMS:
            try:
                req=state.restore()
                token,info=cold_forward(p,state,arm,qs[0],capture=True)
                c=p.cache; slot=req.kv_slot_id; n=req.prefill_offset
                k=c.k_cache[:,slot,:,:n,:]; v=c.v_cache[:,slot,:,:n,:]
                if arm==ORIGINAL: original_kv=(k.clone(),v.clone())
                drift=None if original_kv is None else dict(k_max_abs=(k-original_kv[0]).abs().amax(dim=(1,2,3)).tolist(),
                    v_max_abs=(v-original_kv[1]).abs().amax(dim=(1,2,3)).tolist())
                valid=state.valid()
                for q in qs[1:]: token=state.run([q])
                out=p.continuation(req,token); after=state.valid()
                rec=dict(complete=True,token_ids=out,exact=out==ref,first_mismatch=first_mismatch(out,ref),
                         changed_calls=info['changed_calls'],observed_calls=info['calls'],first_layout=info['layouts'][0] if info['layouts'] else None,
                         layerwise_first_chunk_kv_delta=drift,**{k:valid[k] and after[k] for k in valid})
                rec['targets']=[dict(offset=o,expected=tok,oracle=ref[o],actual=out[o],exact=out[o]==ref[o]==tok) for o,tok in targets]
                records[arm]=rec
            except Exception as exc:
                records[arm]=dict(complete=False,exact=False,error=repr(exc),changed_calls=0)
        result=dict(request_id=rid,cap=cap,first_chunk=qs[0],chunks=qs,oracle=ref,targets=[dict(offset=o,expected=tok) for o,tok in targets],arms=records)
        print('NUMERICAL',rid,'cap',cap,{a:(v['exact'],v.get('first_mismatch'),v.get('error')) for a,v in records.items()},flush=True)
        return result
    finally: state.close()


def timed_shape(p,q,final,args,rng):
    state=p.synthetic(0,q,final); data={a:dict(wall_ms=[],cuda_ms=[],peak_mib=[],predictions=[]) for a in ARMS}
    errors={}; order=[]
    def run(a): return cold_forward(p,state,a,q)[0]
    try:
        for i in range(args.warmups+args.repeats):
            if i%len(ARMS)==0: names=list(ARMS); rng.shuffle(names)
            trial=names[i%len(ARMS):]+names[:i%len(ARMS)]
            if i>=args.warmups: order.append(trial)
            for a in trial:
                if a in errors: continue
                try:
                    state.restore()
                    if i<args.warmups: run(a); p.torch.cuda.synchronize()
                    else: measure(lambda:run(a),data[a])
                except Exception as exc: errors[a]=repr(exc)
        arms={a:dict(data[a],complete=False,error=errors[a]) if a in errors else dict(annotate(data[a]),complete=True) for a in ARMS}
        print('TIMING',q,final,{a:round(v['wall_median_ms'],2) if v['complete'] else v['error'] for a,v in arms.items()},flush=True)
        return dict(chunk=q,final=final,trial_order=order,arms=arms)
    finally: state.close()


def profile_shape(p,q,final,arm):
    import torch
    state=p.synthetic(0,q,final); row=dict(chunk=q,final=final,arm=arm,complete=False)
    try:
        for _ in range(2): state.restore(); cold_forward(p,state,arm,q); torch.cuda.synchronize()
        state.restore(); torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            _,info=cold_forward(p,state,arm,q,capture=True); torch.cuda.synchronize()
        ops=[dict(name=e.key,count=e.count,self_cpu_us=float(e.self_cpu_time_total),
                  self_device_us=float(getattr(e,'self_device_time_total',0.))) for e in prof.key_averages()]
        names=' '.join(o['name'].lower() for o in ops)
        backend=('memory-efficient' if ('_scaled_dot_product_efficient_attention' in names or '_efficient_attention_forward' in names) else
                 'math' if '_scaled_dot_product_attention_math' in names else
                 'flash' if '_scaled_dot_product_flash_attention' in names else
                 'cudnn' if '_scaled_dot_product_cudnn_attention' in names else 'unresolved')
        kernels=sorted({e.name for e in prof.events() if 'cuda' in str(e.device_type).lower() and ('fmha' in e.name.lower() or 'attention' in e.name.lower())})
        row.update(complete=backend!='unresolved',backend=backend,**info,
                   top10_cpu=sorted(ops,key=lambda x:x['self_cpu_us'],reverse=True)[:10],
                   top10_cuda=sorted(ops,key=lambda x:x['self_device_us'],reverse=True)[:10],
                   all_ops=ops,cuda_attention_kernels=kernels)
        print('PROFILE',q,final,arm,backend,'layout',info['layouts'][0] if info['layouts'] else None,flush=True)
        print('TOP10 CPU',json.dumps(row['top10_cpu']),flush=True)
        print('TOP10 CUDA',json.dumps(row['top10_cuda']),flush=True)
    except Exception as exc:
        row['error']=repr(exc); print('PROFILE ERROR',q,final,arm,repr(exc),flush=True)
    finally: state.close()
    return row


def run(args,report):
    import torch
    from tests.oracle import oracle_generate
    from practice import run_replay
    from src.phase_d import make_phase_d
    from src.execution.phase_f_config import FROZEN
    from metrics import calculate_metrics
    inputs,canary,prior=map(read_json,(args.inputs,args.canary,args.prior))
    if (not prior.get('complete') or prior.get('fingerprints',{}).get('inputs_sha256')!=sha256(args.inputs) or
        prior.get('fingerprints',{}).get('canary_sha256')!=sha256(args.canary) or
        prior.get('summary',{}).get('decision') not in ('f5-numerical-no-go','f5-insufficient-upside') or prior['summary'].get('scheduler_authorized') is not False):
        raise ValueError('incompatible F.4.3 NO-GO')
    ctx,env=load_pinned(args); report['environment']=env
    if env!=prior['environment']: raise ValueError('pinned environment mismatch')
    req=canary['request']
    compare_tokens({req['request_id']:oracle_generate(ctx,req['prompt_ids'],req['output_tokens'])},
        {req['request_id']:canary['expected_token_ids']},'F.5 pinned canary')
    report['pinned_canary_exact']=True
    for family in ('burst','pressure'):
        raw=run_replay(lambda c:make_phase_d(c,FROZEN),ctx,inputs[family],family)
        report['discarded_warmups'][family]=calculate_metrics(raw,inputs[family]); del raw
    report['warmup_complete']=True; gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    p=Standalone(ctx,inputs,None); report['settings']['layers']=p.cache.num_layers
    def checkpoint(): write_json(args.out,report)
    report['phase']='tie-first'; checkpoint()
    # First s0 and the two recurring failures, then the remaining mined targets.
    targets=target_cases(); ids=['s0','314159:x-83','314159:y-37']+[r for r in targets if r not in ('s0','314159:x-83','314159:y-37')]
    for rid in ids:
        report['numerical'].append(numerical_case(p,rid,targets[rid])); checkpoint()
    initial={a:all(r['arms'][a].get('exact') for r in report['numerical']) for a in ARMS}
    report['tie_first_exact']=initial; print('FRONT-LOADED TIE EXACTNESS',initial,flush=True)
    # Do not run more numerical recovery experiments on failed arms. Timing
    # and profiler data remain diagnostic even when all candidates fail.
    rng=random.Random(args.seed); shapes=[(q,f) for q in CHUNKS for f in (False,True)]; rng.shuffle(shapes)
    report['phase']='timing'; checkpoint()
    for q,f in shapes:
        report['timing'].append(timed_shape(p,q,f,args,rng)); checkpoint()
    report['phase']='profiling'; checkpoint()
    for q in (128,512):
        for f in (False,True):
            for a in ARMS:
                report['profiles'].append(profile_shape(p,q,f,a)); checkpoint()
    report['summary']=probe_summary(report); report['complete']=report['summary']['complete']; report['phase']='finished'
    print('SUMMARY',json.dumps(report['summary'],indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior',type=Path,required=True); p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json')); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=7); p.add_argument('--warmups',type=int,default=2); p.add_argument('--seed',type=int,default=50016)
    args=p.parse_args()
    if args.repeats<7 or args.warmups<2: p.error('require >=7 paired trials and >=2 warmups')
    if args.out.exists(): p.error('refusing to overwrite results')
    report=dict(phase='starting',complete=False,pinned_canary_exact=False,warmup_complete=False,
        fingerprints=dict(prior_sha256=sha256(args.prior),inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary)),
        settings=dict(repeats=args.repeats,warmups=args.warmups,seed=args.seed),discarded_warmups={},numerical=[],timing=[],profiles=[])
    try: run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally: write_json(args.out,report)


if __name__=='__main__': main()
