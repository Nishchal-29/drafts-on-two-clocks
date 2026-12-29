"""F.3R.5 standalone tie diagnostics and experimental block recovery on T4.

No scheduler integration. Oracle traces are used ONLY after execution.
Block-shaped KV and same-tainted-KV Q1 agreement are experimental, not
authoritative. Full serial fallback remains available.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import traceback

from phase_e_tools import read_json, write_json, sha256
from phase_f_tools import load_pinned
from phase_f3r import safe
from phase_f3r_adaptive import AdaptiveProbe, run_case
from phase_f3r_next import regression_plans
from src.execution.f3r_tie_plan import (LIMIT, GUARDS, BLOCK_SIZES, guard_action,
    recheck_accept, history_blocks, classify_trace, trace_summary, valid_arm,
    guard_screen, select_block)


class TieProbe(AdaptiveProbe):
    def trajectory(self,dec,pre,mode,threshold,recovery,reference_mib,*,guard='all',
                   block=None,block_strict=False,historical=None,**kwargs):
        self.tie_guard=guard;self.block=block;self.block_strict=block_strict
        self.trace=[];self._captured=None
        # Actual adaptive policy is re-run from the historical snapshot, but
        # does not inherit the fixed historical chunk schedule.
        if mode not in ('hybrid','separate'):historical=None
        r=super().trajectory(dec,pre,mode,threshold,recovery,reference_mib,
                             historical=historical,**kwargs)
        r['trace']=self.trace
        return r

    def reset_run(self,*args,**kwargs):
        super().reset_run(*args,**kwargs)
        self.stats.update(zero_rows=0,positive_tight_rows=0,zero_skipped=0,
                          tie_rechecks=0,tie_recheck_accept=0,tie_recheck_ms=0.,
                          block_attempts=0,block_accepts=0,block_fallbacks=0,
                          block_attempt_ms=0.,block_history_calls=0)

    def capture(self,fn):
        # One head call only. A later serial repair must not replace saved
        # mixed/final logits. Hook is installed only in the untimed audit.
        if not self.audit:return fn()
        previous=self._captured;self._captured=None
        def hook(module,inputs,output):
            if self._captured is None:
                self._captured=output.reshape(-1,output.shape[-1])
        handle=self.ctx.target.lm_head.register_forward_hook(hook)
        try:return fn()
        finally:
            handle.remove();self._captured=previous

    def mixed_step(self,dec,pre,c,hybrid):
        fn=lambda:super(TieProbe,self).mixed_step(dec,pre,c,hybrid)
        return self.capture(fn) if hybrid else fn()

    def prefill_step(self,r,c):
        fn=lambda:super(TieProbe,self).prefill_step(r,c)
        return self.capture(fn) if c>=r.remaining_prefill else fn()

    def audit_fast_rows(self,rows,ids,source,flags):
        if not self.audit:return
        if source=='q1':
            logits=[self.graph.static_logits[r.kv_slot_id] for r in rows]
        else:
            assert self._captured is not None, 'Missing audit LM head logits'
            # Hybrid logits have decodes first, final prefill last.
            logits=(list(self._captured[:len(rows)]) if source=='mixed'
                    else [self._captured[-1]])
        for r,ident,logit,flag in zip(rows,ids,logits,flags,strict=True):
            fast=self.logit_row(logit)
            assert fast['token']==ident
            last=self.steps[-1] if self.steps else {}
            mixed=source=='mixed' or (source=='final' and last.get('mode')=='hybrid')
            self.trace.append(dict(request_id=r.request_id,offset=len(r.output_ids),source=source,
                exposed=bool(flag),fast=fast,batch=last.get('batch') if mixed else len(rows),
                packed_rows=last.get('packed_rows') if mixed else None,
                prefill_chunk=last.get('chunk') if source in ('mixed','final') else None,
                previous_hybrid_steps=sum(x['mode']=='hybrid' for x in self.steps)-int(mixed),
                last_hybrid_shape=next((x['packed_rows'] for x in reversed(self.steps) if x['mode']=='hybrid'),None)))

    def independent_q1(self,r):
        """Recompute one decision on a private copy of the tainted prefix.

        Never write the dynamic result into static KV or retain it as a
        reference. Rechecking the same tainted prefix is not serial proof.
        """
        from transformers.cache_utils import DynamicCache
        length=self.cache.get_seq_length(r.kv_slot_id)
        assert length==len(r.prompt_ids)+len(r.output_ids) and length>0
        cache=None
        if length>1:
            cache=DynamicCache(config=self.ctx.target.config)
            slot=r.kv_slot_id
            for i in range(self.cache.num_layers):
                k=self.cache.k_cache[i,slot,:,:length-1,:].unsqueeze(0).clone()
                v=self.cache.v_cache[i,slot,:,:length-1,:].unsqueeze(0).clone()
                cache.update(k,v,i)
            assert cache.get_seq_length()==length-1
        ident=r.output_ids[-1] if r.output_ids else r.prompt_ids[-1]
        out=self.selective._serial_forward(self.tensor([ident]),cache,'decode')
        assert out.past_key_values.get_seq_length()==length
        return self.logit_row(out.logits[0,-1,:])

    def check_rows(self,rows,ids,margins,source,flags):
        self.audit_fast_rows(rows,ids,source,flags)
        if margins is not None:
            self.stats['nonfinite_margins']+=sum(not math.isfinite(m) for m in margins)
        if self.limit is not None and any(flags):
            assert margins is not None
            self.stats['checked_batches']+=1;self.stats['checked_rows']+=sum(flags)
            self.stats['hybrid_checked_rows']+=sum(f and r.hybrid_tainted for f,r in zip(flags,rows,strict=True))
            self.stats['partition_checked_rows']+=sum(f and r.partition_tainted for f,r in zip(flags,rows,strict=True))
            self.stats['history_checked_rows']+=sum(f and not(r.hybrid_tainted or r.partition_tainted) for f,r in zip(flags,rows,strict=True))
            field={'mixed':'mixed_guard_rows','final':'final_guard_rows'}.get(source)
            if field:self.stats[field]+=sum(flags)
        for i,r in enumerate(rows):
            ident=ids[i]
            if flags[i] and self.limit is not None:
                m=margins[i]
                self.stats['zero_rows']+=int(m==0)
                self.stats['positive_tight_rows']+=int(0<m<=self.limit)
                action=guard_action(True,m,self.tie_guard,self.limit)
                if action=='recheck':
                    self.torch.cuda.synchronize();start=perf_counter()
                    candidate=self.independent_q1(r)
                    self.torch.cuda.synchronize();elapsed=(perf_counter()-start)*1000
                    self.stats['tie_rechecks']+=1;self.stats['tie_recheck_ms']+=elapsed
                    cm=candidate['margin']
                    accepted=isinstance(cm,(int,float)) and recheck_accept(ident,candidate['token'],cm,self.limit)
                    self.stats['tie_recheck_accept']+=int(accepted)
                    action='accept' if accepted else 'serial'
                    if self.audit:
                        e=next(x for x in reversed(self.trace) if x['request_id']==r.request_id and x['offset']==len(r.output_ids))
                        e['independent_q1']=dict(**candidate,accepted=accepted,wall_ms=elapsed)
                elif action=='accept' and m==0:self.stats['zero_skipped']+=1
                if action=='serial':
                    ident=self.repair(r,ident,self.stats,self.events,m,source)
            self.record_commit(r,ident)

    def audit_block(self,r,cache,ident):
        """Independent serial diagnostic only; never controls runtime branch."""
        ref,token,count=self.build_reference(r)
        prefix_exact=True
        for expected in r.output_ids:
            if int(token.item())!=expected:prefix_exact=False
            # Consume actual committed history, even if previously divergent.
            out=self.selective._serial_forward(self.tensor([expected]),ref,'catchup')
            ref=out.past_key_values;token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True)
        assert ref.get_seq_length()==cache.get_seq_length()
        delta=0.;finite=True
        for a,b in zip(cache.layers,ref.layers,strict=True):
            for x,y in ((a.keys,b.keys),(a.values,b.values)):
                finite &= bool(self.torch.isfinite(x).all().item()) and bool(self.torch.isfinite(y).all().item())
                d=float((x.float()-y.float()).abs().max().item())
                if math.isfinite(d):delta=max(delta,d)
                else:finite=False
        return dict(prefix_exact=prefix_exact,prediction_exact=int(token.item())==ident,
                    serial_token=int(token.item()),kv_max_abs=delta if finite else None,finite=bool(finite))

    def repair(self,r,predicted,stats,events,margin,source='q1'):
        if self.block is None or len(r.output_ids)<3:
            return super().repair(r,predicted,stats,events,margin,source)
        from src.speculative.numerics import top_two_margin
        t=self.torch;t.cuda.synchronize();started=perf_counter()
        n=len(r.output_ids);history=r.output_ids
        components={};stats['block_attempts']+=1
        cache,token,count=self.component(components,'reference_prefill',lambda:self.build_reference(r))
        reason=None;calls=0;out=None;block_margins=[]
        if int(token.item())!=history[0]:reason='prompt_prefix_disagreement'
        def catchup():
            nonlocal cache,token,count,reason,calls,out
            for start,end in history_blocks(count,n,self.block):
                if reason:break
                out=self.selective._serial_forward(self.tensor(history[start:end]),cache,'catchup')
                cache=out.past_key_values;calls+=1
                logits=out.logits[0]
                ids=logits.argmax(dim=-1).tolist()
                margins=top_two_margin(logits).tolist()
                block_margins.extend(margins)
                if len(ids)!=end-start or ids!=history[start+1:end+1]:
                    reason='history_prefix_disagreement';break
                if not all(math.isfinite(x) for x in margins):
                    reason='nonfinite_history_logits';break
                if self.block_strict and any(x<=LIMIT for x in margins):
                    reason='ambiguous_history';break
                token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True);count+=end-start
        self.component(components,'block_history',catchup)
        ident=None;final_margin=None
        if not reason:
            assert count==n and int(token.item())==history[-1]
            def predict():
                return self.selective._serial_forward(token,cache,'decode')
            out=self.component(components,'reference_decode',predict)
            cache=out.past_key_values;token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True)
            ident=int(token.item());final_margin=float(top_two_margin(out.logits[:,-1,:]).item())
            if not math.isfinite(final_margin):reason='nonfinite_prediction'
            elif self.block_strict and final_margin<=LIMIT:reason='ambiguous_prediction'
            # A nonfinite candidate must never be copied into static KV.
            elif not bool(t.stack([t.isfinite(x).all() for l in cache.layers for x in (l.keys,l.values)]).all().item()):
                reason='nonfinite_candidate_kv'
        t.cuda.synchronize();attempt_ms=(perf_counter()-started)*1000
        stats['block_attempt_ms']+=attempt_ms;stats['block_history_calls']+=calls
        block=dict(width=self.block,strict=self.block_strict,accepted=reason is None,
                   fallback_reason=reason,history_calls=calls,attempt_ms=attempt_ms,
                   final_margin=safe(final_margin) if final_margin is not None else None,
                   min_history_margin=safe(min(block_margins)) if block_margins else None,
                   components_ms=components)
        if reason is not None:
            # Discard candidate, retain any existing authoritative reference.
            cache=out=token=None
            stats['block_fallbacks']+=1
            ident=super().repair(r,predicted,stats,events,margin,source)
            stats['repair_ms']+=attempt_ms
            events[-1]['wall_ms']+=attempt_ms;events[-1]['block']=block
            return ident
        assert cache.get_seq_length()==len(r.prompt_ids)+n==self.cache.get_seq_length(r.kv_slot_id)
        if self.audit:block['serial_audit']=self.audit_block(r,cache,ident)
        # The approximate reconstruction is NEVER stored as authoritative
        # reference_cache. Keep an older exact reference if present.
        t.cuda.synchronize();copy_start=perf_counter();length=cache.get_seq_length()
        for i,layer in enumerate(cache.layers):
            self.cache.k_cache[i,r.kv_slot_id,:,:length,:].copy_(layer.keys[0,:,:length,:])
            self.cache.v_cache[i,r.kv_slot_id,:,:length,:].copy_(layer.values[0,:,:length,:])
        self.cache.rollback(r.kv_slot_id,length)
        r.last_token=token;r.hybrid_tainted=True;r.partition_tainted=True
        t.cuda.synchronize();copy_ms=(perf_counter()-copy_start)*1000
        block['copy_ms']=copy_ms;elapsed=attempt_ms+copy_ms
        stats['block_accepts']+=1;stats['repairs']+=1;stats['changed']+=int(ident!=predicted);stats['repair_ms']+=elapsed
        events.append(dict(request_id=r.request_id,offset=n,source=source,margin=safe(margin),
                           fast=predicted,serial=None,reconstructed=ident,wall_ms=elapsed,block=block))
        return ident


def spec(mode,guard='raw',block=None,strict=False):
    return dict(mode=mode,threshold=None if guard=='raw' else LIMIT,recovery='retain',
                guard=guard,block=block,block_strict=strict)


def oracle_traces(probe,plans):
    """Pristine serial trace, with no KV snapshots and no runtime injection."""
    rows={rid for p in plans for rid in [p['request_id'],*p['decode_ids']]}
    traces={}
    for rid in sorted(rows):
        row=probe.by_id[rid];cache=None
        for start in range(0,len(row['prompt_ids']),128):
            out=probe.ctx.target(input_ids=probe.tensor(row['prompt_ids'][start:start+128]),
                                 past_key_values=cache,use_cache=True,return_dict=True)
            cache=out.past_key_values
        trace=[]
        for i in range(row['output_tokens']):
            logits=out.logits[0,-1,:];trace.append(probe.logit_row(logits))
            if i+1<row['output_tokens']:
                out=probe.ctx.target(input_ids=logits.argmax().reshape(1,1),past_key_values=cache,
                                     use_cache=True,return_dict=True)
                cache=out.past_key_values
        traces[rid]=trace
    return traces


def label_case(item,oracle):
    for a in item['arms'].values():
        classify_trace(a['trace'],a['outputs'],oracle)
        a['timing']=a.get('timing',{})
        if a['timing']:
            samples=a['timing']['samples']
            for s,trial in zip(samples,a['trials'],strict=True):
                s['tie_recheck_ms']=trial['stats']['tie_recheck_ms']
                s['guard_work_ms']=s['repair_ms']+s['tie_recheck_ms']
            a['timing']['median_guard_work_ms']=median(s['guard_work_ms'] for s in samples)
    return item


def heldout_plans(probe,inputs):
    """Seven independent seeded contexts, guaranteed to use held-out rows."""
    from tools import fixtures
    rows=[]
    for seed in (1931,2026):
        for family,group in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).items():
            rows.extend(dict(r,request_id=f'{seed}:{r["request_id"]}') for r in group)
    valid=[r for r in rows if len(r['prompt_ids'])+r['output_tokens']-1<=probe.cache.max_seq_len-1]
    pool=[r for r in valid if r['output_tokens']>=4]
    plans=[]
    for b,remaining in enumerate((128,249,252,257,512,640,768),1):
        candidates=[r for r in valid if len(r['prompt_ids'])>=remaining]
        if not candidates:raise ValueError(f'Held-out fixture lacks length {remaining}')
        pre=candidates[(b*7)%len(candidates)]
        choices=[r for r in pool if r['request_id']!=pre['request_id']]
        start=b*3%len(choices)
        plans.append(dict(case_id=f'heldout-{b}',context='heldout',index=b,batch=b,
            request_id=pre['request_id'],remaining=remaining,old_length=len(pre['prompt_ids'])-remaining,
            requested=256,decode_ids=[r['request_id'] for r in (choices[start:]+choices[:start])[:b]],
            history=1,noncontiguous=bool(b%2),donor_id=None))
    probe.by_id.update({r['request_id']:r for r in rows})
    return plans


def setup_plans(probe,inputs,prior):
    from tools import fixtures
    historical=regression_plans(probe,inputs)
    for p in historical:
        p['decode_ids']=[r['request_id'] for r in probe.select_rows(p['batch'],p['index'],p['request_id'])]
    # Recreate the exact already measured F.3R.4 plans, rather than silently
    # changing decode cohorts or selecting only successful cases.
    for seed in prior['stress_seeds']:
        for group in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).values():
            probe.by_id.update({f'{seed}:{r["request_id"]}':dict(r,request_id=f'{seed}:{r["request_id"]}') for r in group})
    pilot=prior['plan']
    assert len(pilot)==29 and {p['case_id'] for p in pilot}==set(prior['case_ids'])
    heldout=heldout_plans(probe,inputs)
    return historical,pilot,heldout


def measured(probe,plan,arms,oracle,args,**kw):
    expected={rid:[x['token'] for x in v] for rid,v in oracle.items()}
    item=label_case(run_case(probe,plan,arms,expected,args,**kw),oracle)
    print('CASE',plan['case_id'],{k:dict(exact=valid_arm(a),repairs=a['stats']['repairs'],
          tie_rechecks=a['stats']['tie_rechecks'],ms=round(a['timing'].get('median_full_ms',-1),1))
          for k,a in item['arms'].items()},flush=True)
    return item


def guard_stage(probe,historical,pilot,heldout,args,report,previous_recovery):
    plans=[*pilot,*heldout];oracle=oracle_traces(probe,[*historical,*plans])
    report.update(historical=[],cases=[],case_ids=[p['case_id'] for p in plans],heldout_seeds=[1931,2026])
    hist_arms={'legacy-separate-raw':spec('separate'),'legacy-hybrid-raw':spec('hybrid'),'adaptive-raw':spec('adaptive')}
    for g in GUARDS:
        hist_arms.update({f'legacy-separate-{g}':spec('separate',g),f'legacy-hybrid-{g}':spec('hybrid',g),
                          f'adaptive-{g}':spec('adaptive',g)})
    for p in historical:
        report['historical'].append(measured(probe,p,hist_arms,oracle,args,historical=True));write_json(args.out,report)
    observed=[report['historical'][0]['arms']['legacy-separate-raw']['mismatches'].get('s0'),
              report['historical'][1]['arms']['legacy-hybrid-raw']['mismatches'].get('s0')]
    reproduced=observed==previous_recovery['summary']['observed'] and all(x is not None for x in observed)
    arms={'separate-raw':spec('separate'),'adaptive-raw':spec('adaptive')}
    for g in GUARDS:
        arms.update({f'separate-{g}':spec('separate',g),f'adaptive-{g}':spec('adaptive',g)})
    for p in plans:
        report['cases'].append(measured(probe,p,arms,oracle,args));write_json(args.out,report)
    summary=guard_screen(report['cases'],report['historical'],report['case_ids'],fallback_tolerance=args.fallback_tolerance)
    if not reproduced:
        for v in summary['policies'].values():v['pilot_pass']=False
    summary.update(raw_failure_reproduced=reproduced,raw_observed=observed,
                   raw_trace=trace_summary(report['cases'],'adaptive-raw'),
                   legacy_hybrid_trace=trace_summary(report['historical'],'legacy-hybrid-raw'),
                   legacy_separate_trace=trace_summary(report['historical'],'legacy-separate-raw'),
                   adaptive_historical_trace=trace_summary(report['historical'],'adaptive-raw'))
    report['summary']=summary


def block_stage(probe,historical,pilot,heldout,args,report,guards,previous_pilot):
    # Force first and repeated repairs on real trajectories. Offset 15 includes
    # the knife edge, and offsets 8/23 exercise prefix and history lengths.
    forced=[]
    for rid,offsets in (('s0',(15,)),('s3',(27,)),('s2',(8,15,23))):
        forced.append(dict(case_id=f'forced-{rid}',request_id=rid,decode_ids=[],batch=0,
             old_length=0,noncontiguous=False,donor_id=None,history=0,index=0,forced_offsets=list(offsets)))
    names=[f'block-{w}-{kind}' for w in BLOCK_SIZES for kind in ('candidate','strict')]
    arms={'serial':spec('separate')}
    for w in BLOCK_SIZES:
        for kind in ('candidate','strict'):
            arms[f'block-{w}-{kind}']=spec('separate',block=w,strict=kind=='strict')
    # Prior heavy cases are selected ONLY for offline diagnostic coverage,
    # plus a non-repair case and hold-out contexts.
    heavy={c['case_id'] for c in previous_pilot['cases'] if c['arms']['adaptive-0.015625-retain']['events']}
    targeted=[p for p in pilot if p['case_id'] in heavy]
    targeted.extend([next(p for p in pilot if p['case_id'] not in heavy),*heldout])
    oracle=oracle_traces(probe,[*forced,*historical,*targeted])
    report.update(forced=[],historical=[],cases=[],case_ids=[p['case_id'] for p in targeted])
    for p in forced:
        report['forced'].append(measured(probe,p,arms,oracle,args,forced_offsets=p['forced_offsets']));write_json(args.out,report)
    selection=select_block(report['forced'],names);report['forced_selection']=selection
    chosen=selection['selected']
    if chosen is None:
        report['summary']=dict(selected=None,reason='No exact and faster block candidate in forced replay',scheduler_authorized=False)
        return
    w=chosen.split('-')[1];w=int(w) if w!='all' else w;strict=chosen.endswith('-strict')
    # Evaluate same guard with serial and accelerated reconstruction, not
    # merely forced microbenchmarks. Always include existing all-tie guard;
    # separately compare best eligible tie policy if one exists.
    guard_choices=['all']
    eligible=[g for g in ('positive','two-stage') if guards['summary']['policies'][g]['historical_exact']
              and guards['summary']['policies'][g]['validation_exact']
              and guards['summary']['policies'][g]['zero_shortcut_not_disproved']]
    if eligible:
        guard_choices.append(max(eligible,key=lambda g:guards['summary']['policies'][g]['median_gain_ms']
                                 if guards['summary']['policies'][g]['median_gain_ms'] is not None else -math.inf))
    hist_arms={};case_arms={'separate-raw':spec('separate'),'adaptive-raw':spec('adaptive')}
    for g in guard_choices:
        for mode,label in (('hybrid','legacy-hybrid'),('separate','legacy-separate'),('adaptive','adaptive')):
            hist_arms[f'{label}-{g}-serial']=spec(mode,g)
            hist_arms[f'{label}-{g}-block']=spec(mode,g,w,strict)
        for mode in ('adaptive','separate'):
            case_arms[f'{mode}-{g}-serial']=spec(mode,g)
            case_arms[f'{mode}-{g}-block']=spec(mode,g,w,strict)
    for p in historical:
        report['historical'].append(measured(probe,p,hist_arms,oracle,args,historical=True));write_json(args.out,report)
    for p in targeted:
        report['cases'].append(measured(probe,p,case_arms,oracle,args));write_json(args.out,report)
    from src.execution.f3r_tie_plan import paired_gain
    policies={}
    for g in guard_choices:
        hist=all(valid_arm(c['arms'][f'{k}-{g}-block'],blocks=True) and valid_arm(c['arms'][f'{k}-{g}-serial'])
                 for c in report['historical'] for k in ('legacy-hybrid','legacy-separate','adaptive'))
        a=[c['arms'][f'adaptive-{g}-block'] for c in report['cases']]
        b=[c['arms'][f'adaptive-{g}-serial'] for c in report['cases']]
        raw=[c['arms']['separate-raw'] for c in report['cases']]
        gains=[paired_gain(x,y,'full_ms') for x,y in zip(a,b,strict=True)]
        rawg=[paired_gain(x,y,'full_ms') for x,y in zip(a,raw,strict=True)]
        gaps=[paired_gain(x,y,'worst_gap_ms') for x,y in zip(a,raw,strict=True)]
        prompt=[paired_gain(x,y,'prompt_ms') for x,y in zip(a,raw,strict=True)]
        # Same predeclared no-regression convention as the guard screen.
        comparisons=[(x, [paired_gain(x,y,m) for y in (c['arms']['separate-raw'],
                       c['arms'][f'separate-{g}-block']) for m in ('full_ms','prompt_ms','worst_gap_ms')])
                     for x,c in zip(a,report['cases'],strict=True)]
        no_regression=all(all(v is not None and v>=-(0 if x['hybrid_steps'] else args.fallback_tolerance)
                              for v in values) for x,values in comparisons)
        active=sum(x['stats']['block_accepts'] for x in a)
        numerical=all(valid_arm(x,blocks=True) and valid_arm(y) and valid_arm(c['arms'][f'separate-{g}-block'],blocks=True)
                      for x,y,c in zip(a,b,report['cases'],strict=True))
        accelerated=bool(hist and numerical and active and all(x is not None for x in gains) and median(gains)>0)
        policies[g]=dict(historical_exact=hist,targeted_exact=numerical,accepted_blocks=active,
            median_gain_vs_serial_ms=median(gains) if all(x is not None for x in gains) else None,
            median_gain_vs_raw_ms=median(rawg) if all(x is not None for x in rawg) else None,
            worst_gap_gain_vs_raw_ms=min(gaps) if all(x is not None for x in gaps) else None,
            worst_prompt_gain_vs_raw_ms=min(prompt) if all(x is not None for x in prompt) else None,
            accelerated_exact=accelerated,no_regression=no_regression,
            targeted_pass=bool(accelerated and no_regression and all(x is not None for x in rawg) and median(rawg)>=15.))
    report['summary']=dict(selected=chosen,policies=policies,scheduler_authorized=False,
                           note='Targeted evidence only; not full validation or deployment authorization.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('guards','blocks'))
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    p.add_argument('--prior-recovery',type=Path,required=True)
    p.add_argument('--prior-pilot',type=Path,required=True)
    p.add_argument('--guards',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmups',type=int,default=1)
    p.add_argument('--reference-mib',type=float,default=128.)
    p.add_argument('--fallback-tolerance',type=float,default=5.)
    args=p.parse_args()
    if (args.out.exists() or args.out.resolve().parent!=Path('results').resolve()
        or not args.out.name.startswith('phase_f3r_tie_'+args.stage) or args.out.suffix!='.json'
        or args.repeats<3 or args.warmups<1 or not math.isfinite(args.reference_mib) or args.reference_mib<0
        or not math.isfinite(args.fallback_tolerance) or not 0<=args.fallback_tolerance<=5):
        p.error('Use a fresh stage-specific results JSON, >=3 repeats, >=1 warmup, valid budgets')
    fingerprints=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    def require(path,stage):
        d=read_json(path)
        if d.get('stage')!=stage or not d.get('complete') or not d.get('canary_exact') or d.get('fingerprints')!=fingerprints:
            p.error(f'Missing complete matching {stage} evidence: {path}')
        return d
    recovery=require(args.prior_recovery,'recovery');pilot=require(args.prior_pilot,'validation')
    rh=sha256(args.prior_recovery);ph=sha256(args.prior_pilot)
    if (pilot.get('recovery_sha256')!=rh or pilot['settings']['suite']!='pilot'
        or recovery['summary']['raw_failure_reproduced'] is not True
        or recovery['environment']!=pilot['environment'] or pilot['settings']['reference_mib']!=args.reference_mib):
        p.error('Prior recovery and 29-case pilot must match')
    guards=None
    if args.stage=='blocks':
        if args.guards is None:p.error('--guards required for block experiments')
        guards=require(args.guards,'guards')
        if (guards.get('prior_recovery_sha256')!=rh or guards.get('prior_pilot_sha256')!=ph
            or not guards['summary']['raw_failure_reproduced'] or guards['settings']['reference_mib']!=args.reference_mib
            or guards['environment']!=pilot['environment']):
            p.error('Guard evidence must match the prior pilot and reproduce both regressions')
    report=dict(stage=args.stage,complete=False,canary_exact=False,fingerprints=fingerprints,
                prior_recovery_sha256=rh,prior_pilot_sha256=ph,scheduler_authorized=False,
                settings=dict(repeats=args.repeats,warmups=args.warmups,reference_mib=args.reference_mib,
                              margin=LIMIT,fallback_tolerance_ms=args.fallback_tolerance))
    if guards is not None:report['guards_sha256']=sha256(args.guards)
    write_json(args.out,report)
    try:
        import torch
        from tests.oracle import oracle_generate
        ctx,env=load_pinned(args);report['environment']=env
        if env!=pilot['environment']:raise RuntimeError('Pinned environment differs from F.3R.4')
        c=read_json(args.canary)
        assert oracle_generate(ctx,c['request']['prompt_ids'],c['request']['output_tokens'])==c['expected_token_ids']
        report['canary_exact']=True;inputs=read_json(args.inputs)
        with torch.inference_mode():
            probe=TieProbe(ctx,inputs)
            historical,plans,heldout=setup_plans(probe,inputs,pilot)
            if args.stage=='guards':guard_stage(probe,historical,plans,heldout,args,report,recovery)
            else:block_stage(probe,historical,plans,heldout,args,report,guards,pilot)
        report['complete']=True;write_json(args.out,report)
        print('SUMMARY',json.dumps(report['summary'],allow_nan=False),flush=True)
    except Exception as exc:
        report['complete']=False;report['error']=dict(message=repr(exc),traceback=traceback.format_exc())
        write_json(args.out,report);raise


if __name__=='__main__':main()
