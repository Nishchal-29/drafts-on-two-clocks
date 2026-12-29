"""F.3R.4 standalone T4 probe: adaptive dispatch and reference recovery.

Actual wall time includes guards, checkpoint construction, catch-up, and KV
restoration. Audit snapshots and synchronized component profiling are separate
from timed trials. No oracle token enters any execution or dispatch decision.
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
from phase_f3r import Probe, safe, totals, timed
from phase_f3r_next import expected_outputs, regression_plans
from src.execution.f3r_adaptive_plan import (
    REMAINING, THRESHOLDS, RECOVERY, RAW_MODES, ReferenceBudget,
    arm_name, dispatch, exact, select_recovery, screen, validation_plans,
)
from src.execution.hybrid_plan import first_mismatch, common_prefix
from src.execution.f3r_plan import needs_repair


class AdaptiveProbe(Probe):
    """Isolated Q=1 experiment, deliberately not a PhaseFEngine subclass."""
    def reset_run(self, dec, pre, threshold, recovery, reference_mib, *, audit=False, profile=False):
        self.limit, self.recovery, self.audit, self.profile = threshold, recovery, audit, profile
        self.stats, self.events, self.steps = totals(), [], []
        self.stats.update(checkpoint_builds=0, checkpoint_ms=0., checkpoint_denied=0,
                          reference_hits=0, reference_misses=0, retention_denied=0,
                          repair_components_ms={}, checkpoint_components_ms={},
                          mixed_guard_rows=0, final_guard_rows=0)
        self.requests = [*dec, pre]
        self.pre = pre
        self.budget = ReferenceBudget(int(reference_mib*2**20),
            2*self.cache.num_layers*self.cache.num_kv_heads*self.cache.head_dim*self.cache.k_cache.element_size())
        self.started = perf_counter()
        self.last_emit = {r.request_id: self.started for r in dec}
        self.start_counts={r.request_id:r.emitted_count for r in dec}
        self.decode_progress_at_prefill=None
        self.gaps, self.prompt_ms = [], None
        for r in self.requests:
            assert r.reference_cache is None and r.reference_count == 0
            r.f3ra_history = bool(r.hybrid_tainted or r.partition_tainted)
            r.f3ra_checkpoint_attempted = False

    def cleanup(self):
        for r in self.requests:
            self.clear_reference(r)
        self.requests = []

    def clear_reference(self, r):
        r.reference_cache = r.reference_token = None
        r.reference_count = 0
        self.budget.release(r.kv_slot_id)

    def reserve(self,r):
        return self.budget.reserve(r.kv_slot_id,len(r.prompt_ids),r.output_tokens)

    def component(self, target, key, fn):
        # Synchronized attribution ONLY in the untimed audit/profile run.
        if not self.profile:
            return fn()
        self.torch.cuda.synchronize()
        start = perf_counter()
        result = fn()
        self.torch.cuda.synchronize()
        target[key] = target.get(key,0.)+(perf_counter()-start)*1000
        return result

    def build_reference(self,r):
        # Same prompt partition, standard unfused model forwards and argmax
        # as tests/oracle.py and StaticExecutor._serial_verify().
        cache = None
        for start in range(0,len(r.prompt_ids),128):
            out = self.selective._serial_forward(self.tensor(r.prompt_ids[start:start+128]), cache, 'prefill')
            cache = out.past_key_values
        return cache,out.logits[:,-1,:].argmax(dim=-1,keepdim=True),1

    def checkpoint(self,r):
        # Proactive prompt-only reference; never copy hybrid/static KV into it.
        # Build at most once, and only for an exposed request with a complete
        # prompt. All construction cost is charged, even if no repair follows.
        if self.recovery!='checkpoint' or r.reference_cache is not None or r.f3ra_checkpoint_attempted:
            return
        r.f3ra_checkpoint_attempted=True
        if not self.reserve(r):
            self.stats['checkpoint_denied']+=1
            return
        self.torch.cuda.synchronize(); start=perf_counter()
        r.reference_cache,r.reference_token,r.reference_count=self.component(
            self.stats['checkpoint_components_ms'],'reference_prefill',lambda:self.build_reference(r))
        if r.output_ids and int(r.reference_token.item())!=r.output_ids[0]:
            raise RuntimeError(f'Serial target disagrees with previously committed token at position 0 for request {r.request_id}')
        self.torch.cuda.synchronize()
        self.stats['checkpoint_builds']+=1
        self.stats['checkpoint_ms']+=(perf_counter()-start)*1000

    def catchup_reference(self,r,cache,token,count):
        """Canonical serial history validation; overridable by isolated probes."""
        n=len(r.output_ids)
        if n==0:
            assert count==1
            return cache,token,count
        assert 1<=count<=n
        while True:
            if int(token.item())!=r.output_ids[count-1]:
                raise RuntimeError(f'Serial target disagrees with previously committed token at position {count-1} for request {r.request_id}')
            if count==n:
                return cache,token,count
            out=self.selective._serial_forward(token,cache,'catchup')
            cache=out.past_key_values
            token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True);count+=1

    def repair(self,r,predicted,stats,events,margin,source='q1'):
        """Reference-shaped replay with optional lazy retained state.

        Mirrors the no-draft branch of _serial_verify; explicit phases make
        copy and history costs measurable without modifying production code.
        """
        t=self.torch
        t.cuda.synchronize(); start=perf_counter()
        n=len(r.output_ids)
        cache,token,count=r.reference_cache,r.reference_token,r.reference_count
        reused=cache is not None
        components={}
        if cache is None:
            assert count==0 and token is None
            stats['reference_misses']+=1
            cache,token,count=self.component(components,'reference_prefill',lambda:self.build_reference(r))
        else:
            stats['reference_hits']+=1
        initial_count=count
        cache,token,count=self.component(components,'history_catchup',lambda:self.catchup_reference(r,cache,token,count))
        def predict():
            nonlocal cache,token,count
            if n:
                out=self.selective._serial_forward(token,cache,'decode')
                cache=out.past_key_values
                token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True);count+=1
            return int(token.item())
        ident=self.component(components,'reference_decode',predict)
        length=len(r.prompt_ids)+count-1
        assert count==n+1 and cache.get_seq_length()==length
        assert len(cache.layers)==self.cache.num_layers and self.cache.get_seq_length(r.kv_slot_id)==length
        def restore_kv():
            for i,layer in enumerate(cache.layers):
                self.cache.k_cache[i,r.kv_slot_id,:,:length,:].copy_(layer.keys[0,:,:length,:])
                self.cache.v_cache[i,r.kv_slot_id,:,:length,:].copy_(layer.values[0,:,:length,:])
            self.cache.rollback(r.kv_slot_id,length)
        self.component(components,'kv_restore',restore_kv)
        r.last_token=token;r.speculative_kv=False
        r.hybrid_tainted=r.partition_tainted=False
        # Keep exposure history even after repair: graph-shaped Q=1 can
        # perturb newly generated KV. Compare cold/retain with same checking.
        if self.recovery!='cold' and self.reserve(r):
            r.reference_cache,r.reference_token,r.reference_count=cache,token,count
        else:
            if self.recovery!='cold':stats['retention_denied']+=1
            self.clear_reference(r)
        t.cuda.synchronize();elapsed=(perf_counter()-start)*1000
        stats['repairs']+=1;stats['repair_ms']+=elapsed;stats['changed']+=int(ident!=predicted)
        for k,v in components.items():
            stats['repair_components_ms'][k]=stats['repair_components_ms'].get(k,0.)+v
        events.append(dict(request_id=r.request_id,offset=n,source=source,margin=safe(margin),
                           fast=predicted,serial=ident,wall_ms=elapsed,components_ms=components,
                           reference_reused=reused,reference_start_count=initial_count,
                           prefill_calls=0 if reused else math.ceil(len(r.prompt_ids)/128),
                           catchup_calls=max(0,n-initial_count),decode_calls=int(n>0),
                           kv_copy_bytes=length*self.budget.bytes_per_token))
        return ident

    def record_commit(self,r,ident):
        super().commit(r,ident)
        now=perf_counter()
        if r.request_id in self.last_emit:
            self.gaps.append((now-self.last_emit[r.request_id])*1000)
        self.last_emit[r.request_id]=now
        if r is self.pre and r.emitted_count==1:
            self.prompt_ms=(now-self.started)*1000
            self.decode_progress_at_prefill={x.request_id:x.emitted_count-self.start_counts[x.request_id]
                                             for x in self.requests if x is not self.pre}
        if r.is_finished:
            self.clear_reference(r)

    def exposed(self,r):
        r.f3ra_history=bool(r.f3ra_history or r.hybrid_tainted or r.partition_tainted)
        return r.f3ra_history

    def check_rows(self,rows,ids,margins,source,flags):
        if margins is not None:
            self.stats['nonfinite_margins']+=sum(not math.isfinite(m) for m in margins)
        if self.limit is not None and any(flags):
            assert margins is not None
            self.stats['checked_batches']+=1
            self.stats['checked_rows']+=sum(flags)
            self.stats['hybrid_checked_rows']+=sum(f and r.hybrid_tainted for f,r in zip(flags,rows,strict=True))
            self.stats['partition_checked_rows']+=sum(f and r.partition_tainted for f,r in zip(flags,rows,strict=True))
            self.stats['history_checked_rows']+=sum(f and not (r.hybrid_tainted or r.partition_tainted)
                                                   for f,r in zip(flags,rows,strict=True))
            field={'mixed':'mixed_guard_rows','final':'final_guard_rows'}.get(source)
            if field:self.stats[field]+=sum(flags)
        for i,r in enumerate(rows):
            ident=ids[i]
            if flags[i] and self.limit is not None:
                self.checkpoint(r)
                if needs_repair(True,margins[i],self.limit):
                    ident=self.repair(r,ident,self.stats,self.events,margins[i],source)
            self.record_commit(r,ident)

    def prefix_snapshot(self):
        if not self.audit:return {}
        return {s:(n,self.cache.k_cache[:,s,:,:n,:].clone(),self.cache.v_cache[:,s,:,:n,:].clone())
                for s in self.cache.owned_slots for n in (self.cache.get_seq_length(s),)}

    def verify_prefixes(self,prefixes):
        # A normal fast append must not alter valid KV; an intentional
        # authoritative Stage B restore is checked separately after the append.
        self.stats['prefix_violations']+=sum(not(
            self.torch.equal(self.cache.k_cache[:,s,:,:n,:],k) and
            self.torch.equal(self.cache.v_cache[:,s,:,:n,:],v)) for s,(n,k,v) in prefixes.items())
        prefixes.clear()

    def decode_step(self,dec):
        if not dec:return
        flags=[self.exposed(r) for r in dec]
        prefixes=self.prefix_snapshot()
        if (self.limit is not None and any(flags)) or self.audit:
            ids,margins=self.graph.decode_batch(dec,return_margins=True)
        else:
            ids=self.graph.decode_batch(dec);margins=None
        self.verify_prefixes(prefixes)
        self.check_rows(dec,ids,margins,'q1',flags)

    def prefill_step(self,r,c):
        start=r.prefill_offset;c=min(c,r.remaining_prefill)
        if c!=min(128,r.remaining_prefill) or start%128:
            r.partition_tainted=True
        flag=self.exposed(r)
        final=c==r.remaining_prefill
        prefixes=self.prefix_snapshot()
        if not final or not (self.audit or (self.limit is not None and flag)):
            ident=self.selective.prefill_chunk(r,c)
            self.verify_prefixes(prefixes)
            if ident is not None:self.record_commit(r,ident)
            return
        # Guard the first token before emission, not on the next Q=1 call.
        logits=self.selective._selected_forward(r.prompt_tensor[:,start:start+c],r.kv_slot_id)[:, -1, :]
        self.verify_prefixes(prefixes)
        r.prefill_offset+=c;r.prompt_tensor=None
        r.last_token=logits.argmax(-1,keepdim=True)
        from src.speculative.numerics import top_two_margin
        self.check_rows([r],[int(r.last_token.item())],[float(top_two_margin(logits).item())],'final',[flag])

    def mixed_step(self,dec,pre,c,hybrid):
        self.stats['mixed_steps']+=1
        if not hybrid:
            self.decode_step(dec);self.prefill_step(pre,c)
            return
        prefixes=self.prefix_snapshot()
        out=self.hybrid.forward(dec,pre,c,pad_to_8=False)
        self.verify_prefixes(prefixes)
        for i,r in enumerate(dec):
            r.hybrid_tainted=True;r.last_token=out.device_ids[i:i+1].reshape(1,1)
            self.exposed(r)
        pre.hybrid_tainted=True;self.exposed(pre)
        pre.prefill_offset+=min(c,pre.remaining_prefill)
        # Read all hybrid outputs before any reference forward. This is direct
        # Stage B on risky decisions, not the historical Stage A recheck.
        self.check_rows(dec,out.decode_ids,out.decode_margins,'mixed',[True]*len(dec))
        if out.prefill_id is not None:
            pre.prompt_tensor=None;pre.last_token=out.device_ids[len(dec):len(dec)+1].reshape(1,1)
            self.check_rows([pre],[out.prefill_id],[out.prefill_margin],'final',[True])

    def choose_dispatch(self,batch,pre,mode,requested):
        """Experiment hook; existing F.3R.4/5 decisions remain unchanged."""
        return dispatch(batch,pre.remaining_prefill,mode,requested)

    def trajectory(self,dec,pre,mode,threshold,recovery,reference_mib,*,requested=256,historical=None,
                   audit=False,profile=False,forced_offsets=()):
        self.reset_run(dec,pre,threshold,recovery,reference_mib,audit=audit,profile=profile)
        unresolved=[];run=max_run=hybrid_steps=0
        try:
            while not pre.prefill_done:
                active=[r for r in dec if not r.is_finished]
                if historical is not None:
                    c=min(historical['chunk'] if not self.steps else 256,pre.remaining_prefill)
                    method=('hybrid' if mode=='hybrid' else 'separate') if not self.steps and active else 'prefill'
                else:
                    choice=self.choose_dispatch(len(active),pre,mode,requested)
                    c,method=choice.chunk,choice.mode
                self.steps.append(dict(batch=len(active),chunk=c,mode=method,final=c==pre.remaining_prefill,
                                       packed_rows=len(active)+c if method=='hybrid' else None))
                if method=='prefill':self.prefill_step(pre,c)
                else:self.mixed_step(active,pre,c,method=='hybrid')
                run=run+1 if method=='hybrid' else 0
                hybrid_steps+=int(method=='hybrid');max_run=max(max_run,run)
            while True:
                active=[r for r in [*dec,pre] if not r.is_finished]
                if not active:break
                if forced_offsets:
                    # Separate controlled replay micro-experiment. Force
                    # checks on real reference decisions, not on oracle IDs.
                    prefixes=self.prefix_snapshot()
                    ids,margins=self.graph.decode_batch(active,return_margins=True)
                    self.verify_prefixes(prefixes)
                    self.stats['nonfinite_margins']+=sum(not math.isfinite(m) for m in margins)
                    for r,ident,margin in zip(active,ids,margins,strict=True):
                        if r is pre and len(r.output_ids) in forced_offsets:
                            r.f3ra_history=True
                            self.checkpoint(r)
                            ident=self.repair(r,ident,self.stats,self.events,margin,'forced')
                        self.record_commit(r,ident)
                else:self.decode_step(active)
        except RuntimeError as exc:
            if 'previously committed token' not in str(exc):raise
            unresolved.append(str(exc))
        finally:
            # Timed run includes reservation and reference release.
            self.cleanup()
        return dict(outputs={r.request_id:list(r.output_ids) for r in [*dec,pre]},
                    unresolved=unresolved,stats=self.stats,events=self.events,steps=self.steps,
                    hybrid_steps=hybrid_steps,max_consecutive=max_run,prompt_ms=self.prompt_ms,
                    decode_progress_at_prefill=self.decode_progress_at_prefill,
                    worst_gap_ms=max(self.gaps,default=0.),reference_peak_mib=self.budget.peak/2**20,
                    elapsed_ms=(perf_counter()-self.started)*1000)

    def assess(self,result,dec,pre,expected,*,finite_check):
        # After timing: scan only valid KV positions, never reserved dummy rows.
        mismatches={k:m for k,v in result['outputs'].items() if (m:=first_mismatch(v,expected[k])) is not None}
        finite=not result['stats']['nonfinite_margins'];invariants=not result['stats']['prefix_violations']
        for r in [*dec,pre]:
            n=self.cache.get_seq_length(r.kv_slot_id)
            invariants &= (n==(len(r.prompt_ids)+r.emitted_count-1 if r.prefill_done and r.emitted_count else r.prefill_offset)
                           and r.kv_slot_id in self.cache.owned_slots and r.reference_cache is None
                           and r.emitted_count==len(r.output_ids))
            if finite_check:
                finite &= all(bool(self.torch.isfinite(x[:,r.kv_slot_id,:,:n,:]).all().item())
                              for x in (self.cache.k_cache,self.cache.v_cache))
        result.update(mismatches=mismatches,exact=not mismatches and not result['unresolved'],
                      finite=bool(finite),invariants=bool(invariants and not self.budget.reserved))
        return result


def arm_specs(mode, threshold=None, recovery='cold'):
    return dict(mode=mode,threshold=threshold,recovery=recovery)


def run_case(probe,plan,arms,expected,args,*,historical=False,forced_offsets=()):
    dec,pre=probe.state(probe.by_id[plan['request_id']],[probe.by_id[i] for i in plan['decode_ids']],
                        plan['old_length'],history=plan.get('history',0),
                        noncontiguous=plan['noncontiguous'],donor=probe.by_id.get(plan.get('donor_id')))
    snap=probe.snapshot(dec,pre)
    samples={k:[] for k in arms};checks={k:[] for k in arms};profiles={};orders=[]
    def run(key,*,audit=False):
        d,p=probe.restore(dec,pre,snap); spec=arms[key]
        def call():
            return probe.trajectory(d,p,**spec,reference_mib=args.reference_mib,
                requested=plan.get('requested',256),historical=plan if historical else None,
                audit=audit,profile=audit,forced_offsets=forced_offsets)
        if audit:
            result=call();probe.torch.cuda.synchronize()
            return probe.assess(result,d,p,expected,finite_check=True)
        result,timing=timed(probe.torch,call)
        result=probe.assess(result,d,p,expected,finite_check=True)
        timing.update(full_ms=timing['wall_ms'],prompt_ms=result['prompt_ms'],worst_gap_ms=result['worst_gap_ms'],
                      repair_ms=result['stats']['repair_ms'],checkpoint_ms=result['stats']['checkpoint_ms'],
                      reference_peak_mib=result['reference_peak_mib'])
        return result,timing
    names=list(arms)
    for _ in range(args.warmups):
        for key in names:run(key)
    for i in range(args.repeats):
        pivot=(plan.get('index',0)+i)%len(names); order=names[pivot:]+names[:pivot]
        if i%2:order.reverse()
        orders.append(order)
        for key in order:
            result,timing=run(key);samples[key].append(timing)
            checks[key].append(dict(exact=exact(result),mismatches=result['mismatches'],
                                    unresolved=result['unresolved'],stats=result['stats']))
    for key in names:
        v=run(key,audit=True)
        s=samples[key]
        v['trials']=checks[key];v['trials_exact']=all(x['exact'] for x in checks[key])
        valid=all(all(isinstance(x[k],(float,int)) and math.isfinite(x[k]) for k in ('full_ms','prompt_ms','worst_gap_ms')) for x in s)
        if valid:
            v['timing']=dict(samples=s,median_full_ms=median(x['full_ms'] for x in s),
                             median_prompt_ms=median(x['prompt_ms'] for x in s),
                             median_worst_gap_ms=median(x['worst_gap_ms'] for x in s),
                             max_incremental_peak_mib=max(x['incremental_peak_mib'] for x in s),
                             median_recovery_ms=median(x['repair_ms']+x['checkpoint_ms'] for x in s))
        profiles[key]=v
    del snap
    return dict(**plan,arms=profiles,trial_orders=orders,complete=True)


def recovery_stage(probe,inputs,args,report,diagnosis):
    plans=regression_plans(probe,inputs)
    for p in plans:
        p['decode_ids']=[r['request_id'] for r in probe.select_rows(p['batch'],p['index'],p['request_id'])]
    rows={rid for p in plans for rid in [p['request_id'],*p['decode_ids']]}
    expected=expected_outputs(probe,[probe.by_id[r] for r in sorted(rows)])
    arms={arm_name(m):arm_specs(m) for m in ('separate','hybrid')}
    arms.update({arm_name(m,t,r):arm_specs(m,t,r) for m in ('separate','hybrid') for t in THRESHOLDS for r in RECOVERY})
    report['cases']=[]
    for p in plans:
        item=run_case(probe,p,arms,expected,args,historical=True)
        report['cases'].append(item);write_json(args.out,report)
        print('REGRESSION',p['case_id'],{k:(exact(v),v['stats']['repairs']) for k,v in item['arms'].items()},flush=True)
    observed=[report['cases'][0]['arms']['separate-raw']['mismatches'].get('s0'),
              report['cases'][1]['arms']['hybrid-raw']['mismatches'].get('s0')]
    matrix={r['name']:r for r in diagnosis['matrix']}
    history=[matrix['E-selective-64+64']['mismatch'],matrix['F-hybrid-decode-drift12']['mismatch']]
    reproduced=observed==history and all(x is not None for x in observed)
    # Force repeated serial repairs on one real request to expose whether
    # retention saves catch-up; no forced check participates in selection.
    r=probe.by_id['s0']
    plan=dict(case_id='forced-reuse',request_id=r['request_id'],decode_ids=[],batch=0,
              old_length=0,noncontiguous=False,donor_id=None,history=0,index=0)
    forced={arm_name('separate',.015625,recovery):arm_specs('separate',None,recovery) for recovery in RECOVERY}
    report['forced_reuse']=run_case(probe,plan,forced,expected,args,forced_offsets=(1,8,15,23))
    selection=select_recovery(report['cases'])
    report['summary']=dict(raw_failure_reproduced=reproduced,observed=observed,historical=history,
        selection=selection if reproduced else {},note='Pilot recovery selection only; forced repairs are diagnostic.')


def validation_stage(probe,inputs,args,report,recovery):
    from tools import fixtures
    # New deterministic stress prompts are kept unmodified. Prefix the fixture
    # IDs by seed only to keep independent reference outputs disjoint.
    extra={}
    for seed in (729,42):
        for family,rows in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).items():
            extra[f'{family}-seed{seed}']=[dict(r,request_id=f'{seed}:{r["request_id"]}') for r in rows]
    plans,skipped=validation_plans(inputs,extra,probe.cache.max_seq_len,args.suite)
    for rows in extra.values():
        probe.rows.extend(rows);probe.by_id.update({r['request_id']:r for r in rows})
    report.update(case_ids=[p['case_id'] for p in plans],skipped_lengths=skipped,cases=[],
                  plan=plans,kv_capacity=probe.cache.max_seq_len,stress_seeds=[729,42])
    rows={rid for p in plans for rid in [p['request_id'],*p['decode_ids']]}
    expected=expected_outputs(probe,[probe.by_id[r] for r in sorted(rows)])
    arms={arm_name(m):arm_specs(m) for m in RAW_MODES}
    candidates={}
    for t in THRESHOLDS:
        selected=recovery['summary']['selection'].get(str(t),{}).get('selected')
        if selected is None:continue
        for mode in ('separate','uncapped','adaptive','lookahead'):
            key=arm_name(mode,t,selected)
            arms[key]=arm_specs(mode,t,selected)
            if mode in ('adaptive','lookahead'):
                candidates[key]=arm_name('separate',t,selected)
    report['arms']=arms;report['candidates']=candidates
    write_json(args.out,report)
    print('VALIDATION',args.suite,len(plans),'cases',len(arms),'arms; skipped',skipped,flush=True)
    for p in plans:
        item=run_case(probe,p,arms,expected,args)
        report['cases'].append(item);write_json(args.out,report)
        print('CASE',p['case_id'],'B',p['batch'],'remaining',p['remaining'],
              {k:dict(exact=exact(v) and v['trials_exact'],
                      full_ms=round(v.get('timing',{}).get('median_full_ms',-1),1),
                      prompt_ms=round(v.get('timing',{}).get('median_prompt_ms',-1),1),
                      repairs=v['stats']['repairs']) for k,v in item['arms'].items()},flush=True)
    # Report actual coverage, not just requested plans. Eight consecutive
    # hybrid steps must actually have executed in the small-budget lane.
    coverage={}
    for key in arms:
        items=[(c,c['arms'][key]) for c in report['cases']]
        coverage[key]=dict(batches=sorted({c['batch'] for c,a in items if a['hybrid_steps']}),
            remaining_lengths=sorted({c['remaining'] for c,a in items if a['hybrid_steps']}),
            max_consecutive=max((a['max_consecutive'] for c,a in items),default=0),
            consecutive_stress_caps=sorted({c['batch'] for c,a in items
                                if c['context']=='consecutive-64' and a['max_consecutive']>=8}),
            prefix_hit_cases=sum(c['donor_id'] is not None for c,a in items),
            exact_cases=sum(exact(a) and a['trials_exact'] for c,a in items))
    summary=screen(report['cases'],report['case_ids'],candidates,full_suite=args.suite=='full',
                   min_gain_ms=args.min_gain_ms,tolerance_ms=args.tolerance_ms)
    for key,policy in summary['policies'].items():
        cov=coverage[key]
        policy['coverage_ok']=(cov['batches']==list(range(1,8)) and cov['max_consecutive']>=8
                               and cov['prefix_hit_cases']>0 and
                               cov['consecutive_stress_caps']==list(range(1,8)))
        policy['expanded_pass'] &= policy['coverage_ok']
    summary['ready_for_scheduler_pilot']=any(p['expanded_pass'] for p in summary['policies'].values())
    report['summary']=dict(**summary,coverage=coverage,note='Standalone probe only. A pass permits planning an opt-in scheduler pilot, never promotion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('recovery','validation'))
    p.add_argument('--suite',choices=('pilot','full'),default='pilot')
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    p.add_argument('--diagnosis',type=Path,default=Path('results/phase_f3r_diagnosis.json'))
    p.add_argument('--boundary',type=Path,default=Path('results/phase_f3r_boundary.json'))
    p.add_argument('--recovery',type=Path,default=Path('results/phase_f3r_adaptive_recovery.json'))
    p.add_argument('--out',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--warmups',type=int,default=1)
    p.add_argument('--reference-mib',type=float,default=128.)
    p.add_argument('--min-gain-ms',type=float,default=15.)
    p.add_argument('--tolerance-ms',type=float,default=0.)
    args=p.parse_args()
    prefix='phase_f3r_adaptive_'+args.stage
    args.out=args.out or Path('results')/(prefix+'.json')
    if (args.out.resolve().parent!=Path('results').resolve() or not args.out.name.startswith(prefix)
        or args.out.suffix!='.json' or args.repeats<3 or args.warmups<1 or
        not all(math.isfinite(x) and x>=0 for x in (args.reference_mib,args.min_gain_ms,args.tolerance_ms))):
        p.error('Use separate adaptive-stage JSON, >=3 repeats, >=1 warmup and finite nonnegative limits')
    if args.out.exists():
        p.error(f'Output already exists: {args.out}; choose a new --out suffix to preserve evidence')
    fingerprints=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    def require(path,stage):
        d=read_json(path)
        if (d.get('stage')!=stage or not d.get('complete') or not d.get('canary_exact')
            or d.get('fingerprints')!=fingerprints):
            p.error(f'Complete matching {stage} evidence required: {path}')
        return d
    diagnosis=require(args.diagnosis,'diagnose')
    boundary=require(args.boundary,'boundary')
    diagnosis_hash=sha256(args.diagnosis)
    boundary_hash=sha256(args.boundary)
    if boundary.get('diagnosis_sha256')!=diagnosis_hash:
        p.error('Boundary evidence belongs to a different diagnosis')
    # The previous regression JSON may be an incomplete overwritten run.
    # Reproduce regressions independently; never authorize from its contents.
    old=Path('results/phase_f3r_regressions.json')
    old_matches=old.exists() and sha256(old)==boundary.get('regressions_sha256')
    recovery=None
    if args.stage=='validation':
        recovery=require(args.recovery,'recovery')
        if (recovery.get('diagnosis_sha256')!=diagnosis_hash or recovery.get('boundary_sha256')!=boundary_hash
            or recovery['settings']['reference_mib']!=args.reference_mib
            or not recovery.get('summary',{}).get('raw_failure_reproduced')):
            p.error('Run matching adaptive recovery first (same evidence, reference budget and reproduced failures)')
    report=dict(stage=args.stage,complete=False,canary_exact=False,fingerprints=fingerprints,
                diagnosis_sha256=diagnosis_hash,boundary_sha256=boundary_hash,
                historical_regression_hash_matches=old_matches,scheduler_authorized=False,
                settings=dict(suite=args.suite,repeats=args.repeats,warmups=args.warmups,
                    reference_mib=args.reference_mib,min_gain_ms=args.min_gain_ms,tolerance_ms=args.tolerance_ms,
                    padding=False,guard_sources=['mixed','final','q1'],persistent_exposure=True))
    if recovery is not None:report['recovery_sha256']=sha256(args.recovery)
    write_json(args.out,report)
    try:
        import torch
        from tests.oracle import oracle_generate
        ctx,env=load_pinned(args);report['environment']=env
        if recovery is not None and recovery.get('environment')!=env:
            raise RuntimeError('Recovery and validation environments differ')
        req=read_json(args.canary)
        assert oracle_generate(ctx,req['request']['prompt_ids'],req['request']['output_tokens'])==req['expected_token_ids']
        report['canary_exact']=True
        inputs=read_json(args.inputs)
        with torch.inference_mode():
            probe=AdaptiveProbe(ctx,inputs)
            if args.stage=='recovery':recovery_stage(probe,inputs,args,report,diagnosis)
            else:validation_stage(probe,inputs,args,report,recovery)
        report['complete']=True;write_json(args.out,report)
        print('SUMMARY',json.dumps(report['summary'],allow_nan=False),flush=True)
    except Exception as exc:
        report['complete']=False;report['error']=dict(message=repr(exc),traceback=traceback.format_exc())
        write_json(args.out,report);raise


if __name__=='__main__':main()

