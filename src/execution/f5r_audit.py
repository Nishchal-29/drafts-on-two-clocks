"""Numerical-replay-only observer of the unmodified F.5 scheduler.

Observe actual restored/published block IDs, never predict cache matches or
change admission, publication, verification, or guard decisions. Provenance
is conservative: subsequent blocks of an exposed request inherit its cold
roots. This is lineage, not a claim that every derived tensor differs.
"""
from collections import Counter
from weakref import WeakMethod


def observe(obj,name,callback):
    # Do not keep engines/KV pools alive via bound-method reference cycles.
    original=WeakMethod(getattr(obj,name))
    def wrapped(*a,**kw):
        method=original()
        if method is None: raise RuntimeError(f'Expired observer: {name}')
        return callback(method,*a,**kw)
    setattr(obj,name,wrapped)


class ReplayAudit:
    def __init__(self):
        self.current=None; self.roots={}; self.blocks={}; self.prefills=[]
        self.restores=[]; self.publications=[]; self.verifications=[]; self.rechecks=[]

    def ready(self,original,request,emit):
        if self.current is not None: raise RuntimeError('Nested prefill observation')
        self.current=(request.request_id,request.kv_slot_id)
        try: return original(request,emit)
        finally: self.current=None

    def prefill(self,original,request,chunk_size=128):
        executor=original.__self__; rid=request.request_id
        old=request.prefill_offset; q=min(chunk_size,request.remaining_prefill)
        final=q==request.remaining_prefill
        before=getattr(executor,'cold_changed_prefills',0)
        token=original(request,chunk_size)
        changed=getattr(executor,'cold_changed_prefills',0)-before
        if changed not in (0,1): raise RuntimeError('Unexpected cold counter delta')
        if changed: self.roots.setdefault(rid,set()).add(rid)
        self.prefills.append(dict(request_id=rid,old=old,chunk=q,cap=chunk_size,final=final,
                                  changed=bool(changed),cold_roots=sorted(self.roots.get(rid,()))))
        return token

    def restore(self,original,cache_manager,slot,block_ids):
        result=original(cache_manager,slot,block_ids)
        if not block_ids: return result
        if self.current is None or self.current[1]!=slot: raise RuntimeError('Restore outside observed prefill')
        rid=self.current[0]; lineage=[self.blocks[b] for b in block_ids]
        roots={r for row in lineage for r in row['cold_roots']}
        self.roots.setdefault(rid,set()).update(roots)
        self.restores.append(dict(request_id=rid,block_ids=list(block_ids),
            tokens=len(block_ids)*original.__self__.block_size,
            donors=sorted({row['donor'] for row in lineage}),cold_roots=sorted(roots)))
        return result

    def publish(self,original,cache_manager,slot,prompt_ids,cached_end):
        prefix=original.__self__; before=prefix.num_blocks
        result=original(cache_manager,slot,prompt_ids,cached_end)
        if prefix.num_blocks==before: return result
        if self.current is None or self.current[1]!=slot: raise RuntimeError('Publication outside observed prefill')
        rid=self.current[0]; row=dict(donor=rid,cold_roots=sorted(self.roots.get(rid,())))
        ids=list(range(before,prefix.num_blocks))
        for b in ids: self.blocks[b]=row.copy()
        self.publications.append(dict(**row,block_ids=ids,cached_end=cached_end))
        return result

    def verify(self,original,requests,proposals,*,on_group=None):
        executor=original.__self__; ids=[r.request_id for r in requests]
        exposed=[rid for rid in ids if self.roots.get(rid)]
        before=executor.verify_calls; qs=dict(executor.verify_physical_q_histogram)
        result=original(requests,proposals,on_group=on_group)
        if executor.verify_calls!=before:
            changed=[q for q,n in executor.verify_physical_q_histogram.items() if n>qs.get(q,0)]
            if executor.verify_calls!=before+1 or len(changed)!=1: raise RuntimeError('Unexpected verification count')
            self.verifications.append(dict(request_ids=ids,exposed_request_ids=exposed,physical_q=changed[0]))
        return result

    def recheck(self,original,requests):
        ids=[r.request_id for r in requests]
        result=original(requests)
        self.rechecks.append(dict(request_ids=ids,exposed_request_ids=[rid for rid in ids if self.roots.get(rid)]))
        return result

    def result(self,stats):
        changed=[r for r in self.prefills if r['changed']]
        checks=dict(prefill_calls=len(self.prefills)==stats['prefill_calls'],
                    prefill_tokens=sum(r['chunk'] for r in self.prefills)==stats['prefill_tokens'],
                    prefix_hit_requests=len(self.restores)==stats['prefix_hit_requests'],
                    prefix_hit_tokens=sum(r['tokens'] for r in self.restores)==stats['prefix_hit_tokens'],
                    prefix_stored_blocks=len(self.blocks)==stats['prefix_stored_blocks'],
                    cold_changed_prefills=len(changed)==stats.get('cold_changed_prefills',0),
                    verify_calls=len(self.verifications)==stats['verify_calls'],
                    q1_recheck_calls=len(self.rechecks)==stats['q1_recheck_calls'],
                    q1_recheck_rows=sum(len(r['request_ids']) for r in self.rechecks)==stats['q1_recheck_rows'])
        count=lambda rows:sum(len(r['exposed_request_ids']) for r in rows)
        return dict(complete=all(checks.values()),checks=checks,prefills=self.prefills,
                    prefix_restores=self.restores,prefix_publications=self.publications,
                    cold_prefill_histogram=dict(Counter(f"{r['chunk']}:{'final' if r['final'] else 'intermediate'}" for r in changed)),
                    cold_direct_requests=sorted({r['request_id'] for r in changed}),
                    cold_prefix_recipients=sorted({r['request_id'] for r in self.restores if r['cold_roots']}),
                    request_cold_roots={rid:sorted(roots) for rid,roots in self.roots.items() if roots},
                    verify_batches=self.verifications,q1_recheck_batches=self.rechecks,
                    exposed_verify_rows=count(self.verifications),
                    exposed_q5_verify_rows=count([v for v in self.verifications if v['physical_q']==5]),
                    exposed_q1_recheck_rows=count(self.rechecks))


def instrument(engine):
    audit=ReplayAudit(); engine._f5r_audit=audit
    observe(engine,'_prefill_ready',audit.ready)
    observe(engine.executor,'prefill_chunk',audit.prefill)
    observe(engine.prefix_cache,'restore_to_slot',audit.restore)
    observe(engine.prefix_cache,'insert_from_slot',audit.publish)
    observe(engine.executor,'verify_batch',audit.verify)
    observe(engine.executor,'_raw_q1_recheck',audit.recheck)


def finish(engine,stats):
    return engine._f5r_audit.result(stats)
