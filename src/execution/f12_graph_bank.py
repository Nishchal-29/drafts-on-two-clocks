"""F.12 shared-pool graph ownership and immutable route metadata."""
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace
import torch
from src.execution.exact_verify_graph import SharedDecodeBank,ExactVerifyGraph
from src.execution.extended_prefill_graph import ExtendedPrefillGraphBank,PrefillView
from src.execution.grouped_decode_graph import ExtendedDecodeBank
from src.execution.folded_gqa_graph import capture_folded
from src.execution.f10_policy import label
from src.execution.f12_policy import BASE,CANDIDATE

@dataclass(frozen=True)
class RetiredRoute:
    route: str
    replacement: str
    def decode_batch(self,*args,**kwargs):
        # A bad policy must fail visibly, never silently choose a new
        # arithmetic path or treat routing metadata as a captured graph.
        raise RuntimeError('Retired graph unexpectedly dispatched: '+self.route)

class CompactDecodeBank(SharedDecodeBank):
    """Only exact verification and folded Q1 graphs consume GPU residency.

    F.10 route signatures remain in a non-owning view so bucket/guard
    selection is byte-for-byte the same as F.11. The frozen 840 Q1 graph
    lives in the original shared runtime, outside this bank.
    """
    def __init__(self,model,cache,short,plan):
        if (cache.in_forward or cache.owned_slots or any(cache.seq_lens) or model.training or short.cache is not cache
            or short.model is not model or short.closed):
            raise ValueError('Invalid compact capture state')
        qkeys=plan['q1_keys'];groups=list(map(tuple,plan['group_keys']));verify=list(map(tuple,plan['verify']))
        if len(verify)!=len(set(verify)) or len(verify)>30 or len(qkeys)!=len(set(qkeys)) or len(groups)!=len(set(groups)):
            raise ValueError('Invalid bounded compact graph plan')
        if set(qkeys)!=set(plan['retired_q1']) or set(groups)!=set(map(tuple,plan['retired_groups'])):
            raise ValueError('Unsafe retirement of uncovered graph')
        folded=plan['folded']
        self.route_q1={k:RetiredRoute(label('q1',k),folded[label('q1',k)]) for k in qkeys}
        self.route_groups={k:RetiredRoute(label('group',k),folded[label('group',k)]) for k in groups}
        if any(x.replacement not in plan['folded_graphs'] for x in (*self.route_q1.values(),*self.route_groups.values())):
            raise ValueError('Missing folded replacement')
        self.cache,self.model,self.pool,self.stream=cache,model,short.pool,short.stream
        self.replay_stream=short.replay_stream
        self.q1={};self.verify={};self.groups={};self.capture_rows=[];self.closed=False
        self.folded={};started=perf_counter()
        try:
            for k in verify:self.verify[k]=ExactVerifyGraph(model,cache,k,self)
            # capture_folded needs a zero logical/live cache state.
            cache.reset(zero_buffers=True);torch.cuda.synchronize()
            self.folded=capture_folded(model,cache,self,plan['folded_graphs'])
            self.memory=dict(capture_ms=(perf_counter()-started)*1000,graph_count=len(self.verify)+len(self.folded),
                retired_q1=len(qkeys),retired_groups=len(groups),shared_pool=True)
        except BaseException:
            self.close();raise
    def view(self,keys):
        keys=set(map(tuple,keys))
        if self.closed or not keys<=self.verify.keys():raise ValueError('Unknown verification graph')
        return SimpleNamespace(q1=self.route_q1,groups=self.route_groups,verify={k:self.verify[k] for k in keys})
    def close(self):
        if self.closed:return
        torch.cuda.synchronize()
        for g in self.folded.values():g.close()
        self.folded.clear()
        super().close()

class RuntimeBank:
    """Own one bank and produce restricted baseline/candidate dispatch views."""
    def __init__(self,model,cache,plan,*,compact=True):
        self.short=self.decode=None;self.graphs={};self.compact=compact;self.plan=plan
        try:
            keys=plan['prefills'] if compact else plan['base_prefills']
            self.short=ExtendedPrefillGraphBank(model,cache,list(map(tuple,keys)))
            if compact:
                self.decode=CompactDecodeBank(model,cache,self.short,plan)
                self.graphs=self.decode.folded
            else:
                self.decode=ExtendedDecodeBank(model,cache,self.short,plan['q1_keys'],plan['base_verify'],plan['group_keys'])
                self.graphs=capture_folded(model,cache,self.decode,plan['folded_graphs'])
        except BaseException:
            self.close();raise
    def view(self,variant):
        if variant not in (BASE,CANDIDATE) or (variant==CANDIDATE and not self.compact):raise ValueError('Invalid bank view')
        base=variant==BASE
        pkeys=self.plan['base_prefills'] if base else self.plan['prefills']
        vkeys=self.plan['base_verify'] if base else self.plan['verify']
        bank=self.decode.view(vkeys) if self.compact else self.decode
        return PrefillView(self.short,pkeys),bank
    def inventory(self):
        return dict(prefill=len(self.short.graphs),verify=len(self.decode.verify),folded=len(self.graphs),
            legacy_q1=len(self.decode.q1),legacy_groups=len(self.decode.groups),
            graph_count=len(self.short.graphs)+len(self.decode.verify)+len(self.graphs)+len(self.decode.q1)+len(self.decode.groups),
            compact=self.compact,retired_routes=sorted(x.route for x in (*getattr(self.decode,'route_q1',{}).values(),
                *getattr(self.decode,'route_groups',{}).values())))
    def close(self):
        if not self.compact:
            for g in self.graphs.values():g.close()
        self.graphs={}
        if self.decode is not None:self.decode.close();self.decode=None
        if self.short is not None:self.short.close();self.short=None
