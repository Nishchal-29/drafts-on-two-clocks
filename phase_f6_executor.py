"""Opt-in F.6 scheduler executor. No changes to D.4.3 or F.5S sources."""
from collections import Counter
from time import perf_counter

import torch

from phase_f6_policy import GRAPH, shape_name
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import Options
from src.phase_f import PhaseFExecutor
from src.phase_f5s import CanonicalColdEngine, make_phase_f5s


class GraphPrefillExecutor(PhaseFExecutor):
    def __init__(self, context, opts, fusion, bank):
        super().__init__(context, opts, fusion)
        if self.cache is not bank.cache or self.model is not bank.model:
            raise RuntimeError('F.6 graph/live cache storage identity changed')
        self.bank = bank
        self.graph_hits = Counter()
        self.graph_misses = Counter()
        self.graph_prefill_events = []
        self.graph_prefill_dispatch_wall_ms = 0.

    @torch.inference_mode()
    def prefill_chunk(self, request, chunk_size=128):
        old = request.prefill_offset
        end = min(old+chunk_size, len(request.prompt_ids))
        q = end-old
        final = end==len(request.prompt_ids)
        key = (old,q,final)
        # Guarded modes other than the frozen verify-only guard are not
        # captured. Every miss uses the exact existing selective executor.
        if not self.bank.supports(key) or self._guard_enabled('prefill',request):
            self.graph_misses[shape_name(key)] += 1
            return super().prefill_chunk(request,chunk_size)
        assert q>0 and self.cache.get_seq_length(request.kv_slot_id)==old
        if request.prompt_tensor is None:
            request.prompt_tensor = torch.tensor([request.prompt_ids],dtype=torch.long,device=self.device)
        start=perf_counter()
        token=self.bank.replay(request.prompt_tensor[:,old:end],request.kv_slot_id,key)
        request.prefill_offset=end
        self.prefill_calls+=1
        self.prefill_tokens+=q
        self.graph_hits[shape_name(key)]+=1
        self.graph_prefill_events.append(dict(request_id=request.request_id,slot=request.kv_slot_id,
            old=old,chunk=q,final=final))
        if final:
            request.prompt_tensor=None
            request.last_token=token
            self.final_prefill_calls+=1
            self.final_prefill_logit_rows+=1
            self.final_prefill_logits_avoided+=q-1
            result=int(token.item())
        else:
            self.lm_head_calls_avoided+=1
            result=None
        self.graph_prefill_dispatch_wall_ms+=(perf_counter()-start)*1000
        return result

    def get_stats(self):
        stats=super().get_stats()
        hits=sum(self.graph_hits.values()); misses=sum(self.graph_misses.values())
        return {**stats,'prefill_graph_calls':hits,'prefill_graph_fallback_calls':misses,
            'prefill_graph_fraction':hits/max(1,hits+misses),
            'prefill_graph_shape_hits':dict(self.graph_hits),'prefill_graph_shape_misses':dict(self.graph_misses),
            'prefill_graph_events':list(self.graph_prefill_events),
            'prefill_graph_dispatch_wall_ms':self.graph_prefill_dispatch_wall_ms}


def make_phase_f6(context, variant, *, bank, cold_arm=None):
    if variant!=GRAPH:
        return make_phase_f5s(context,variant,cold_arm=cold_arm)
    if cold_arm is not None or getattr(context.target,'_phase_f_fusion',None) is not None:
        raise ValueError('F.6 requires pristine model and original SDPA')
    opts=Options(selective_logits=True)
    fusion=FusionRuntime(context.target,'none')
    executor=GraphPrefillExecutor(context,opts,fusion,bank)
    return CanonicalColdEngine(context,opts,fusion,_executor=executor)
