"""Opt-in F.5 qualification factories; no changes to submission dispatch."""
from src.execution.cold_sdpa import ARMS,ORIGINAL,cold_eligible,cold_sdpa_scope
from src.execution.f5_policy import COLD,COMBINED,LOGITS
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import FROZEN,Options
from src.phase_d import make_phase_d
from src.phase_f import PhaseFEngine,PhaseFExecutor


class ColdExecutor(PhaseFExecutor):
    def __init__(self,context,opts,fusion,arm):
        super().__init__(context,opts,fusion)
        if arm not in ARMS[1:]: raise ValueError('Expected qualified cold SDPA arm')
        self.cold_arm=arm; self.cold_changed_prefills=0; self.cold_changed_layers=0

    def prefill_chunk(self,request,chunk_size=128):
        q=min(chunk_size,request.remaining_prefill)
        if not cold_eligible(request.prefill_offset,q):
            return super().prefill_chunk(request,chunk_size)
        # The actual prefix lookup/restore has already happened in the
        # inherited scheduler. Scope ends before publish, emit or decode.
        # Verify-only guard means no serial oracle can run inside prefill.
        if self.guard_scope!='verify': raise RuntimeError('Cold candidate requires fixed verify-only guard')
        with cold_sdpa_scope(self.cold_arm,q,expected_layers=self.cache.num_layers) as info:
            token=super().prefill_chunk(request,chunk_size)
        self.cold_changed_prefills+=1; self.cold_changed_layers+=info['changed_calls']
        return token

    def get_stats(self):
        return dict(super().get_stats(),cold_arm=self.cold_arm,cold_changed_prefills=self.cold_changed_prefills,
                    cold_changed_layers=self.cold_changed_layers)


def make_phase_f5(context,variant,*,cold_arm=None):
    # 'none' FusionRuntime is an ordinary no-op wrapper, deliberately not
    # prepare_fusion(), which permanently installs a per-model profile marker.
    # All arms safely share the same pristine weights and graph runtime.
    if variant==FROZEN: return make_phase_d(context,FROZEN)
    if getattr(context.target,'_phase_f_fusion',None) is not None:
        raise RuntimeError('F.5 requires an unmodified target')
    if variant not in (LOGITS,COLD,COMBINED): raise ValueError(variant)
    opts=Options(selective_logits=variant in (LOGITS,COMBINED)); fusion=FusionRuntime(context.target,'none')
    if variant==LOGITS: return PhaseFEngine(context,opts,fusion)
    if cold_arm not in ARMS[1:]: raise ValueError('Cold arm must come from the completed probe gate')
    return PhaseFEngine(context,opts,fusion,_executor=ColdExecutor(context,opts,fusion,cold_arm))
