"""Opt-in F.5S scheduler; only uncached prefill boundaries change."""
from src.execution.f5s_policy import CANONICAL, CANONICAL_LOGITS, canonical_prefill_ready
from src.execution.fused_projections import FusionRuntime
from src.execution.phase_f_config import FROZEN, Options
from src.phase_d import make_phase_d
from src.phase_f import PhaseFEngine


class CanonicalColdEngine(PhaseFEngine):
    def _prefill_ready(self,r,emit):
        return canonical_prefill_ready(self,r,emit)


def make_phase_f5s(context,variant,*,cold_arm=None):
    if cold_arm is not None: raise ValueError('Cold SDPA is parked in F.5S')
    if getattr(context.target,'_phase_f_fusion',None) is not None:
        raise RuntimeError('F.5S requires pristine weights')
    if variant==FROZEN: return make_phase_d(context,FROZEN)
    if variant not in (CANONICAL,CANONICAL_LOGITS): raise ValueError(variant)
    opts=Options(selective_logits=variant==CANONICAL_LOGITS)
    return CanonicalColdEngine(context,opts,FusionRuntime(context.target,'none'))
