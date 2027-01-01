"""F.12 reuses exactly F.11 math and Stage A via restricted graph views."""
from src.phase_f11 import make_phase_f11
from src.execution.f12_policy import BASE,CANDIDATE

def make_phase_f12(context,variant,*,runtime,costs,cold_arm=None,trace=False):
    if variant not in (BASE,CANDIDATE):raise ValueError('Invalid F.12 variant')
    short,bank=runtime.view(variant)
    return make_phase_f11(context,variant,short=short,bank=bank,costs=costs,
        graphs=runtime.graphs,selection=runtime.plan['folded'],cold_arm=cold_arm,trace=trace)
