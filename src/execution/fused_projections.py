"""Exact FP16 weight repacking, with a separately selectable unfused path.

Keep the original nn.Linear modules and their parameter objects. Rebind their
storage to contiguous row slices of one packed allocation. Only the fast
forward changes; disabling fusion invokes the original linear forwards.
Install before any CUDA Graph capture, in an isolated model runtime.
"""
from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F


class ProjectionGroup:
    def __init__(self, owner, names):
        self.owner = owner
        self.names = tuple(names)
        self.linears = tuple(getattr(owner, name) for name in names)
        self.originals = tuple(linear.forward for linear in self.linears)
        self.original_owner_forward = owner.forward
        self.sizes = tuple(linear.out_features for linear in self.linears)
        self.enabled = True
        self._input = self._outputs = None
        self._used = set()
        first = self.linears[0]
        assert all(isinstance(m, torch.nn.Linear) and m.in_features == first.in_features and
                   m.weight.is_contiguous() and m.weight.dtype == first.weight.dtype and
                   m.weight.device == first.weight.device for m in self.linears)
        assert all((m.bias is None) == (first.bias is None) for m in self.linears)
        with torch.no_grad():
            # cat owns the only packed projection allocation. Rebinding .data
            # preserves the named Parameter objects and the original forwards.
            self.weight = torch.cat([m.weight.detach() for m in self.linears], dim=0)
            self.bias = (None if first.bias is None else
                         torch.cat([m.bias.detach() for m in self.linears], dim=0))
            offset = 0
            for linear, size in zip(self.linears, self.sizes, strict=True):
                linear.weight.data = self.weight[offset:offset+size]
                if self.bias is not None:
                    linear.bias.data = self.bias[offset:offset+size]
                offset += size
        self.assert_shared_storage()
        self._install()

    def assert_shared_storage(self):
        offset = 0
        for linear, size in zip(self.linears, self.sizes, strict=True):
            assert linear.weight.is_contiguous()
            assert linear.weight.untyped_storage().data_ptr() == self.weight.untyped_storage().data_ptr()
            assert linear.weight.data_ptr() == self.weight[offset:].data_ptr()
            if self.bias is not None:
                assert linear.bias.is_contiguous()
                assert linear.bias.untyped_storage().data_ptr() == self.bias.untyped_storage().data_ptr()
                assert linear.bias.data_ptr() == self.bias[offset:].data_ptr()
            offset += size
        return True

    @property
    def packed_bytes(self):
        return self.weight.numel() * self.weight.element_size() + (
            0 if self.bias is None else self.bias.numel() * self.bias.element_size())

    def _install(self):
        group = self

        def owner_forward(_module, *args, **kwargs):
            if not group.enabled:
                return group.original_owner_forward(*args, **kwargs)
            if group._outputs is not None:
                raise RuntimeError("Recursive fused projection group")
            # Qwen2 attention/MLP receive hidden_states as the first argument.
            x = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
            if x is None:
                raise RuntimeError("Unexpected Qwen2 forward signature")
            group._input = x
            group._used.clear()
            try:
                group._outputs = F.linear(x, group.weight, group.bias).split(group.sizes, dim=-1)
                result = group.original_owner_forward(*args, **kwargs)
                if len(group._used) != len(group.linears):
                    raise RuntimeError("Qwen2 forward did not consume all fused projections")
                return result
            finally:
                # Never retain activations, even if the forward or capture fails.
                group._input = group._outputs = None
                group._used.clear()

        def projection_forward(index):
            def forward(_linear, input):
                x = input
                if group._outputs is None:
                    return group.originals[index](x)
                if x is not group._input or index in group._used:
                    raise RuntimeError("Unexpected input or repeated projection in fused group")
                group._used.add(index)
                return group._outputs[index]
            return forward

        for i, linear in enumerate(self.linears):
            linear.forward = MethodType(projection_forward(i), linear)
        self.owner.forward = MethodType(owner_forward, self.owner)


class FusionRuntime:
    MODES = ('none', 'qkv', 'gateup', 'both')

    def __init__(self, model, mode):
        if mode not in self.MODES:
            raise ValueError(f"Unknown fusion mode: {mode}")
        self.mode = mode
        self.groups = []
        for layer in model.model.layers:
            if mode in ('qkv', 'both'):
                self.groups.append(ProjectionGroup(layer.self_attn, ('q_proj', 'k_proj', 'v_proj')))
            if mode in ('gateup', 'both'):
                self.groups.append(ProjectionGroup(layer.mlp, ('gate_proj', 'up_proj')))
        self.assert_shared_storage()

    def assert_shared_storage(self):
        return all(group.assert_shared_storage() for group in self.groups)

    @contextmanager
    def unfused(self):
        """Only eager forwards observe this switch; captured graphs do not."""
        previous = [group.enabled for group in self.groups]
        try:
            for group in self.groups:
                group.enabled = False
            yield
        finally:
            for group, enabled in zip(self.groups, previous, strict=True):
                group.enabled = enabled

    def stats(self):
        return dict(fusion_mode=self.mode, fused_groups=len(self.groups),
                    packed_projection_bytes=sum(g.packed_bytes for g in self.groups),
                    shared_projection_storage=self.assert_shared_storage())


def prepare_fusion(model, mode):
    """One immutable execution profile per model, before creating any engine."""
    from src.cuda_graph_decoder import _SHARED_GRAPH_RUNTIMES

    old = getattr(model, '_phase_f_fusion', None)
    if old is not None:
        if old.mode != mode:
            raise RuntimeError("Use a fresh model/process for a different fusion profile")
        return old
    if any(key[0] == id(model) for key in _SHARED_GRAPH_RUNTIMES):
        raise RuntimeError("Fusion must be prepared before CUDA Graph capture")
    runtime = FusionRuntime(model, mode)
    # Non-Module object: packed storage is already represented by named weights.
    model._phase_f_fusion = runtime
    return runtime
