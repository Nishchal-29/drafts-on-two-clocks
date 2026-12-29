import torch
from transformers.cache_utils import Cache

class StaticKVCacheManager:
    def __init__(self, config, max_active=8, max_seq_len=840, dtype=torch.float16, device="cuda", contiguous_fast_path=True, debug=False):
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.max_active = max_active
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.dtype = dtype
        self.contiguous_fast_path = contiguous_fast_path
        self.debug = debug

        shape = (self.num_layers, max_active, self.num_kv_heads, max_seq_len, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=dtype, device=device)
        self.v_cache = torch.zeros_like(self.k_cache)

        self.positions = torch.arange(max_seq_len, device=device, dtype=torch.long)
        self._slot_buf = torch.empty(max_active, dtype=torch.long, device=device)
        self._starts_buf = torch.empty(max_active, dtype=torch.long, device=device)
        self._decode_mask_buf = torch.empty((max_active, 1, 1, max_seq_len), dtype=torch.bool, device=device)

        self.seq_lens = [0] * max_active
        self.free_slots = set(range(max_active))
        self.owned_slots = set()

        self.in_forward = False
        self.slot_ids = None
        self.slot_tensor = None
        self.contiguous_slice = None  
        self.old_lengths = None
        self.new_lengths = None
        self.write_positions = None
        self.max_kv_len = 0
        self.q_len = 0
        self.updated_layers = 0

    @property
    def allocated_mib(self):

        total_bytes = (
            self.k_cache.numel()
            * self.k_cache.element_size()
            +
            self.v_cache.numel()
            * self.v_cache.element_size()
        )

        return total_bytes / 2**20

    def allocate(self):

        if not self.free_slots:
            raise RuntimeError("No free KV slots")

        slot = min(self.free_slots)

        self.free_slots.remove(slot)
        self.owned_slots.add(slot)

        self.seq_lens[slot] = 0

        return slot

    def release(self, slot):

        assert not self.in_forward
        assert slot in self.owned_slots

        self.seq_lens[slot] = 0

        self.owned_slots.remove(slot)
        self.free_slots.add(slot)

    def get_seq_length(self, slot):

        assert slot in self.owned_slots

        return self.seq_lens[slot]

    def rollback(self, slot, length):

        assert not self.in_forward
        assert slot in self.owned_slots

        assert 0 <= length <= self.seq_lens[slot]

        self.seq_lens[slot] = length

    def begin_forward(self, slots, q_len):
        assert not self.in_forward
        assert len(slots) > 0
        assert len(slots) == len(set(slots))
        assert q_len > 0

        assert all(s in self.owned_slots for s in slots)

        b = len(slots)

        old_lengths = [self.seq_lens[s] for s in slots]
        new_lengths = [l + q_len for l in old_lengths]

        assert max(new_lengths) <= self.max_seq_len
        b = len(slots)
        old_lengths = [self.seq_lens[s] for s in slots]
        new_lengths = [l + q_len for l in old_lengths]

        self.slot_ids = list(slots)
        self.old_lengths = old_lengths
        self.new_lengths = new_lengths
        self.q_len = q_len
        self.max_kv_len = max(new_lengths)

        if self.contiguous_fast_path and b > 1 and all(
            slots[i] == slots[0] + i for i in range(1, b)
        ):
            self.contiguous_slice = (slots[0], slots[0] + b)
        else:
            self.contiguous_slice = None

        if b == 1:
            start = old_lengths[0]
            self.slot_tensor = None
            self.write_positions = self.positions[start : start + q_len].unsqueeze(0)
        else:
            slot_view = self._slot_buf[:b]
            slot_view.copy_(torch.tensor(slots, dtype=torch.long), non_blocking=False)
            self.slot_tensor = slot_view

            starts_view = self._starts_buf[:b]
            starts_view.copy_(torch.tensor(old_lengths, dtype=torch.long), non_blocking=False)
            self.write_positions = starts_view[:, None] + self.positions[:q_len][None, :]

        self.updated_layers = 0
        self.in_forward = True

    def build_attention_mask(self):
        b = len(self.slot_ids)
        q_pos = self.write_positions[:, None, :, None]
        k_pos = self.positions[: self.max_kv_len][None, None, None, :]
        if self.q_len == 1:
            out = self._decode_mask_buf[:b, :, :, : self.max_kv_len]
            torch.le(k_pos, q_pos, out=out)
            return out
        return k_pos <= q_pos

    def update(self, key_states, value_states, layer_idx):
        layer_k = self.k_cache[layer_idx]
        layer_v = self.v_cache[layer_idx]
        b = len(self.slot_ids)

        if b == 1:
            slot = self.slot_ids[0]
            start = self.old_lengths[0]
            end = self.new_lengths[0]
            layer_k[slot, :, start:end, :].copy_(key_states[0])
            layer_v[slot, :, start:end, :].copy_(value_states[0])
            keys = layer_k[slot : slot + 1, :, :end, :]
            values = layer_v[slot : slot + 1, :, :end, :]
        else:
            if self.contiguous_slice is not None and self.q_len == 1:
                s0, s1 = self.contiguous_slice
                idx = self.write_positions[:, None, :, None].expand(
                    b, self.num_kv_heads, 1, self.head_dim
                )
                layer_k[s0:s1].scatter_(2, idx, key_states)
                layer_v[s0:s1].scatter_(2, idx, value_states)
                keys = layer_k[s0:s1, :, : self.max_kv_len, :]
                values = layer_v[s0:s1, :, : self.max_kv_len, :]
            else:
                k_view = layer_k.permute(0, 2, 1, 3)
                v_view = layer_v.permute(0, 2, 1, 3)
                k_view[self.slot_tensor[:, None], self.write_positions] = key_states.transpose(1, 2)
                v_view[self.slot_tensor[:, None], self.write_positions] = value_states.transpose(1, 2)
                keys = layer_k[:, :, : self.max_kv_len, :].index_select(0, self.slot_tensor)
                values = layer_v[:, :, : self.max_kv_len, :].index_select(0, self.slot_tensor)

        self.updated_layers += 1
        return keys, values
    
    def end_forward(self):
        assert self.in_forward

        assert self.updated_layers == self.num_layers, (
            f"Expected {self.num_layers} layer updates, "
            f"got {self.updated_layers}"
        )

        for slot, length in zip(self.slot_ids, self.new_lengths):
            self.seq_lens[slot] = length

        self.in_forward = False

    def abort_forward(self):
        self.in_forward = False
        self.updated_layers = 0

    def reset(self, zero_buffers=False):
        assert not self.in_forward
        self.seq_lens = [0] * self.max_active
        self.free_slots = set(range(self.max_active))
        self.owned_slots.clear()
        self.updated_layers = 0
        self.slot_ids = None
        self.slot_tensor = None
        self.contiguous_slice = None
        self.old_lengths = None
        self.new_lengths = None
        self.write_positions = None
        self.max_kv_len = 0
        self.q_len = 0
        if zero_buffers:
            self.k_cache.zero_()
            self.v_cache.zero_()

class SlotCacheAdapter(Cache):

    def __init__(self, manager):
        super().__init__(layers=[])
        self.manager = manager

    def update(
        self,
        key_states,
        value_states,
        layer_idx,
        *args,
        **kwargs
    ):

        return self.manager.update(
            key_states,
            value_states,
            layer_idx
        )

    def get_seq_length(self, layer_idx=0):

        if self.manager.old_lengths is None:
            return 0

        if not self.manager.in_forward:
            return 0

        return max(self.manager.old_lengths)

    def get_max_cache_shape(self, layer_idx=0):

        return self.manager.max_seq_len