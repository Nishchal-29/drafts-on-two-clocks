import torch
from transformers.cache_utils import Cache

class StaticKVCacheManager:

    def __init__(
        self,
        config,
        max_active=8,
        max_seq_len=832,
        dtype=torch.float16,
        device="cuda"
    ):

        self.num_layers = config.num_hidden_layers

        self.num_kv_heads = (
            config.num_key_value_heads
        )

        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size
            // config.num_attention_heads
        )

        self.max_active = max_active
        self.max_seq_len = max_seq_len

        self.device = torch.device(device)
        self.dtype = dtype

        shape = (
            self.num_layers,
            max_active,
            self.num_kv_heads,
            max_seq_len,
            self.head_dim
        )

        # Pre-allocated GPU storage.
        self.k_cache = torch.zeros(
            shape,
            dtype=dtype,
            device=device
        )

        self.v_cache = torch.zeros_like(
            self.k_cache
        )

        # CPU-side metadata.
        self.seq_lens = [0] * max_active

        self.free_slots = set(
            range(max_active)
        )

        self.owned_slots = set()

        # Reusable absolute position tensor.
        self.positions = torch.arange(
            max_seq_len,
            device=device,
            dtype=torch.long
        )

        # Forward transaction state.
        self.in_forward = False

        self.slot_ids = None
        self.slot_tensor = None
        self.old_lengths = None
        self.new_lengths = None

        self.write_positions = None
        self.max_kv_len = 0

        self.q_len = 0

        self.updated_layers = set()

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

        # No physical tensor clearing required.
        # Future reads are restricted by valid lengths.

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

        assert all(
            s in self.owned_slots
            for s in slots
        )

        old_lengths = [
            self.seq_lens[s]
            for s in slots
        ]

        new_lengths = [
            length + q_len
            for length in old_lengths
        ]

        assert max(new_lengths) <= self.max_seq_len

        self.slot_ids = list(slots)

        self.slot_tensor = torch.tensor(
            slots,
            dtype=torch.long,
            device=self.device
        )

        self.old_lengths = old_lengths
        self.new_lengths = new_lengths

        self.q_len = q_len

        self.max_kv_len = max(new_lengths)

        starts = torch.tensor(
            old_lengths,
            dtype=torch.long,
            device=self.device
        )

        # Shape: [B, Q]
        self.write_positions = (
            starts[:, None]
            + self.positions[:q_len][None, :]
        )

        self.updated_layers.clear()
        self.in_forward = True

    def update(self, key_states, value_states, layer_idx):

        assert self.in_forward

        assert layer_idx not in self.updated_layers

        batch_size = len(self.slot_ids)

        expected_shape = (
            batch_size,
            self.num_kv_heads,
            self.q_len,
            self.head_dim
        )

        assert key_states.shape == expected_shape
        assert value_states.shape == expected_shape

        layer_k = self.k_cache[layer_idx]
        layer_v = self.v_cache[layer_idx]

        # Fast path for a single request.
        if batch_size == 1:

            slot = self.slot_ids[0]

            start = self.old_lengths[0]
            end = self.new_lengths[0]

            layer_k[slot, :, start:end, :].copy_(
                key_states[0]
            )

            layer_v[slot, :, start:end, :].copy_(
                value_states[0]
            )

            # Return views, not gathered copies.
            keys = layer_k[
                slot:slot + 1,
                :,
                :end,
                :
            ]

            values = layer_v[
                slot:slot + 1,
                :,
                :end,
                :
            ]

        else:

            # Permute:
            # [slots, heads, seq, dim]
            # ->
            # [slots, seq, heads, dim]
            k_view = layer_k.permute(
                0, 2, 1, 3
            )

            v_view = layer_v.permute(
                0, 2, 1, 3
            )

            # Index pairs:
            # [B, 1] and [B, Q]
            #
            # Each batch row writes into its
            # own physical slot and positions.

            k_view[
                self.slot_tensor[:, None],
                self.write_positions
            ] = key_states.transpose(1, 2)

            v_view[
                self.slot_tensor[:, None],
                self.write_positions
            ] = value_states.transpose(1, 2)

            # Slice sequence length before gathering.
            # Avoid copying all 832 positions.
            keys = layer_k[
                :,
                :,
                :self.max_kv_len,
                :
            ].index_select(
                0,
                self.slot_tensor
            )

            values = layer_v[
                :,
                :,
                :self.max_kv_len,
                :
            ].index_select(
                0,
                self.slot_tensor
            )

        self.updated_layers.add(layer_idx)

        return keys, values

    def end_forward(self):

        assert self.in_forward

        assert len(self.updated_layers) == (
            self.num_layers
        )

        # Advance lengths exactly once.
        for slot, length in zip(
            self.slot_ids,
            self.new_lengths
        ):

            self.seq_lens[slot] = length

        self.in_forward = False

    def abort_forward(self):

        # Previously committed lengths are unchanged.
        # Any partially written suffix is invalid.
        self.in_forward = False

        self.updated_layers.clear()

    def build_attention_mask(self):

        assert self.in_forward

        # Query positions: [B, 1, Q, 1]
        q_positions = self.write_positions[
            :, None, :, None
        ]

        # Key positions: [1, 1, 1, K]
        k_positions = self.positions[
            :self.max_kv_len
        ][None, None, None, :]

        # Boolean mask: [B, 1, Q, K]
        # True means attention is permitted.
        return k_positions <= q_positions

    def reset(self):

        assert not self.in_forward

        self.seq_lens = [
            0
        ] * self.max_active

        self.free_slots = set(
            range(self.max_active)
        )

        self.owned_slots.clear()

        self.updated_layers.clear()


class SlotCacheAdapter(Cache):

    def __init__(self, manager):

        # The underlying cache layers are managed
        # externally by StaticKVCacheManager.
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

        # Compatibility method only.
        # Explicit position_ids are supplied for
        # every actual model forward.
        return max(self.manager.old_lengths)

    def get_max_cache_shape(self, layer_idx=0):

        return self.manager.max_seq_len