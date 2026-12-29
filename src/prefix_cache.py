import torch

class InReplayPrefixCache:
    def __init__(
        self,
        num_layers,
        num_kv_heads,
        head_dim,
        block_size=16,
        max_blocks=1536,
        dtype=torch.float16,
        device="cuda",
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.device = torch.device(device)

        # Contiguous GPU block pool: [max_blocks, layers, heads, block_size, dim]
        pool_shape = (max_blocks, num_layers, num_kv_heads, block_size, head_dim)
        self.k_pool = torch.empty(pool_shape, dtype=dtype, device=device)
        self.v_pool = torch.empty(pool_shape, dtype=dtype, device=device)

        self.num_blocks = 0
        # Trie map: (parent_block_id, tuple_of_16_token_ids) -> block_id
        # Root parent_block_id is -1.
        self.children = {}

        # Telemetry for report.pdf
        self.lookup_calls = 0
        self.hit_requests = 0
        self.hit_tokens = 0
        self.inserted_blocks = 0

    def match(self, prompt_ids):
        """Return (matched_block_ids, matched_token_count), leaving >=1 token uncached."""
        self.lookup_calls += 1
        max_reusable = len(prompt_ids) - 1
        num_full = max_reusable // self.block_size
        if num_full <= 0:
            return [], 0

        parent = -1
        matched = []
        bs = self.block_size
        for b in range(num_full):
            key = (parent, tuple(prompt_ids[b * bs : (b + 1) * bs]))
            block_id = self.children.get(key)
            if block_id is None:
                break
            matched.append(block_id)
            parent = block_id

        matched_tokens = len(matched) * bs
        if matched_tokens > 0:
            self.hit_requests += 1
            self.hit_tokens += matched_tokens
        return matched, matched_tokens

    @torch.inference_mode()
    def restore_to_slot(self, cache_manager, slot, block_ids):
        """Copy matched prefix blocks into a request's static KV slot."""
        if not block_ids:
            return
        bs = self.block_size
        n = len(block_ids)
        idx = torch.tensor(block_ids, dtype=torch.long, device=self.device)

        # Gather [n, layers, heads, bs, dim] -> [layers, heads, n*bs, dim]
        k_blocks = (
            self.k_pool.index_select(0, idx)
            .permute(1, 2, 0, 3, 4)
            .reshape(self.num_layers, self.num_kv_heads, n * bs, self.head_dim)
        )
        v_blocks = (
            self.v_pool.index_select(0, idx)
            .permute(1, 2, 0, 3, 4)
            .reshape(self.num_layers, self.num_kv_heads, n * bs, self.head_dim)
        )

        cache_manager.k_cache[:, slot, :, : n * bs, :].copy_(k_blocks)
        cache_manager.v_cache[:, slot, :, : n * bs, :].copy_(v_blocks)
        cache_manager.seq_lens[slot] = n * bs

    @torch.inference_mode()
    def insert_from_slot(self, cache_manager, slot, prompt_ids, cached_end):
        """Store all newly completed full blocks in [0, cached_end) into the trie."""
        bs = self.block_size
        num_full = cached_end // bs
        if num_full <= 0:
            return

        parent = -1
        for b in range(num_full):
            start = b * bs
            end = start + bs
            key = (parent, tuple(prompt_ids[start:end]))
            block_id = self.children.get(key)
            if block_id is None:
                if self.num_blocks >= self.max_blocks:
                    break
                block_id = self.num_blocks
                self.num_blocks += 1
                self.k_pool[block_id].copy_(
                    cache_manager.k_cache[:, slot, :, start:end, :]
                )
                self.v_pool[block_id].copy_(
                    cache_manager.v_cache[:, slot, :, start:end, :]
                )
                self.children[key] = block_id
                self.inserted_blocks += 1
            parent = block_id

    def get_stats(self):
        return {
            "prefix_lookup_calls": self.lookup_calls,
            "prefix_hit_requests": self.hit_requests,
            "prefix_hit_tokens": self.hit_tokens,
            "prefix_stored_blocks": self.num_blocks,
            "prefix_pool_mib": (
                (self.k_pool.numel() + self.v_pool.numel())
                * self.k_pool.element_size()
                / 2**20
            ),
        }