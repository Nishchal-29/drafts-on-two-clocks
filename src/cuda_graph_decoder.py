import torch
from transformers.cache_utils import Cache
from src.speculative.numerics import top_two_margin

class GraphSlotCacheAdapter(Cache):
    def __init__(self, manager, write_pos_expanded):
        super().__init__(layers=[])
        self.manager = manager
        self.write_pos_expanded = write_pos_expanded

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer_k = self.manager.k_cache[layer_idx]
        layer_v = self.manager.v_cache[layer_idx]
        layer_k.scatter_(2, self.write_pos_expanded, key_states)
        layer_v.scatter_(2, self.write_pos_expanded, value_states)
        return layer_k, layer_v

    def get_seq_length(self, layer_idx=0):
        return self.manager.max_seq_len - self.write_pos_expanded.shape[2]

    def get_max_cache_shape(self, layer_idx=0):
        return self.manager.max_seq_len

class CUDAGraphDecoder:
    def __init__(self, model, cache_manager):
        self.model = model
        self.cache = cache_manager
        self.device = cache_manager.device
        self.B = cache_manager.max_active
        self.S = cache_manager.max_seq_len
        self.dummy_pos = self.S - 1  
        self.static_input_ids = torch.zeros((self.B, 1), dtype=torch.long, device=self.device)
        self.dummy_token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_pos_ids = torch.full((self.B, 1), self.dummy_pos, dtype=torch.long, device=self.device)
        self.static_scatter_idx = torch.full(
            (self.B, cache_manager.num_kv_heads, 1, cache_manager.head_dim),
            self.dummy_pos,
            dtype=torch.long,
            device=self.device,
        )
        self.static_mask = torch.zeros((self.B, 1, 1, self.S), dtype=torch.bool, device=self.device)
        self.static_mask[:, :, :, 0] = True  # prevent all-False softmax NaN

        self.static_next_tokens = torch.zeros((self.B, 1), dtype=torch.long, device=self.device)
        self.static_logits = None

        self.adapter = GraphSlotCacheAdapter(cache_manager, self.static_scatter_idx)
        self.graph = None
        self._capture()

    @torch.inference_mode()
    def _run_step(self):
        outputs = self.model(
            input_ids=self.static_input_ids,
            position_ids=self.static_pos_ids,
            attention_mask={"full_attention": self.static_mask},
            past_key_values=self.adapter,
            use_cache=True,
            return_dict=True,
        )
        # Keep the captured output alive for optional Phase D confidence checks.
        # The graph's original argmax and Q=1 kernel path remain unchanged.
        self.static_logits = outputs.logits[:, -1, :]
        next_toks = self.static_logits.argmax(dim=-1, keepdim=True)
        self.static_next_tokens.copy_(next_toks)

    def _capture(self):
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_step()
        torch.cuda.current_stream(device=self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._run_step()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def decode_batch(self, requests, *, return_margins=False):
        if not requests:
            return ([], []) if return_margins else []

        assert not self.cache.in_forward
        pos_list = [self.dummy_pos] * self.B
        token_rows = [self.dummy_token] * self.B

        active_slots = []
        for req in requests:
            slot = req.kv_slot_id
            position = self.cache.seq_lens[slot]

            assert slot in self.cache.owned_slots
            assert req.prefill_done
            assert not req.is_finished
            assert req.last_token is not None
            assert position < self.dummy_pos

            expected_length = (len(req.prompt_ids) + req.emitted_count - 1)
            assert position == expected_length
            active_slots.append(slot)
            pos_list[slot] = position
            token_rows[slot] = req.last_token

        assert len(active_slots) == len(set(active_slots))

        torch.cat(token_rows, dim=0, out=self.static_input_ids)
        self.static_pos_ids[:, 0].copy_(torch.tensor(pos_list, dtype=torch.long))
    
        self.static_scatter_idx.copy_(
            self.static_pos_ids[:, None, :, None]
            .expand_as(self.static_scatter_idx)
        )

        k_pos = self.cache.positions[None, None, None, :]
        q_pos = self.static_pos_ids[:, None, :, None]
        torch.le(k_pos, q_pos, out=self.static_mask)
        
        self.graph.replay()
        next_tokens = self.static_next_tokens.clone()
        margins = top_two_margin(self.static_logits).tolist() if return_margins else None
        all_tokens = next_tokens[:, 0].tolist()
        
        for slot in active_slots:
            self.cache.seq_lens[slot] += 1

        token_ids = []
        for req in requests:
            slot = req.kv_slot_id
            req.last_token = next_tokens[slot:slot + 1]
            token_ids.append(all_tokens[slot])

        return (token_ids, [margins[s] for s in active_slots]) if return_margins else token_ids
    
    def reset_buffers(self):
        """Clear static graph scratch buffers between replays."""
        self.static_input_ids.zero_()
        self.static_pos_ids.fill_(self.dummy_pos)
        self.static_scatter_idx.fill_(self.dummy_pos)
        self.static_mask.zero_()
        self.static_mask[:, :, :, 0] = True
        self.static_next_tokens.zero_()

    def close(self):
        """Explicitly release CUDA Graph memory pool if tearing down."""
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
        self.static_logits = None
            
class CUDAGraphVerifier(CUDAGraphDecoder):
    """Fixed-slot B=8, Q=5 verification sharing the decoder's KV storage."""
    Q = 5

    def __init__(self, model, cache_manager):
        self.model, self.cache = model, cache_manager
        self.device = cache_manager.device
        self.B, self.S = cache_manager.max_active, cache_manager.max_seq_len
        assert self.B == 8 and self.S >= 848
        self.dummy_start = self.S - self.Q
        self.static_input_ids = torch.zeros((self.B, self.Q), dtype=torch.long, device=self.device)
        self.static_pos_ids = torch.arange(self.dummy_start, self.S, device=self.device).repeat(self.B, 1)
        self.static_scatter_idx = self.static_pos_ids[:, None, :, None].expand(
            self.B, cache_manager.num_kv_heads, self.Q, cache_manager.head_dim).clone()
        self.static_mask = torch.zeros((self.B, 1, self.Q, self.S), dtype=torch.bool, device=self.device)
        self.static_mask[..., 0] = True
        self.static_next_tokens = torch.zeros_like(self.static_input_ids)
        self.static_margins = torch.zeros((self.B, self.Q), dtype=torch.float32, device=self.device)
        self.static_logits = None
        self.adapter = GraphSlotCacheAdapter(cache_manager, self.static_scatter_idx)
        self.graph = None
        self._capture()

    @torch.inference_mode()
    def _run_step(self):
        output = self.model(
            input_ids=self.static_input_ids, position_ids=self.static_pos_ids,
            attention_mask={"full_attention": self.static_mask},
            past_key_values=self.adapter, use_cache=True, return_dict=True,
        )
        # Separate argmax preserves the lowest-ID tie behavior of the oracle.
        # Only two tiny outputs survive capture; no full-logit host transfer.
        self.static_next_tokens.copy_(output.logits.argmax(dim=-1))
        self.static_margins.copy_(top_two_margin(output.logits))

    @torch.inference_mode()
    def verify(self, rows, slots, *, return_margins=True):
        assert rows and len(rows) == len(slots) == len(set(slots))
        assert not self.cache.in_forward
        padded = [[0] * self.Q for _ in range(self.B)]
        positions = [list(range(self.dummy_start, self.S)) for _ in range(self.B)]
        old_lengths = [self.cache.get_seq_length(slot) for slot in slots]
        for slot, old, row in zip(slots, old_lengths, rows, strict=True):
            assert slot in self.cache.owned_slots
            assert 2 <= len(row) <= self.Q and old + self.Q <= self.dummy_start
            padded[slot] = list(row) + [0] * (self.Q - len(row))
            positions[slot] = list(range(old, old + self.Q))
        self.static_input_ids.copy_(torch.tensor(padded, dtype=torch.long))
        self.static_pos_ids.copy_(torch.tensor(positions, dtype=torch.long))
        self.static_scatter_idx.copy_(self.static_pos_ids[:, None, :, None].expand_as(self.static_scatter_idx))
        torch.le(self.cache.positions[None, None, None, :],
                 self.static_pos_ids[:, None, :, None], out=self.static_mask)
        self.graph.replay()
        # Clone tiny predictions: request.last_token may outlive this replay.
        # Gather in request order, including non-contiguous slots.
        index = torch.tensor(slots, dtype=torch.long, device=self.device)
        predictions = self.static_next_tokens.index_select(0, index)
        margins = self.static_margins.index_select(0, index).tolist() if return_margins else None
        target_ids = predictions.tolist()
        for slot, old in zip(slots, old_lengths, strict=True):
            self.cache.seq_lens[slot] = old + self.Q
        return predictions, target_ids, margins

    def reset_buffers(self):
        self.static_input_ids.zero_()
        self.static_pos_ids.copy_(torch.arange(self.dummy_start, self.S, device=self.device))
        self.static_scatter_idx.copy_(self.static_pos_ids[:, None, :, None].expand_as(self.static_scatter_idx))
        self.static_mask.zero_()
        self.static_mask[..., 0] = True
        self.static_next_tokens.zero_()
        self.static_margins.zero_()


_SHARED_GRAPH_RUNTIMES = {}


def get_shared_graph_runtime(model, max_active=8, max_seq_len=840, dtype=torch.float16, device="cuda", contiguous_fast_path=True, *, use_verify_graph=False):
    from src.kv_cache import StaticKVCacheManager

    key = (id(model), max_active, max_seq_len, dtype, str(device))
    runtime = _SHARED_GRAPH_RUNTIMES.get(key)

    if runtime is None:
        cache_mgr = StaticKVCacheManager(
            config=model.config,
            max_active=max_active,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
            contiguous_fast_path=contiguous_fast_path,
        )
        graph_decoder = CUDAGraphDecoder(model, cache_mgr)
        runtime = (cache_mgr, graph_decoder, None)
        _SHARED_GRAPH_RUNTIMES[key] = runtime

    cache_mgr, graph_decoder, verifier = runtime
    if use_verify_graph and verifier is None:
        verifier = CUDAGraphVerifier(model, cache_mgr)
        _SHARED_GRAPH_RUNTIMES[key] = (cache_mgr, graph_decoder, verifier)
    cache_mgr.contiguous_fast_path = contiguous_fast_path
    cache_mgr.reset(zero_buffers=True)
    graph_decoder.reset_buffers()
    if verifier is not None:
        verifier.reset_buffers()
    return (cache_mgr, graph_decoder, verifier) if use_verify_graph else (cache_mgr, graph_decoder)


def clear_shared_graph_runtimes(model):
    """Benchmark lifecycle only: call with no live engines using the graphs."""
    for key in list(_SHARED_GRAPH_RUNTIMES):
        if key[0] == id(model):
            _, decoder, verifier = _SHARED_GRAPH_RUNTIMES.pop(key)
            decoder.close()
            if verifier is not None:
                verifier.close()
