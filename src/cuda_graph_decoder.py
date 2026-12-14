import torch
from transformers.cache_utils import Cache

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
        return self.manager.max_seq_len - 1

    def get_max_cache_shape(self, layer_idx=0):
        return self.manager.max_seq_len

class CUDAGraphDecoder:
    def __init__(self, model, cache_manager):
        self.model = model
        self.cache = cache_manager
        self.device = cache_manager.device
        self.B = cache_manager.max_active
        self.S = cache_manager.max_seq_len
        self.dummy_pos = self.S - 1  # index 839: safe scratch position

        self.static_input_ids = torch.zeros((self.B, 1), dtype=torch.long, device=self.device)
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
        next_toks = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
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
    def decode_batch(self, requests):
        pos_list = [self.dummy_pos] * self.B
        tok_list = [0] * self.B
        active_slots = []

        for req in requests:
            slot = req.kv_slot_id
            active_slots.append(slot)
            pos_list[slot] = self.cache.seq_lens[slot]
            tok_list[slot] = int(req.last_token.item())

        self.static_input_ids[:, 0].copy_(torch.tensor(tok_list, dtype=torch.long))
        self.static_pos_ids[:, 0].copy_(torch.tensor(pos_list, dtype=torch.long))
        self.static_scatter_idx.copy_(
            self.static_pos_ids[:, None, :, None].expand_as(self.static_scatter_idx)
        )
        k_pos = self.cache.positions[None, None, None, :]  # [1, 1, 1, S]
        q_pos = self.static_pos_ids[:, None, :, None]      # [B, 1, 1, 1]
        torch.le(k_pos, q_pos, out=self.static_mask)

        self.graph.replay()

        for slot in active_slots:
            self.cache.seq_lens[slot] += 1

        all_tokens = self.static_next_tokens[:, 0].tolist()
        token_ids = []
        for req in requests:
            slot = req.kv_slot_id
            tok = all_tokens[slot]
            req.last_token = self.static_next_tokens[slot : slot + 1]
            token_ids.append(tok)

        return token_ids