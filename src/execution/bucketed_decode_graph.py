"""F.9 Q1 attention extent buckets. Physical B, scatter and dummy slot unchanged."""
import torch
from transformers.cache_utils import Cache
from src.cuda_graph_decoder import CUDAGraphDecoder
from src.execution.f9_policy import BUCKETS,q1_key

class BucketSlotCache(Cache):
    def __init__(self,cache,scatter,extent):
        super().__init__(layers=[])
        self.cache,self.scatter,self.extent=cache,scatter,extent
    def get_seq_length(self,layer_idx=0): return self.cache.max_seq_len-1
    def get_max_cache_shape(self,layer_idx=0): return self.cache.max_seq_len
    def update(self,key_states,value_states,layer_idx,*args,**kwargs):
        k,v=self.cache.k_cache[layer_idx],self.cache.v_cache[layer_idx]
        k.scatter_(2,self.scatter,key_states); v.scatter_(2,self.scatter,value_states)
        return k[:,:,:self.extent,:],v[:,:,:self.extent,:]

class BucketDecoder(CUDAGraphDecoder):
    """Keep the reference's physical 8-row GEMMs and 839 dummy write."""
    def __init__(self,model,cache,extent,shared):
        if extent not in BUCKETS[:-1] or cache.max_seq_len!=840 or cache.max_active!=8:
            raise ValueError('Invalid Q1 extent/physical cache')
        self.model,self.cache,self.device=model,cache,cache.device
        self.B,self.S=cache.max_active,extent
        self.dummy_pos=cache.max_seq_len-1
        self.static_input_ids=torch.zeros((self.B,1),dtype=torch.long,device=self.device)
        self.dummy_token=torch.zeros((1,1),dtype=torch.long,device=self.device)
        self.static_pos_ids=torch.full((self.B,1),self.dummy_pos,dtype=torch.long,device=self.device)
        self.static_scatter_idx=torch.full((self.B,cache.num_kv_heads,1,cache.head_dim),self.dummy_pos,dtype=torch.long,device=self.device)
        self.static_mask=torch.ones((self.B,1,1,extent),dtype=torch.bool,device=self.device)
        self.static_next_tokens=torch.zeros((self.B,1),dtype=torch.long,device=self.device)
        self.adapter=BucketSlotCache(cache,self.static_scatter_idx,extent)
        self.static_logits=None; self.graph=None
        self.replay_stream=shared.replay_stream
        shared.capture(self,self._run_step)
    @torch.inference_mode()
    def _run_step(self):
        out=self.model(input_ids=self.static_input_ids,position_ids=self.static_pos_ids,
            attention_mask={'full_attention':self.static_mask},past_key_values=self.adapter,use_cache=True,return_dict=True)
        self.static_next_tokens.copy_(out.logits[:,-1,:].argmax(dim=-1,keepdim=True))
    @torch.inference_mode()
    def decode_batch(self,requests,*,return_margins=False):
        if return_margins: raise ValueError('Stage A must use the original Q1 graph')
        if not requests: return []
        if self.graph is None or self.cache.in_forward or torch.cuda.current_stream(self.device)!=self.replay_stream:
            raise RuntimeError('Invalid bucket graph state')
        pos=[self.dummy_pos]*self.B; tokens=[self.dummy_token]*self.B; slots=[]
        for r in requests:
            s=r.kv_slot_id; old=self.cache.get_seq_length(s)
            if (not r.prefill_done or r.is_finished or r.last_token is None or
                old!=len(r.prompt_ids)+r.emitted_count-1 or old>=self.S):
                raise RuntimeError('Q1 request outside captured extent')
            slots.append(s); pos[s]=old; tokens[s]=r.last_token
        if len(set(slots))!=len(slots): raise ValueError('Duplicate Q1 slot')
        torch.cat(tokens,dim=0,out=self.static_input_ids)
        self.static_pos_ids[:,0].copy_(torch.tensor(pos,dtype=torch.long))
        self.static_scatter_idx.copy_(self.static_pos_ids[:,None,:,None].expand_as(self.static_scatter_idx))
        torch.le(self.cache.positions[:self.S][None,None,None,:],self.static_pos_ids[:,None,:,None],out=self.static_mask)
        self.graph.replay()
        next_tokens=self.static_next_tokens.clone()
        ids=next_tokens[:,0].tolist()
        for r,s in zip(requests,slots,strict=True):
            self.cache.seq_lens[s]+=1; r.last_token=next_tokens[s:s+1]
        return [ids[s] for s in slots]

class BucketRouter:
    def __init__(self,reference,buckets):
        self.reference,self.buckets=reference,buckets
    def decode_batch(self,requests,*,return_margins=False):
        if not requests or return_margins:
            return self.reference.decode_batch(requests,return_margins=return_margins)
        key=q1_key([self.reference.cache.get_seq_length(r.kv_slot_id) for r in requests])
        return self.buckets.get(key,self.reference).decode_batch(requests)
