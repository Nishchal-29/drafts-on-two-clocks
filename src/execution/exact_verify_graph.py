"""F.9 exact eager-shaped verification: no additional padding or slot remap."""
from time import perf_counter
import torch
from transformers.cache_utils import Cache
from src.speculative.numerics import top_two_margin
from src.execution.f9_policy import verify_key

class ExactVerifyCache(Cache):
    def __init__(self,cache,slots,positions,key):
        super().__init__(layers=[])
        self.cache,self.slots,self.positions,self.key=cache,slots,positions,key
    def get_seq_length(self,layer_idx=0): return self.key[2]-self.key[1]
    def get_max_cache_shape(self,layer_idx=0): return self.cache.max_seq_len
    def update(self,key_states,value_states,layer_idx,*args,**kwargs):
        b,q,end,layout=self.key
        k,v=self.cache.k_cache[layer_idx],self.cache.v_cache[layer_idx]
        if b==1:
            slot=int(layout.split('-')[1]); old=end-q
            k[slot,:,old:end,:].copy_(key_states[0]); v[slot,:,old:end,:].copy_(value_states[0])
            return k[slot:slot+1,:,:end,:],v[slot:slot+1,:,:end,:]
        k.permute(0,2,1,3)[self.slots[:,None],self.positions]=key_states.transpose(1,2)
        v.permute(0,2,1,3)[self.slots[:,None],self.positions]=value_states.transpose(1,2)
        return k[:,:,:end,:].index_select(0,self.slots),v[:,:,:end,:].index_select(0,self.slots)

class ExactVerifyGraph:
    def __init__(self,model,cache,key,shared):
        b,q,end,layout=key
        initial_slots=[int(layout.split('-')[1])] if b==1 and layout.startswith('slot-') else list(range(b))
        if tuple(key)!=verify_key(initial_slots,[end-q]*b,q):
            raise ValueError('Invalid exact verification graph key')
        self.model,self.cache,self.key,self.device=model,cache,tuple(key),cache.device
        self.replay_stream=shared.replay_stream
        self.ids=torch.zeros((b,q),dtype=torch.long,device=self.device)
        self.slots=torch.tensor(initial_slots,dtype=torch.long,device=self.device)
        self.positions=torch.arange(end-q,end,dtype=torch.long,device=self.device).expand(b,q).clone()
        self.mask=cache.positions[:end][None,None,None,:]<=self.positions[:,None,:,None]
        self.predictions=torch.empty((b,q),dtype=torch.long,device=self.device)
        # Top-two margin dtype follows the original helper, not an inferred dtype.
        self.margins=torch.empty((b,q),dtype=torch.float32,device=self.device)
        self.adapter=ExactVerifyCache(cache,self.slots,self.positions,self.key)
        self.graph=None
        shared.capture(self,self._run)
    @torch.inference_mode()
    def _run(self):
        out=self.model(input_ids=self.ids,position_ids=self.positions,attention_mask={'full_attention':self.mask},
                       past_key_values=self.adapter,use_cache=True,return_dict=True)
        self.predictions.copy_(out.logits.argmax(dim=-1))
        self.margins.copy_(top_two_margin(out.logits))
    @torch.inference_mode()
    def replay(self,rows,slots,*,guarded):
        lengths=[self.cache.get_seq_length(s) for s in slots]; b,q,end,_=self.key
        if (self.graph is None or self.cache.in_forward or torch.cuda.current_stream(self.device)!=self.replay_stream
                or verify_key(slots,lengths,len(rows[0]))!=self.key or len(rows)!=b or
                any(len(row)!=q for row in rows) or not guarded):
            raise RuntimeError('Unexpected exact verification replay state')
        # Host construction mirrors the eager shape, with static destination buffers.
        self.ids.copy_(torch.tensor(rows,dtype=torch.long))
        self.slots.copy_(torch.tensor(slots,dtype=torch.long))
        self.positions.copy_(torch.tensor([[old+i for i in range(q)] for old in lengths],dtype=torch.long))
        torch.le(self.cache.positions[:end][None,None,None,:],self.positions[:,None,:,None],out=self.mask)
        self.graph.replay()
        pred=self.predictions.clone(); margins=self.margins.tolist(); target=pred.tolist()
        for slot,old in zip(slots,lengths,strict=True): self.cache.seq_lens[slot]=old+q
        return pred,target,margins,q
    def close(self):
        if self.graph is not None: self.graph.reset(); self.graph=None

class SharedDecodeBank:
    """Offline-only capture; all small outputs owned outside the shared pool."""
    def __init__(self,model,cache,short,q1_keys,verify_keys):
        from src.execution.bucketed_decode_graph import BucketDecoder
        from src.execution.f9_policy import MAX_VERIFY_GRAPHS,BUCKETS
        if (cache.in_forward or cache.owned_slots or any(cache.seq_lens) or model.training or
            short.cache is not cache or short.model is not model or short.closed or
            len(set(q1_keys))!=len(q1_keys) or any(k not in BUCKETS[:-1] for k in q1_keys) or
            len(verify_keys)>MAX_VERIFY_GRAPHS or len(set(map(tuple,verify_keys)))!=len(verify_keys)):
            raise ValueError('Invalid F.9 capture plan')
        self.cache,self.model,self.pool,self.stream=cache,model,short.pool,short.stream
        self.replay_stream=short.replay_stream; self.q1={}; self.verify={}; self.capture_rows=[]
        self.closed=False
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        def mem():
            return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20)
        before=mem(); torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        try:
            for k in q1_keys: self.q1[k]=BucketDecoder(model,cache,k,self)
            for k in map(tuple,verify_keys): self.verify[k]=ExactVerifyGraph(model,cache,k,self)
            cache.reset(zero_buffers=True); torch.cuda.synchronize(); torch.cuda.empty_cache()
            self.memory=dict(before=before,after=mem(),capture_ms=(perf_counter()-start)*1000,
                capture_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                graph_count=len(self.q1)+len(self.verify),shared_pool=True)
        except BaseException:
            self.close(); raise
    def capture(self,obj,call):
        started=perf_counter(); current=torch.cuda.current_stream(self.cache.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            for _ in range(2): call()
        current.wait_stream(self.stream); torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,pool=self.pool,stream=self.stream): call()
        torch.cuda.synchronize(); obj.graph=g
        key=getattr(obj,'key',getattr(obj,'S',None))
        self.capture_rows.append(dict(key=key,capture_ms=(perf_counter()-started)*1000))
        print('F9 GRAPH CAPTURE',key,flush=True)
    def close(self):
        torch.cuda.synchronize()
        for graph in (*self.q1.values(),*self.verify.values()): graph.close()
        self.q1.clear(); self.verify.clear(); self.closed=True
