"""CPU tests of orchestration using a synthetic executor; not Qwen exactness."""
import unittest
from types import SimpleNamespace
from src.phase_b_and_c import SimplePhaseBEngine, CONFIGS


class FakeCache:
    def __init__(self, n):
        self.n=n
        self.lengths={}
    def allocate(self):
        s=next(i for i in range(self.n) if i not in self.lengths)
        self.lengths[s]=0
        return s
    def get_seq_length(self,s): return self.lengths[s]
    def release(self,s): del self.lengths[s]


class FakeExecutor:
    def __init__(self,n):
        self.cache=FakeCache(n)
        self.calls=[]
    def prefill_chunk(self,r,c=128):
        end=min(r.prefill_offset+c,len(r.prompt_ids))
        self.calls.append(('prefill',r.request_id,end-r.prefill_offset))
        r.prefill_offset=end
        self.cache.lengths[r.kv_slot_id]=end
        return 0 if r.prefill_done else None # EOS-like token, must continue
    def decode_batch(self,rs):
        self.calls.append(('decode',tuple(r.request_id for r in rs)))
        for r in rs: self.cache.lengths[r.kv_slot_id]+=1
        return [r.emitted_count+10 for r in rs]
    def get_stats(self): return {}


def req(rid,p=1,o=2):
    return dict(request_id=rid,arrival_ms=0,prompt_ids=[17]*p,output_tokens=o)


def make(n=2,**kwargs):
    return SimplePhaseBEngine(SimpleNamespace(max_active=n),_executor=FakeExecutor(n),**kwargs)


class Tests(unittest.TestCase):
    def test_fifo_and_non_aligned(self):
        e=make(); out=[]
        emit=lambda r,t:out.append((r,t))
        e.step([req('a',129),req('b')],emit)
        self.assertEqual(out,[])
        e.step([],emit)
        self.assertEqual(out,[('a',0)])
        e.step([],emit)
        self.assertEqual(out,[('a',0),('a',11),('b',0)])
        e.step([],emit)
        self.assertEqual(out[-1],('b',11))
        self.assertFalse(e.has_work)
    def test_immediate(self):
        e=make(1,immediate=True);out=[]
        emit=lambda r,t:out.append((r,t))
        e.step([req('a'),req('b')],emit)
        e.step([],emit)
        self.assertEqual(out,[('a',0),('a',11),('b',0)])
        self.assertEqual(e.readmissions,1)
    def test_delayed(self):
        e=make(1);out=[]
        emit=lambda r,t:out.append((r,t))
        e.step([req('a'),req('b')],emit)
        e.step([],emit)
        self.assertEqual(out,[('a',0),('a',11)])
        e.step([],emit)
        self.assertEqual(out[-1],('b',0))
    def test_admission_fairness(self):
        e=make(1,slot_aware=True)
        e.enqueue([req('old',768,64),req('s1',1,1),req('s2',1,1),req('s3',1,1)])
        seen=[]
        for _ in range(3):
            e.admit(); r=next(iter(e.active.values()));seen.append(r.request_id)
            e.cache.release(r.kv_slot_id);e.active.clear()
        self.assertEqual(seen,['s1','s2','old'])
        self.assertEqual(e.protected_admissions,1)
    def test_one_token_and_fresh_state(self):
        e=make(1,immediate=True);out=[]
        e.step([req('a',1,1),req('b',1,1)],lambda r,t:out.append((r,t)))
        self.assertEqual(out,[('a',0)])
        e.step([],lambda r,t:out.append((r,t)))
        self.assertEqual(out,[('a',0),('b',0)])
        self.assertFalse(e.has_work)
        self.assertEqual(e.cache.lengths,{})
        fresh=make(1)
        self.assertFalse(fresh.has_work)
    def test_no_slot_overflow_and_per_step_budget(self):
        e=make(8,immediate=True,slot_aware=True);total={}
        arrivals=[req(str(i),1+i*17,1+i%5) for i in range(24)]
        for step in range(200):
            seen=set()
            def emit(r,t):
                self.assertNotIn(r,seen);seen.add(r);total[r]=total.get(r,0)+1
            e.step(arrivals if step==0 else [],emit)
            self.assertLessEqual(len(e.active),8)
            self.assertEqual(len(e.cache.lengths),len(e.active))
            if not e.has_work: break
        self.assertFalse(e.has_work)
        self.assertEqual(total,{r['request_id']:r['output_tokens'] for r in arrivals})
    def test_bplus_configs_exist_and_run_on_fake_executor(self):
        for name in ("bplus-fast", "bplus-graph"):
            self.assertIn(name, CONFIGS)
            self.assertEqual(CONFIGS[name]["active_chunk"], 256)
            self.assertEqual(CONFIGS[name]["idle_chunk"], 512)
            self.assertTrue(CONFIGS[name]["prestage_prompts"])
            self.assertTrue(CONFIGS[name]["contiguous_fast_path"])

        self.assertFalse(CONFIGS["bplus-fast"]["use_cuda_graph"])
        self.assertTrue(CONFIGS["bplus-graph"]["use_cuda_graph"])

        e = make(2, **CONFIGS["bplus-fast"])
        out = []
        e.step([req("a", 300, 2), req("b", 100, 1)], lambda r, t: out.append((r, t)))
        while e.has_work:
            e.step([], lambda r, t: out.append((r, t)))
        self.assertEqual(len(out), 3)

if __name__=='__main__': unittest.main()
