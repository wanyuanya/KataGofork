import tempfile,threading,unittest
import numpy as np
from katatank.async_search import AsyncSearch
from katatank.graph_bridge import GraphTable,build_graph
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute,Direct
from katatank.edge_bridge import build_edge
from katatank.nn_features import ACTION_COUNT,ACTIONS,encode
from katatank.test_native_arena import fixture

def priors(a):
    p=np.zeros((a.n,ACTION_COUNT))
    for i in range(a.n):
        slots=np.flatnonzero(encode(a,i)[2])[:2]
        if len(slots):p[i,slots]=1/len(slots)
    return [Direct(.5,.5,0,0,0,0,0,0) for _ in range(a.n)],p

class AsyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();d=cls.tmp.name
        cls.g=build_graph(d);cls.edge=build_edge(d)
        cls.libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_parallel_overlap(self):
        for failing in (False,True):
            barrier=threading.Barrier(2);threads=set()
            def ev(x):
                if x.tick==4:
                    threads.add(threading.get_ident())
                    barrier.wait(timeout=10)
                    if failing:raise RuntimeError("injected")
                return priors(x)
            with GraphTable(self.g) as t,AsyncSearch(t,*self.libs,ev,b"overlap",2,workers=2,edge=self.edge) as s:
                a=fixture(2)
                if failing:
                    with self.assertRaisesRegex(RuntimeError,"injected"):s.run(a,2)
                    with self.assertRaises(ValueError):s.run(a,2)
                else:np.testing.assert_equal(s.run(a,2).sum(1),[2,2])
                self.assertEqual(len(threads),2)
                self.assertFalse(s.inflight)

    def test_retained_graph(self):
        for n in (2,4,6):
            a=fixture(n)
            with GraphTable(self.g) as t,AsyncSearch(t,*self.libs,priors,b"graph",4,workers=3,edge=self.edge) as s:
                counts=s.run(a,48)
                np.testing.assert_array_equal(counts.sum(1),[48]*n)
                joint=max(s.root_joint_visits,key=s.root_joint_visits.get)
                child=s.root.children[joint]
                expected={k:v for k,v in s.joint[id(child)].items()}
                with self.assertRaises(ValueError):s.advance_root(joint,a)
                a.advance([dict(ACTIONS[i]) for i in joint])
                self.assertEqual(a.native_state_bytes(),child.arena.native_state_bytes())
                visits=s.advance_root(joint,a)
                self.assertGreater(visits,0)
                self.assertEqual(s.root_joint_visits,expected)
                self.assertIs(s.root,child)
                self.assertEqual(s.root.depth,0)
                np.testing.assert_array_equal(s.run(a,11).sum(1),[visits+11]*n)
                self.assertFalse(s.inflight)
                self.assertGreater(s.caught,0)
                print("RETAINED_ROOT",n,visits,s.caught,flush=True)

if __name__=="__main__":unittest.main(verbosity=2)
