"""Independent checks on legality, native LCB, actual move replay and data integrity."""
import ctypes as C
from pathlib import Path
import tempfile
import unittest
import numpy as np
from katatank import child_selection as sel, selfplay_policy as policy
from katatank import test_wave_search as wave
from katatank.native_arena import NativeArena
from katatank.nn_features import ACTION_COUNT
from katatank.search_data import read,save,validate
from katatank.simultaneous_search import collect_search_game
from katatank.training_window import GameSource,verify_game

class Sharp:
    fingerprint="c"*64
    def verify(self):pass
    def __call__(self,a):
        p=np.zeros((a.n,ACTION_COUNT))
        for i in range(a.n):
            if a.match.S.tanks[i].alive:
                legal=np.flatnonzero(wave.encode(a,i)[2])
                p[i,legal]=.001/(len(legal)-1)
                p[i,legal[0]]=.999
        return [wave.Direct(.5,.5,0,0,0,0,0,0) for _ in range(a.n)],p

def scouts():
    raw=dict(width=1728,height=1152,walls=[],nodes=[],outline=[
        dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
    return NativeArena(raw,[dict(x=300+i*150,y=300,angle=0) for i in range(2)],["scout"]*2,seed=123)

class SelfplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):wave.WaveTests.setUpClass()
    @classmethod
    def tearDownClass(cls):wave.WaveTests.tearDownClass()

    def test_noise_and_temperature(self):
        p=np.zeros(ACTION_COUNT);p[0]=1
        legal=np.arange(ACTION_COUNT)<7
        x=policy.noisy_policy(p,legal,100,60,0)
        self.assertEqual(p[0],1)
        self.assertFalse(x[~legal].any())
        self.assertTrue(.749999<x[0]<1)
        np.testing.assert_array_equal(x,policy.noisy_policy(p,legal,100,60,0))
        self.assertFalse(np.array_equal(x,policy.noisy_policy(p,legal,100,60,1)))
        for bad in (np.roll(p,7),p*np.nan,p*-1):
            with self.assertRaises(ValueError):policy.noisy_policy(bad,legal,100,60,0)
        p[1]=.5
        for tick,t in ((0,.75),(76,.45),(152,.30)):
            k,w=policy.choose(p,123,tick,0)
            self.assertIn(k,(0,1))
            self.assertAlmostEqual(w[1]/w[0],.5**(1/t))
        with self.assertRaises(ValueError):policy.choose(p,123,3,0)
        with self.assertRaises(ValueError):policy.choose(p*0,123,4,0)

    def test_lcb_affects_labels_only(self):
        dll=wave.WaveTests.libs[3]
        params=sel.Params(1,1,0,0,0,2,0)
        arms=(sel.Input*2)()
        for i,(count,u) in enumerate(((80,-.8),(20,.8))):
            arms[i]=sel.Input(visits=count,edgeVisits=count,weight=count,utility=u,scale=10,
                totalWeight=100,parentWeightPerVisit=1,policy=.5,root=1,white=1,existing=1,countEdgeVisit=1)
        values=(C.c_int16*2)();plain=(C.c_int16*2)();moves=(C.c_double*2)()
        moments=(C.c_double*4)(.65,80,.65,20)
        self.assertEqual(dll.kt_policy_pair(C.byref(params),arms,2,values,moments,moves),0)
        self.assertEqual(dll.kt_final_policy(C.byref(params),arms,2,plain),0)
        self.assertEqual(list(moves),[80.,20.])
        self.assertEqual(list(plain),[80,20])
        self.assertEqual(values[0],80)
        self.assertGreater(values[1],80)

    def test_exploration_all_modes(self):
        ev=Sharp()
        for n in (2,4,6):
            a=wave.fixture(n)
            for _ in range(15):a.advance([{}]*n)
            counts=[]
            for seed in (None,51,52,53):
                with wave.GraphTable(wave.WaveTests.g) as t,wave.WaveSearch(t,*wave.WaveTests.libs,ev,b"probe",3) as s:
                    if seed is not None:policy.configure(s,seed)
                    v=s.run(a,32)
                    self.assertTrue((v.sum(axis=1)==32).all())
                    counts.append(np.count_nonzero(v))
            self.assertEqual(counts[0],n)
            self.assertGreater(max(counts[1:]),n)

    def test_replay_and_profile(self):
        a=scouts();a.match.S.maxTick=68
        ev=Sharp()
        with tempfile.TemporaryDirectory() as d,wave.GraphTable(wave.WaveTests.g) as t:
            def make():return wave.WaveSearch(t,*wave.WaveTests.libs,ev,b"replay",2)
            with self.assertRaisesRegex(ValueError,"scout initial"):
                collect_search_game(wave.fixture(2),ev,make,4,8,selfplay=True)
            labels=[]
            data=collect_search_game(a,ev,make,4,8,selfplay=True,root_policy=labels)
            self.assertTrue((data["chosen"][data["prep"]]==0).all())
            path=Path(d)/"game.npz"
            save(path,data,a,ev.fingerprint)
            self.assertEqual(read(path,a,ev.fingerprint)["profile"],policy.PROFILE)
            derived={}
            src=GameSource(path,a,ev,make,True,True)
            verify_game(src,derived)
            np.testing.assert_array_equal(derived["root_policy"],np.stack(labels))
            with self.assertRaises(ValueError):verify_game(GameSource(path,a,ev,make,True),{})
            with self.assertRaises(ValueError):validate(dict(data,profile="other"),a,ev.fingerprint)
            bad=data["move_weights"].copy();bad[0,1]=1
            with self.assertRaises(ValueError):validate(dict(data,move_weights=bad),a,ev.fingerprint)
            bad=data["move_weights"].copy();bad[0]*=2
            np.savez_compressed(path,**dict(data,move_weights=bad))
            with self.assertRaisesRegex(ValueError,"deterministic search mismatch: move_weights"):
                verify_game(src,{})
