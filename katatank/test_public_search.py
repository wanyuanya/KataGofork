"""Offline 2/4/6 player tests against the supplied original wrapper."""
import json,unittest
import numpy as np
from katatank.test_native_arena import fixture
from katatank.public_search import ObservationHistory,PublicSearch
from katatank import test_async_search as fixtures
from katatank.contract import legal_actions

class PublicObservationTests(unittest.TestCase):
    def test_public_roundtrip(self):
        for n in (2,4,6):
            for seat in range(n):
                arena=fixture(n)
                history=ObservationHistory()
                for turn in range(22):
                    obs,conf=json.loads(json.dumps(arena.observation(seat)))
                    restored,idx=history.reconstruct(obs,conf)
                    self.assertEqual(idx,seat)
                    self.assertEqual(restored.observation(idx),(obs,conf))
                    for j in range(n):
                        self.assertEqual(arena.match.S.tanks[j].cooldown,restored.match.S.tanks[j].cooldown)
                    moves=[dict(tankType="heavy",fire=True,turn=.3) for _ in range(n)]
                    arena.advance(moves);restored.advance(moves)
                    self.assertEqual(arena.observation(seat),restored.observation(seat))
    def test_invalid(self):
        a=fixture(2)
        for key,val in [("tick",1),("tick",7200),("phase","battle")]:
            o,c=a.observation(0);o[key]=val
            with self.assertRaises(ValueError):ObservationHistory().reconstruct(o,c)
        o,c=a.observation(0);o["self"]["x"]+=1
        with self.assertRaises(ValueError):ObservationHistory().reconstruct(o,c)
        o,c=a.observation(0);c["playerId"]=o["players"][1]["id"]
        with self.assertRaises(ValueError):ObservationHistory().reconstruct(o,c)
    def test_history_and_hidden_mutations(self):
        a=fixture(2)
        for _ in range(15):a.advance([{}]*2)
        a.advance([{"fire":True},{}])
        o,c=a.observation(0)
        self.assertTrue(o["bullets"])
        h=ObservationHistory();b,i=h.reconstruct(o,c)
        self.assertEqual(b.match.S.tanks[0].cooldown,6)
        a.match.S.tanks[0].cooldown=0
        a.match.S.tanks[1].contactAcc=7
        a.match.S.bullets[0].bounces=2
        self.assertEqual((o,c),a.observation(0))
        other,_=ObservationHistory().reconstruct(*a.observation(0))
        self.assertEqual(b.native_state_bytes(),other.native_state_bytes())
        a.advance([{},{}])
        o,c=a.observation(0)
        o["bullets"].clear()
        tracked,_=h.reconstruct(o,c)
        self.assertEqual(tracked.match.S.tanks[0].cooldown,2)
        independent,_=ObservationHistory().reconstruct(o,c)
        self.assertEqual(independent.match.S.tanks[0].cooldown,0)
        fresh=fixture(2)
        initial,_=h.reconstruct(*fresh.observation(0))
        self.assertEqual(initial.match.S.tanks[0].cooldown,0)

class PublicGraphTests(unittest.TestCase):
    def test_decisions(self):
        fixtures.AsyncTests.setUpClass()
        self.addCleanup(fixtures.AsyncTests.tearDownClass)
        for n in (2,4,6):
            a=fixture(n)
            agent=PublicSearch(fixtures.AsyncTests.g,fixtures.AsyncTests.libs,fixtures.priors,b"public",visits=8,depth=3,leaf_batch=1)
            for phase in (0,60,64):
                while a.tick<phase:a.advance([{}]*n)
                o,c=a.observation(n-1)
                decision,counts=agent.search(o,c)
                self.assertIn(decision,legal_actions(o))
                self.assertEqual(counts.sum(),8)
                self.assertTrue(np.all(counts>=0))
                self.assertEqual(a.observation(n-1),(o,c))

class DeadlineTests(unittest.TestCase):
    def test_expired_turn_cannot_decide_next_turn(self):
        from katatank.public_search import TimedSearch
        from threading import Event
        from types import SimpleNamespace
        started,release=Event(),Event()
        def busy(obs,conf):
            started.set()
            if not release.wait(5):raise RuntimeError("worker release")
            return dict(turn=obs["turn"])
        busy.evaluator=SimpleNamespace(fingerprint="abc")
        policy=SimpleNamespace(FINGERPRINT="abc",agent=lambda o,c:dict(move=o["move"]))
        config=dict(decisionTimeoutMs=100)
        with self.assertRaises(ValueError):TimedSearch(busy,policy,100)
        with self.assertRaises(ValueError):TimedSearch(busy,SimpleNamespace(FINGERPRINT="x"),40)
        with TimedSearch(busy,policy,40) as t:
            try:
                self.assertEqual(t(dict(move=1,turn=1),config),dict(move=1))
                self.assertTrue(started.wait(1))
                self.assertEqual(t(dict(move=-1,turn=-1),config),dict(move=-1))
            finally:release.set()
            t.pending.result(timeout=2)
            self.assertEqual(t(dict(move=0,turn=-1),config),dict(turn=-1))
            self.assertEqual((t.searched,t.fallbacks),(1,2))

if __name__=="__main__":unittest.main(verbosity=2)
