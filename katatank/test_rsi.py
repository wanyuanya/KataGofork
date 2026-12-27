"""Synthetic score fixtures. No archive data and no external submissions."""
from pathlib import Path
import json,tempfile,unittest
from katatank import rsi

def trial(tag,wins,*,confirmed=True,trainable=True,errors=False):
    def block(n):
        return dict(schedule="m"+str(n),games=58*n,wins=wins*n,draws=0,timeouts=0,
                    points={str(i):100*n*min(2,max(0,wins-2*i)) for i in range(29)})
    item=dict(tag=tag,policy=tag,trainable=trainable,sets=[block(1)]+([block(6)] if confirmed else []))
    if errors:item["action_errors"]=dict(turn=.7,move=.5,fire=.1)
    return item

class Local:
    def __init__(self):
        self.h=[trial("old",16),trial("stalled",0,errors=True)]
        self.a=[];self.stages=[];self.outcomes=[0,20]
    def history(self):return list(self.h),list(self.a)
    def check(self,s,*args):self.stages.append(s)
    def fit(self,p):
        return dict(tag=str(p["seed"]),policy=str(p["seed"]),validation=dict(turn=.1,move=.3,fire=.8))
    def evaluate(self,t,extra):
        return trial(t["tag"],self.outcomes[len(self.a)],confirmed=extra,trainable=False)
    def commit(self,a,h,p):
        self.h.append(h);self.a.append(a)

class Tests(unittest.TestCase):
    def test_previous_results_drive_next_round_and_resume(self):
        adapter=Local()
        p=rsi.cycle(adapter)
        self.assertEqual(adapter.a[0]["objective"],"turn")
        self.assertEqual(adapter.a[0]["decision"],"REJECT_REGRESSION")
        self.assertEqual(p["reality"]["incumbent"],"old")
        self.assertEqual(p["objective"],"fire")
        self.assertEqual(p,rsi.plan(*adapter.history()))
        q=rsi.cycle(adapter)
        self.assertEqual(adapter.a[1]["objective"],p["objective"])
        self.assertEqual(adapter.a[1]["decision"],"KEEP_FOR_DEVELOPMENT")
        self.assertEqual(q["reality"]["incumbent"],adapter.a[1]["tag"])
        self.assertEqual(q["objective"],"move")
        self.assertEqual(q["release"],"BLOCKED")
        self.assertEqual(adapter.stages.count("CONFIRM"),1)
        adapter.h[0]["sets"][0]["wins"]=15
        with self.assertRaisesRegex(ValueError,"history chain"):rsi.plan(*adapter.history())
    def test_matched_scores_only(self):
        old=trial("old",15);new=trial("new",16)
        self.assertEqual(rsi.compare(old,new),"KEEP_FOR_DEVELOPMENT")
        old["sets"][0]["draws"]=40
        self.assertEqual(rsi.compare(old,new),"REJECT_REGRESSION")
        new["sets"][0]["timeouts"]=1
        self.assertEqual(rsi.compare(old,new),"REJECT_TIMEOUT")
        new["sets"][0]["schedule"]="changed"
        with self.assertRaises(ValueError):rsi.compare(old,new)
    def test_malformed_raw_games(self):
        with tempfile.TemporaryDirectory() as d:
            league=Path(d)/"games";policy=Path(d)/"policy"
            policy.write_bytes(b"fixture")
            hero=rsi.digest(policy.read_bytes())
            games=[dict(mode=2,split="train",map_id=str(i),seed=str(i),seat=seat,opponents=[str(i)],
                        opponent_sha256={str(i):"opp"},hero_sha256=hero,timeout=False,any_timeout=False,
                        rank=1,win=True,points=100) for i in range(29) for seat in (0,1)]
            def score(records):
                league.write_text("".join(json.dumps(r)+"\n" for r in records))
                return rsi.total(rsi.measure("trial",policy,league))
            self.assertEqual(score(games)["series"],29)
            for patch in (dict(seat=1),dict(seed="other"),dict(hero_sha256="other"),dict(rank=2),
                          dict(win=False),dict(points=True),dict(timeout=True),dict(opponent_sha256={"0":"other"})):
                with self.assertRaises(ValueError):score([dict(games[0],**patch)]+games[1:])
            with self.assertRaises(ValueError):score(games[:-1])
    def test_stale_data_or_changed_candidate_cannot_commit(self):
        class Bad(Local):
            def evaluate(self,t,extra):
                self.h[0]["sets"][0]["wins"]=10
                return super().evaluate(t,extra)
        bad=Bad()
        with self.assertRaisesRegex(ValueError,"history changed"):rsi.cycle(bad)
        self.assertFalse(bad.a)
        class Stale(Local):
            def check(self,s,*args):
                if s=="DECISION":raise ValueError("stale evidence")
        stopped=Stale()
        with self.assertRaises(ValueError):rsi.cycle(stopped)
        self.assertFalse(stopped.a)

    def test_a_failed_control_reduces_the_next_update(self):
        class Control(Local):
            def fit(self,p):
                return dict(super().fit(p),controls=[trial("weights",5,confirmed=False,trainable=False),
                                                    trial("controller",6,trainable=False)])
        a=Control()
        p=rsi.cycle(a)
        self.assertEqual(p["learning_rate_scale"],.5)
        self.assertFalse(p["allow_controller"])
        self.assertEqual(len(p["reality"]["controls"]),2)
        a.a[0]["decision"]="KEEP_FOR_DEVELOPMENT"
        with self.assertRaisesRegex(ValueError,"unverified decision"):rsi.plan(*a.history())

    def test_confirmation_must_run_and_search_is_gated(self):
        class Broken(Local):
            def evaluate(self,t,extra):return super().evaluate(t,False)
        a=Broken();a.outcomes=[20]
        with self.assertRaisesRegex(ValueError,"confirmation"):rsi.cycle(a)
        self.assertFalse(a.a)
        # Synthetic perfect coverage selects the search phase without release.
        p=rsi.plan([trial("enough",58)],[])
        self.assertEqual(p["objective"],"SEARCH_EVALUATION")
        self.assertEqual(p["release"],"BLOCKED")
