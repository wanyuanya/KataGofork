"""Local search from a single seat's public JSON and its own observation history.

Rebuild each root from the supplied referee v1 public schema. A hypothesis about
unobserved fields is never a known native successor and cannot enter training
replay. No opponent callbacks, hidden match pointer or opponent action inputs.
"""
import math
import numpy as np
from katatank.native_arena import NativeArena
from katatank.referee_build import load
from katatank.nn_features import ACTIONS,encode_public
from katatank.graph_bridge import GraphTable
from katatank.wave_search import WaveSearch

class ObservationHistory:
    def __init__(self):
        self.previous=None
        self.shots={}
        self.projectiles={}

    def reconstruct(self,obs,conf):
        """One explicit estimate. Unknown contact/kills/ties are not observed."""
        tick=obs["tick"]
        if (type(tick)!=int or not 0<=tick<7200 or tick%4 or conf["maxSeconds"]!=120 or
                obs["phase"]!=("preparation" if tick<60 else "battle")):
            raise ValueError("unsupported decision boundary")
        players=obs["players"]
        ids=[p["id"] for p in players]
        me=obs["self"]
        if len(set(ids))!=len(ids) or me["id"] not in ids or conf["playerId"]!=me["id"]:
            raise ValueError("public seat")
        seat=ids.index(me["id"])
        if not me["alive"] or any(me[k]!=v for k,v in players[seat].items()):
            raise ValueError("inconsistent self")
        encode_public(obs,conf)
        r=load()
        if len(obs["bullets"])>r.MAX_BULLETS:raise ValueError("bullet capacity")
        identity=(conf["matchSeed"],tuple(ids),me["id"])
        adjacent=self.previous==(identity,tick-4)
        shots=dict(self.shots) if adjacent else {}
        projectiles={}
        # Tie priority is private. Use the public seat seed for a stable
        # hypothesis, never try to recover the original match seed.
        a=NativeArena(obs["map"],players,[p["tankType"] for p in players],seed=int(conf["seed"]))
        s=a.match.S
        s.tick=tick
        a.match.pids=ids[:]
        a.match.match_seed=conf["matchSeed"]
        pick=obs["capacityPickup"]
        s.pickupX=pick["x"];s.pickupY=pick["y"]
        s.pickupAvail=int(pick["available"])
        s.pickupClaimedBy=ids.index(pick["claimedBy"]) if pick["claimedBy"] is not None else -1
        for i,p in enumerate(players):
            t=s.tanks[i]
            t.hp=p["hp"];t.alive=int(p["alive"])
            t.outTicks=round(p["outsideSeconds"]*60)
            t.maxBullets=p["maxBullets"]
            a.match.changes_left[i]=p["tankTypeChangesRemaining"]
            if not t.alive:t.elimTick=tick
        s.tanks[seat].contactAcc=me["capacityPickupContactTicks"]
        for i,src in enumerate(obs["bullets"]):
            owner=ids.index(src["ownerId"])
            kind=src["tankType"]
            age=src["age"]
            frames=round(age*60)
            if frames<=0 or frames>tick or not math.isclose(age*60,frames,abs_tol=1e-5):
                raise ValueError("projectile clock")
            birth=tick-frames
            key=(owner,birth)
            if key in projectiles:raise ValueError("duplicate projectile")
            b=s.bullets[i]
            b.active=1;b.id=i;b.owner=owner;b.tankType=r.TYPE_IDX[kind]
            b.r=r.TANK_TYPES[kind]["bulletRadius"]
            # Supplied referee.c bounce_limit_of. A changed velocity between
            # adjacent observations certifies at least one reflection.
            b.bounceLimit={"sniper":3,"assault":4}.get(kind,999999)
            b.age=age
            b.x=src["x"];b.y=src["y"];b.vx=src["vx"];b.vy=src["vy"]
            prior=self.projectiles.get(key) if adjacent else None
            if prior is not None:
                b.bounces=prior[2]+int((b.vx,b.vy)!=prior[:2])
            projectiles[key]=(b.vx,b.vy,b.bounces)
            s.tanks[owner].inFlight+=1
            shots[owner]=max(shots.get(owner,-1),birth)
        s.nextBulletId=len(projectiles)
        for owner,last in shots.items():
            s.tanks[owner].cooldown=max(0,last+10-tick)
        # Validate all supplied public fields by round-trip through the actual
        # C wrapper. Unsupported rules, map or metadata cannot silently drift.
        observed,configuration=a.match._build_obs_conf(seat)
        if a.terminal or observed!=obs or configuration!=conf:
            raise ValueError("incompatible public referee schema")
        self.previous=(identity,tick)
        self.projectiles=projectiles
        self.shots=shots
        return a,seat

class PublicSearch:
    """Real bounded WaveSearch, one history per seat. Never cache a private tree."""
    def __init__(self,graph,libs,evaluator,context,*,visits,depth,leaf_batch):
        if type(visits)!=int or not 1<=visits<=10000:raise ValueError("public visits")
        self.history=ObservationHistory()
        self.graph=graph
        self.libs=libs
        self.evaluator=evaluator
        self.context=context
        self.visits=visits
        self.depth=depth
        self.leaf_batch=leaf_batch

    @classmethod
    def from_checkpoint(cls,checkpoint,build_dir,*,device,visits,depth,leaf_batch):
        """Load the frozen producer and compile the pinned native adapters once."""
        from katatank.checkpoint import load_checkpoint
        from katatank.simultaneous_search import NetworkEvaluator
        from katatank.graph_bridge import build_graph
        from katatank.node_stats_bridge import build_node_stats
        from katatank.puct_bridge import build_puct
        from katatank.fpu_bridge import build_fpu
        from katatank.child_selection import build_selection
        from katatank.recompute_bridge import build_recompute
        t=load_checkpoint(checkpoint,device=device,allow_v17=True)
        m=t.swa_model.module if t.swa_model is not None and int(t.swa_model.n_averaged)>0 else t.model
        ev=NetworkEvaluator(m)
        graph=build_graph(build_dir)
        libs=tuple(build(build_dir) for build in (build_node_stats,build_puct,build_fpu,build_selection,build_recompute))
        return cls(graph,libs,ev,ev.fingerprint.encode(),visits=visits,depth=depth,leaf_batch=leaf_batch)

    def search(self,obs,conf):
        a,seat=self.history.reconstruct(obs,conf)
        with GraphTable(self.graph) as table,WaveSearch(table,*self.libs,self.evaluator,
                self.context,self.depth,leaf_batch=self.leaf_batch) as s:
            counts=s.run(a,self.visits)[seat]
            probs=s.root.priors[seat]
            choices=np.flatnonzero(counts==counts.max())
            best=int(choices[np.argmax(probs[choices])])
            return dict(ACTIONS[best]),counts.copy()
    def __call__(self,obs,conf):
        return self.search(obs,conf)[0]

class TimedSearch:
    """Local latency guard. Search only on the current input, with one worker.

    The fallback is the NumPy policy exported from the same frozen checkpoint.
    Never queue multiple turns. Let each submission finish before touching the
    history again, discard late results and propagate model errors.
    """
    def __init__(self,search,policy,budget_ms):
        import concurrent.futures
        if type(budget_ms) not in (int,float) or not 0<budget_ms<100:
            raise ValueError("invalid decision budget")
        if not policy.FINGERPRINT or policy.FINGERPRINT!=search.evaluator.fingerprint:
            raise ValueError("policy and search must use the same checkpoint")
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.search=search
        self.policy=policy
        self.budget=budget_ms/1000
        self.pending=None
        self.fallbacks=0
        self.searched=0
    def close(self):
        self.pool.shutdown(wait=True)
        if self.pending is not None:self.pending.result()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __call__(self,obs,conf):
        import time,concurrent.futures
        from copy import deepcopy
        deadline=time.perf_counter()+self.budget
        if conf["decisionTimeoutMs"]<=self.budget*1000:
            raise ValueError("budget exceeds public timeout")
        if self.pending is not None and self.pending.done():
            self.pending.result() # surface exceptions, discard stale action
            self.pending=None
        if self.pending is not None:
            self.fallbacks+=1
            return self.policy.agent(obs,conf)
        # Own a stable input even when the caller reuses mutable objects.
        self.pending=self.pool.submit(self.search,*deepcopy((obs,conf)))
        fallback=self.policy.agent(obs,conf)
        ready,_=concurrent.futures.wait([self.pending],timeout=max(0,deadline-time.perf_counter()))
        if ready and time.perf_counter()<=deadline:
            result=self.pending.result()
            self.pending=None
            self.searched+=1
            return result
        self.fallbacks+=1
        return fallback
