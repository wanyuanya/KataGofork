"""Experimental game-facing simultaneous search (decoupled action edges).
Use original compiled scoring, FPU, atomic weighted stats and recompute.
Not a proof of KataGo equivalence or a Nash equilibrium algorithm.
"""
from dataclasses import dataclass,field
import math
import numpy as np
from katatank import child_selection as sel,fpu_bridge as fpu
from katatank.recompute_bridge import recompute,Child,Direct,Params,PersistentMarginal
from katatank.node_stats_bridge import PlayerStats
from katatank.nn_features import ACTIONS,ACTION_COUNT,encode
from katatank.search_path import STAT_NAMES

def zero(*args):return 0.
def terminal_direct(arena):
    points,_=arena.scores()
    return [Direct(points[i]/100,1-points[i]/100,0,0,0,0,0,0) for i in range(arena.n)]

class NetworkEvaluator:
    """Only provisional pairwise outcome head used; no fake score/lead target."""
    def __init__(self,model):
        from katatank.trajectory import model_fingerprint
        self.model=model.eval();self.fingerprint=model_fingerprint(model)
        self.max_batch_rows=0
    def verify(self):
        from katatank.trajectory import model_fingerprint
        if self.model.training or model_fingerprint(self.model)!=self.fingerprint:
            raise ValueError("model changed during search collection")
    def __call__(self,arena):
        return self.evaluate_batch([arena])[0]
    def evaluate_batch(self,arenas):
        """Pack requests in arena/seat order. Only live seats receive a policy."""
        import torch
        from katatank.nn_model import forward
        if not 1<=len(arenas)<=16:raise ValueError("invalid leaf batch")
        rows=[encode(a,i) for a in arenas for i in range(a.n)]
        device=next(self.model.parameters()).device
        arrays=list(map(np.stack,zip(*rows)))
        live=arrays[2].any(1)
        policy=np.zeros((len(rows),ACTION_COUNT),np.float64)
        values=np.zeros((len(rows),3),np.float64)
        with torch.inference_mode():
            if live.any():
                batch=[torch.from_numpy(x[live]).to(device) for x in arrays]
                logits,v,_=forward(self.model,*batch)
                policy[live]=torch.softmax(logits[:,0],dim=1).cpu().numpy()
                values[live]=torch.softmax(v,dim=1).cpu().numpy()
                self.max_batch_rows=max(self.max_batch_rows,len(v))
            if (~live).any():
                raw=self.model(*(torch.from_numpy(x[~live]).to(device) for x in arrays[:2]))
                values[~live]=torch.softmax(raw[0][1],dim=1).cpu().numpy()
        # Original noResult is not a multiplayer tie; use the same tentative
        # half-win mapping as terminal value smoke, and disable score utility.
        direct=[Direct(w+t*.5,l+t*.5,0,0,0,0,0,0) for w,l,t in values]
        result=[];start=0
        for a in arenas:
            result.append((direct[start:start+a.n],policy[start:start+a.n]))
            start+=a.n
        return result

@dataclass
class Node:
    arena:object
    depth:int
    direct:list
    priors:np.ndarray
    initial:list
    stats:list
    arms:list
    backups:dict=field(default_factory=dict)
    children:dict=field(default_factory=dict)
    visits:int=1

class SimultaneousSearch:
    """Single-thread, bounded research implementation.
    One marginal edge per seat/action, not a Go child representing a unique
    successor. All actions chosen from the same pre-action state, then
    simulate once. Original recompute uses sampled marginal-edge stats.
    No live graph catch-up for marginal arms, persistent cache/bias,
    final action temperature, uncertainty, or concurrent traversal.
    """
    def __init__(self,table,stats_dll,puct_dll,fpu_dll,selection_dll,recompute_dll,evaluator,context,depth):
        if not isinstance(context,bytes) or not context or not 1<=depth<=32:raise ValueError("context/depth")
        self.table=table;self.stats_dll=stats_dll;self.puct=puct_dll;self.fpu=fpu_dll;self.sel=selection_dll;self.back=recompute_dll
        self.evaluator=evaluator;self.context=context;self.depth=depth;self.nodes={};self.root=None;self.root_joint_visits={}
        # Explicit deterministic upstream constructor defaults (searchparams.cpp).
        # Score utility disabled because Go score is not the tank objective.
        self.fp=fpu.Params(.25,1,0,1,0,.2,.2,0,0,1,0,0,0)
        self.sp=sel.Params(3,1,0,0,0,0,0)
        self.cpuct=(1.,0.,500.)
        self.selfplay_seed=None
        self.scout_only=False
    def close(self):
        for node in self.nodes.values():
            for backup in node.backups.values():backup.close()
            for arms in node.arms:
                for arm in arms.values():arm.close()
        self.nodes.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def _params(self,depth):
        return Params(valueWeightExponent=.5,noisePruneUtilityScale=.15,noisePruningCap=1e50,
            chosenMovePrune=1,winLossUtilityFactor=1,subtreeValueBiasWeightExponent=.5,
            uncertaintyExponent=1,uncertaintyCoeff=.2,uncertaintyMaxWeight=8,evalCacheMinVisits=100,
            white=1,isRoot=int(depth==0))
    def _key(self,arena,depth):
        return self.table.intern(arena,b"KataTank-marginal-v1\0"+len(self.context).to_bytes(4,"big")+self.context+depth.to_bytes(2,"big"))
    def _init(self,arena,depth,evaluation=None):
        ident=self._key(arena,depth)
        if ident in self.nodes:return self.nodes[ident],False
        if arena.terminal:
            direct=terminal_direct(arena);p=np.zeros((arena.n,ACTION_COUNT),np.float64)
        else:
            direct,p=self.evaluator(arena.clone()) if evaluation is None else evaluation
            p=np.asarray(p,dtype=np.float64).copy()
        if len(direct)!=arena.n or p.shape!=(arena.n,ACTION_COUNT) or not np.isfinite(p).all() or (p<0).any():raise ValueError("invalid evaluator")
        ds=[]
        for i,d in enumerate(direct):
            if not isinstance(d,Direct) or not all(math.isfinite(getattr(d,k)) for k,_ in Direct._fields_):raise ValueError("invalid direct")
            if min(d.whiteWinProb,d.whiteLossProb)<0 or abs(d.whiteWinProb+d.whiteLossProb-1)>1e-6 or any(getattr(d,k)!=0 for k,_ in Direct._fields_[2:]):raise ValueError("only provisional win/loss value supported")
            ds.append(Direct.from_buffer_copy(d))
            if not arena.terminal and arena.match.S.tanks[i].alive:
                legal=encode(arena,i)[2]
                if (p[i,~legal]!=0).any() or abs(p[i].sum()-1)>1e-6:raise ValueError("illegal prior")
                p[i]/=p[i].sum()
                if self.scout_only and arena.tick<60:
                    # The archive starts with scout. Leave the original referee and
                    # legal mask untouched, but condition the search on no type switch.
                    if not legal[0] or arena.match._build_obs_conf(i)[0]["self"]["tankType"]!="scout":
                        raise ValueError("scout initial state required")
                    p[i].fill(0.);p[i,0]=1.
                elif depth==0 and self.selfplay_seed is not None:
                    from katatank.selfplay_policy import noisy_policy
                    p[i]=noisy_policy(p[i],legal,self.selfplay_seed,arena.tick,i)
            elif p[i].any():raise ValueError("dead or terminal policy")
        initial=[recompute(self.back,self._params(depth),[],d,None,zero,zero)[0] for d in ds]
        node=Node(arena.clone(),depth,ds,p,initial,[dict(x) for x in initial],[{} for _ in ds])
        self.nodes[ident]=node
        return node,True
    def _select(self,node,i,remaining,reservations=None):
        arms=node.arms[i];s=node.stats[i];p=node.priors[i]
        snapshots={a:arm.snapshot(i,0) for a,arm in arms.items()}
        mass=sum(p[a] for a in arms)
        fv,_,wpv,stdev=fpu.evaluate(self.fpu,self.fp,int(s["visits"]),s["weightSum"],s["utilityAvg"],s["utilitySqAvg"],node.initial[i]["utilityAvg"],1,node.depth==0,min(float(mass),1.))
        total=sum(v["weightSum"] for v in snapshots.values());maximum=max((v["weightSum"] for v in snapshots.values()),default=0.)
        scale=self.puct.kt_scale(total,stdev,*self.cpuct)
        best=None;best_score=-math.inf
        for a in np.flatnonzero(p>0):
            a=int(a)
            common=dict(scale=scale,totalWeight=total,fpu=fv,parentWeightPerVisit=wpv,maxChildWeight=maximum,upperBoundVisitsLeft=remaining,
                        policy=p[a],white=1,root=int(node.depth==0),countEdgeVisit=1,duringSearch=1)
            pending=0 if reservations is None else int(reservations[i,a])
            x=sel.from_snapshot(snapshots[a],int(snapshots[a]["visits"]),existing=1,virtualLosses=pending,**common) if a in snapshots else sel.Input(existing=int(pending>0),virtualLosses=pending,**common)
            value=sel.evaluate(self.sel,self.sp,x)
            if value>best_score:best,best_score=a,value
        if best is None or best_score<=-1e40:raise RuntimeError("no selectable action")
        return best
    def _descend(self,node,remaining):
        if node.arena.terminal or node.depth>=self.depth:
            node.visits+=1
            return node.direct
        # No seat can inspect other seats' pending choices; nothing is
        # mutated between selections. Dead seats use ignored idle controls.
        chosen=tuple(self._select(node,i,remaining) if node.priors[i].any() else -1 for i in range(node.arena.n))
        if node is self.root:self.root_joint_visits[chosen]=self.root_joint_visits.get(chosen,0)+1
        if chosen in node.children:
            child=node.children[chosen]
            leaf=self._descend(child,remaining)
        else:
            a=node.arena.clone();a.advance([dict(ACTIONS[k]) if k>=0 else {} for k in chosen])
            if a.tick<=node.arena.tick:raise RuntimeError("nonprogressing physics")
            child,new=self._init(a,node.depth+1);node.children[chosen]=child
            leaf=child.direct if new else self._descend(child,remaining)
        self._backup(node,chosen,leaf)
        return leaf
    def _backup(self,node,chosen,leaf):
        # Marginal action statistics use actual sampled descendant evaluations,
        # not a fabricated distribution over unseen opponents' actions.
        rows=[(d.whiteWinProb-d.whiteLossProb,0,0,0,0,d.whiteWinProb-d.whiteLossProb) for d in leaf]
        for i,k in enumerate(chosen):
            if k<0:continue
            arms=node.arms[i]
            if k not in arms:arms[k]=PlayerStats(self.stats_dll,node.arena.n)
            arms[k].append(rows,1.)
            cs={}
            for action,arm in sorted(arms.items()):
                c=arm.snapshot(i,0);v=int(c["visits"])
                cs[action]=Child(v,v,*[c[f] for f in STAT_NAMES],node.priors[i,action])
            if i not in node.backups:
                node.backups[i]=PersistentMarginal(self.back,self._params(node.depth),node.direct[i],node.priors[i])
            node.stats[i]=node.backups[i].update(cs)
        node.visits+=1
    def run(self,arena,playouts):
        if self.root is not None or arena.terminal or not 1<=playouts<=10000:raise ValueError("single live root and positive playout budget")
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        self.root,_=self._init(arena,0)
        for i in range(playouts):self._descend(self.root,playouts-i)
        counts=np.zeros((arena.n,ACTION_COUNT),np.int32)
        for i,arms in enumerate(self.root.arms):
            for a,arm in arms.items():counts[i,a]=int(arm.snapshot(i,0)["visits"])
        live=np.array([bool(t.alive) for t in arena.match.S.tanks[:arena.n]])
        if not np.array_equal(counts.sum(1),live.astype(np.int32)*playouts):raise RuntimeError("visit accounting")
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        return counts

def search_decision(arena,make_search,playouts,rng,root_values=None,root_trace=None,expected_evaluator=None,root_q=None,root_policy=None,*,selfplay_seed=None,move_weights=None,quiet=False):
    """Use marginal visits by default. The scout profile samples reduced move weights.
    Return a joint action only for local self-play, not a competition agent.
    """
    with make_search() as search:
        if expected_evaluator is not None and search.evaluator is not expected_evaluator:
            raise ValueError('search evaluator does not match collection model')
        if selfplay_seed is not None:
            from katatank.selfplay_policy import configure,choose
            if move_weights is None:raise ValueError("missing self-play weight log")
            configure(search,selfplay_seed,quiet=quiet)
        visits=search.run(arena,playouts)
        if root_policy is not None or selfplay_seed is not None:
            if selfplay_seed is not None:
                labels,weights=sel.root_targets(search,selfplay=True)
                move_weights.extend(weights[i] for i in range(arena.n) if arena.match.S.tanks[i].alive)
            else:labels=sel.root_targets(search)
            if root_policy is not None:
                root_policy.extend(labels[i] for i in range(arena.n) if arena.match.S.tanks[i].alive)
        if root_q is not None:
            q=np.zeros((arena.n,ACTION_COUNT),np.float32)
            for i,arms in enumerate(search.root.arms):
                for action,arm in arms.items():
                    snap=arm.snapshot(i,0)
                    if int(snap['visits'])!=visits[i,action]:raise RuntimeError('Q visit mismatch')
                    q[i,action]=snap['winLossValueAvg']
            root_q.append(q)
        if root_trace is not None:
            root_trace.append(sorted(search.root_joint_visits.items()))
        if root_values is not None:
            root_values.append(np.array([[v['winLossValueAvg'],v['noResultValueAvg']] for v in search.root.stats],np.float64))
    chosen=np.full(arena.n,-1,np.int16);joint=[{} for _ in range(arena.n)]
    for i,v in enumerate(visits):
        if v.sum():
            if selfplay_seed is None:chosen[i]=rng.choice(ACTION_COUNT,p=v.astype(np.float64)/v.sum())
            else:chosen[i]=choose(weights[i],selfplay_seed,arena.tick,i)[0]
            joint[i]=dict(ACTIONS[chosen[i]])
    return joint,visits,chosen

def collect_search_game(arena,evaluator,make_search,playouts,seed,*,root_policy=None,selfplay=False,variable_visits=False):
    """Small local research collector, distinct from network-prior NPZ schema.
    Retains complete joint action replay and actual marginal search targets.
    No production batching, shuffling, checkpoint management or full loss.
    """
    import hashlib
    if arena.tick!=0 or arena.terminal:raise ValueError("initial live game required")
    evaluator.verify()
    if type(seed)!=int or not 0<=seed<2**63 or not 1<=playouts<=10000:raise ValueError('seed or budget')
    if type(selfplay)!=bool:raise ValueError("invalid self-play profile")
    a=arena.clone();rng=np.random.default_rng(seed);records=[];replay=[];root_values=[];root_trace=[];root_q=[]
    if type(variable_visits)!=bool or (variable_visits and (a.n!=2 or not selfplay or playouts<2)):
        raise ValueError("variable visits require two scouts and >=2 full visits")
    move_weights=[] if selfplay else None
    limit_log=[]
    initial_raw,initial_changes=a.native_state_bytes()
    initial_hash=hashlib.sha256(initial_raw+bytes(initial_changes)).hexdigest()
    while not a.terminal:
        rows={i:encode(a,i) for i in range(a.n) if a.match.S.tanks[i].alive}
        budget,quiet=playouts,False
        if variable_visits:
            from katatank.selfplay_policy import visit_limit
            limit=visit_limit(seed,a.tick,playouts,root_values)
            budget,quiet=limit[0],limit[2]
            limit_log.append(limit)
        joint,visits,chosen=search_decision(a,make_search,budget,rng,root_values,root_trace,evaluator,root_q,root_policy,
            selfplay_seed=seed if selfplay else None,move_weights=move_weights,quiet=quiet)
        for i,row in rows.items():
            v=visits[i]
            if v.sum()!=budget or (v[~row[2]]!=0).any() or v[chosen[i]]<=0:
                raise RuntimeError("invalid search target")
            records.append((a.tick,i,row,v.copy(),int(chosen[i]),root_q[-1][i].copy()))
        replay.append(chosen.copy());a.advance(joint)
    evaluator.verify()
    points,_=a.scores()
    tick,seat,rows,counts,chosen,q=zip(*records)
    spatial,g,legal,cell,prep=map(np.stack,zip(*rows))
    raw,changes=a.native_state_bytes()
    offsets=np.array([0]+list(np.cumsum([len(t) for t in root_trace])),np.int64)
    flattened=[item for t in root_trace for item in t]
    data=dict(seed=seed,playouts=playouts,initial_state_sha256=initial_hash,root_joint_offsets=offsets,
        root_joint_actions=np.array([x[0] for x in flattened],np.int16),root_joint_counts=np.array([x[1] for x in flattened],np.int32),
        schema="katatank-search-visits-v1",source="simultaneous_marginal_search",model_fingerprint=evaluator.fingerprint,
        tick=np.array(tick,np.int32),seat=np.array(seat,np.int16),spatial=spatial,global_input=g,legal=legal,cell=cell,prep=prep,
        search_visits=np.stack(counts),search_q_wl=np.stack(q),chosen=np.array(chosen,np.int16),joint_replay=np.stack(replay),
        terminal_points=np.array([points[i] for i in range(a.n)],np.float32),root_values=np.stack(root_values),end_tick=a.tick,
        terminal_state_sha256=hashlib.sha256(raw+bytes(changes)).hexdigest())
    if selfplay:
        from katatank.selfplay_policy import PROFILE
        data.update(schema="katatank-search-visits-v2",profile=PROFILE,move_weights=np.stack(move_weights))
    if variable_visits:
        from katatank.search_data import LIMIT_SCHEMA
        data.update(schema=LIMIT_SCHEMA,visit_limits=np.asarray(limit_log,dtype=np.float64))
    return data

def policy_value_smoke_loss(model,data):
    """Original cross_entropy, with real visit targets and actual terminal placement.
    Partial diagnostic loss only, not original full Metrics or optimizer.
    """
    import torch
    from katatank.nn_model import forward,verify
    if data["schema"]!="katatank-search-visits-v1" or data["source"]!="simultaneous_marginal_search":
        raise ValueError("real search targets required")
    verify()
    from katago.train.metrics_pytorch import cross_entropy
    device=next(model.parameters()).device
    sp,g,l,i,p=[torch.from_numpy(data[k]).to(device) for k in ("spatial","global_input","legal","cell","prep")]
    visits=torch.from_numpy(data["search_visits"]).to(device)
    if (visits<0).any() or (visits[~l]!=0).any() or (visits.sum(1)<=0).any():raise ValueError("invalid visit target")
    policy,value,_=forward(model,sp,g,l,i,p)
    target=visits.float()/visits.sum(1,keepdim=True)
    # Original cross entropy multiplies zero target by log probability.
    # Finite mask sentinel avoids 0 * -inf = NaN.
    policy=policy[:,0].masked_fill(~l,-5000.)
    points=torch.from_numpy(data["terminal_points"][data["seat"]]/100).to(device)
    outcome=torch.stack((points,1-points,torch.zeros_like(points)),1)
    return (cross_entropy(policy,target,1)+cross_entropy(value,outcome,1)).mean()
