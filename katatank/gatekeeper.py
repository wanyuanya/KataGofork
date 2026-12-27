"""Seat-balanced local 2/4/6P research gate, based on original gatekeeper scoring.
No deployment, leaderboard, strength or automatic promotion authorization.
Each model searches its own decision using its own network, not the opponent's
private network; both actual chosen actions are applied to the same native state.
"""
import hashlib,math,re,subprocess
import numpy as np
from katatank.nn_model import ROOT
from katatank.nn_features import ACTION_COUNT,ACTIONS,encode
from katatank.simultaneous_search import NetworkEvaluator
SOURCE="cpp/command/gatekeeper.cpp"
OID="9b7ab4c38cb8708e4c85ded48c1f6f664c9fa743"
CONFIG="cpp/configs/training/gatekeeper1.cfg"
CONFIG_OID="03eb535eb7d66539b17c4235b17aa45d6700d645"
def upstream_defaults():
    for p,oid in ((SOURCE,OID),(CONFIG,CONFIG_OID)):
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/p)],text=True).strip()!=oid:
            raise RuntimeError("gatekeeper source drift: "+p)
    src=(ROOT/SOURCE).read_text()
    if "netAndStuff->numCandidateWinPoints + 1e-10 < requiredCandidateWinProp * netAndStuff->numGamesTallied" not in src:
        raise RuntimeError("original final gate condition missing")
    cfg=(ROOT/CONFIG).read_text()
    return dict(games=int(re.search(r"^numGamesPerGating\s*=\s*(\d+)",cfg,re.M).group(1)),
        visits=int(re.search(r"^maxVisits\s*=\s*(\d+)",cfg,re.M).group(1)),
        search_threads=int(re.search(r"^numSearchThreads\s*=\s*(\d+)",cfg,re.M).group(1)),
        threshold=.5,draw=.5)
def gate_decision(points,threshold=.5):
    # Exact original final inequality, with tank 2P placement normalized to
    # 0, 0.5, 1. Complete paired maps only; no optional early stopping.
    p=tuple(points)
    if not p or len(p)%2 or any(type(v) not in (int,float) or v not in (0.,.5,1.) for v in p) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError("invalid paired gating results")
    score=sum(p);n=len(p)
    return dict(games=n,candidate_points=score,baseline_points=n-score,required=threshold,
        accepted_by_score=not(score+1e-10<threshold*n))
def digest(a):
    b,c=a.native_state_bytes()
    return hashlib.sha256(b+bytes(c)).hexdigest()
def play_pair_game(initial,candidate,baseline,make_search,seat,playouts,seed):
    """One candidate against n-1 identical frozen incumbents. Repeat for every seat."""
    n=initial.n
    if n not in (2,4,6) or initial.tick!=0 or initial.terminal or type(seat)!=int or not 0<=seat<n:
        raise ValueError("initial match required")
    if not isinstance(candidate,NetworkEvaluator) or not isinstance(baseline,NetworkEvaluator):
        raise ValueError("network evaluators required")
    if type(seed)!=int or not 0<=seed<2**63 or type(playouts)!=int or not 1<=playouts<=10000:
        raise ValueError("seed or playout budget")
    candidate.verify();baseline.verify()
    a=initial.clone();rng=np.random.default_rng(seed);replay=[]
    evaluators=[baseline]*n;evaluators[seat]=candidate
    trace=hashlib.sha256()
    while not a.terminal:
        actions=[{} for _ in range(n)];ids=[-1]*n
        # Identical incumbent networks issue the same simultaneous search.
        # Share it within this tick only. Do not expose any pending choices.
        decided={}
        for i,e in enumerate(evaluators):
            if not a.match.S.tanks[i].alive:continue
            if e not in decided:
                with make_search(e) as search:
                    if search.evaluator is not e:raise ValueError("wrong model for seat")
                    decided[e]=search.run(a,playouts)
            visits=decided[e][i]
            legal=encode(a,i)[2]
            if visits.shape!=(ACTION_COUNT,) or not np.issubdtype(visits.dtype,np.integer) or visits.sum()!=playouts or (visits<0).any() or (visits[~legal]!=0).any():
                raise RuntimeError("invalid gate search visits")
            trace.update(bytes.fromhex(e.fingerprint))
            trace.update(visits.astype("<i8").tobytes())
            ids[i]=int(rng.choice(ACTION_COUNT,p=visits.astype(np.float64)/playouts))
            actions[i]=dict(ACTIONS[ids[i]])
        replay.append(ids);a.advance(actions)
    candidate.verify();baseline.verify()
    pts,_=a.scores()
    if abs(sum(pts.values())-50*n)>1e-5:raise RuntimeError("unexpected points total")
    return dict(mode=n,seat=seat,seed=seed,points=pts[seat]/100,seat_points=[pts[i] for i in range(n)],
        initial_hash=digest(initial),terminal_hash=digest(a),decisions_sha256=trace.hexdigest(),
        end_tick=a.tick,joint_replay=replay,candidate=candidate.fingerprint,baseline=baseline.fingerprint)

def rotation_decision(rows,threshold=.5):
    """Use exact gatekeeper inequality for 2P. In FFA compare with the mean
    of all other seats, weight each map equally and forbid a mode regression.
    The per-mode comparison is a tank selection rule, not an upstream claim.
    """
    if not rows or type(threshold) not in (float,int) or not 0<=threshold<=1:raise ValueError("invalid gate")
    by_mode={};i=0;seen=set()
    while i<len(rows):
        n=rows[i]["mode"];key=rows[i]["map_id"]
        if type(n)!=int or n not in (2,4,6) or not isinstance(key,str) or not key or key in seen or i+n>len(rows):
            raise ValueError("incomplete rotation")
        seen.add(key)
        block=rows[i:i+n]
        for seat,r in enumerate(block):
            v=r["points"]
            if (type(r["seat"])!=int or r["seat"]!=seat or type(r["mode"])!=int or r["mode"]!=n or r["map_id"]!=key
                    or type(v) not in (int,float) or not 0<=v<=1 or (n==2 and v not in (0,.5,1))):
                raise ValueError("invalid rotation")
        by_mode.setdefault(str(n),[]).append(math.fsum(r["points"] for r in block)/n)
        i+=n
    if set(by_mode)=={"2"}:
        return gate_decision([r["points"] for r in rows],threshold)
    details={}
    for mode,values in by_mode.items():
        n=int(mode);c=math.fsum(values)/len(values)
        details[mode]=dict(maps=len(values),candidate=c,baseline=(n*.5-c)/(n-1))
    total=math.fsum(row["points"] for row in rows)
    baseline=math.fsum((row["mode"]*.5-row["points"])/(row["mode"]-1) for row in rows)
    mean=math.fsum(x for group in by_mode.values() for x in group)/len(seen)
    return dict(games=len(rows),candidate_points=total,baseline_points=baseline,mode_means=details,
        map_mean=mean,required=threshold,accepted_by_score=mean+1e-10>=threshold)

def schedule(initials,seed):
    if type(seed)!=int or not 0<=seed<2**63 or not initials:raise ValueError("seed or maps")
    seen=set()
    for idx,(map_id,initial) in enumerate(initials):
        if not isinstance(map_id,str) or not map_id or map_id in seen:raise ValueError("duplicate or missing map id")
        if initial.n not in (2,4,6) or initial.terminal or initial.tick!=0 or seed+idx>=2**63:raise ValueError("invalid gate start")
        seen.add(map_id)
        for seat in range(initial.n):yield map_id,initial,seat,seed+idx

def evaluate_pairs(initials,candidate,baseline,make_search,*,playouts=150,threshold=.5,seed=123):
    """All maps, all seat rotations. No early stopping."""
    defaults=upstream_defaults()
    rows=[dict(map_id=key,**play_pair_game(a,candidate,baseline,make_search,i,playouts,s))
          for key,a,i,s in schedule(initials,seed)]
    result=rotation_decision(rows,threshold)
    scope="LOCAL_2P_RESEARCH_ONLY" if all(x["mode"]==2 for x in rows) else "LOCAL_ROTATIONS_ONLY"
    return dict(**result,original_defaults=defaults,playouts=playouts,results=rows,scope=scope,promotion="NOT_AUTHORIZED")

def verify_pairs(report,initials,candidate,baseline,seed,*,threshold=.5,networks=None,make_search=None,playouts=None):
    """Reconstruct the score and optionally require an independent second search
    from the frozen pair. Training always requires the second search."""
    rows=report["results"]
    if report.get("promotion")!="NOT_AUTHORIZED":raise ValueError("gate scope")
    if not initials or len(rows)!=sum(a.n for _,a in initials):raise ValueError("incomplete pairs")
    if networks is not None:
        if (len(networks)!=2 or tuple(e.fingerprint for e in networks)!=(candidate,baseline)
                or not make_search or type(playouts)!=int or report.get("playouts")!=playouts):
            raise ValueError("gate models or budget")
    for row,(map_id,initial,seat,s) in zip(rows,schedule(initials,seed),strict=True):
        n=initial.n
        if (row["mode"],row["map_id"],row["seat"],row["seed"],row["initial_hash"],row["candidate"],row["baseline"])!=(
                n,map_id,seat,s,digest(initial),candidate,baseline):
            raise ValueError("gate provenance")
        a=initial.clone()
        for joint in row["joint_replay"]:
            if a.terminal or len(joint)!=n:raise ValueError("invalid gate replay")
            actions=[]
            for i,k in enumerate(joint):
                alive=bool(a.match.S.tanks[i].alive)
                if type(k)!=int or (not alive and k!=-1) or (alive and not (0<=k<ACTION_COUNT and encode(a,i)[2][k])):
                    raise ValueError("illegal gate action")
                actions.append(dict(ACTIONS[k]) if alive else {})
            a.advance(actions)
        if not a.terminal or a.tick!=row["end_tick"] or digest(a)!=row["terminal_hash"]:
            raise ValueError("gate replay mismatch")
        pts=a.scores()[0]
        if [pts[i] for i in range(n)]!=row["seat_points"] or pts[seat]/100!=row["points"]:raise ValueError("gate replay mismatch")
        if networks is not None:
            fresh=play_pair_game(initial,*networks,make_search,seat,playouts,s)
            if dict(map_id=map_id,**fresh)!=row:raise ValueError("gate decision mismatch")
    score=rotation_decision(rows,threshold)
    if any(report[k]!=v for k,v in score.items()):raise ValueError("gate score mismatch")
    if "mode_means" in score:
        return (score["accepted_by_score"] and score["map_mean"]>.5+1e-10 and
                all(m["candidate"]+1e-10>=m["baseline"] for m in score["mode_means"].values()))
    return score["accepted_by_score"] and score["candidate_points"]>score["baseline_points"]
