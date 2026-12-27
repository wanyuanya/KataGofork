"""Evidence-driven, local development loop. Never submits a policy or changes a release.

The adapter supplies trusted local files and runs training and matches. This
module owns score validation, decisions and replay of the complete history.
"""
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

VERSION="scout-rsi-1"

def require(ok,reason):
    if not ok:raise ValueError(reason)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fingerprint(value):
    return digest(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode())

def rows(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]

def match_key(r,hero):
    if "opponents" in r:
        require(r["mode"]==2 and r["split"]=="train" and len(r["opponents"])==1,"development duel required")
        name=r["opponents"][0]
        require(set(r["opponent_sha256"])=={name} and r["hero_sha256"]==hero,"lineup or policy changed")
        other=r["opponent_sha256"][name]
    else:
        name=r["opponent"]
        other=r["opponent_sha256"]
        require(r["policy"]==hero,"supplement policy changed")
    require(type(r["seat"]) is int and r["seat"] in (0,1) and type(r["timeout"]) is bool
            and type(r["any_timeout"]) is bool and (not r["timeout"] or r["any_timeout"]),"seat or timer")
    require(type(r["points"]) in (int,float) and r["points"] in (0,50,100)
            and r["rank"]==(2 if r["points"]==0 else 1),"inconsistent score")
    if "win" in r:require(r["win"] is (r["points"]==100),"inconsistent win")
    return name,other,r["map_id"],r["seed"],r["seat"]

def measure(tag,policy,league,extra=None,*,trainable=False):
    """One digest per policy and schedule. Keep development sets separate."""
    hero=digest(Path(policy).read_bytes())
    paths=[league] if extra is None else [league,extra]
    results=[]
    seen=set()
    for count,path in zip((1,6),paths):
        records=rows(path)
        keyed={match_key(r,hero):r for r in records}
        require(len(keyed)==len(records)==58*count,"duplicate or incomplete matches")
        keys=sorted(keyed)
        require(all(tuple(a[:-1])==tuple(b[:-1]) and a[-1]==0 and b[-1]==1 for a,b in zip(keys[::2],keys[1::2])),"unpaired seats")
        roster=Counter(k[0] for k in keys)
        require(len(roster)==29 and set(roster.values())=={count*2},"roster coverage")
        opponents={k[0]:k[1] for k in keys}
        require(all(k[1]==opponents[k[0]] for k in keys),"opponent changed")
        maps={k[2] for k in keys}
        require(len(maps)==29*count and not seen.intersection(maps),"duplicate map")
        seen.update(maps)
        if results:require(results[0]["roster"]==fingerprint(opponents),"supplement opponent mismatch")
        points=defaultdict(int)
        for k in keys:points[k[0]]+=int(keyed[k]["points"])
        results.append(dict(schedule=fingerprint(keys),roster=fingerprint(opponents),raw=digest(Path(path).read_bytes()),
            games=len(keys),wins=sum(r["points"]==100 for r in records),draws=sum(r["points"]==50 for r in records),
            timeouts=sum(r["any_timeout"] for r in records),points=dict(points)))
    return dict(tag=tag,policy=hero,trainable=trainable,sets=results)

def total(item):
    sets=item["sets"]
    result={k:sum(s[k] for s in sets) for k in ("games","wins","draws","timeouts")}
    result["series"]=sum(sum(s["points"][name] for s in sets)>50*result["games"]//29 for name in sets[0]["points"])
    return result

def compare(before,after):
    require([s["schedule"] for s in before["sets"]]==[s["schedule"] for s in after["sets"]],"unmatched schedules")
    old,new=total(before),total(after)
    # A short development improvement always needs the separate 348-game check.
    if new["timeouts"]:return "REJECT_TIMEOUT"
    if (new["wins"]<=old["wins"] or 2*new["wins"]+new["draws"]<2*old["wins"]+old["draws"]
            or new["series"]<old["series"]):return "REJECT_REGRESSION"
    return "CONFIRM" if new["games"]==58 else "KEEP_FOR_DEVELOPMENT"

def plan(history,attempts):
    """Recompute the incumbent, per-opponent deficits and next intervention."""
    require(history and len({h["tag"] for h in history})==len(history),"missing or repeated trial")
    by_tag={h["tag"]:h for h in history}
    require(len({r["sets"][0]["schedule"] for r in history})==1,"changed league")
    require(len({r["sets"][1]["schedule"] for r in history if len(r["sets"])==2})==1,"changed or missing confirmation")
    candidates=[h for h in history if h["trainable"] and len(h["sets"])==2 and not total(h)["timeouts"]]
    require(candidates,"no verified starting checkpoint")
    base=max(candidates,key=lambda r:(total(r)["wins"],total(r)["series"],total(r)["draws"]))
    score=total(base)
    # Every comparable earlier result contributes to the current learning priority.
    # Each policy has one vote, even if re-evaluated under another tag.
    deficit=Counter()
    unique=set()
    for h in history:
        if h["policy"] in unique or total(h)["timeouts"]:continue
        unique.add(h["policy"])
        for opponent,points in h["sets"][0]["points"].items():deficit[opponent]+=200-points
    focus=sorted(deficit,key=lambda name:(-deficit[name],name))
    require(len({a["tag"] for a in attempts})==len(attempts),"duplicate trial receipt")
    tried=Counter()
    for index_attempt,a in enumerate(attempts):
        require(a["tag"] in by_tag and a["parent"] in by_tag,"missing trial result")
        require(a["policy"]==by_tag[a["tag"]]["policy"],"trial policy changed")
        index=len(history)-len(attempts)+index_attempt
        require(index>0 and history[index]["tag"]==a["tag"]
                and a["history"]==fingerprint([history[:index],attempts[:index_attempt]]),"history chain changed")
        parent=by_tag[a["parent"]]
        require(parent["trainable"] and parent in history[:index] and len(parent["sets"])==2,"unconfirmed parent")
        trial=history[index]
        paired=parent if len(trial["sets"])==2 else dict(parent,sets=parent["sets"][:1])
        actual=compare(paired,trial)
        require(actual!="CONFIRM" and a["decision"]==actual
                and trial["trainable"] is (actual=="KEEP_FOR_DEVELOPMENT"),"unverified decision")
        require(fingerprint(by_tag[a["tag"]])==a["result"],"historical score changed")
        tried[a["objective"]]+=1
    reality=dict(rounds=len(history),unique_policies=len(unique),zero_win_rounds=sum(h["sets"][0]["wins"]==0 for h in history),
                 incumbent=base["tag"],score=score,focus=focus,deficit=dict(deficit))
    # Component comparisons are separate measurements. Never pool their wins
    # with another policy or give the same policy multiple votes.
    failures=0
    controls=[]
    for a in attempts:
        failures=0 if a["decision"]=="KEEP_FOR_DEVELOPMENT" else failures+1
        for c in a.get("controls",[]):
            previous=by_tag[a["parent"]]
            if len(c["sets"])==1:previous=dict(previous,sets=previous["sets"][:1])
            decision=compare(previous,c)
            require(c["tag"] in ("controller","weights"),"unknown control")
            controls.append(dict(tag=c["tag"],score=total(c),decision=decision))
            if c["policy"] not in unique and not total(c)["timeouts"]:
                unique.add(c["policy"])
                for name,points in c["sets"][0]["points"].items():deficit[name]+=200-points
    if attempts:
        reality.update(controls=controls,consecutive_rejections=failures,unique_policies=len(unique),
            focus=sorted(deficit,key=lambda name:(-deficit[name],name)),deficit=dict(deficit))
    pilot=history[-1].get("action_errors",{})
    if score["wins"]*10>=9*score["games"] and score["series"]==29:
        objective="SEARCH_EVALUATION"
    elif attempts and total(by_tag[attempts[-1]["tag"]])["timeouts"]:
        objective="PROFILE_TIMEOUT"
    else:
        # Prefer the least-rehearsed skill. Use validation errors to break ties
        # and revisit the largest residual once each skill has been attempted.
        skills=("fire","turn","move")
        errors=attempts[-1]["validation"] if attempts else pilot
        require(set(errors)==set(skills) and all(type(x) in (int,float) and 0<=x<=1 for x in errors.values()),"invalid validation errors")
        objective=min(skills,key=lambda k:(tried[k],-errors[k],skills.index(k)))
        reality["action_errors"]=errors
    result=dict(version=VERSION,reality=reality,objective=objective,history=fingerprint([history,attempts]),
                seed=51000+len(attempts),release="BLOCKED")
    if attempts:
        # Restart rejected trials from the strongest confirmed parent. Shrink
        # the next policy update when either the combined or weights-only
        # change lost. Never silently carry an unconfirmed controller forward.
        reduced=any(c["tag"]=="weights" and c["decision"].startswith("REJECT") for c in controls)
        result["learning_rate_scale"]=.5**min(3,max(failures,int(reduced)))
        result["allow_controller"]=any(c["tag"]=="controller" and c["decision"]=="KEEP_FOR_DEVELOPMENT" for c in controls)
    return result

def cycle(adapter):
    """All training and evaluation come from checked, explicit adapter methods."""
    adapter.check("READ_HISTORY")
    history,attempts=adapter.history()
    direction=plan(history,attempts)
    adapter.check("PLAN",direction)
    if direction["objective"] in ("PROFILE_TIMEOUT","SEARCH_EVALUATION"):
        # These require a different evaluation protocol. Never fall through
        # to another policy-only training iteration.
        return adapter.investigate(direction)
    parent=next(h for h in history if h["tag"]==direction["reality"]["incumbent"])
    adapter.check("TRAIN",direction)
    trial=adapter.fit(direction)
    adapter.check("EVALUATE",trial)
    candidate=adapter.evaluate(trial,False)
    require(len(candidate["sets"])==1 and candidate["policy"]==trial["policy"] and candidate["tag"]==trial["tag"],"trial identity changed")
    decision=compare(dict(parent,sets=parent["sets"][:1]),candidate)
    if decision=="CONFIRM":
        adapter.check("CONFIRM",total(candidate))
        confirmed=adapter.evaluate(trial,True)
        require(len(confirmed["sets"])==2 and confirmed["policy"]==candidate["policy"] and confirmed["sets"][0]==candidate["sets"][0]
                and confirmed["tag"]==candidate["tag"],"changed trial on confirmation")
        candidate=confirmed
        decision=compare(parent,candidate)
    require(direction["history"]==fingerprint(list(adapter.history())),"history changed during training")
    candidate["trainable"]=decision=="KEEP_FOR_DEVELOPMENT"
    receipt=dict(trial,parent=parent["tag"],objective=direction["objective"],decision=decision,
                 history=direction["history"],result=fingerprint(candidate))
    after=plan(history+[candidate],attempts+[receipt])
    adapter.check("DECISION",dict(receipt=receipt,score=total(candidate),next_plan=after))
    adapter.commit(receipt,candidate,after)
    return after
