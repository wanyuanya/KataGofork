"""Fail-closed three-way Git audit; explicit path/status and Git object fingerprints required."""
import json
import subprocess
import sys
from pathlib import Path

BASE = "74ba865fe380a9b5805749a2feae04c693c4bda5"
TREE = "27f72b7bb93bed29695f8aafa87fcc6e869647bd"
ROOT = Path(__file__).resolve().parent.parent

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])

def changes(a,b):
    fields = git("diff", "--no-renames", "--name-status", "-z", a,b).split(b"\0")
    if fields[-1] != b"": raise RuntimeError("invalid diff")
    fields.pop()
    if len(fields)%2: raise RuntimeError("invalid diff")
    return {p.decode("utf8"):s.decode("ascii") for s,p in zip(fields[::2],fields[1::2])}

def check_duels():
    """Synthetic replay receipts only. CI never receives local opponent code."""
    from copy import deepcopy
    from katatank import bench_archive as b
    from katatank.referee_build import ARCHIVE_SHA
    from katatank.rsi import summarize_duel, next_duels
    key="0"*63+"1"
    header=dict(version=b.DUEL_VERSION,mode=2,lineup=["scout"]*2,archive=b.DUEL_SHA,referee=ARCHIVE_SHA,
                opponent=b.BABY_SHA,hero="a"*64,maps=1,split="dev",schedule=[[key,42,i] for i in range(2)])
    games=[dict(map_id=key,seed=42,seat=i,points=100*i,native_calls=100,timeout=False,peak_ms=15.,
                enemy_peak_ms=14.,cause="opponent" if not i else "alive") for i in range(2)]
    result=summarize_duel(header,games)
    if result["wins"]!=1 or result["seat_wins"]!=[0,1] or result["release"]!="BLOCKED":
        raise RuntimeError("invalid paired score")
    entry=dict(summary=result,tasks=["REJECT_CONSTANT_MOVEMENT"],schedule="dev",receipt="test")
    if next_duels([entry])["development"]["dev"]["best"] is not None:
        raise RuntimeError("constant movement promoted")
    mutations=[("seat",0),("seed",41),("map_id","b"*64),("native_calls",0),
               ("timeout",True),("points",25),("enemy_peak_ms",101),("peak_ms",101)]
    for field,value in mutations:
        bad=deepcopy(games)
        bad[1][field]=value
        try:
            summarize_duel(header,bad)
        except ValueError:
            continue
        raise RuntimeError("accepted invalid game "+field)
    for plan,rows in ((header,games[:1]), (dict(header,split="holdout"),games),
                      (dict(header,opponent="b"*64),games), (dict(header,mode=4),games),
                      (dict(header,maps=2,schedule=header["schedule"]*2),games*2)):
        try:
            summarize_duel(plan,rows)
        except ValueError:
            continue
        raise RuntimeError("accepted broken schedule")
    return {"synthetic_games":2,"rejected_mutations":len(mutations)+5,"private_matches_in_ci":0}


def check_limits():
    """Additional opt-in native replay test. Existing frozen tests remain intact."""
    import tempfile
    import numpy as np
    from katatank.test_selfplay_policy import Sharp,scouts,wave
    from katatank.selfplay_policy import visit_limit
    from katatank.simultaneous_search import collect_search_game
    from katatank.training_window import GameSource,verify_game,retained_rows
    from katatank.search_data import save,validate
    for value,expected in [(0,600),(.9,600),(.95,475),(-1,100)]:
        result=visit_limit(12,12,600,[[[value],[-value]]]*3,force_full=True)
        if result[0]!=expected:
            raise RuntimeError("reduction schedule")
    choices=[visit_limit(seed,0,600,[]) for seed in range(1000)]
    if {x[0] for x in choices}!={100,600} or any(x[2]!=x[3] or x[3]==x[4] for x in choices):
        raise RuntimeError("full/cheap search branches")
    wave.WaveTests.setUpClass()
    try:
        a=scouts()
        a.match.S.maxTick=128
        ev=Sharp()
        with tempfile.TemporaryDirectory() as d,wave.GraphTable(wave.WaveTests.g) as t:
            def make():
                return wave.WaveSearch(t,*wave.WaveTests.libs,ev,b"cap-test",3)
            data=collect_search_game(a,ev,make,12,52,selfplay=True,variable_visits=True)
            path=Path(d)/"game.npz"
            save(path,data,a,ev.fingerprint)
            restored=verify_game(GameSource(path,a,ev,make,True,True,True),{})
            kept=int(retained_rows(restored).sum())
            if not 0<kept<len(data["seat"]) or kept%2:
                raise RuntimeError("unpaired retention")
            for col in range(5):
                corrupt=data["visit_limits"].copy()
                corrupt[0,col]+=1
                try:
                    validate(dict(data,visit_limits=corrupt),a,ev.fingerprint)
                except ValueError:
                    continue
                raise RuntimeError("tampered limits")
            if not np.array_equal(data["search_visits"].sum(1),data["visit_limits"][data["tick"]//4,0]):
                raise RuntimeError("visit accounting")
    finally:
        wave.WaveTests.tearDownClass()
    print(json.dumps(dict(cheap=sum(x[3] for x in choices),draws=len(choices),kept=kept,rejected=5)))

def main():
    sys.path.insert(0,str(ROOT))
    if sys.argv[1:]==["--check-limits"]:
        check_limits()
        return 0
    official, fork, port = sys.argv[1:4]
    if git("rev-parse", BASE+"^{tree}").decode().strip()!=TREE:
        raise RuntimeError("baseline tree drift")
    if git("merge-base", BASE,port).decode().strip()!=BASE:
        raise RuntimeError("port ancestry changed")
    manifest=json.loads(git("show", port+":katatank/manifest.json"))
    expected={p:v["status"] for p,v in manifest.items()}
    delta=changes(BASE,port)
    # Read actual committed objects, not working-tree files.
    objects={}
    for entry in git("ls-tree","-r","-z",port).split(b"\0"):
        if not entry: continue
        meta,path=entry.split(b"\t",1)
        mode,kind,oid=meta.decode("ascii").split()
        objects[path.decode("utf8")]={"mode":mode,"type":kind,"oid":oid}
    fingerprints={}
    invalid_records=[]
    for p,record in manifest.items():
        if not record.get("reason") or not record.get("reference"):
            invalid_records.append(p)
        if p=="katatank/manifest.json": continue # self-hash cannot be embedded
        actual=objects.get(p)
        expected_obj=record.get("object")
        if actual!=expected_obj or ("object" not in record):
            fingerprints[p]={"expected":expected_obj,"actual":actual}
    anchors=json.loads(git("show",port+":katatank/upstream_interfaces.json"))
    anchor_errors={}
    if anchors["baseline"]!=BASE: anchor_errors["baseline"]="wrong pinned baseline"
    for p,record in anchors["interfaces"].items():
        actual=git("rev-parse",BASE+":"+p).decode().strip()
        if actual!=record["oid"]: anchor_errors[p]={"expected":record["oid"],"actual":actual}
    official_fork_delta=changes(fork,official)
    upstream=changes(BASE,official)
    overlap=sorted(set(delta)&set(upstream))
    current=git("rev-parse",official).decode().strip()
    mirror=git("rev-parse",fork).decode().strip()
    report={"duel_checks":check_duels(),"base":BASE,"official":current,"fork":mirror,
            "baseline_drift":current!=BASE or mirror!=BASE,
            "changed_originals":{p:s for p,s in delta.items() if s!="A"},
            "port":git("rev-parse",port).decode().strip(),
            "fingerprint_mismatches":fingerprints,"invalid_records":invalid_records,
            "official_fork_delta":official_fork_delta,"upstream_anchor_errors":anchor_errors,
            "port_delta":delta,"upstream_delta":upstream,"overlap":overlap,
            "unregistered":{p:s for p,s in delta.items() if expected.get(p)!=s},
            "missing":{p:s for p,s in expected.items() if delta.get(p)!=s}}
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return int(bool(report["baseline_drift"] or report["changed_originals"] or report["unregistered"] or report["missing"] or overlap or fingerprints or invalid_records or official_fork_delta or anchor_errors))
if __name__=="__main__": sys.exit(main())
