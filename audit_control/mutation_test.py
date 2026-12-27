"""Mutation tests against the independent verifier; create no persistent refs."""
import json,os,subprocess,sys,tempfile
from pathlib import Path

def run(args,env=None,data=None):
    return subprocess.check_output(args,env=env,input=data).decode().strip()

def mutate(port, edits):
    with tempfile.TemporaryDirectory() as d:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(d)/"index"),
                 GIT_AUTHOR_NAME="Audit test",GIT_AUTHOR_EMAIL="audit@example.invalid",
                 GIT_COMMITTER_NAME="Audit test",GIT_COMMITTER_EMAIL="audit@example.invalid")
        run(["git","read-tree",port],env)
        for path,data in edits.items():
            if data is None:run(["git","update-index","--force-remove",path],env)
            else:
                oid=run(["git","hash-object","-w","--stdin"],env,data)
                run(["git","update-index","--add","--cacheinfo",f"100644,{oid},{path}"],env)
        tree=run(["git","write-tree"],env)
        return run(["git","commit-tree",tree,"-p",port,"-m","synthetic audit mutation"],env)
def main():
    verifier,official,fork,port=sys.argv[1:5]
    p="katatank/PROGRESS.json"
    progress=json.loads(run(["git","show",f"{port}:{p}"]))
    progress["stages"]["selfplay_training"]["status"]="passed"
    wf=".github/workflows/katatank-audit.yml"
    original=subprocess.check_output(["git","show",f"{port}:{wf}"])
    cases=[
      ("upstream edit",{"cpp/search/searchexplorehelpers.cpp":b"// changed\n"},"upstream file modified/deleted"),
      ("weaken test",{"katatank/test_cpp_bridge.py":b"pass\n"},"frozen regression test"),
      ("missing file",{"katatank/bench_archive.py":None},"candidate path set differs"),
      ("unknown file",{"katatank/unregistered.py":b"pass\n"},"candidate path set differs"),
      ("false completion",{p:json.dumps(progress).encode()},"unapproved completion claim: selfplay_training"),
      ("skip recovery regression",{wf:original.replace(b"python -m katatank.session_smoke",b"true")},"candidate workflow changed"),
      ("remove scheduled watchdog",{".github/workflows/katatank-watch.yml":None},"candidate path set differs"),
      ("skip feedback regression",{wf:original.replace(b"python -m katatank.feedback_smoke",b"true")},"candidate workflow changed"),
      ("replace controller pin",{wf:original.replace(progress["controller_commit"].encode(),b"0"*40)},"inconsistent audit controller pin"),
    ]
    historic=json.loads(run(["git","show",f"{port}:{p}"]))
    historic["checkpoint45"]["run"]=0
    false46=json.loads(run(["git","show",f"{port}:{p}"]))
    false46["checkpoint46"]["receipt"]["watch"]=0
    refs="katatank/upstream_interfaces.json"
    anchors=json.loads(run(["git","show",f"{port}:{refs}"]))
    del anchors["interfaces"]["cpp/search/searchresults.cpp"]
    cases.extend([
      ("invented monitor evidence",{p:json.dumps(false46).encode()},"missing verified 46 receipt"),
      ("skip public search checks",{"katatank/test_public_search.py":b"pass"},"frozen regression test"),
      ("invented previous evidence",{p:json.dumps(historic).encode()},"previous run receipt changed"),
      ("missing root selection evidence",{refs:json.dumps(anchors).encode()},"broken source references"),
      ("skip rotation regression",{wf:original.replace(b"python -m katatank.rotation_smoke",b"true")},"candidate workflow changed"),
      ("replace async checks",{"katatank/test_async_search.py":b"pass"},"frozen regression test"),
    ])
    false50=json.loads(run(["git","show",f"{port}:{p}"]))
    false50["checkpoint50"]["promotion"]="passed"
    false50["checkpoint50"]["receipt"]["run"]=0
    missing=json.loads(run(["git","show",f"{port}:{refs}"]))
    del missing["interfaces"]["cpp/configs/training/selfplay1.cfg"]
    cases.extend([
      ("disable scout checks",{"katatank/test_selfplay_policy.py":b"pass"},"frozen regression test"),
      ("promote scout without evidence",{p:json.dumps(false50).encode()},"unapproved scout promotion"),
      ("invent previous candidate receipt",{p:json.dumps(false50).encode()},"missing verified 47 receipt"),
      ("omit upstream selfplay config",{refs:json.dumps(missing).encode()},"broken source references"),
    ])
    invalid=json.loads(run(["git","show",f"{port}:{p}"]))
    invalid["checkpoint51"]["promotion"]="passed"
    invalid["checkpoint51"]["receipt"]["sha"]="0"*40
    cases.extend([
      ("disable RSI guards",{"katatank/test_rsi.py":b"pass"},"frozen regression test"),
      ("invented scout receipt",{p:json.dumps(invalid).encode()},"missing verified 50 receipt"),
      ("promote a research result",{p:json.dumps(invalid).encode()},"unapproved training loop claim"),
    ])
    reports=[]
    for name,edits,expected in cases:
        bad=mutate(port,edits)
        r=subprocess.run([sys.executable,verifier,official,fork,bad],capture_output=True,text=True)
        try:errors=json.loads(r.stdout)["errors"]
        except Exception:raise RuntimeError(f"{name}: invalid verifier output: {r.stderr}")
        passed=r.returncode!=0 and any(expected in e for e in errors)
        reports.append({"case":name,"detected":passed,"errors":errors})
    print(json.dumps(reports,indent=2))
    return int(not all(r["detected"] for r in reports))
if __name__=="__main__":sys.exit(main())
