"""Read only GitHub, independently of the candidate checkout. No Actions dispatch."""
import argparse,base64,datetime,json,os,re,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

BASE="74ba865fe380a9b5805749a2feae04c693c4bda5"
REPO="repos/wanyuanya/KataGofork"
WORKFLOW=".github/workflows/katatank-audit.yml"
REQUIRED={"official-build-reference","audit","NN smoke (pipeline)","NN smoke (network)","NN smoke (optimizer)",
          "CodeQL (c-cpp)","CodeQL (python)","independent / independent",
          "independent / semantic-probes","independent / optimizer-probes","Recheck live GitHub refs"}

ARTIFACTS={"three-way-audit","independent-audit","semantic-probes-and-open-gaps",
           "independent-optimizer-probes","codeql-c-cpp","codeql-python"}

def api(path):
    cmd=["gh","api","--hostname","github.com",path]
    raw=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),env=dict(os.environ,GH_PROMPT_DISABLED="1"))
    if raw.returncode:raise RuntimeError("GitHub read failed "+path.split("?")[0])
    return json.loads(raw.stdout)

def read_heads():
    with ThreadPoolExecutor(2) as pool:
        official=pool.submit(api,"repos/lightvector/KataGo/branches/master")
        branches=api(REPO+"/branches?per_page=100")
        heads={x["name"]:x["commit"]["sha"] for x in branches}
        return dict(official=official.result()["commit"]["sha"],mirror=heads["master"],
                    candidate=heads["katatank"],controller=heads["audit-control"])

@lru_cache(maxsize=6)
def objects(repo,sha):
    # Immutable trees are fetched once per new SHA. Check all blobs, modes
    # and submodules. Tree entries themselves also include port additions.
    r=api(repo+"/git/trees/"+sha+"?recursive=1")
    if r["truncated"] or not r["tree"]:raise ValueError("incomplete GitHub tree")
    return {x["path"]:(x["mode"],x["type"],x["sha"]) for x in r["tree"] if x["type"]!="tree"}

def compare(heads):
    with ThreadPoolExecutor(3) as pool:
        up=pool.submit(objects,"repos/lightvector/KataGo",heads["official"])
        fork=pool.submit(objects,REPO,heads["mirror"])
        port=pool.submit(objects,REPO,heads["candidate"])
        a,b,c=up.result(),fork.result(),port.result()
    return dict(original_paths=len(a),added=len(set(c)-set(a)),
                mirror_changes=sorted(p for p in set(a)|set(b) if a.get(p)!=b.get(p)),
                original_changes=sorted(p for p in a if a[p]!=c.get(p)))

def observe(heads):
    result=dict(repository=REPO,heads=heads,release="BLOCKED",**compare(heads))
    def finish(status,**details):return dict(result,status=status,**details)
    if heads["official"]!=heads["mirror"] or result["mirror_changes"]:return finish("MIRROR_DRIFT")
    if heads["official"]!=BASE:return finish("BASELINE_CHANGED")
    if result["original_changes"]:return finish("ORIGINAL_CHANGED")
    sha=heads["candidate"]
    path=REPO+"/actions/runs?branch=katatank&event=push&head_sha="+sha+"&per_page=30"
    with ThreadPoolExecutor(2) as pool:
        wf=pool.submit(api,REPO+"/contents/"+WORKFLOW+"?ref="+sha)
        runs=api(path)["workflow_runs"]
        text=base64.b64decode(wf.result()["content"]).decode()
    pins=re.findall(r"katatank-independent\.yml@([0-9a-f]{40})",text)
    if pins!=[heads["controller"]]:return finish("STALE_CONTROLLER",pins=pins)
    selected=[r for r in runs if r["path"]==WORKFLOW and r["head_sha"]==sha and r["event"]=="push"]
    if not selected:return finish("MISSING_AUDIT")
    run=max(selected,key=lambda r:r["id"])
    result.update(run=run["id"],url=run["html_url"],attempt=run["run_attempt"])
    page=api(REPO+f'/actions/runs/{run["id"]}/jobs?per_page=100')
    jobs=page["jobs"]
    if len(jobs)!=page.get("total_count",len(jobs)) or len({j["name"] for j in jobs})!=len(jobs):
        return finish("AMBIGUOUS_JOBS")
    outcomes={j["name"]:j["conclusion"] or j["status"] for j in jobs}
    result.update(jobs=outcomes)
    if any(x in ("failure","cancelled","timed_out") for x in outcomes.values()):return finish("CHECK_FAILED")
    if run["status"]!="completed":return finish("PENDING")
    missing=sorted(n for n in REQUIRED if outcomes.get(n)!="success")
    if run["conclusion"]!="success" or missing:return finish("UNVERIFIED",missing=missing)
    # A successful job without its output cannot provide a current receipt.
    page=api(REPO+f'/actions/runs/{run["id"]}/artifacts?per_page=100')
    files=page["artifacts"]
    digests={}
    for item in files:
        name=item["name"]
        if name not in ARTIFACTS:continue
        if (name in digests or item["expired"] or item["size_in_bytes"]<=0 or
                item.get("workflow_run",{}).get("head_sha")!=sha or
                not re.fullmatch("sha256:[0-9a-f]{64}",item.get("digest") or "")):
            return finish("INVALID_ARTIFACT",artifact=name)
        digests[name]=item["digest"]
    if len(files)!=page["total_count"] or digests.keys()!=ARTIFACTS:
        return finish("MISSING_ARTIFACTS",missing=sorted(ARTIFACTS-digests.keys()))
    result.update(artifact_digests=digests)
    # A branch may move while the run and job endpoints are being read.
    if read_heads()!=heads:return finish("HEADS_MOVED")
    return finish("CHECKS_PASSED")

def cycle():
    try:return observe(read_heads())
    except Exception as e:
        return dict(status="READ_ERROR",error=str(e)[:180] if isinstance(e,RuntimeError) else type(e).__name__,release="BLOCKED")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    p.add_argument("--interval",type=int,default=0,help="seconds between polls, default once")
    a=p.parse_args()
    if a.interval and (a.interval<30 or not a.output):p.error("polling needs an output path and interval >=30")
    previous=None
    while True:
        start=time.monotonic()
        data=cycle()
        now=datetime.datetime.now(datetime.timezone.utc)
        payload=json.dumps(dict(data,checked_at=now.isoformat(),pid=os.getpid(),
            expires_at=(now+datetime.timedelta(seconds=max(a.interval,60)*2)).isoformat()),sort_keys=True)
        if a.output:
            path=a.output
            tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
            tmp.write_text(payload+"\n",encoding="utf-8")
            os.replace(tmp,path)
            if data!=previous:
                with path.with_suffix(".events.jsonl").open("a",encoding="utf-8") as log:log.write(payload+"\n")
            previous=data
        else:print(payload)
        if not a.interval:return 0 if data["status"]=="CHECKS_PASSED" else 1
        time.sleep(max(1,a.interval-(time.monotonic()-start)))

if __name__=="__main__":raise SystemExit(main())
