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

def main():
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
    report={"base":BASE,"official":current,"fork":mirror,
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
