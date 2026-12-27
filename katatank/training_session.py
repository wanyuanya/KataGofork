"""Local disk training journal. A single writer commits a verified checkpoint and row cursor together."""
import base64,fcntl,hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.disk_window import Record,digest
from katatank.nn_model import ROOT

def checksum(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()

def implementation():
    files=list((ROOT/"katatank").glob("*.py"))+list((ROOT/"katatank/cpp").glob("*.cpp"))
    return checksum({str(p.relative_to(ROOT)):digest(p) for p in files if not p.name.startswith("test_") and not p.stem.endswith("_smoke")})

def torch_state(device):
    import torch
    def pack(t):return base64.b64encode(t.cpu().numpy().tobytes()).decode()
    return dict(cpu=pack(torch.get_rng_state()),gpu=pack(torch.cuda.get_rng_state(device)) if device.type=="cuda" else None)

def restore_random(state,device):
    import torch
    def unpack(s):return torch.tensor(list(base64.b64decode(s,validate=True)),dtype=torch.uint8)
    torch.set_rng_state(unpack(state["cpu"]))
    if device.type=="cuda":torch.cuda.set_rng_state(unpack(state["gpu"]),device)

class Session:
    """Trusted local run only. Metadata digests detect accidental changes, not malicious editing."""
    def __init__(self,root,options=None):
        self.root=Path(root).resolve()
        if options is not None:self.root.mkdir(parents=True,exist_ok=False)
        self.path=self.root/"resume.json"
        self.options=options

    def __enter__(self):
        self.lock=open(self.root/".writer","a+b")
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.source=implementation()
            if self.options is None:
                packet=json.loads(self.path.read_bytes())
                state=packet["state"]
                if packet["sha256"]!=checksum(state) or state["schema"]!=1 or state["source"]!=self.source:
                    raise ValueError("session digest, format or code changed")
                self.options=state["options"]
                self.state=state
            else:self.state=dict(cycle=0,rows=[],seen=[],reports=[],trained=[],partial=None)
            return self
        except BaseException:
            self.lock.close()
            raise

    def __exit__(self,*exc):self.lock.close()

    def attempt(self):
        # A crash can leave files in an attempt. Only the published manifest
        # owns rows, and no subsequent process overwrites those files.
        return Path(tempfile.mkdtemp(dir=self.root,prefix="attempt-"))/"run"

    def file(self,path):
        p=Path(path).resolve()
        return dict(relative=p.relative_to(self.root).as_posix(),sha256=digest(p))

    def checked(self,record):
        p=(self.root/record["relative"]).resolve()
        if not p.is_relative_to(self.root) or digest(p)!=record["sha256"]:
            raise ValueError("session file changed")
        return p

    def trainer(self,record):
        args=self.options
        t=load_checkpoint(self.checked(record),device=args["device"],expected_config=args["model"],
            expected_optimizer=args["optimizer"],expected_batch=args["batch"],allow_v17=True)
        if (t.auxiliary,t.trajectory_auxiliary,t.optimistic,t.swa_period)!=tuple(args[k] for k in
                ("auxiliary","trajectory_auxiliary","optimistic","swa_period")):
            raise ValueError("session training profile")
        return t

    def restore_store(self,store):
        for item in self.state["rows"]:
            path=self.checked(item)
            mm=np.load(path,allow_pickle=False,mmap_mode="r")
            try:
                if mm.shape!=(item["rows"],) or mm.dtype.hasobject or not mm.dtype.names or "td" not in mm.dtype.names:
                    raise ValueError("invalid saved rows")
                dtype=mm.dtype
            finally:mm._mmap.close()
            identity=tuple(item["identity"])
            if identity in store._identities:raise ValueError("repeated session game")
            store.disk_bytes+=path.stat().st_size
            if store.disk_bytes>store.max_disk_bytes:raise ValueError("restored disk budget")
            store._identities.add(identity)
            store._records.append(Record(path,item["sha256"],item["raw_sha256"],item["rows"],identity,dtype))
        if len(store._records)!=len(self.state["seen"]):raise ValueError("session row history")
        producer=None
        for index,r in enumerate(self.state["reports"]):
            path=self.checked(r)
            record=json.loads(path.read_bytes())
            if record["cycle"]!=index or (producer is not None and record["producer_fingerprint"]!=producer):
                raise ValueError("broken producer chain")
            producer=record["next_producer_fingerprint"]
            def artifact(name,sha):
                if name not in ("gate.json","candidate.ckpt","baseline.ckpt","incumbent.ckpt","deferred.ckpt"):
                    raise ValueError("unknown training evidence")
                return self.checked(dict(relative=(path.parent/name).relative_to(self.root).as_posix(),sha256=sha))
            artifact(record["selected_checkpoint"],record["selected_sha256"])
            if record.get("gate_sha256"):
                gate=json.loads(artifact("gate.json",record["gate_sha256"]).read_bytes())
                artifact("candidate.ckpt",record["checkpoint_sha256"])
                if (gate["games"]!=record["gate_games"] or not record["gate_replay_verified"]
                        or not record["decisions_recomputed"] or gate["candidate_points"]!=record["gate_candidate_points"]
                        or gate["baseline_points"]!=record["gate_baseline_points"]):
                    raise ValueError("unverified rotation evidence")

    def publish(self,cycle,trainer,checkpoint,store,seen,trained,*,partial=None,report=None):
        rows=list(self.state["rows"])
        for r in store._records[len(rows):]:
            item=self.file(r.path)
            if item["sha256"]!=r.sha256:raise ValueError("verified rows changed before commit")
            rows.append(dict(item,raw_sha256=r.raw_sha256,rows=r.rows,identity=r.identity))
        reports=list(self.state["reports"])
        if report is not None:reports.append(self.file(report))
        if cycle!=len(reports) or len(rows)!=len(seen):raise ValueError("inconsistent session progress")
        state=dict(schema=1,options=self.options,source=self.source,cycle=cycle,reports=reports,
            checkpoint=self.file(checkpoint),samples=trainer.state["global_step_samples"],
            rng=torch_state(next(trainer.model.parameters()).device),partial=partial,
            rows=rows,seen=sorted(seen),trained=sorted(trained))
        packet=dict(state=state,sha256=checksum(state))
        tmp=self.path.with_suffix(".tmp")
        with open(tmp,"w",encoding="utf-8") as f:
            json.dump(packet,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,self.path)
        self.state=state

    def save_progress(self,folder,cycle,trainer,store,seen,trained,window,entries,baseline,steps):
        block=window.cursor//(trainer.batch_size*self.options["save_every_steps"])
        path=folder/f"progress-{block%2}.ckpt"
        save_checkpoint(trainer,path,self.options["model"],allow_v17=True)
        partial=dict(cursor=window.cursor,steps=steps,entries=entries,baseline=self.file(baseline),
                     refs=hashlib.sha256(window._refs.tobytes()).hexdigest())
        self.publish(cycle,trainer,path,store,seen,trained,partial=partial)

    def seek(self,window,steps,batch,original_samples):
        part=self.state["partial"]
        cursor=part["cursor"]
        if (type(cursor)!=int or cursor<0 or cursor>=steps*batch or cursor%(6*batch)
                or steps!=part["steps"] or self.state["samples"]!=original_samples+cursor
                or hashlib.sha256(window._refs.tobytes()).hexdigest()!=part["refs"]):
            raise ValueError("session shuffle order, progress or samples changed")
        window.cursor=cursor
