"""Reproduce power loss between committed updates with fresh interpreter processes."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile

def worker(mode,d,device):
    d=Path(d)
    from unittest.mock import patch
    sys.path.insert(0,str(Path.cwd()))
    from katatank.synchronous_training import execute
    from katatank.disk_window import DiskWindow
    from katatank.test_native_arena import fixture
    def supply(path,n,index):
        if mode=="restart":raise AssertionError("unexpected recollection")
        arena=fixture(n);arena.match.S.maxTick=48
        return arena,f"fixture{index}"
    args=["--out",str(d),"--device",device]+(
        "--archive unused --cycles 1 --games-per-mode 1 --recoverable --save-every-steps 6 "
        "--modes 2 --model b2c16 --swa-period 12 --optimizer SGD --batch 2 --min-rows 1 "
        "--depth 1 --playouts 2 --max-samples 24 --keep-rows 24 --seed 19 --threads 2").split()
    train=DiskWindow.train_next
    def checked(window,trainer):
        result=train(window,trainer)
        with open(d/"trace","a") as log:log.write(str(window.cursor)+"\n")
        if mode=="crash" and window.cursor==16:os._exit(74)
        return result
    with patch("katatank.synchronous_training.archive_arena",supply),patch.object(DiskWindow,"train_next",checked):
        execute(["--continue-run",str(d)] if mode=="restart" else args)

def main(device):
    import torch
    def read(root):
        packet=json.loads((root/"resume.json").read_bytes())
        state=packet["state"]
        if packet["sha256"]!=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest():
            raise ValueError("journal checksum")
        cp=state["checkpoint"]
        path=root/cp["relative"]
        if cp["sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError("checkpoint checksum")
        return state,torch.load(path,map_location="cpu",weights_only=True)
    with tempfile.TemporaryDirectory() as temp:
        direct=Path(temp)/"direct"
        resumed=Path(temp)/"restart"
        for mode,root,code in (("normal",direct,0),("crash",resumed,74),("restart",resumed,0)):
            p=subprocess.run([sys.executable,__file__,mode,str(root),device])
            if p.returncode!=code:raise RuntimeError(f"{mode} returned {p.returncode}")
            if mode=="crash":
                state,_=read(root)
                if state["samples"]!=12 or state["partial"]["cursor"]!=12:raise ValueError("wrong recovery boundary")
        trace=[int(x) for x in (resumed/"trace").read_text().splitlines()]
        if trace!=list(range(2,17,2))+list(range(14,25,2)):raise ValueError("committed batch repeated or lost")
        p,a=read(direct)
        q,b=read(resumed)
        if p["samples"]!=24 or q["samples"]!=24 or q["cycle"]!=1 or q["partial"] is not None:raise ValueError("incorrect progress")
        for key in ("model","swa_model","running_metrics"):
            torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
        if a["train_state"]!=b["train_state"] or a["optimizer"]["param_groups"]!=b["optimizer"]["param_groups"]:
            raise ValueError("state mismatch")
        torch.testing.assert_close(a["optimizer"]["state"],b["optimizer"]["state"],atol=0,rtol=0)
        print(json.dumps(dict(device=device,crash_after=16,recovered_at=12,samples=24,
                              exact_parameters=len(a["model"]),optimizer_slots=len(a["optimizer"]["state"]),
                              swa_snapshots=int(b["swa_model"]["n_averaged"]))))
if __name__=="__main__":
    if len(sys.argv)==4:worker(*sys.argv[1:])
    else:main(sys.argv[1] if len(sys.argv)>1 else "cpu")
