"""Compare continuous training to a process restart and extension on synthetic fixtures."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from katatank.synchronous_training import execute
from katatank.training_session import Session
from katatank.test_native_arena import fixture

def synthetic(path,n,index):
    a=fixture(n);a.match.S.maxTick=48
    return a,"map-"+str(index)

def arguments(d,cycles):
    return ["--out",str(d),"--cycles",str(cycles)]+(
        "--archive unused --recoverable --games-per-mode 1 --modes 2 --model b2c16 "
        "--optimizer AdamW --batch 2 --seed 81 --swa-period 12 --playouts 2 --depth 1 "
        "--min-rows 1 --max-samples 24 --keep-rows 48 --save-every-steps 6 --shuffle-workers 2 "
        "--shuffle-waves 2 --auxiliary --trajectory-auxiliary --optimistic").split()

class SessionSmoke(unittest.TestCase):
    def test_continue(self):
        import torch
        with tempfile.TemporaryDirectory() as temp,patch("katatank.synchronous_training.archive_arena",synthetic):
            root=Path(temp)/"resumed"
            ref,ref_rows=execute(arguments(Path(temp)/"reference",2))
            original=Session.save_progress
            def stop(self,*args):
                original(self,*args)
                if self.state["samples"]==12:raise InterruptedError("test interruption")
            with patch.object(Session,"save_progress",stop),self.assertRaises(InterruptedError):
                execute(arguments(root,1))
            resume=["--continue-run",str(root)]
            with Session(root) as s:
                self.assertEqual(s.state["partial"]["cursor"],12)
                with self.assertRaises(BlockingIOError):
                    with Session(root):pass
            with patch("katatank.synchronous_training.archive_arena",side_effect=AssertionError("replayed collection")):
                first,rows=execute(resume)
            self.assertEqual(rows[0]["resumed_at_step"],6)
            self.assertEqual(first.state["global_step_samples"],24)
            with self.assertRaisesRegex(ValueError,"target reached"):execute(resume)
            final,more=execute(resume+["--extend","1"])
            self.assertEqual([r["window_rows"] for r in rows+more],[24,48])
            for r,s in zip(ref_rows,rows+more):
                for k in ("cycle","seed","raw_before","raw_after","producer_fingerprint","next_producer_fingerprint","selected_samples"):
                    self.assertEqual(r[k],s[k],k)
            self.assertEqual(final.state,ref.state)
            for k in ("model","swa_model"):
                torch.testing.assert_close(getattr(final,k).state_dict(),getattr(ref,k).state_dict(),rtol=0,atol=0)
            actual=final.optimizer.state_dict()
            expected=ref.optimizer.state_dict()
            self.assertEqual(actual["param_groups"],expected["param_groups"])
            torch.testing.assert_close(actual["state"],expected["state"],rtol=0,atol=0)
            with Session(root) as s:
                self.assertEqual(len(s.state["reports"]),2)
                with s.checked(s.state["rows"][0]).open("ab") as f:f.write(b"x")
                with self.assertRaisesRegex(ValueError,"file changed"):s.checked(s.state["rows"][0])
            path=root/"resume.json"
            packet=json.loads(path.read_bytes())
            packet["state"]["cycle"]=0
            path.write_text(json.dumps(packet))
            with self.assertRaisesRegex(ValueError,"session digest"):execute(resume)
            print("EXACT_DISK_RESTART_AND_EXTENSION",final.state["global_step_samples"],flush=True)

if __name__=="__main__":unittest.main(verbosity=2)
