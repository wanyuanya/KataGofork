"""Offline feedback and budget checks, with the supplied native referee."""
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
from katatank.session_smoke import arguments
from katatank.synchronous_training import execute
from katatank.test_native_arena import fixture
from katatank.train_budget import allocate

def arena(path,n,index):
    a=fixture(n)
    a.match.S.maxTick=24 if index<20 else 8
    return a,f"{n}-{index}"

class RotationSmoke(unittest.TestCase):
    def test_budget(self):
        n,state=allocate(None,12,12,1,48,96)
        self.assertEqual(n,12)
        n,state=allocate(state,24,12,1,48,96)
        self.assertEqual(n,12)
        self.assertEqual(allocate(state,24,12,1,48,96)[0],0)
        self.assertEqual(allocate(state,2400,12,1,48,96)[0],48)
        self.assertEqual(allocate(state,4,12,1,48,96)[1]["train_bucket_level_at_row"],4)
        with self.assertRaises(ValueError):allocate(state,24,12,float("nan"),48,96)

    def test_rotations(self):
        with tempfile.TemporaryDirectory() as d,patch("katatank.synchronous_training.archive_arena",arena):
            root=Path(d)/"rotations"
            args=arguments(root,1)
            args[args.index("--modes")+1:args.index("--modes")+2]=["2","4","6"]
            args+=["--root-policy","--epoch-samples","12","--gate-maps","1","--gate-map-start","20",
                   "--max-train-per-data","0.01","--nn-cache-power","5","--leaf-batch","2"]
            tr,rows=execute(args)
            r=rows[0]
            self.assertTrue(r["decisions_recomputed"])
            self.assertTrue(r["root_policy"] and tr.state["tank_root_policy"])
            self.assertEqual(r["gate_games"],12)
            self.assertEqual(set(r["gate_mode_means"]),{"2","4","6"})
            self.assertEqual(r["trained_samples"],12)
            self.assertEqual(r["status"],"LOCAL_GATE_BASELINE")
            self.assertGreater(r["nn_cache_hits"],0)
            self.assertEqual(len(tr.state["tank_train_maps"]),3)
            self.assertEqual(len(tr.state["tank_gate_maps"]),3)
            resume=["--continue-run",str(root),"--extend","1"]
            tr2,more=execute(resume)
            self.assertEqual(more[0]["status"],"COLLECT_MORE_ROWS")
            self.assertEqual(tr2.state["global_step_samples"],0)
            self.assertEqual(len(tr2.state["tank_train_maps"]),6)
            self.assertEqual(tr2.state["tank_train_bucket"]["total_num_data_rows"],144)
            gate=next(root.glob("attempt-*/run/cycle-0000/gate.json"))
            payload=json.loads(gate.read_bytes())
            self.assertEqual([r["seat"] for r in payload["results"]],[i for n in (2,4,6) for i in range(n)])
            payload["results"][0]["decisions_sha256"]="f"*64
            gate.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,"file changed"):execute(resume)
            print("ROTATIONS",r["gate_games"],"HITS",r["nn_cache_hits"],"TAMPER_REJECTED",flush=True)

if __name__=="__main__":unittest.main(verbosity=2)
