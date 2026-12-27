"""Offline drift regressions for the read-only GitHub watcher."""
import base64,unittest
from unittest.mock import patch
import live_watch as watch

class TestLiveWatch(unittest.TestCase):
    def setUp(self):
        self.heads=dict(official=watch.BASE,mirror=watch.BASE,controller="1"*40,candidate="2"*40)
        self.jobs=[dict(name=n,conclusion="success") for n in sorted(watch.REQUIRED)]
        self.runs=[dict(id=9,head_sha="2"*40,event="push",status="completed",conclusion="success",
                        html_url="fixture",run_attempt=1,path=watch.WORKFLOW)]
        self.objects={"original":1}
        self.artifacts=[dict(name=n,expired=False,size_in_bytes=300,workflow_run=dict(head_sha="2"*40),
                            digest="sha256:"+"9"*64) for n in sorted(watch.ARTIFACTS)]
        def api(path):
            if "/contents/" in path:
                return dict(content=base64.b64encode(("katatank-independent.yml@"+"1"*40).encode()))
            if "/artifacts" in path:return dict(artifacts=self.artifacts,total_count=len(self.artifacts))
            if "/jobs" in path:return dict(jobs=self.jobs)
            if "/actions/runs?" in path:return dict(workflow_runs=self.runs)
            raise AssertionError(path)
        for name,fn in (("api",api),("read_heads",lambda:self.heads),
                        ("objects",lambda repo,sha:self.objects if sha=="2"*40 else {"original":1})):
            ctx=patch.object(watch,name,fn)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_ref_changes(self):
        def status(**changes):return watch.observe(dict(self.heads,**changes))["status"]
        self.assertEqual(status(),"CHECKS_PASSED")
        self.assertEqual(status(official="9"*40),"MIRROR_DRIFT")
        self.assertEqual(status(official="8"*40,mirror="8"*40),"BASELINE_CHANGED")
        self.assertEqual(status(controller="3"*40),"STALE_CONTROLLER")
        self.assertEqual(status(candidate="3"*40),"MISSING_AUDIT")
        self.objects.clear()
        self.assertEqual(status(),"ORIGINAL_CHANGED")

    def test_receipts(self):
        for edit in [dict(expired=True),dict(workflow_run=dict(head_sha="0"*40)),dict(size_in_bytes=0),dict(digest="")]:
            with patch.dict(self.artifacts[0],edit):self.assertEqual(watch.cycle()["status"],"INVALID_ARTIFACT")
        self.artifacts.append(self.artifacts[0])
        self.assertEqual(watch.cycle()["status"],"INVALID_ARTIFACT")
        self.artifacts.pop()
        self.artifacts.pop()
        self.assertEqual(watch.cycle()["status"],"MISSING_ARTIFACTS")
        self.jobs.append(self.jobs[0])
        self.assertEqual(watch.cycle()["status"],"AMBIGUOUS_JOBS")

    def test_jobs_and_race(self):
        self.jobs[0]["conclusion"]="skipped"
        self.assertEqual(watch.cycle()["status"],"UNVERIFIED")
        self.jobs[0]["conclusion"]="failure"
        self.assertEqual(watch.cycle()["status"],"CHECK_FAILED")
        self.jobs[0]["conclusion"]="success"
        self.runs[0]["status"]="in_progress"
        self.assertEqual(watch.cycle()["status"],"PENDING")
        self.runs[0]["status"]="completed"
        with patch.object(watch,"read_heads",side_effect=[self.heads,{}]):
            self.assertEqual(watch.cycle()["status"],"HEADS_MOVED")
        with patch.object(watch,"read_heads",side_effect=TimeoutError()):
            self.assertEqual(watch.cycle()["status"],"READ_ERROR")

if __name__=="__main__":unittest.main()
