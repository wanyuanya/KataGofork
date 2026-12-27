"""Separate, generated edge cases and raw PyTorch reference. No real players."""
import json,logging,math,runpy,sys,tempfile
from pathlib import Path
from fractions import Fraction
from collections import Counter
import numpy as np
import torch
import hypothesis
from hypothesis import given,settings,strategies as st
sys.path.insert(0,str(Path.cwd()))
from katatank.gatekeeper import rotation_decision
from katatank.train_budget import allocate
from katatank.nn_model import build_model
from katatank.policy_export import export_policy
from katatank.nn_features import encode,ACTIONS
from katatank.native_arena import NativeArena

counts=Counter()
# A separate integer oracle, including the strict 99% boundary.
@settings(max_examples=240,deadline=None,derandomize=True,database=None)
@given(st.integers(1,1000),st.integers(1,20),st.integers(1,40),st.integers(0,3000),
       st.integers(0,3000),st.integers(0,3000),st.integers(0,3000))
def budget(epoch,times,ratio,balance,old,total,kept):
    state=dict(total_num_data_rows=old,train_bucket_level_at_row=old,train_bucket_level=balance)
    cap=epoch*times
    left=balance if total<=old else min(cap,balance+(total-old)*ratio)
    expected=0
    for _ in range(min(kept,cap)//epoch):
        if 100*left<=99*epoch:break
        left-=epoch
        expected+=epoch
    n,end=allocate(state,total,epoch,ratio,cap,kept)
    assert state["train_bucket_level"]==balance
    assert n==expected and end==dict(total_num_data_rows=total,train_bucket_level_at_row=total,train_bucket_level=left)
    counts["bucket"]+=1

@settings(max_examples=180,deadline=None,derandomize=True,database=None)
@given(st.lists(st.sampled_from([2,4,6]),min_size=1,max_size=8),st.data())
def rotations(modes,data):
    rows=[];means=[]
    for j,n in enumerate(modes):
        points=data.draw(st.lists(st.integers(0,2),min_size=n,max_size=n))
        means.append(Fraction(sum(points),2*n))
        for seat,p in enumerate(points):
            rows.append(dict(map_id=str(j),mode=n,seat=seat,points=p/2))
    expected=sum(means)/len(means)
    r=rotation_decision(rows)
    assert r["games"]==len(rows) and r["accepted_by_score"]==(expected>=Fraction(1,2))
    if "map_mean" in r:
        assert math.isclose(r["map_mean"],float(expected),abs_tol=1e-12)
        for n in set(modes):
            value=sum(m for m,k in zip(means,modes) if k==n)/modes.count(n)
            assert math.isclose(r["mode_means"][str(n)]["baseline"],float((Fraction(n,2)-value)/(n-1)),abs_tol=1e-12)
    for corrupted in (rows[:-1],rows+[rows[0]],rows[::-1],[dict(rows[0],points=float("nan"))]+rows[1:]):
        try:rotation_decision(corrupted)
        except ValueError:pass
        else:raise AssertionError("bad rotation accepted")
        counts["rotation_corruptions"]+=1
    counts["rotations"]+=1

def seeded_validation(root):
    # Use the official reader twice after disturbing both global RNGs.
    from katago.train import data_processing_pytorch as dp,modelconfigs as configs
    cfg=configs.get_config("b2c16")
    n=128;side=9
    rng=np.random.default_rng(712)
    file=root/"v.npz"
    np.savez(file,binaryInputNCHWPacked=rng.integers(256,size=(n,configs.get_num_bin_input_features(cfg),11),dtype=np.uint8),
             globalInputNC=np.ones((n,configs.get_num_global_input_features(cfg)),np.float32),
             globalTargetsNC=np.zeros((n,64),np.float32),policyTargetsNCMove=rng.random((n,2,82)),
             scoreDistrN=np.zeros((n,222)),valueTargetsNCHW=rng.random((n,5,9,9)))
    def read(seed):
        batches=list(dp.read_npz_training_data([str(file)],16,1,0,side,torch.device("cpu"),True,False,cfg,seed=seed))
        assert len(batches)==8
        return {k:torch.cat([b[k] for b in batches]) for k in ("binaryInputNCHW","globalInputNC","policyTargetsNCMove")}
    a=read(0)
    torch.rand(311);np.random.random(53)
    b=read(0);c=read(99)
    for k in a:
        assert torch.equal(a[k],b[k]) and not torch.equal(a[k],c[k]),k
    counts["seeded_validation_rows"]=n

def final_policy(root):
    # Independent scalar oracle for the compiled default, no-LCB branch.
    from katatank.child_selection import build_selection,Params,Input
    import ctypes as C
    lib=build_selection(root)
    params=Params(3.,1.,0.,0.,0.,0.,0.)
    rng=np.random.default_rng(611)
    for j in range(96):
        n=int(rng.integers(1,31))
        weights=rng.integers(1,[3,8,125,55000][j%4],size=n)
        priors=rng.dirichlet(np.ones(n)).astype(np.float32).astype(float)
        utility=rng.uniform(-1,1,size=n)
        scale=float(rng.uniform(0.1,30))
        inputs=(Input*n)()
        for i in range(n):
            inputs[i]=Input(visits=int(weights[i]),edgeVisits=int(weights[i]),weight=float(weights[i]),
                utility=float(utility[i]),policy=priors[i],totalWeight=float(sum(weights)),scale=scale,
                parentWeightPerVisit=1.,existing=1,countEdgeVisit=1,white=1,root=1)
        actual=(C.c_int16*n)()
        assert lib.kt_final_policy(C.byref(params),inputs,n,actual)==0
        best=int(np.argmax(weights-1+2*priors))
        winner=scale*priors[best]/(1+weights[best])+utility[best]
        values=weights.astype(float)
        for i in range(n):
            if i!=best and winner>utility[i]:
                inverse=max(0,scale*priors[i]/(winner-utility[i])-1)
                values[i]=math.ceil(min(weights[i],inverse))
        values[values<min(1.,max(values)/64)]=0
        values*=max(1.,10./max(values))
        values*=min(1.,30000./max(values))
        np.testing.assert_array_equal(actual,np.floor(values+.5))
        counts["compiled_root_targets"]+=1

def public_policy(root):
    model=build_model("b7c96h3tfrs-fson-silu-ktq").eval()
    path=root/"agent.py"
    info=export_policy(model,path)
    assert path.stat().st_size==info["bytes"]<=10_000_000
    ns=runpy.run_path(str(path))
    worst=0.
    for n in (2,4,6):
        mp=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
        a=NativeArena(mp,[dict(x=250+i*170,y=320,angle=.1*i) for i in range(n)],["assault"]*n,seed=19)
        for t in (0,60,68):
            while a.tick<t:a.advance([dict(fire=True)]*n)
            for i in range(n):
                o,c=a.observation(i)
                x,g,mask,cell,prep=encode(a,i)
                with torch.inference_mode():
                    raw=model(torch.from_numpy(x[None]),torch.from_numpy(g[None]))[0][0]
                # Index the original model output directly, without adapter.forward.
                y=raw[0,:len(ACTIONS),-1 if prep else cell].numpy()
                z=ns["policy_logits"](o,c)
                assert np.array_equal(np.isfinite(z),mask)
                np.testing.assert_allclose(z[mask],y[mask],rtol=2e-5,atol=5e-5)
                worst=max(worst,float(np.max(np.abs(y[mask]-z[mask]))))
                assert ns["agent"](o,c)==ACTIONS[int(np.argmax(np.where(mask,y,-np.inf)))]
                counts["public_policy_rows"]+=1
    return dict(max_abs=worst,export_bytes=info["bytes"])

if __name__=="__main__":
    torch.manual_seed(919);torch.set_num_threads(2)
    # Generated row regressions exercise the upstream warning path.
    logging.disable(logging.WARNING)
    try:budget()
    finally:logging.disable(logging.NOTSET)
    rotations()
    with tempfile.TemporaryDirectory() as d:
        result=public_policy(Path(d))
        seeded_validation(Path(d))
        final_policy(Path(d))
    print(json.dumps(dict(hypothesis=hypothesis.__version__,**counts,**result,scope="offline, no promotion")))
