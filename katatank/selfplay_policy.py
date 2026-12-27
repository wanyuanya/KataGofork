"""The original KataGo root-noise and move-temperature algorithms for tank self-play.

A joint decision is a turn on the 19 x 19 feature grid. Give each seat and
purpose an independent reproducible Rand stream, including after recovery.
No noise is added to a cached evaluation, an internal node or a gate game.
"""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
from katatank.nn_features import ACTION_COUNT,POS_LEN
from katatank.nn_model import ROOT

SOURCES={
    "cpp/configs/training/selfplay1.cfg": "100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb",
    "cpp/core/bsearch.h": "dbdc1800592802185dd7a57f3545c8ba97c8fb35",
    "cpp/core/global.cpp": "df6a560e5dc2a60dbd5181b0b4f876eac8711a59",
    "cpp/core/global.h": "455cced8ad16f53f486852b796c9bbc9d5fc3c1d",
    "cpp/core/hash.h": "bbfb8c0dd7149ad970603f090f2c54b40a0215cf",
    "cpp/core/md5.cpp": "22db3e6165a8cdf7965e6826515cb6f2daddf806",
    "cpp/core/md5.h": "10826f0b26fe7f1cd8cd83b65d15d58624f922ca",
    "cpp/core/os.h": "49192dbece53950fbd146b98170df8ea69ae6f69",
    "cpp/core/rand.cpp": "16ebce2f0426cd9112a8c60ce44bad00f9417c7e",
    "cpp/core/rand.h": "37c1e7ea6b975f2c7725b0b88287a7d37bcbc10e",
    "cpp/core/rand_helpers.h": "d0178ede2a5414c8d7da126d0b5b165e2bcb6a32",
    "cpp/core/sha2.cpp": "38c8070f542fc272e40f6f73eb594bef8d399e4d",
    "cpp/core/sha2.h": "ae40447bfb3b70a5260cc0fe880e504d37f69be6",
    "cpp/core/test.h": "983978e4cdf76cf5ba6f0887683c9e69b8ede9d1",
    "cpp/core/timer.h": "c2ee19d087e3fb293606f53c90a45a50a27e45fc",
    "cpp/search/searchhelpers.cpp": "45c467c60df3667795e88111a7c7c3a6e50c3d0c",
    "cpp/search/searchparams.cpp": "17075ef29510328e10bbc9381b2e763559c685ae"
}
PROFILE="selfplay1-scout-v1"

@lru_cache(maxsize=1)
def settings():
    for path,oid in SOURCES.items():
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",path],text=True).strip()!=oid:
            raise RuntimeError("self-play input changed: "+path)
    cfg=(ROOT/"cpp/configs/training/selfplay1.cfg").read_text()
    options=dict(re.findall(r"^([a-zA-Z0-9]+)\s*=\s*([^\s#]+)",cfg,re.M))
    for flag in ("rootNoiseEnabled","fpuParentWeightByVisitedPolicy","useLcbForSelection","useNonBuggyLcb"):
        if options[flag]!="true":raise ValueError("unsupported self-play setting: "+flag)
    keys=("rootDirichletNoiseTotalConcentration","rootDirichletNoiseWeight","rootPolicyTemperature",
          "rootPolicyTemperatureEarly","chosenMoveTemperatureHalflife","chosenMoveTemperatureEarly",
          "chosenMoveTemperature","rootDesiredPerChildVisitsCoeff","cpuctExploration","cpuctExplorationLog",
          "fpuParentWeightByVisitedPolicyPow","rootFpuReductionMax","fpuReductionMax","numVirtualLossesPerThread",
          "lcbStdevs","minVisitPropForLCB","chosenMoveSubtract","chosenMovePrune")
    return {key:float(options[key]) for key in keys}

@lru_cache(maxsize=1)
def native():
    cfg=settings()
    lines=(ROOT/"cpp/search/searchhelpers.cpp").read_text().splitlines(keepends=True)
    helpers="".join(lines[11:151]+lines[559:564])
    apply="".join(lines[176:212])
    fields="".join(f"double {k}={v};\n" for k,v in cfg.items())
    cpp=r"""
#include "core/rand.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
namespace KTPolicy {
using namespace std;
struct Board { static constexpr int MAX_ARR_SIZE=NUM_ACTIONS; };
struct NNPos { static constexpr int MAX_NN_POLICY_SIZE=NUM_ACTIONS; };
struct SearchParams {
""" + fields + r"""
 bool rootNoiseEnabled=true;
};
struct Search {
 struct { int turn; int getCurrentTurnNumber() const {return turn;} } rootHistory;
 struct { int x_size=GRID_LEN,y_size=GRID_LEN; } rootBoard;
 SearchParams searchParams;
 static uint32_t chooseIndexWithTemperature(Rand&,const double*,int,double,double,double*);
 static void computeDirichletAlphaDistribution(int,const float*,double*);
 static void addDirichletNoise(const SearchParams&,Rand&,int,float*);
 double interpolateEarly(double,double,double) const;
 void perturb(Rand& rng,float* noisedPolicyProbs) {
   struct { Rand& rand; } thread{rng};
   int policySize=NUM_ACTIONS;
""" + apply + r"""
 }
};
""" + helpers + r"""
extern "C" __attribute__((visibility("default"))) int kt_policy(const char* stream,int turn,float* prior,const double* weights,double* processed) {
 try {
    Rand rng(stream);
    Search s;
    s.rootHistory.turn=turn;
    if(prior!=nullptr){s.perturb(rng,prior);return 0;}
    const auto& p=s.searchParams;
    double temp=s.interpolateEarly(p.chosenMoveTemperatureHalflife,p.chosenMoveTemperatureEarly,p.chosenMoveTemperature);
    // searchparams.cpp:59, chosenMoveTemperatureOnlyBelowProb is not overwritten by selfplay1.cfg.
    return Search::chooseIndexWithTemperature(rng,weights,NUM_ACTIONS,temp,1.0,processed);
 } catch(...) {return -1;}
}
}
"""
    with tempfile.TemporaryDirectory() as td:
        src=Path(td)/"training_policy.cpp"
        src.write_text(cpp)
        lib=src.with_suffix(".so")
        subprocess.run(["g++","-std=c++17","-O2","-fPIC","-shared","-ffunction-sections","-fdata-sections",
            "-fvisibility=hidden","-Wl,--gc-sections","-Wl,-z,defs","-I",str(ROOT/"cpp"),
            f"-DNUM_ACTIONS={ACTION_COUNT}",f"-DGRID_LEN={POS_LEN}",str(src),
            *(str(ROOT/p) for p in SOURCES if p.startswith("cpp/core/") and p.endswith(".cpp")),"-o",str(lib)],check=True)
        dll=C.CDLL(str(lib))
    dll.kt_policy.argtypes=[C.c_char_p,C.c_int,C.POINTER(C.c_float),C.POINTER(C.c_double),C.POINTER(C.c_double)]
    dll.kt_policy.restype=C.c_int
    return dll

def stream(seed,tick,seat,purpose):
    if (type(seed)!=int or not 0<=seed<2**63 or type(tick)!=int or not 0<=tick<7200 or tick%4
            or type(seat)!=int or not 0<=seat<6):raise ValueError("invalid decision identity")
    return f"{PROFILE}/{seed}/{tick}/{seat}/{purpose}".encode()

def noisy_policy(p,legal,seed,tick,seat):
    key=stream(seed,tick,seat,"noise")
    x=np.array(p,dtype=np.float32,copy=True,order="C")
    if (x.shape!=(ACTION_COUNT,) or legal.shape!=x.shape or legal.dtype!=np.bool_ or not np.isfinite(x).all()
            or (x<0).any() or x[~legal].any() or abs(float(x.sum())-1.)>1e-6):raise ValueError("invalid prior")
    x[~legal]=-1 # KataGo's illegal sentinel. A legal zero can receive noise.
    if native().kt_policy(key,tick//4,x.ctypes.data_as(C.POINTER(C.c_float)),None,None):
        raise RuntimeError("native exploration failed")
    x[~legal]=0
    if not np.isfinite(x).all() or (x<0).any() or abs(float(x.sum())-1.)>1e-6:raise ValueError("invalid noisy policy")
    y=x.astype(np.float64)
    return y/y.sum()

def choose(weights,seed,tick,seat):
    key=stream(seed,tick,seat,"play")
    x=np.ascontiguousarray(weights,dtype=np.float64)
    if x.shape!=(ACTION_COUNT,) or not np.isfinite(x).all() or (x<0).any() or x.max()<=0 or x.max()>1e8:
        raise ValueError("invalid selection weights")
    processed=np.empty_like(x)
    ptr=C.POINTER(C.c_double)
    idx=native().kt_policy(key,tick//4,None,x.ctypes.data_as(ptr),processed.ctypes.data_as(ptr))
    if not 0<=idx<ACTION_COUNT or x[idx]<=0:raise RuntimeError("invalid native move")
    return idx,processed

def configure(search,seed):
    stream(seed,0,0,"check")
    if search.root is not None:raise ValueError("search already started")
    cfg=settings()
    search.scout_only=True
    search.selfplay_seed=seed
    search.fp.fpuParentWeightByVisitedPolicy=1
    for name in ("rootFpuReductionMax","fpuReductionMax","fpuParentWeightByVisitedPolicyPow"):
        setattr(search.fp,name,cfg[name])
    for name in ("numVirtualLossesPerThread","rootDesiredPerChildVisitsCoeff"):
        setattr(search.sp,name,cfg[name])
    search.cpuct=(cfg['cpuctExploration'],cfg['cpuctExplorationLog'],search.cpuct[2])
