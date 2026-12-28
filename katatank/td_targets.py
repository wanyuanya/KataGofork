"""Original KataGo TD mixture and loss, adapted to fixed tank seat perspective.

Tank timing uses a provisional effective area of 19*19 (raster area), not
a claim that the original Go turn horizon is optimal at 15 decisions/s.
No fake score, ownership, lead, or Q targets.
"""
import ctypes as C
from pathlib import Path
import subprocess
import numpy as np
from katatank.node_stats_bridge import ROOT

SOURCE="cpp/dataio/trainingwrite.cpp"
OID="8a77a7efc101252bf66ae3f16a36f65fc0d71294"

def build_td(directory):
    d=Path(directory).resolve();d.mkdir(parents=True,exist_ok=True)
    p=ROOT/SOURCE
    if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(p)],text=True).strip()!=OID:
        raise RuntimeError("original training writer drift")
    lines=p.read_text().splitlines(keepends=True)
    body="".join(lines[411:448])
    if not body.startswith("static void fillValueTDTargets(") or not body.rstrip().endswith("}"):
        raise RuntimeError("TD function boundary")
    cpp=d/"upstream_td.cpp"
    cpp.write_text(r'''
#include <vector>
using std::vector;
enum Player {P_WHITE,P_BLACK};
struct ValueTargets {double win,loss,noResult,score;};
namespace NNPos {constexpr int MAX_BOARD_AREA=361,EXTRA_SCORE_DISTR_RADIUS=60;}
'''+body+r'''
extern "C" void kt_td(const double* values,int n,int idx,double factor,float* out) {
 vector<ValueTargets> v;
 v.reserve(n);
 for(int i=0;i<n;i++)v.push_back({values[3*i],values[3*i+1],values[3*i+2],0.});
 fillValueTDTargets(v,idx,P_WHITE,factor,out);
}
''')
    lib=d/"libkt_td.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-Wno-sign-compare","-shared","-fPIC",str(cpp),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib))
    dll.kt_td.argtypes=[C.POINTER(C.c_double),C.c_int,C.c_int,C.c_double,C.POINTER(C.c_float)]
    dll.kt_td.restype=None
    return dll

def factors(area):
    if type(area)!=int or area<=0:raise ValueError("positive effective area required")
    # Exact original constants, trainingwrite.cpp 578-580.
    return tuple(1/(1+area*c) for c in (.176,.056,.016))

def mixture(dll,values,index,factor):
    v=np.ascontiguousarray(values,dtype=np.float64)
    if v.ndim!=2 or v.shape[1]!=3 or not 0<=index<len(v) or not 0<=factor<=1 or not np.isfinite(v).all() or (v<0).any() or not np.allclose(v.sum(1),1,atol=1e-6,rtol=0):
        raise ValueError("invalid value trajectory")
    out=(C.c_float*4)()
    dll.kt_td(v.ctypes.data_as(C.POINTER(C.c_double)),len(v),index,factor,out)
    return np.array(out[:3],np.float32)

def targets(dll,data,area):
    from katatank.search_data import SCHEMA,SCOUT_SCHEMA,LIMIT_SCHEMA
    if data["schema"] not in (SCHEMA,SCOUT_SCHEMA,LIMIT_SCHEMA) or data["source"]!="simultaneous_marginal_search":raise ValueError("search provenance")
    if data["schema"] in (SCOUT_SCHEMA,LIMIT_SCHEMA):
        from katatank.selfplay_policy import PROFILE
        if data.get("profile")!=PROFILE or "move_weights" not in data:raise ValueError("missing exploration evidence")
    values=np.asarray(data["root_values"],np.float64)
    points=np.asarray(data["terminal_points"],np.float64)/100
    seat=np.asarray(data["seat"]);tick=np.asarray(data["tick"]);joint=np.asarray(data["joint_replay"])
    n=len(points);m=len(seat);steps=len(joint)
    if n not in (2,4,6) or values.shape!=(steps,n,2) or joint.shape!=(steps,n) or not steps or not m or tick.shape!=(m,) or seat.dtype.kind not in "iu" or tick.dtype.kind not in "iu" or joint.dtype.kind not in "iu":
        raise ValueError("trajectory shape")
    if not np.isfinite(values).all() or not np.isfinite(points).all() or (points<0).any() or (points>1).any() or abs(points.sum()-n/2)>1e-5:
        raise ValueError("invalid points or search value")
    if (tick<0).any() or (tick%4!=0).any() or (tick//4>=steps).any() or (seat<0).any() or (seat>=n).any() or len(set(zip(tick.tolist(),seat.tolist())))!=m:
        raise ValueError("row identity")
    if set(zip((tick//4).tolist(),seat.tolist()))!=set(zip(*np.where(joint>=0))):
        raise ValueError("missing active decision rows")
    # After elimination, placement may depend on tie breaks; do not use
    # the network's unevaluated dead-seat values. Stop at last real search
    # row for that seat, then append its actual terminal outcome.
    result=np.empty((m,3,3),np.float32)
    for i in range(n):
        rows=np.flatnonzero(seat==i);rows=rows[np.argsort(tick[rows])]
        if not len(rows):raise ValueError("missing seat")
        if not np.array_equal(tick[rows]//4,np.arange(len(rows))):raise ValueError("seat history not contiguous")
        wl=values[tick[rows]//4,i,0];nr=values[tick[rows]//4,i,1]
        if np.any(np.abs(nr)>1e-7) or np.any(np.abs(wl)>1+1e-6):raise ValueError("unsupported utility semantics")
        w=(np.clip(wl,-1,1)+1)/2
        seq=np.column_stack((w,1-w,np.zeros_like(w)))
        seq=np.vstack((seq,[points[i],1-points[i],0.]))
        for j,row in enumerate(rows):
            for k,f in enumerate(factors(area)):result[row,k]=mixture(dll,seq,j,f)
    return result

def td_loss(model,data,td):
    import torch
    from katatank.nn_model import forward,verify
    verify()
    from katago.train.metrics_pytorch import Metrics
    device=next(model.parameters()).device
    sp,g,l,i,p=[torch.from_numpy(data[k]).to(device) for k in ("spatial","global_input","legal","cell","prep")]
    _,_,raw=forward(model,sp,g,l,i,p)
    output=model.postprocess_output(raw)[0][2]
    target=torch.as_tensor(td,dtype=output.dtype,device=device)
    if target.shape!=output.shape or not torch.isfinite(target).all() or (target<0).any() or not torch.allclose(target.sum(2),torch.ones_like(target[:,:,0]),atol=1e-6,rtol=0):raise ValueError("invalid TD target")
    weight=torch.ones(output.shape[0],device=device)
    # Original method (KL, 1.20 coefficient). No alternate loss formula.
    return Metrics(1,model).loss_td_value_samplewise(output,target,weight,weight).sum(1).mean()
