"""Compile the entire original recomputeNodeStats and concurrent update body.
The game-specific score/derivative hooks are explicit caller inputs.
This is an isolated native boundary, not the upstream Search executable.
"""
import ctypes as C
import math
from pathlib import Path
import subprocess
from katatank.node_stats_bridge import generate,exact_slice,ROOT

class Params(C.Structure):
    _fields_=[(k,C.c_double) for k in (
        "valueWeightExponent","noisePruneUtilityScale","noisePruningCap","chosenMoveSubtract","chosenMovePrune",
        "winLossUtilityFactor","noResultUtilityForWhite","subtreeValueBiasFactor","subtreeValueBiasWeightExponent",
        "uncertaintyExponent","uncertaintyCoeff","uncertaintyMaxWeight","patternBonus")]+[
        ("evalCacheMinVisits",C.c_int64),("visitCap",C.c_int64)]+[(k,C.c_int) for k in (
        "useNoisePruning","rootNoiseEnabled","useUncertainty","useEvalCache","useGraphSearch","isRoot","white","supportsShorttermError","forceNonTerminal","enableBias")]
class Child(C.Structure):
    _fields_=[("visits",C.c_int64),("edgeVisits",C.c_int64)]+[(k,C.c_double) for k in (
        "winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg",
        "utilityAvg","utilitySqAvg","weightSum","weightSqSum","policy")]
class Direct(C.Structure):
    _fields_=[(k,C.c_float) for k in ("whiteWinProb","whiteLossProb","whiteNoResultProb","whiteScoreMean","whiteScoreMeanSq","whiteLead","shorttermWinlossError","shorttermScoreError")]
class Cache(C.Structure):
    _fields_=[(k,C.c_float) for k in ("avgWinLoss","avgNoResult","avgScoreMean","avgLead","cacheWeight")]
Score=C.CFUNCTYPE(C.c_double,C.c_double,C.c_double)
Derivative=C.CFUNCTYPE(C.c_double,C.c_double)
FIELDS=("visits","winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg","utilitySqAvg","weightSum","weightSqSum","dirtyCounter","biasDelta","biasWeight","capSize")
DEPS={
 "cpp/search/distributiontable.h":"4866f200e57889052ecec41cf4407be93cf4e538",
 "cpp/search/distributiontable.cpp":"81168464b296d4e117e9fc84d575d57cc311b80a",
 "cpp/core/fancymath.h":"5155450ac95f79198425ddd412e98c4f5d45157d",
 "cpp/core/fancymath.cpp":"4481ae4636bf4a191d748dc663041aca7bfd010c",
 "cpp/search/search.cpp":"739bbe61fb2556fb71a5c77335f1c1cd664dc817",
 "cpp/search/searchhelpers.cpp":"45c467c60df3667795e88111a7c7c3a6e50c3d0c",
 "cpp/search/evalcache.h":"5b13115c9ae4265a16b4b2162e5836ebcdd701d2",
 "cpp/search/subtreevaluebiastable.h":"669897841277dbd733e653c228693da5f853115c",
}
def build_recompute(directory):
    d=Path(directory).resolve();generate(d)
    for path,oid in DEPS.items():
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
            raise RuntimeError("upstream blob mismatch: "+path)
    def sl(p,a,b):return "".join((ROOT/p).read_text().splitlines(keepends=True)[a-1:b])
    blocks={
        "recompute_math.inc":sl("cpp/core/fancymath.cpp",11,116),
        "recompute_stats.inc":exact_slice("cpp/search/searchnode.h",93,106,"struct MoreNodeStats {","};")+exact_slice("cpp/search/searchnode.h",109,142,"struct SearchChildPointer {","};")+sl("cpp/search/searchnode.h",182,194),
        "recompute_stats_impl.inc":exact_slice("cpp/search/searchnode.cpp",66,73,"MoreNodeStats::MoreNodeStats()","{}")+exact_slice("cpp/search/searchnode.cpp",79,100,"SearchChildPointer::SearchChildPointer():","}")+sl("cpp/search/searchnode.cpp",106,115),
        "recompute_body.inc":exact_slice("cpp/search/searchupdatehelpers.cpp",114,136,"double Search::computeWeightFromNNOutput(","}")+exact_slice("cpp/search/searchupdatehelpers.cpp",139,425,"void Search::updateStatsAfterPlayout(","}")+exact_slice("cpp/search/searchupdatehelpers.cpp",428,565,"void Search::downweightBadChildrenAndNormalizeWeight(","}")+sl("cpp/search/searchhelpers.cpp",259,264),
        "recompute_distribution.inc":sl("cpp/search/search.cpp",133,139),
    }
    for name,body in blocks.items():(d/name).write_text(body)
    lib=d/"libkt_recompute.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC","-pthread","-I",str(d),"-I",str(ROOT/"cpp"),str(ROOT/"katatank/cpp/recompute_bridge.cpp"),str(ROOT/"cpp/search/distributiontable.cpp"),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));D=C.c_double
    dll.kt_recompute.argtypes=[C.POINTER(Params),C.POINTER(Child),C.c_int,C.POINTER(Direct),C.POINTER(Cache),Score,Derivative,C.c_int,C.c_int,C.POINTER(D),C.POINTER(D)]
    dll.kt_recompute.restype=C.c_int
    return dll

def recompute(dll,params,children,direct,cache,score,derivative,updates=1,threads=1):
    if not 1<=updates<=100000 or not 1<=threads<=min(32,updates) or len(children)>362:raise ValueError("invalid work size")
    if any(not math.isfinite(getattr(params,k)) for k,t in Params._fields_) or params.visitCap<0 or params.evalCacheMinVisits<=0 or params.uncertaintyCoeff<=0 or params.uncertaintyMaxWeight<=0 or params.uncertaintyExponent<=0 or params.noisePruneUtilityScale<=0 or min(params.valueWeightExponent,params.noisePruningCap,params.chosenMoveSubtract,params.chosenMovePrune,params.winLossUtilityFactor,params.subtreeValueBiasFactor,params.subtreeValueBiasWeightExponent)<0:raise ValueError("invalid params")
    if any(not math.isfinite(getattr(direct,k)) for k,t in Direct._fields_) or min(direct.shorttermWinlossError,direct.shorttermScoreError)<0:raise ValueError("invalid direct evaluation")
    if cache is not None and (any(not math.isfinite(getattr(cache,k)) for k,t in Cache._fields_) or cache.cacheWeight<=0):raise ValueError("invalid cache")
    for c in children:
        if any(not math.isfinite(getattr(c,k)) for k,t in Child._fields_) or min(c.visits,c.edgeVisits,c.weightSum,c.weightSqSum,c.policy)<0 or c.policy>1:raise ValueError("invalid child")
    # Callbacks must be deterministic, pure and valid for all queried values.
    # Catch exceptions before returning through a C callback, where exceptions
    # otherwise cannot propagate reliably. Fail the entire result if one fails.
    errors=[]
    def checked(fn,nonnegative=False):
        def f(*args):
            try:
                x=float(fn(*args))
                if not math.isfinite(x) or (nonnegative and x<0):raise ValueError("invalid utility callback")
                return x
            except Exception as e:
                errors.append(str(e));return 0.
        return f
    cb=Score(checked(score));db=Derivative(checked(derivative,True))
    arr=(Child*len(children))(*children);out=(C.c_double*len(FIELDS))();caps=(C.c_double*len(children))()
    rc=dll.kt_recompute(C.byref(params),arr,len(children),C.byref(direct),C.byref(cache) if cache is not None else None,cb,db,updates,threads,out,caps)
    if rc or errors or any(not math.isfinite(v) for v in out):raise RuntimeError("recompute failed: "+str(errors))
    return dict(zip(FIELDS,out)),tuple(caps)

class PersistentMarginal:
    """Own one native parent and fixed child slots throughout its lifetime.
    Single writer, each update must add exactly one marginal edge visit.
    Only the existing restricted tank win/loss recompute configuration.
    """
    def __init__(self,dll,params,direct,priors):
        self.dll=dll;self.handle=None
        self.priors=tuple(map(float,priors));self.n=len(self.priors)
        if not 1<=self.n<=362 or any(not math.isfinite(v) or v<0 or v>1 for v in self.priors):raise ValueError("invalid priors")
        if not math.isclose(sum(self.priors),1.,abs_tol=1e-6):raise ValueError("prior mass")
        if any(not math.isfinite(getattr(params,k)) for k,_ in Params._fields_) or params.valueWeightExponent<0 or params.noisePruneUtilityScale<=0:raise ValueError("invalid parameters")
        if any(not math.isfinite(getattr(direct,k)) for k,_ in Direct._fields_):raise ValueError("invalid direct")
        D=C.c_double;P=C.c_void_p
        dll.kt_marginal_create.argtypes=[C.POINTER(Params),C.POINTER(Direct),C.POINTER(D),C.c_int,C.POINTER(D)]
        dll.kt_marginal_create.restype=P
        dll.kt_marginal_delete.argtypes=[P];dll.kt_marginal_delete.restype=None
        dll.kt_marginal_update.argtypes=[P,C.POINTER(Child),C.c_int,C.POINTER(D)];dll.kt_marginal_update.restype=C.c_int
        out=(D*len(FIELDS))()
        self.handle=dll.kt_marginal_create(C.byref(params),C.byref(direct),(D*self.n)(*self.priors),self.n,out)
        if not self.handle:raise ValueError("unsupported persistent marginal parameters")
        self.snapshot=dict(zip(FIELDS,out));self.counts=[0]*self.n
    def close(self):
        if self.handle:self.dll.kt_marginal_delete(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def promote(self):
        if not self.handle:raise ValueError("closed marginal node")
        fn=self.dll.kt_marginal_promote
        fn.argtypes=[C.c_void_p,C.POINTER(C.c_double)]
        fn.restype=C.c_int
        out=(C.c_double*len(FIELDS))()
        if fn(self.handle,out) or out[0]!=self.snapshot["visits"] or not all(math.isfinite(x) for x in out):
            raise RuntimeError("root promotion changed visits or produced invalid statistics")
        self.snapshot=dict(zip(FIELDS,out))
        return dict(self.snapshot)
    def update(self,children):
        if not self.handle:raise ValueError("closed marginal node")
        dense=(Child*self.n)()
        for a,c in children.items():
            if type(a)!=int or not 0<=a<self.n or not isinstance(c,Child):raise ValueError("invalid action slot")
            if any(not math.isfinite(getattr(c,k)) for k,_ in Child._fields_) or c.visits!=c.edgeVisits or c.visits<=0 or min(c.weightSum,c.weightSqSum)<=0 or not self.priors[a]>0 or abs(c.policy-self.priors[a])>1e-7:raise ValueError("invalid child statistics")
            dense[a]=c
        counts=[c.edgeVisits for c in dense]
        if any(a<b for a,b in zip(counts,self.counts)) or sum(counts)-sum(self.counts)!=1:raise ValueError("exactly one completed visit required")
        out=(C.c_double*len(FIELDS))()
        if self.dll.kt_marginal_update(self.handle,dense,self.n,out) or any(not math.isfinite(v) for v in out):raise RuntimeError("native marginal update failed")
        self.counts=counts;self.snapshot=dict(zip(FIELDS,out))
        return dict(self.snapshot)
