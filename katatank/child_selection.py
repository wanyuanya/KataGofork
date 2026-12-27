"""Compile exact upstream existing/new child scoring and wide-root noise.
The ABI is deliberately isolated, with no Go-specific pass/mirror/hint action.
This is not the full child traversal or simultaneous-action policy.
"""
import ctypes as C
from pathlib import Path
import subprocess
import math
from katatank.node_stats_bridge import generate,ROOT
from katatank.puct_bridge import SOURCE,SOURCE_OID

class Params(C.Structure):
    _fields_=[(name,C.c_double) for name in (
        "numVirtualLossesPerThread","winLossUtilityFactor","staticScoreUtilityFactor",
        "dynamicScoreUtilityFactor","futileVisitsThreshold","rootDesiredPerChildVisitsCoeff","wideRootNoise")]
class Input(C.Structure):
    _fields_=[("visits",C.c_int64),("edgeVisits",C.c_int64),("virtualLosses",C.c_int32)]+[(name,C.c_double) for name in (
        "weight","utility","scoreMean","scoreMeanSq","scale","totalWeight","fpu","parentWeightPerVisit","maxChildWeight","upperBoundVisitsLeft","gaussian")]+[("policy",C.c_float)]+[(name,C.c_int) for name in ("white","root","countEdgeVisit","duringSearch","noiseDraw","existing")]

def build_selection(directory):
    d=Path(directory).resolve();generate(d)
    oid=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(SOURCE)],text=True).strip()
    if oid!=SOURCE_OID:raise RuntimeError("original exploration source changed")
    lines=SOURCE.read_text().splitlines(keepends=True)
    selection="".join(lines[81:227]);score="".join(lines[37:54])
    if not selection.startswith("static void maybeApplyWideRootNoise(") or not selection.rstrip().endswith("}") or not score.startswith("double Search::getExploreSelectionValue("):
        raise RuntimeError("selection slice boundary mismatch")
    def upstream(path,expected):
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",path],text=True).strip()!=expected:
            raise RuntimeError("final root selector drift: "+path)
        return (ROOT/path).read_text().splitlines(keepends=True)
    result=upstream("cpp/search/searchresults.cpp","645e4e32102078e41ebde6698de0f2b54110070f")
    play=upstream("cpp/program/play.cpp","0cf3f02e5c6cdfec4a1d42574006e51169e41010")
    inverse="".join(lines[57:80])
    reduce_weight="".join(lines[228:263])
    choose="".join(result[118:139])
    finish="".join(result[317:328]+result[431:442])
    quantize="".join(play[935:952])
    cpp=d/"upstream_child_selection.cpp"
    cpp.write_text(r'''
#include "upstream_tank_stats.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <vector>
#include <memory>
namespace KTSelect {
using std::sqrt;
using std::pow;
using Loc=int;
enum Player {P_WHITE,P_BLACK};
struct Board {static constexpr Loc NULL_LOC=-1;};
struct SearchNode;
struct SearchChildPointer {
 const SearchNode* getIfAllocated() const {return nullptr;}
 int64_t getEdgeVisits() const {return 0;}
};
struct ConstSearchNodeChildrenReference {
 int getCapacity() const {return 0;}
 const SearchChildPointer& operator[](int) const {throw std::logic_error("hint children unavailable");}
};
struct SearchNode {
 KataTankStats::NodeStatsAtomic stats;
 std::atomic<int32_t> virtualLosses{0};
 Player nextPla=P_WHITE;
 ConstSearchNodeChildrenReference getChildren() const {return {};}
};
struct SearchParams {
 double numVirtualLossesPerThread,winLossUtilityFactor,staticScoreUtilityFactor,dynamicScoreUtilityFactor;
 double futileVisitsThreshold,rootDesiredPerChildVisitsCoeff,wideRootNoise;
};
struct RandFixture {
 bool outcome; double gaussian;
 bool nextBool(double) {return outcome;}
 double nextGaussian() {return gaussian;}
};
struct SearchThread {double upperBoundVisitsLeft; RandFixture rand;};
struct Search {
 SearchParams searchParams;
 const SearchNode* rootNode=nullptr;
 Loc rootHintLoc=Board::NULL_LOC;
 static constexpr double POLICY_ILLEGAL_SELECTION_VALUE=-1e50;
 static constexpr double FUTILE_VISITS_PRUNE_VALUE=-1e40;
 int getPos(Loc l) const {return l;}
 // A tank has no Go pass score bonus; Go-only hooks cannot be invoked here.
 double getEndingWhiteScoreBonus(const SearchNode&,Loc) const {return 0;}
 double getScoreUtilityDiff(double,double,double) const {throw std::logic_error("score bonus unavailable");}
 void maybeApplyAntiMirrorPolicy(float&,Loc,const float*,Player,SearchThread*) const {throw std::logic_error("Go mirror unavailable");}
 void maybeApplyAntiMirrorForcedExplore(double&,double,Loc,const float*,double,double,Player,SearchThread*,const SearchNode&) const {throw std::logic_error("Go mirror unavailable");}
 double getExploreSelectionValue(double,double,double,double,Player) const;
 double getExploreSelectionValueInverse(double,double,double,double,Player) const;
 double getReducedPlaySelectionWeight(const SearchNode&,const float*,const SearchNode*,Loc,double,int64_t,double) const;
 double getExploreSelectionValueOfChild(const SearchNode&,const float*,const SearchNode*,Loc,double,double,int64_t,double,double,double,bool,bool,double,bool,SearchThread*) const;
 double getNewExploreSelectionValue(const SearchNode&,double,float,double,double,double,bool,SearchThread*) const;
};
'''+score+selection+inverse+reduce_weight+r'''
}
struct Input {
 int64_t visits,edgeVisits;
 int32_t virtualLosses;
 double weight,utility,scoreMean,scoreMeanSq,scale,totalWeight,fpu,parentWeightPerVisit,maxChildWeight,upperBoundVisitsLeft,gaussian;
 float policy;
 int white,root,countEdgeVisit,duringSearch,noiseDraw,existing;
};
extern "C" int kt_child_score(const KTSelect::SearchParams* p,const Input* a,double* out) {
 if(!p||!a||!out)return -1;
 try {
  KTSelect::SearchNode parent,child;
  parent.nextPla=a->white?KTSelect::P_WHITE:KTSelect::P_BLACK;
  child.stats.visits.store(a->visits);child.stats.weightSum.store(a->weight);
  child.stats.utilityAvg.store(a->utility);child.stats.scoreMeanAvg.store(a->scoreMean);
  child.stats.scoreMeanSqAvg.store(a->scoreMeanSq);child.virtualLosses.store(a->virtualLosses);
  KTSelect::Search s{*p};s.rootNode=a->root?&parent:nullptr;
  KTSelect::SearchThread t{a->upperBoundVisitsLeft,{a->noiseDraw!=0,a->gaussian}};
  if(a->existing)
   *out=s.getExploreSelectionValueOfChild(parent,&a->policy,&child,0,a->scale,a->totalWeight,a->edgeVisits,a->fpu,0,a->parentWeightPerVisit,a->duringSearch!=0,false,a->maxChildWeight,a->countEdgeVisit!=0,&t);
  else
   *out=s.getNewExploreSelectionValue(parent,a->scale,a->policy,a->fpu,a->parentWeightPerVisit,a->maxChildWeight,a->countEdgeVisit!=0,&t);
  return 0;
 } catch(...) {return -1;}
}
// Gather only explored, legal tank arms in insertion order. Human policy,
// Go pass, and LCB are disabled for this constructor-default profile.
extern "C" int kt_final_policy(const KTSelect::SearchParams* p,const Input* a,int numChildren,int16_t* out) {
 if(!p||!a||!out||numChildren<1||numChildren>362)return -1;
 try {
  using KTSelect::Loc;
  using KTSelect::SearchNode;
  auto testAssert=[](bool ok){if(!ok)throw std::runtime_error("invalid final policy");};
  struct SearchChildPointer {
   int loc;int64_t visits;
   int64_t getEdgeVisits() const {return visits;}
   int getMoveLocRelaxed() const {return loc;}
  };
  auto getPos=[](int i){return i;};
  SearchNode parent;
  auto nodes=std::make_unique<SearchNode[]>(numChildren);
  KTSelect::Search s{*p};s.rootNode=&parent;
  std::vector<double> playSelectionValues;
  std::vector<float> policyProbs;
  std::vector<SearchChildPointer> children;
  std::vector<int> locsBuf;
  for(int i=0;i<numChildren;i++){
   auto& stats=nodes[i].stats;
   stats.visits.store(a[i].visits);stats.weightSum.store(a[i].weight);
   stats.utilityAvg.store(a[i].utility);stats.scoreMeanAvg.store(a[i].scoreMean);
   stats.scoreMeanSqAvg.store(a[i].scoreMeanSq);
   children.push_back({i,a[i].edgeVisits});
   policyProbs.push_back(a[i].policy);
   playSelectionValues.push_back(stats.getChildWeight(a[i].edgeVisits,a[i].visits));
   locsBuf.push_back(i);
  }
  double scaleMaxToAtLeast=10.0;
  struct {double chosenMoveSubtract=0.,chosenMovePrune=1.;} searchParams;
'''+choose+r'''
  {
   const auto& b=a[nonLCBBestIdx];
   double best=s.getExploreSelectionValueOfChild(parent,policyProbs.data(),&nodes[nonLCBBestIdx],
      nonLCBBestIdx,b.scale,b.totalWeight,b.edgeVisits,b.fpu,0,b.parentWeightPerVisit,
      false,false,nonLCBBestChildWeight,true,nullptr);
   for(int i=0;i<numChildren;i++){
    if(i!=nonLCBBestIdx)playSelectionValues[i]=std::ceil(s.getReducedPlaySelectionWeight(
      parent,policyProbs.data(),&nodes[i],i,b.scale,a[i].edgeVisits,best));
   }
   double maxValue=*std::max_element(playSelectionValues.begin(),playSelectionValues.end());
   testAssert(maxValue>0. && maxValue<1e40);
'''+finish+r'''
  }
  const auto& playSelectionValuesBuf=playSelectionValues;
  std::vector<std::pair<int,int16_t>> buf;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
'''+quantize+r'''
#pragma GCC diagnostic pop
  for(const auto& x:buf)out[x.first]=x.second;
  return 0;
 } catch(...) {return -1;}
}
''')
    lib=d/"libkt_child_selection.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC","-I",str(d),str(cpp),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));dll.kt_child_score.argtypes=[C.POINTER(Params),C.POINTER(Input),C.POINTER(C.c_double)];dll.kt_child_score.restype=C.c_int
    dll.kt_final_policy.argtypes=[C.POINTER(Params),C.POINTER(Input),C.c_int,C.POINTER(C.c_int16)]
    dll.kt_final_policy.restype=C.c_int
    return dll

def evaluate(dll,params,inputs):
    if inputs.visits<0 or inputs.edgeVisits<0 or inputs.virtualLosses<0 or inputs.weight<0 or inputs.parentWeightPerVisit<=0:
        raise ValueError("invalid statistics")
    if any(not math.isfinite(getattr(inputs,n)) for n,t in Input._fields_) or any(not math.isfinite(getattr(params,n)) or getattr(params,n)<0 for n,t in Params._fields_):
        raise ValueError("invalid numeric inputs")
    out=C.c_double()
    if dll.kt_child_score(C.byref(params),C.byref(inputs),C.byref(out))!=0:raise RuntimeError("selection failed")
    return out.value

def from_snapshot(snapshot,edge_visits,**kw):
    return Input(visits=int(snapshot["visits"]),edgeVisits=edge_visits,weight=snapshot["weightSum"],
                 utility=snapshot["utilityAvg"],scoreMean=snapshot["scoreMeanAvg"],scoreMeanSq=snapshot["scoreMeanSqAvg"],**kw)

def root_targets(search):
    """Use the original constructor-default root reduction and training quantization."""
    import numpy as np
    from katatank.fpu_bridge import evaluate as get_fpu
    from katatank.nn_features import ACTION_COUNT
    node=search.root
    out=np.zeros((node.arena.n,ACTION_COUNT),np.int16)
    for seat,arms in enumerate(node.arms):
        if not arms:continue
        stats=node.stats[seat]
        fv,_,wpv,sd=get_fpu(search.fpu,search.fp,int(stats["visits"]),stats["weightSum"],
            stats["utilityAvg"],stats["utilitySqAvg"],node.initial[seat]["utilityAvg"],1,True,1.)
        snaps={k:v.snapshot(seat,0) for k,v in arms.items()}
        total=sum(v["weightSum"] for v in snaps.values())
        scale=search.puct.kt_scale(total,sd,*search.cpuct)
        items=(Input*len(arms))()
        for j,(k,v) in enumerate(snaps.items()):
            if not v["visits"] or v["weightSum"]<=0:raise ValueError("unvisited policy arm")
            items[j]=from_snapshot(v,int(v["visits"]),policy=node.priors[seat,k],fpu=fv,parentWeightPerVisit=wpv,
                                   totalWeight=total,scale=scale,root=1,white=1,existing=1,countEdgeVisit=1)
        values=(C.c_int16*len(items))()
        if search.sel.kt_final_policy(C.byref(search.sp),items,len(items),values):
            raise RuntimeError("upstream final policy extraction failed")
        out[seat,list(arms)]=list(values)
        if out[seat].max()<10 or out[seat].min()<0:raise ValueError("invalid scaled policy")
    return out
