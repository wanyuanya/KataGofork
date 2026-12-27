// Isolated component ABI. The included bodies are generated from pinned original
// KataGo files; never link these fixture types into the full Search executable.
#include "upstream_tank_stats.hpp"
#include "search/distributiontable.h"
#include "core/fancymath.h"
#include <array>
#include <cmath>
#include <cassert>
#include <thread>
#include <vector>
#include <memory>
using namespace std;
#include "recompute_math.inc"

namespace KTRecompute {
using KataTankStats::NodeStats;
using KataTankStats::NodeStatsAtomic;
using Loc=int;
enum Player {C_EMPTY=0,P_WHITE=1,P_BLACK=2};
Player getOpp(Player p){return p==P_WHITE?P_BLACK:P_WHITE;}
struct Board {static constexpr Loc NULL_LOC=-1;};
namespace NNPos {constexpr int MAX_NN_POLICY_SIZE=362;}
struct SearchNode;
#include "recompute_stats.inc"
struct Params {
 double valueWeightExponent,noisePruneUtilityScale,noisePruningCap,chosenMoveSubtract,chosenMovePrune;
 double winLossUtilityFactor,noResultUtilityForWhite,subtreeValueBiasFactor,subtreeValueBiasWeightExponent;
 double uncertaintyExponent,uncertaintyCoeff,uncertaintyMaxWeight,patternBonus;
 int64_t evalCacheMinVisits,visitCap;
 int useNoisePruning,rootNoiseEnabled,useUncertainty,useEvalCache,useGraphSearch,isRoot,white,supportsShorttermError,forceNonTerminal,enableBias;
};
struct SearchParams: Params {bool antiMirror=false;};
struct Direct {
 float whiteWinProb,whiteLossProb,whiteNoResultProb,whiteScoreMean,whiteScoreMeanSq,whiteLead,shorttermWinlossError,shorttermScoreError;
};
struct NNOutput:Direct {
 vector<float> policy;
 const float* getPolicyProbsMaybeNoised()const{return policy.data();}
};
struct EvalCacheEntry {
 float avgWinLoss,avgNoResult,avgScoreMean,avgLead,cacheWeight;
};
struct SubtreeValueBiasEntry {
 double deltaUtilitySum=0,weightSum=0;
 atomic_flag entryLock=ATOMIC_FLAG_INIT;
};
struct ConstSearchNodeChildrenReference {
 const SearchChildPointer* ptr;
 int count;
 const SearchChildPointer& operator[](int i)const{return ptr[i];}
 int getCapacity()const{return count;}
};
struct SearchNode {
 NodeStatsAtomic stats;
 atomic_flag statsLock=ATOMIC_FLAG_INIT;
 atomic<int32_t> dirtyCounter{0};
 atomic<VisitCapSnapshot*> visitCapSnapshot{nullptr};
 Player nextPla=P_WHITE;
 bool forceNonTerminal=false;
 int patternBonusHash=0;
 shared_ptr<EvalCacheEntry> evalCacheEntry;
 shared_ptr<SubtreeValueBiasEntry> subtreeValueBiasTableEntry;
 double lastSubtreeValueBiasDeltaSum=0,lastSubtreeValueBiasWeight=0;
 NNOutput nn{};
 unique_ptr<SearchChildPointer[]> children;
 int count=0;
 ~SearchNode(){delete visitCapSnapshot.load();}
 ConstSearchNodeChildrenReference getChildren()const{return {children.get(),count};}
 const NNOutput* getNNOutput()const{return &nn;}
};
#include "recompute_stats_impl.inc"
struct SearchThread {vector<MoreNodeStats> statsBuf;explicit SearchThread(int n):statsBuf(n){}};
struct Evaluator {bool supported;bool supportsShorttermError()const{return supported;}};
using Score=double(*)(double,double);
using Derivative=double(*)(double);
struct Search {
 SearchParams searchParams;
 Player mirroringPla=C_EMPTY;
 const SearchNode* rootNode=nullptr;
 DistributionTable* valueWeightDistribution=nullptr;
 bool ownsDistribution=true;
 static constexpr double VALUE_WEIGHT_DEGREES_OF_FREEDOM=3.0;
 Evaluator evaluator;
 Evaluator* nnEvaluator=&evaluator;
 Score score;
 Derivative derivative;
 Search(const Params& p,Score s,Derivative d,DistributionTable* borrowed=nullptr):searchParams{p,false},evaluator{p.supportsShorttermError!=0},score(s),derivative(d) {
  if(borrowed){valueWeightDistribution=borrowed;ownsDistribution=false;}else{
#include "recompute_distribution.inc"
  }
 }
 ~Search(){if(ownsDistribution)delete valueWeightDistribution;}
 int getPos(Loc p)const{return p;}
 int64_t getVisitCap(Player)const{return searchParams.visitCap;}
 double getPatternBonus(int,Player)const{return searchParams.patternBonus;}
 double getResultUtility(double,double)const;
 double getScoreUtility(double a,double b)const{return score(a,b);}
 double getApproxScoreUtilityDerivative(double a)const{return derivative(a);}
 double computeWeightFromNNOutput(const NNOutput*)const;
 void updateStatsAfterPlayout(SearchNode&,SearchThread&,bool);
 void recomputeNodeStats(SearchNode&,SearchThread&,int,bool);
 void adjustEvalsFromCacheHelper(const shared_ptr<EvalCacheEntry>&,int64_t,double&,double&,double&,double&,double&,double*);
 void downweightBadChildrenAndNormalizeWeight(int,double,double,double,double,vector<MoreNodeStats>&)const;
 double pruneNoiseWeight(vector<MoreNodeStats>&,int,double,const double*)const;
};
#include "recompute_body.inc"
}
struct Child {
 int64_t visits,edgeVisits;
 double winLossValueAvg,noResultValueAvg,scoreMeanAvg,scoreMeanSqAvg,leadAvg,utilityAvg,utilitySqAvg,weightSum,weightSqSum,policy;
};
extern "C" int kt_recompute(const KTRecompute::Params* p,const Child* children,int n,const KTRecompute::Direct* direct,const KTRecompute::EvalCacheEntry* cache,KTRecompute::Score score,KTRecompute::Derivative derivative,int updates,int threads,double* out,double* caps) {
 using namespace KTRecompute;
 if(!p||!direct||!score||!derivative||!out||n<0||n>362||updates<1||threads<1||threads>updates||threads>32)return -1;
 if(n>0&&(!children||!caps))return -1;
 try{
  Search s(*p,score,derivative);SearchNode parent;
  parent.nextPla=p->white?P_WHITE:P_BLACK;parent.forceNonTerminal=p->forceNonTerminal!=0;
  parent.children=make_unique<SearchChildPointer[]>(n);parent.count=n;
  static_cast<Direct&>(parent.nn)=*direct;
  if(p->isRoot)s.rootNode=&parent;
  if(cache)parent.evalCacheEntry=make_shared<EvalCacheEntry>(*cache);
  if(p->enableBias)parent.subtreeValueBiasTableEntry=make_shared<SubtreeValueBiasEntry>();
  auto nodes=make_unique<SearchNode[]>(n);
  for(int i=0;i<n;i++){
   const auto& c=children[i];auto& t=nodes[i].stats;
   t.visits.store(c.visits);t.winLossValueAvg.store(c.winLossValueAvg);t.noResultValueAvg.store(c.noResultValueAvg);
   t.scoreMeanAvg.store(c.scoreMeanAvg);t.scoreMeanSqAvg.store(c.scoreMeanSqAvg);t.leadAvg.store(c.leadAvg);
   t.utilityAvg.store(c.utilityAvg);t.utilitySqAvg.store(c.utilitySqAvg);t.weightSum.store(c.weightSum);t.weightSqSum.store(c.weightSqSum);
   parent.children[i].store(&nodes[i]);parent.children[i].setMoveLoc(i);parent.children[i].setEdgeVisits(c.edgeVisits);
   parent.nn.policy.push_back(static_cast<float>(c.policy));
  }
  auto work=[&](int tid){SearchThread t(n);for(int i=tid;i<updates;i+=threads)s.updateStatsAfterPlayout(parent,t,p->isRoot!=0);};
  // Join even if a thread creation throws.
  vector<thread> workers;
  try{for(int i=1;i<threads;i++)workers.emplace_back(work,i);}catch(...){for(auto& t:workers)t.join();return -1;}
  work(0);for(auto& t:workers)t.join();
  const NodeStats v(parent.stats);
  out[0]=v.visits;out[1]=v.winLossValueAvg;out[2]=v.noResultValueAvg;out[3]=v.scoreMeanAvg;
  out[4]=v.scoreMeanSqAvg;out[5]=v.leadAvg;out[6]=v.utilityAvg;out[7]=v.utilitySqAvg;
  out[8]=v.weightSum;out[9]=v.weightSqSum;out[10]=parent.dirtyCounter.load();
  out[11]=parent.lastSubtreeValueBiasDeltaSum;out[12]=parent.lastSubtreeValueBiasWeight;
  auto* snap=parent.visitCapSnapshot.load();out[13]=snap?snap->entries.size():0;
  for(int i=0;i<n;i++)caps[i]=snap?snap->getWeightFrac(i):0;
  return 0;
 }catch(...){return -1;}
}

// Persistent single-writer marginal node. Original recompute and dirty-counter
// implementation is unchanged; Go child identity is represented by a fixed
// tank action slot. No concurrent child writes or graph catch-up claim.
namespace {
using namespace KTRecompute;
double zeroScore(double,double){return 0.;}
double zeroDerivative(double){return 0.;}
DistributionTable* sharedDistribution(){
 static Search holder(Params{},zeroScore,zeroDerivative);
 return holder.valueWeightDistribution;
}
struct PersistentMarginal {
 Search s;
 SearchNode parent;
 unique_ptr<SearchNode[]> nodes;
 int n;
 SearchThread thread;
 PersistentMarginal(const Params& p,const Direct& d,const double* prior,int count)
 :s(p,zeroScore,zeroDerivative,sharedDistribution()),nodes(make_unique<SearchNode[]>(count)),n(count),thread(count) {
  parent.nextPla=p.white?P_WHITE:P_BLACK;
  parent.children=make_unique<SearchChildPointer[]>(n);parent.count=n;
  static_cast<Direct&>(parent.nn)=d;
  if(p.isRoot)s.rootNode=&parent;
  for(int i=0;i<n;i++){
   parent.children[i].store(&nodes[i]);parent.children[i].setMoveLoc(i);parent.children[i].setEdgeVisits(0);
   parent.nn.policy.push_back(static_cast<float>(prior[i]));
  }
  s.updateStatsAfterPlayout(parent,thread,p.isRoot!=0);
 }
 void output(double* out){
  const NodeStats v(parent.stats);
  out[0]=v.visits;out[1]=v.winLossValueAvg;out[2]=v.noResultValueAvg;out[3]=v.scoreMeanAvg;out[4]=v.scoreMeanSqAvg;
  out[5]=v.leadAvg;out[6]=v.utilityAvg;out[7]=v.utilitySqAvg;out[8]=v.weightSum;out[9]=v.weightSqSum;
  out[10]=parent.dirtyCounter.load();out[11]=parent.lastSubtreeValueBiasDeltaSum;out[12]=parent.lastSubtreeValueBiasWeight;
  out[13]=0;
 }
 bool update(const Child* children){
  int64_t delta=0;
  for(int i=0;i<n;i++){
   const auto& c=children[i];
   if(c.edgeVisits<parent.children[i].getEdgeVisits()||c.visits!=c.edgeVisits)return false;
   delta+=c.edgeVisits-parent.children[i].getEdgeVisits();
  }
  if(delta!=1)return false;
  for(int i=0;i<n;i++){
   const auto& c=children[i];auto& t=nodes[i].stats;
   t.visits.store(c.visits);t.winLossValueAvg.store(c.winLossValueAvg);t.noResultValueAvg.store(c.noResultValueAvg);
   t.scoreMeanAvg.store(c.scoreMeanAvg);t.scoreMeanSqAvg.store(c.scoreMeanSqAvg);t.leadAvg.store(c.leadAvg);
   t.utilityAvg.store(c.utilityAvg);t.utilitySqAvg.store(c.utilitySqAvg);t.weightSum.store(c.weightSum);t.weightSqSum.store(c.weightSqSum);
   parent.children[i].setEdgeVisits(c.edgeVisits);
  }
  s.updateStatsAfterPlayout(parent,thread,s.searchParams.isRoot!=0);
  return true;
 }
};
}
extern "C" void* kt_marginal_create(const KTRecompute::Params* p,const KTRecompute::Direct* d,const double* priors,int n,double* out) noexcept {
 try{
  if(!p||!d||!priors||!out||n<1||n>362||p->visitCap||p->useEvalCache||p->enableBias||p->useGraphSearch||p->useUncertainty||p->subtreeValueBiasFactor)return nullptr;
  auto ptr=make_unique<PersistentMarginal>(*p,*d,priors,n);ptr->output(out);return ptr.release();
 }catch(...){return nullptr;}
}
extern "C" void kt_marginal_delete(void* p) noexcept {delete static_cast<PersistentMarginal*>(p);}
extern "C" int kt_marginal_promote(void* p,double* out) noexcept {
 try {
  auto* state=static_cast<PersistentMarginal*>(p);
  if(!state||!out||state->parent.dirtyCounter.load()!=0)return -1;
  state->s.searchParams.isRoot=1;
  state->s.rootNode=&state->parent;
  state->s.recomputeNodeStats(state->parent,state->thread,0,true);
  state->output(out);
  return 0;
 }catch(...){return -1;}
}
extern "C" int kt_marginal_update(void* p,const Child* c,int n,double* out) noexcept {
 try{
  auto* ptr=static_cast<PersistentMarginal*>(p);
  if(!ptr||!c||!out||n!=ptr->n||!ptr->update(c))return -1;
  ptr->output(out);return 0;
 }catch(...){return -1;}
}
