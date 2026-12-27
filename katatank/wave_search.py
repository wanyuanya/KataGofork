"""Deterministic wave-parallel simultaneous search experiment.
Actual independent native transitions and leaf evaluations run in threads.
Tree selection, publication and original persistent backup have one writer.
Reservations are per-seat marginal arms, not original Go successor nodes.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from katatank.simultaneous_search import SimultaneousSearch,NetworkEvaluator
from katatank.nn_features import ACTIONS,ACTION_COUNT

class WaveSearch(SimultaneousSearch):
    """Opt-in bounded parallel research path; not full upstream playoutDescend.

    Evaluator must be read-only and thread-safe. Worker completion order does
    not determine backup order. Each wave uses only previously published tree
    states; a repeated pending leaf shares evaluation but receives one backup
    per reserved playout. No speculative worker writes to graph or NodeStats.
    Existing sequential run() remains the default deterministic training path.
    """
    def __init__(self,*args,leaf_batch=1,**kw):
        super().__init__(*args,**kw)
        if type(leaf_batch)!=int or not 1<=leaf_batch<=16:raise ValueError("leaf batch")
        self.leaf_batch=leaf_batch
        self.inflight={};self.completed=0;self.unique_evaluations=0
    def run(self,arena,playouts):
        if self.leaf_batch==1:return super().run(arena,playouts)
        from katatank.nn_cache import CachedNetworkEvaluator
        if type(self.evaluator) not in (NetworkEvaluator,CachedNetworkEvaluator):
            raise ValueError("batched inference requires a supported network evaluator")
        return self.run_parallel(arena,playouts,self.leaf_batch,batched=True)
    def _reserve(self,remaining):
        node=self.root;path=[]
        while not node.arena.terminal and node.depth<self.depth:
            reservations=self.inflight.setdefault(id(node),np.zeros((node.arena.n,ACTION_COUNT),np.int32))
            chosen=tuple(self._select(node,i,remaining,reservations) if node.priors[i].any() else -1 for i in range(node.arena.n))
            for i,k in enumerate(chosen):
                if k>=0:reservations[i,k]+=1
            path.append((node,chosen))
            child=node.children.get(chosen)
            if child is None:return path,None
            node=child
        return path,node
    def _transition(self,entry):
        node,chosen=entry
        a=node.arena.clone()
        a.advance([dict(ACTIONS[k]) if k>=0 else {} for k in chosen])
        if a.tick<=node.arena.tick:raise RuntimeError("nonprogressing physics")
        return a
    def _evaluate_pending(self,entry):
        a=self._transition(entry)
        evaluated=None if a.terminal else self.evaluator(a.clone())
        return a,evaluated
    def _evaluate_wave(self,jobs):
        # Only one writer. Preserve insertion order, skip terminals and
        # scatter results back to the exact joint edge that requested them.
        states={key:self._transition(entry) for key,entry in jobs.items()}
        live=[k for k,a in states.items() if not a.terminal]
        outputs=self.evaluator.evaluate_batch([states[k] for k in live]) if live else []
        if len(outputs)!=len(live):raise RuntimeError("incomplete leaf batch")
        by_key=dict(zip(live,outputs))
        return {k:(a,by_key.get(k)) for k,a in states.items()}
    def _release(self,path):
        for node,chosen in path:
            reservations=self.inflight[id(node)]
            for i,k in enumerate(chosen):
                if k>=0:
                    if reservations[i,k]<=0:raise RuntimeError("virtual loss underflow")
                    reservations[i,k]-=1
    def run_parallel(self,arena,playouts,workers,*,batched=False):
        if type(workers)!=int or not 1<=workers<=16:raise ValueError("worker budget")
        if workers==1:
            result=super().run(arena,playouts);self.completed=playouts
            return result
        if self.root is not None or arena.terminal or type(playouts)!=int or not 1<=playouts<=10000:
            raise ValueError("single live root and positive playout budget")
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        self.root,_=self._init(arena,0)
        with (nullcontext() if batched else ThreadPoolExecutor(max_workers=workers)) as pool:
            while self.completed<playouts:
                wave=min(workers,playouts-self.completed);paths=[];jobs={}
                try:
                    for j in range(wave):
                        path,leaf=self._reserve(playouts-self.completed-j)
                        paths.append((path,leaf))
                        if leaf is None:
                            node,chosen=path[-1]
                            jobs.setdefault((id(node),chosen),(node,chosen))
                    # No native node or graph writes from workers. Wait for all
                    # worker evaluations before publishing any in this wave.
                    results=self._evaluate_wave(jobs) if batched else dict(zip(jobs,pool.map(self._evaluate_pending,jobs.values())))
                    self.unique_evaluations+=len(results)
                    for path,leaf in paths:
                        if leaf is None:
                            node,chosen=path[-1]
                            if chosen not in node.children:
                                a,ev=results[(id(node),chosen)]
                                leaf,new=self._init(a,node.depth+1,ev)
                                node.children[chosen]=leaf
                                if not new:leaf.visits+=1
                            else:
                                leaf=node.children[chosen];leaf.visits+=1
                        else:leaf.visits+=1
                        for node,chosen in reversed(path):
                            self._backup(node,chosen,leaf.direct)
                        if path:
                            chosen=path[0][1]
                            self.root_joint_visits[chosen]=self.root_joint_visits.get(chosen,0)+1
                        self._release(path)
                        self.completed+=1
                    if any(v.any() for v in self.inflight.values()):raise RuntimeError("unreleased virtual losses")
                finally:
                    # Aborted waves never return training targets. Clear all
                    # reservations even if evaluator/backup raises; executor
                    # joins before the search object can be destroyed.
                    self.inflight.clear()
        counts=np.zeros((arena.n,ACTION_COUNT),np.int32)
        for i,arms in enumerate(self.root.arms):
            for k,arm in arms.items():counts[i,k]=int(arm.snapshot(i,0)["visits"])
        live=np.array([bool(t.alive) for t in arena.match.S.tanks[:arena.n]])
        if not np.array_equal(counts.sum(1),live.astype(np.int32)*playouts) or sum(self.root_joint_visits.values())!=playouts:
            raise RuntimeError("parallel visit accounting")
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        return counts
