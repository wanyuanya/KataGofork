"""Asynchronous leaf execution on simultaneous actions with one graph writer.
The port uses original marginal selection, atomic catch-up and recomputation.
Worker completion order is intentionally excluded from reproducible training.
"""
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
import numpy as np
from katatank.edge_bridge import catch_up
from katatank.nn_features import ACTION_COUNT
from katatank.recompute_bridge import Direct
from katatank.simultaneous_search import NetworkEvaluator
from katatank.wave_search import WaveSearch

class AsyncSearch(WaveSearch):
    def __init__(self,*args,edge,workers,**kw):
        if type(workers)!=int or not 1<=workers<=12:raise ValueError("asynchronous worker count")
        super().__init__(*args,**kw)
        self.edge=edge
        self.workers=workers
        self.joint={}
        self.caught=0
        self.failed=False

    def _path(self,remaining):
        node=self.root
        path=[]
        while not node.arena.terminal and node.depth<self.depth:
            loss=self.inflight.setdefault(id(node),np.zeros_like(node.priors,dtype=np.int32))
            chosen=tuple(self._select(node,i,remaining,loss) if p.any() else -1 for i,p in enumerate(node.priors))
            for i,k in enumerate(chosen):
                if k>=0:loss[i,k]+=1
            path.append((node,chosen))
            child=node.children.get(chosen)
            if child is None:return path,None
            # A shared successor has visits across different JOINT incoming
            # edges. Never compare those visits with one player's marginal.
            count=self.joint[id(node)][chosen]
            if count<child.visits:return path,child
            node=child
        return path,node

    def _commit(self,path,child,existing):
        node,key=path[-1]
        count=self.joint.setdefault(id(node),{}).get(key,0)
        if existing and count<child.visits:
            # Reuse the child's current backed value, not an unevaluated move.
            caught,total=catch_up(self.edge,child.visits,count,0.,False)
            if not caught or total!=count+1:raise RuntimeError("catch-up delta")
            self.caught+=1
            d=[Direct((1+s["winLossValueAvg"])*.5,(1-s["winLossValueAvg"])*.5,0,0,0,0,0,0) for s in child.stats]
        else:
            if existing:child.visits+=1
            d=child.direct
        for parent,joint in reversed(path):
            self._backup(parent,joint,d)
            edges=self.joint.setdefault(id(parent),{})
            edges[joint]=edges.get(joint,0)+1
        self.completed+=1
        self._release(path)

    def run(self,arena,playouts):
        if self.failed or arena.terminal or type(playouts)!=int or not 1<=playouts<=10000:
            raise ValueError("invalid asynchronous root or budget")
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        if self.root is None:self.root,_=self._init(arena,0)
        if self.root.arena.native_state_bytes()!=arena.native_state_bytes():raise ValueError("explicit root advancement required")
        self.root_joint_visits=self.joint.setdefault(id(self.root),{})
        start=sum(self.root_joint_visits.values())
        self.completed=0
        pending={};edges={}
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                while self.completed<playouts:
                    while len(pending)<self.workers and self.completed+len(pending)<playouts:
                        path,child=self._path(playouts-self.completed-len(pending))
                        if child is not None:
                            self._commit(path,child,True)
                            # Publish a finished task before submitting more work.
                            if any(f.done() for f in pending):break
                            continue
                        parent,key=path[-1];ident=(id(parent),key)
                        if ident in edges:
                            # Another worker already owns that expansion.
                            self._release(path)
                            break
                        task=pool.submit(self._evaluate_pending,path[-1])
                        pending[task]=(ident,path)
                        edges[ident]=task
                    if not pending:continue
                    ready,_=wait(pending,return_when=FIRST_COMPLETED)
                    for task in ready:
                        ident,path=pending.pop(task)
                        edges.pop(ident)
                        state,evaluation=task.result()
                        parent,key=path[-1]
                        child,new=self._init(state,parent.depth+1,evaluation)
                        parent.children[key]=child
                        if evaluation is not None:self.unique_evaluations+=1
                        self._commit(path,child,not new)
            counts=np.zeros_like(self.root.priors,dtype=np.int32)
            for key,num in self.root_joint_visits.items():
                for i,k in enumerate(key):
                    if k>=0:counts[i,k]+=num
            if sum(self.root_joint_visits.values())!=start+playouts or any(v.any() for v in self.inflight.values()):
                raise RuntimeError("asynchronous accounting")
            for i,arms in enumerate(self.root.arms):
                if any(arm.snapshot(i,0)["visits"]!=counts[i,k] for k,arm in arms.items()):
                    raise RuntimeError("joint versus marginal mismatch")
            if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
            return counts
        except BaseException:
            self.failed=True
            raise
        finally:self.inflight.clear()

    def advance_root(self,action,observed):
        """Only on a known native successor. Never guess hidden opponent state."""
        if self.failed or self.inflight or self.root is None:raise ValueError("inactive or busy search")
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        child=self.root.children.get(tuple(action))
        if child is None or observed.terminal or child.arena.native_state_bytes()!=observed.native_state_bytes():
            raise ValueError("missing or different successor")
        live={};stack=[child]
        while stack:
            node=stack.pop()
            if id(node) in live:continue
            live[id(node)]=node
            stack.extend(node.children.values())
        for node in self.nodes.values():
            if id(node) not in live:
                for handle in node.backups.values():handle.close()
                for arms in node.arms:
                    for arm in arms.values():arm.close()
                self.joint.pop(id(node),None)
        self.nodes={}
        for node in live.values():
            node.depth-=1
            self.nodes[self._key(node.arena,node.depth)]=node
        self.root=child
        for i,b in child.backups.items():child.stats[i]=b.promote()
        self.root_joint_visits=self.joint.setdefault(id(child),{})
        return sum(self.root_joint_visits.values())
