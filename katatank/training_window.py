"""Bounded local adapter for the original shuffle window and joint permutation.
Not the full original two-phase disk shuffler or continuous trainer.
Only trusted local game sources; rerun exact research search before ingestion.
"""
import ast,subprocess,math
from dataclasses import dataclass
from typing import Sequence
from types import SimpleNamespace
import numpy as np
from katatank.nn_model import ROOT
from katatank.search_data import read
from katatank.simultaneous_search import collect_search_game
from katatank.td_targets import targets

SOURCE="python/shuffle.py"
OID="25c11680e0a61f47c3863e8ebf67464505d30cd1"
ROW_FIELDS=("spatial","global_input","legal","cell","prep","search_visits","search_q_wl")
def upstream(seed):
    if type(seed)!=int or not 0<=seed<2**32:raise ValueError("shuffle seed")
    path=ROOT/SOURCE
    if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(path)],text=True).strip()!=OID:
        raise RuntimeError("upstream shuffle source drift")
    src=path.read_text();tree=ast.parse(src)
    # Scope only the original RNG call, preserving its RandomState algorithm
    # without altering the caller's global numpy state.
    env=dict(np=SimpleNamespace(ndarray=np.ndarray,random=np.random.RandomState(seed),concatenate=np.concatenate),Sequence=Sequence)
    names=("assert_batch_dim_matches","assert_list_lengths_match","joint_shuffle_take_first_n","joint_concatenate","compute_desired_num_rows")
    for name in names:
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
        if len(nodes)!=1:raise RuntimeError("upstream shuffle function identity")
        n=nodes[0];body=ast.get_source_segment(src,n)
        exec(compile(body,SOURCE+":"+str(n.lineno),"exec"),env)
    return env

@dataclass(frozen=True)
class GameSource:
    # Explicit trusted local manifest order; never trust NPZ timestamps.
    path:object
    initial:object
    evaluator:object
    make_search:object
    root_policy:bool=False
    selfplay:bool=False
    variable_visits:bool=False

def verify_game(source,derived=None):
    source.evaluator.verify()
    data=read(source.path,source.initial,source.evaluator.fingerprint)
    # Stronger than a replay: rerun the exact experimental search from the
    # supplied trusted evaluator and factory. Both must match the producer.
    from katatank.search_data import SCOUT_SCHEMA,LIMIT_SCHEMA
    if (data["schema"]==LIMIT_SCHEMA)!=source.variable_visits:
        raise ValueError("visit schedule mismatch")
    if (data["schema"] in (SCOUT_SCHEMA,LIMIT_SCHEMA))!=source.selfplay or (source.selfplay and not source.root_policy):
        raise ValueError("self-play or root policy mismatch")
    labels=[] if source.root_policy else None
    actual=collect_search_game(source.initial,source.evaluator,source.make_search,data["playouts"],data["seed"],root_policy=labels,selfplay=source.selfplay,variable_visits=source.variable_visits)
    for k in data:
        if not np.array_equal(data[k],actual[k]):
            raise ValueError("deterministic search mismatch: "+k)
    if labels is not None:
        target=np.stack(labels)
        if target.shape!=data["search_visits"].shape or (target[data["search_visits"]==0]!=0).any():
            raise ValueError("root target support")
        if derived is None:raise ValueError("missing derived target storage")
        derived["root_policy"]=target
    return data

def retained_rows(data):
    # Compute TD and future labels before filtering. Both seats share a turn.
    if "visit_limits" not in data:
        return slice(None)
    keep=data["visit_limits"][:,4].astype(bool)[data["tick"]//4]
    if not keep.any():
        raise ValueError("no weighted training positions")
    return keep

def select_window(row_counts,min_rows=250000,max_rows=None,exponent=1.,expand=1.,scale=None):
    if not row_counts or any(type(n)!=int or n<=0 for n in row_counts) or type(min_rows)!=int or min_rows<1:
        raise ValueError("window rows")
    if max_rows is not None and (type(max_rows)!=int or max_rows<min_rows):raise ValueError("max rows")
    if not math.isfinite(exponent) or exponent<=0 or not math.isfinite(expand) or expand<=0 or (scale is not None and (not math.isfinite(scale) or scale<=0)):
        raise ValueError("window parameters")
    total=sum(row_counts)
    if total<min_rows:raise ValueError("not enough rows")
    desired=upstream(0)["compute_desired_num_rows"](total,min_rows,0,exponent,expand,scale,max_rows)
    # Same whole-file newest-first inclusion as original shuffle.py.
    indices=[];used=0
    for i in range(len(row_counts)-1,-1,-1):
        indices.append(i);used+=row_counts[i]
        if used>=desired:break
    return indices,desired,used

class VerifiedWindow:
    """Local, bounded, one shuffle pass. No arbitrary arrays accepted here.
    Keep data per game and shuffle only row references, not padded fictitious
    Go labels. Exact rerun is deliberately costly, a research audit mode.
    """
    def __init__(self,sources,td_dll,*,seed,min_rows=250000,max_rows=None,keep_rows=None,area=361,max_memory_bytes=512*1024*1024,trajectory_auxiliary=False):
        if not sources or type(max_memory_bytes)!=int or max_memory_bytes<=0:raise ValueError("sources or memory budget")
        if type(trajectory_auxiliary)!=bool:raise ValueError("trajectory profile")
        self._trajectory=[] if trajectory_auxiliary else None
        self._games=[];self._td=[];identities=set();used_bytes=0
        for source in sources:
            derived={}
            data=verify_game(source,derived)
            identity=(data["initial_state_sha256"],data["model_fingerprint"],data["seed"])
            if identity in identities:raise ValueError("duplicate game")
            identities.add(identity)
            td=targets(td_dll,data,area)
            used_bytes+=sum(v.nbytes for v in data.values() if isinstance(v,np.ndarray))+td.nbytes
            keep=retained_rows(data)
            if self._trajectory is not None:
                from katatank.trajectory_targets import derive
                labels=derive(data,source.initial)
                used_bytes+=sum(v.nbytes for v in labels.values())
                self._trajectory.append({k:v[keep] for k,v in labels.items()})
            data.update(derived)
            used_bytes+=sum(v.nbytes for v in derived.values())
            if used_bytes>max_memory_bytes:raise ValueError("bounded window memory limit")
            # Only row-indexed fields enter the window, never truncate the replay.
            if source.variable_visits:
                for k in ROW_FIELDS+("seat","root_policy"):
                    data[k]=data[k][keep]
            self._games.append(data);self._td.append(td[keep])
        if len({"root_policy" in game for game in self._games})!=1:raise ValueError("mixed policy targets")
        self.indices,self.desired,self.used=select_window([len(g["seat"]) for g in self._games],min_rows,max_rows)
        if keep_rows is not None and (type(keep_rows)!=int or keep_rows<1):raise ValueError("keep rows")
        self.kept=min(self.used,keep_rows) if keep_rows is not None else self.used
        env=upstream(seed)
        refs=[np.column_stack((np.full(len(self._games[i]["seat"]),i,np.int64),np.arange(len(self._games[i]["seat"]),dtype=np.int64))) for i in self.indices]
        rows=env["joint_concatenate"]([refs])[0]
        self._refs=env["joint_shuffle_take_first_n"](self.kept,[rows])[0]
        self._refs.setflags(write=False)
        self.cursor=0
    def train_next(self,trainer):
        n=trainer.batch_size
        if self.cursor+n>self.kept:raise StopIteration("no complete batch; tail remains unused")
        refs=self._refs[self.cursor:self.cursor+n]
        data=dict(schema="katatank-shuffled-rows-v1",source="verified_search_window")
        for k in ROW_FIELDS+(("root_policy",) if "root_policy" in self._games[0] else ()):
            data[k]=np.stack([self._games[i][k][row] for i,row in refs])
        data["row_terminal_points"]=np.array([self._games[i]["terminal_points"][self._games[i]["seat"][row]] for i,row in refs],np.float32)
        td=np.stack([self._td[i][row] for i,row in refs])
        if getattr(trainer,"trajectory_auxiliary",False):
            if self._trajectory is None:raise ValueError("trajectory labels require verified trajectory window")
            for k in self._trajectory[0]:
                data[k]=np.stack([self._trajectory[i][k][row] for i,row in refs])
        result=trainer.step(data,td,np.arange(n))
        self.cursor+=n
        return result
