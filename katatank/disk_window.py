"""Disk-backed, same-process verified training rows; original window/permutation.
Optional upstream two-phase and wave dispatch on row references. Raw game files
and row-cache files are local trusted data; no reopening untrusted manifests.
"""
from dataclasses import dataclass
from pathlib import Path
import os,tempfile
import numpy as np
from katatank.training_window import ROW_FIELDS,verify_game,select_window,upstream,retained_rows
from katatank.td_targets import targets
from katatank.bench_archive import file_sha as digest

@dataclass(frozen=True)
class Record:
    path:Path
    sha256:str
    raw_sha256:str
    rows:int
    identity:tuple
    dtype:np.dtype

class DiskStore:
    """Only accepts a GameSource and verifies exact search before admission.
    Keep only small immutable metadata after admission, not evaluator or
    initial arena. The cache is not an authenticated external data format.
    """
    def __init__(self,root,td_dll,*,trajectory_auxiliary=False,area=361,max_memory_bytes=512*1024**2,max_disk_bytes=100*1024**3):
        if type(trajectory_auxiliary)!=bool or type(max_memory_bytes)!=int or type(max_disk_bytes)!=int or min(max_memory_bytes,max_disk_bytes)<=0:
            raise ValueError("disk window budgets")
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.td_dll=td_dll;self.area=area;self.trajectory_auxiliary=trajectory_auxiliary
        self.max_memory_bytes=max_memory_bytes;self.max_disk_bytes=max_disk_bytes
        self._records=[];self._identities=set();self.disk_bytes=0

    def add(self,source):
        raw_sha=digest(source.path)
        derived={}
        data=verify_game(source,derived)
        if digest(source.path)!=raw_sha:raise ValueError("raw game changed during verification")
        identity=(data["initial_state_sha256"],data["model_fingerprint"],data["seed"])
        if identity in self._identities:raise ValueError("duplicate game")
        fields={k:data[k] for k in ROW_FIELDS}
        fields.update(derived)
        if self._records and ("root_policy" in derived)!=("root_policy" in self._records[0].dtype.names):
            raise ValueError("mixed policy targets")
        fields["row_terminal_points"]=np.asarray(data["terminal_points"][data["seat"]],np.float32)
        fields["td"]=targets(self.td_dll,data,self.area)
        if self.trajectory_auxiliary:
            from katatank.trajectory_targets import derive
            fields.update(derive(data,source.initial))
        keep=retained_rows(data)
        fields={k:v[keep] for k,v in fields.items()}
        rows=len(fields["spatial"])
        dtype=np.dtype([(k,v.dtype,v.shape[1:]) for k,v in fields.items()])
        if any(v.shape[0]!=rows or v.dtype.hasobject for v in fields.values()):raise ValueError("invalid disk rows")
        # Array working-set estimate, not a decompression/RSS bound.
        size=sum(v.nbytes for v in data.values() if isinstance(v,np.ndarray))+sum(v.nbytes for k,v in fields.items() if k not in ROW_FIELDS)
        if size>self.max_memory_bytes:raise ValueError("single game array budget")
        if self.disk_bytes+rows*dtype.itemsize>self.max_disk_bytes:raise ValueError("disk cache budget")
        path=self.root/f"rows-{len(self._records):08d}.npy"
        fd,tmp=tempfile.mkstemp(prefix=".rows-",dir=self.root);os.close(fd)
        try:
            mm=np.lib.format.open_memmap(tmp,mode="w+",dtype=dtype,shape=(rows,))
            try:
                for k,v in fields.items():mm[k]=v
                mm.flush()
            finally:
                mm._mmap.close()
            with open(tmp,"rb") as f:os.fsync(f.fileno())
            actual=Path(tmp).stat().st_size
            if self.disk_bytes+actual>self.max_disk_bytes:raise ValueError("disk cache budget")
            h=digest(tmp)
            os.link(tmp,path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        record=Record(path,h,raw_sha,rows,identity,dtype)
        self._records.append(record);self._identities.add(identity);self.disk_bytes+=actual
        return record

    def window(self,*,seed,min_rows=250000,max_rows=None,keep_rows=None,shuffle_workers=0,shuffle_waves=1):
        return DiskWindow(self,seed=seed,min_rows=min_rows,max_rows=max_rows,keep_rows=keep_rows,shuffle_workers=shuffle_workers,shuffle_waves=shuffle_waves)

class DiskWindow:
    def __init__(self,store,*,seed,min_rows,max_rows,keep_rows,shuffle_workers=0,shuffle_waves=1):
        from katatank.two_phase_shuffle import validate_shuffle,shuffle_refs
        validate_shuffle(shuffle_workers,shuffle_waves,True)
        self.records=tuple(store._records)
        self.trajectory_auxiliary=store.trajectory_auxiliary;self.max_memory_bytes=store.max_memory_bytes
        self.indices,self.desired,self.used=select_window([r.rows for r in self.records],min_rows,max_rows)
        if keep_rows is not None and (type(keep_rows)!=int or keep_rows<1):raise ValueError("keep rows")
        self.kept=min(self.used,keep_rows) if keep_rows is not None else self.used
        # Original joint shuffle uses temporary permutation/copy arrays.
        if self.used*64>self.max_memory_bytes:raise ValueError("row reference budget")
        for i in self.indices:
            r=self.records[i]
            if digest(r.path)!=r.sha256:raise ValueError("verified row cache changed")
        if shuffle_workers:
            counts={i:self.records[i].rows for i in self.indices}
            self._refs=shuffle_refs(store.root,counts,seed,self.kept,shuffle_workers,
                memory_bytes=self.max_memory_bytes,disk_bytes=store.max_disk_bytes-store.disk_bytes,
                waves=shuffle_waves,desired_rows=self.desired)
            # Upstream rounds the keep probability independently per group.
            self.kept=len(self._refs)
        else:
            env=upstream(seed)
            refs=[np.column_stack((np.full(self.records[i].rows,i,np.int64),np.arange(self.records[i].rows,dtype=np.int64))) for i in self.indices]
            self._refs=env["joint_shuffle_take_first_n"](self.kept,[env["joint_concatenate"]([refs])[0]])[0]
        self._refs.setflags(write=False);self.cursor=0

    def train_next(self,trainer):
        n=trainer.batch_size
        if self.cursor+n>self.kept:raise StopIteration("no complete batch; tail remains unused")
        if getattr(trainer,"trajectory_auxiliary",False) and not self.trajectory_auxiliary:raise ValueError("trajectory labels require verified trajectory window")
        refs=self._refs[self.cursor:self.cursor+n]
        dt=self.records[int(refs[0,0])].dtype
        if n*dt.itemsize*3+self._refs.nbytes>self.max_memory_bytes:raise ValueError("batch array budget")
        batch=np.empty(n,dtype=dt)
        for i in np.unique(refs[:,0]):
            r=self.records[int(i)];dest=np.flatnonzero(refs[:,0]==i)
            mm=np.load(r.path,mmap_mode="r",allow_pickle=False)
            try:
                if mm.shape!=(r.rows,) or mm.dtype!=dt:raise ValueError("row cache schema changed")
                batch[dest]=mm[refs[dest,1]]
            finally:
                mm._mmap.close()
        # Copy out contiguous fields for original torch tensor path.
        data=dict(schema="katatank-shuffled-rows-v1",source="verified_search_window")
        for k in dt.names:
            if k!="td":data[k]=np.ascontiguousarray(batch[k])
        td=np.ascontiguousarray(batch["td"])
        result=trainer.step(data,td,np.arange(n));self.cursor+=n
        return result
