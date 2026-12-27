"""Original NNCacheTable bucket/locking/LRU reused with tank evaluation payload.
Bounded native cache, not the search evalcache or a concurrent search tree.
"""
import ctypes as C
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from katatank.graph_bridge import ROOT,state_key
from katatank.simultaneous_search import NetworkEvaluator
from katatank.recompute_bridge import Direct
from katatank.nn_features import ACTION_COUNT
SOURCES={
"cpp/neuralnet/nneval.h":"0e9ab5791f9db8bb6740290b8cf9649495830fe4",
"cpp/neuralnet/nneval.cpp":"048eaa04bf36517afa60df9a32d67c5ebf6def5a",
"cpp/search/mutexpool.h":"454dd96b040ee085aca099fb686dd7986308a4f4",
"cpp/search/mutexpool.cpp":"3bed32e553933256dd166a40dd8ef5e0b4329d4d",
"cpp/core/hash.h":"bbfb8c0dd7149ad970603f090f2c54b40a0215cf",
"cpp/core/global.h":"455cced8ad16f53f486852b796c9bbc9d5fc3c1d"}
def build_cache(directory):
    d=Path(directory).resolve();d.mkdir(parents=True,exist_ok=True)
    for p,oid in SOURCES.items():
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/p)],text=True).strip()!=oid:
            raise RuntimeError("original NN cache source drift: "+p)
    h=(ROOT/"cpp/neuralnet/nneval.h").read_text()
    start=h.index("class NNCacheTable {");end=h.index("\n};",start)+3
    body=(ROOT/"cpp/neuralnet/nneval.cpp").read_text()
    start2=body.index("NNCacheTable::Bucket::Bucket()");end2=body.index("\n}",body.index("void NNCacheTable::clear()",start2))+2
    cpp=d/"upstream_nn_cache.cpp"
    cpp.write_text(r'''
#include "cpp/search/mutexpool.h"
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
using namespace std;
// Only diagnostic formatting for invalid constructor parameters.
namespace Global {std::string intToString(int n) {return std::to_string(n);}}
// Tank payload, not the original NNOutput ABI.
struct NNOutput {Hash128 nnHash; std::string key; std::vector<double> values;};
'''+h[start:end]+"\n"+body[start2:end2]+r'''
extern "C" {
NNCacheTable* kt_cache_create(int size,int mutexPower) noexcept {
 try {if(size<0||size>10||mutexPower<0||mutexPower>10)return nullptr;
 return new NNCacheTable(size,mutexPower);} catch(...) {return nullptr;}
}
void kt_cache_delete(NNCacheTable* c) noexcept {delete c;}
void kt_cache_clear(NNCacheTable* c) noexcept {c->clear();}
int kt_cache_get(NNCacheTable* c,uint64_t h0,uint64_t h1,const char* key,size_t length,double* out,size_t n) noexcept {
 try {shared_ptr<NNOutput> ret;
 if(!c->get(Hash128(h0,h1),ret))return 0;
 if(ret->key.size()!=length||!std::equal(ret->key.begin(),ret->key.end(),key)||ret->values.size()!=n)return -1;
 std::copy(ret->values.begin(),ret->values.end(),out);return 1;}catch(...) {return -1;}
}
int kt_cache_set(NNCacheTable* c,uint64_t h0,uint64_t h1,const char* key,size_t length,const double* in,size_t n) noexcept {
 try {if(length>262144||n>1024)return -1;
 auto p=make_shared<NNOutput>();p->nnHash=Hash128(h0,h1);p->key.assign(key,length);
 p->values.assign(in,in+n);c->set(p);return 0;}catch(...) {return -1;}
}
}
''')
    lib=d/"libkt_nncache.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC","-pthread","-I",str(ROOT),str(cpp),str(ROOT/"cpp/search/mutexpool.cpp"),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));P=C.c_void_p;U=C.c_uint64;Z=C.c_size_t;D=C.POINTER(C.c_double)
    dll.kt_cache_create.argtypes=[C.c_int,C.c_int];dll.kt_cache_create.restype=P
    for name in ("kt_cache_delete","kt_cache_clear"):
        fun=getattr(dll,name);fun.argtypes=[P];fun.restype=None
    for name in ("kt_cache_get","kt_cache_set"):
        fun=getattr(dll,name);fun.argtypes=[P,U,U,C.c_char_p,Z,D,Z];fun.restype=C.c_int
    return dll
class NativeNNCache:
    def __init__(self,dll,power=6,mutex_power=2):
        self.dll=dll;self.handle=dll.kt_cache_create(power,mutex_power)
        if not self.handle:raise ValueError("cache capacity")
    def close(self):
        if self.handle:self.dll.kt_cache_delete(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def clear(self):
        if not self.handle:raise ValueError("closed cache")
        self.dll.kt_cache_clear(self.handle)
    def _key(self,key):
        if not self.handle or not isinstance(key,bytes) or not 0<len(key)<=262144:raise ValueError("cache key")
        h=hashlib.sha256(key).digest()
        return int.from_bytes(h[:8],"big"),int.from_bytes(h[8:16],"big")
    def get(self,key,n):
        h0,h1=self._key(key)
        if not 0<n<=1024:raise ValueError("payload size")
        out=np.empty(n,np.float64)
        code=self.dll.kt_cache_get(self.handle,h0,h1,key,len(key),out.ctypes.data_as(C.POINTER(C.c_double)),n)
        if code<0:raise RuntimeError("cache hash collision or payload mismatch")
        return out if code else None
    def set(self,key,value):
        h0,h1=self._key(key);v=np.ascontiguousarray(value,dtype=np.float64)
        if v.ndim!=1 or not 0<len(v)<=1024 or not np.isfinite(v).all():raise ValueError("invalid cache payload")
        if self.dll.kt_cache_set(self.handle,h0,h1,key,len(key),v.ctypes.data_as(C.POINTER(C.c_double)),len(v)):
            raise RuntimeError("cache insertion")
class CachedNetworkEvaluator(NetworkEvaluator):
    """Optional cache retained across fresh search trees, model-bound.
    Owner must not close/clear while in flight. No concurrent PyTorch batching.
    """
    def __init__(self,model,cache):
        super().__init__(model);self.cache=cache;self.hits=0;self.misses=0
    def evaluate_batch(self,arenas):
        # Key the complete ordered batch. Repacking a subset of cache misses
        # alone can change floating point arithmetic and thus a close decision.
        self.verify()
        if not 1<=len(arenas)<=16 or any(a.terminal for a in arenas):raise ValueError("invalid live leaf batch")
        prefix=b"KataTank-NN-v3\0"+self.fingerprint.encode()
        raw=[state_key(a,prefix) for a in arenas]
        group=hashlib.sha256(b"".join(hashlib.sha256(k).digest() for k in raw)).digest()
        keys=[k+group+bytes([i]) for i,k in enumerate(raw)]
        width=len(Direct._fields_)
        cached=[self.cache.get(k,a.n*(width+ACTION_COUNT)) for a,k in zip(arenas,keys)]
        if any(payload is None for payload in cached):
            self.misses+=len(arenas)
            results=super().evaluate_batch(arenas)
            self.verify()
            for k,(values,priors) in zip(keys,results):
                v=np.array([[getattr(d,f) for f,_ in Direct._fields_] for d in values])
                self.cache.set(k,np.concatenate((v.reshape(-1),priors.reshape(-1))))
            return results
        self.hits+=len(arenas)
        return [([Direct(*row) for row in v[:a.n*width].reshape(a.n,width)],
                 v[a.n*width:].reshape(a.n,ACTION_COUNT).copy()) for v,a in zip(cached,arenas)]
