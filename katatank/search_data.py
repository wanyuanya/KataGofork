"""Replay-verified local training data, not a signature or full search proof.
A trusted initial arena is supplied by the caller; never deserialize native
memory or execute code from an NPZ. Root visits are independently reconstructed
from logged joint playout counts; only rerunning search can prove those logs.
"""
import hashlib,os,tempfile
from pathlib import Path
import numpy as np
from katatank.nn_features import encode,ACTIONS,ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN
SCHEMA="katatank-search-visits-v1"
SCALARS=set("schema source model_fingerprint seed playouts initial_state_sha256 end_tick terminal_state_sha256".split())
ARRAYS=set("tick seat spatial global_input legal cell prep search_visits search_q_wl chosen joint_replay terminal_points root_values root_joint_offsets root_joint_actions root_joint_counts".split())
SCOUT_SCHEMA="katatank-search-visits-v2"
LIMIT_SCHEMA="katatank-search-visits-v3"
def fields(schema):
    if schema==LIMIT_SCHEMA:return SCALARS|{"profile"},ARRAYS|{"move_weights","visit_limits"}
    if schema==SCHEMA:return SCALARS,ARRAYS
    if schema==SCOUT_SCHEMA:return SCALARS|{"profile"},ARRAYS|{"move_weights"}
    raise ValueError("unknown search data schema")

def digest(arena):
    raw,changes=arena.native_state_bytes()
    return hashlib.sha256(raw+bytes(changes)).hexdigest()
def validate(data,initial,expected_fingerprint):
    scalars,arrays=fields(data.get("schema"))
    variable=data["schema"]==LIMIT_SCHEMA
    scout=variable or data["schema"]==SCOUT_SCHEMA
    if set(data)!=scalars|arrays or data["source"]!="simultaneous_marginal_search":
        raise ValueError("search data schema")
    fp=data["model_fingerprint"]
    if not isinstance(fp,str) or len(fp)!=64 or any(c not in "0123456789abcdef" for c in fp) or fp!=expected_fingerprint:
        raise ValueError("model provenance")
    seed,budget,end=(data[k] for k in ("seed","playouts","end_tick"))
    if any(type(x)!=int for x in (seed,budget,end)) or not 0<=seed<2**63 or not 1<=budget<=10000 or not 0<end<=7200:
        raise ValueError("game metadata")
    if initial.tick!=0 or initial.terminal or digest(initial)!=data["initial_state_sha256"]:
        raise ValueError("initial state mismatch")
    a=initial.clone();n=a.n
    for k in arrays:
        if not isinstance(data[k],np.ndarray) or data[k].dtype.kind not in "biuf" or not np.isfinite(data[k]).all():
            raise ValueError("invalid array: "+k)
    m=len(data["seat"]);steps=len(data["joint_replay"]);j=len(data["root_joint_counts"])
    if not 1<=steps<=1800 or not 1<=m<=n*steps or not 1<=j<=steps*budget:raise ValueError("record count")
    shapes={"tick":(m,),"seat":(m,),"spatial":(m,SPATIAL,POS_LEN,POS_LEN),"global_input":(m,GLOBAL),
        "legal":(m,ACTION_COUNT),"cell":(m,),"prep":(m,),"search_visits":(m,ACTION_COUNT),"search_q_wl":(m,ACTION_COUNT),"chosen":(m,),
        "joint_replay":(steps,n),"terminal_points":(n,),"root_values":(steps,n,2),
        "root_joint_offsets":(steps+1,),"root_joint_actions":(j,n),"root_joint_counts":(j,)}
    if scout:
        from katatank.selfplay_policy import PROFILE,choose
        if data["profile"]!=PROFILE or data["move_weights"].dtype!=np.float64:raise ValueError("self-play profile")
        shapes["move_weights"]=(m,ACTION_COUNT)
        if any(a.match._build_obs_conf(i)[0]["self"]["tankType"]!="scout" for i in range(n)):
            raise ValueError("wrong starting tank")
    if variable:
        if n!=2 or budget<2 or data["visit_limits"].dtype!=np.float64:
            raise ValueError("invalid variable visits profile")
        shapes["visit_limits"]=(steps,5)
    for k,shape in shapes.items():
        if data[k].shape!=shape:raise ValueError("shape: "+k)
    for k in ("tick","seat","cell","search_visits","chosen","joint_replay","root_joint_offsets","root_joint_actions","root_joint_counts"):
        if data[k].dtype.kind!="i":raise ValueError("signed integer: "+k)
    for k in ("legal","prep"):
        if data[k].dtype!=np.bool_:raise ValueError("boolean: "+k)
    off=data["root_joint_offsets"];counts=data["root_joint_counts"];acts=data["root_joint_actions"]
    if off[0]!=0 or off[-1]!=j or (off<0).any() or (off>j).any() or (off[1:]<=off[:-1]).any() or (counts<=0).any() or (counts>budget).any():
        raise ValueError("root trace offsets or counts")
    if (acts<-1).any() or (acts>=ACTION_COUNT).any() or (data["joint_replay"]<-1).any() or (data["joint_replay"]>=ACTION_COUNT).any():
        raise ValueError("action range")
    if (data["search_visits"]<0).any() or (data["search_visits"]>budget).any():raise ValueError("visit range")
    q=data["search_q_wl"]
    if q.dtype!=np.float32 or (np.abs(q)>1).any() or (q[data["search_visits"]==0]!=0).any():raise ValueError("invalid Q targets")
    rng=np.random.default_rng(seed);row=0
    for step,joint in enumerate(data["joint_replay"]):
        if a.terminal:raise ValueError("extra decision after terminal")
        live=[i for i in range(n) if a.match.S.tanks[i].alive]
        legal={i:encode(a,i) for i in live}
        marg=np.zeros((n,ACTION_COUNT),np.int64)
        sl=slice(int(off[step]),int(off[step+1]));aa=acts[sl];cc=counts[sl]
        active_budget=budget
        if variable:
            from katatank.selfplay_policy import visit_limit
            limit=visit_limit(seed,a.tick,budget,data["root_values"][:step])
            if not np.array_equal(data["visit_limits"][step],limit):
                raise ValueError("visit cap or sample weight mismatch")
            active_budget=limit[0]
        if int(cc.sum(dtype=np.int64))!=active_budget or len(set(map(tuple,aa.tolist())))!=len(aa):
            raise ValueError("root trace budget or duplicate joint")
        for action,c in zip(aa,cc):
            for i,k in enumerate(action):
                if i in legal:
                    if k<0 or not legal[i][2][k]:raise ValueError("illegal root joint")
                    marg[i,k]+=int(c)
                elif k!=-1:raise ValueError("dead seat root action")
        for i in range(n):
            if i not in legal:
                if joint[i]!=-1:raise ValueError("dead seat replay action")
                continue
            if row>=m or data["seat"][row]!=i or data["tick"][row]!=a.tick:
                raise ValueError("row order or identity")
            for k,v in zip(("spatial","global_input","legal","cell","prep"),legal[i]):
                if not np.array_equal(data[k][row],v):raise ValueError("replayed feature mismatch: "+k)
            if not np.array_equal(data["search_visits"][row],marg[i]):raise ValueError("root marginal mismatch")
            if scout:
                weights=data["move_weights"][row]
                if (weights[marg[i]==0]!=0).any() or (a.tick<60 and marg[i,0]!=active_budget):
                    raise ValueError("self-play selection support")
                chosen=choose(weights,seed,a.tick,i)[0]
            else:
                chosen=int(rng.choice(ACTION_COUNT,p=marg[i].astype(np.float64)/active_budget))
            if chosen!=joint[i] or chosen!=data["chosen"][row]:raise ValueError("sampled action mismatch")
            wl,nr=data["root_values"][step,i]
            if abs(wl)>1+1e-6 or abs(nr)>1e-7:raise ValueError("unsupported root value")
            row+=1
        a.advance([dict(ACTIONS[k]) if k>=0 else {} for k in joint])
    if row!=m or not a.terminal or a.tick!=end or digest(a)!=data["terminal_state_sha256"]:
        raise ValueError("terminal replay mismatch")
    pts,_=a.scores()
    if not np.allclose(data["terminal_points"],[pts[i] for i in range(n)],rtol=0,atol=1e-5):
        raise ValueError("terminal points mismatch")
    return data
def save(path,data,initial,expected_fingerprint):
    validate(data,initial,expected_fingerprint)
    p=Path(path).resolve()
    # Exclusive publication after full write, with temp in same filesystem.
    fd,tmp=tempfile.mkstemp(prefix=".katatank-",suffix=".npz",dir=p.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            np.savez_compressed(f,**data);f.flush();os.fsync(f.fileno())
        os.link(tmp,p)
    finally:
        os.unlink(tmp)
def read(path,initial,expected_fingerprint):
    with np.load(path,allow_pickle=False) as z:
        if "schema" not in z.files or z["schema"].shape!=():raise ValueError("missing schema")
        scalars,arrays=fields(z["schema"].item())
        if set(z.files)!=scalars|arrays or len(z.files)!=len(scalars|arrays):raise ValueError("archive fields")
        d={}
        for k in z.files:
            v=z[k]
            if k in scalars:
                if v.shape!=():raise ValueError("non-scalar metadata")
                d[k]=v.item()
            else:d[k]=v
    return validate(d,initial,expected_fingerprint)
