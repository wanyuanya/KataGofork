"""Native full-game trajectory collector, not a substitute KataGo trainer.
Policy priors are deliberately NOT recorded as search visit targets.
"""
import hashlib
import json
import numpy as np
from katatank.nn_features import encode,ACTIONS,ACTION_COUNT,FEATURE_SCHEMA
from katatank.native_arena import NativeArena
from katatank.bench_archive import ARCHIVE_SHA, DUEL_SHA, duel_maps, file_sha, split_maps
import zipfile,gzip

SCHEMA="katatank-trajectory-v1"

def archive_arena(path,mode,map_index):
    # Training split only. Private maps and opponents stay on the user's machine.
    identity = file_sha(path)
    if identity == DUEL_SHA:
        if mode != 2:
            raise ValueError("this map archive supports only --modes 2")
        ident, board, spawns, seed = next(duel_maps(path, "train", map_index, 1))
        return NativeArena(board, spawns, ["scout"]*2, seed=seed), ident
    if identity != ARCHIVE_SHA:
        raise ValueError("archive hash mismatch")
    with zipfile.ZipFile(path) as z:
        maps=split_maps(z,mode,"train")
        if not 0<=map_index<len(maps):raise ValueError("training map index")
        name,ident=maps[map_index]
        row=json.loads(gzip.decompress(z.read(name)))
    return NativeArena(row["map"],row["spawns"],["scout"]*mode,seed=int(row["seed"][:12],16)),ident

def model_fingerprint(model):
    h=hashlib.sha256(FEATURE_SCHEMA.encode()+b'\0')
    items=sorted(model.state_dict().items())
    packed=None
    if items and getattr(items[0][1],"is_cuda",False) and all(getattr(t,"device",None)==items[0][1].device for _,t in items):
        # One device synchronization. Preserve byte order, dtypes, scalar
        # shapes and every buffer in the original per-tensor fingerprint.
        import torch
        packed=torch.cat([t.detach().contiguous().reshape(-1).view(torch.uint8) for _,t in items]).cpu().numpy()
        offset=0
    for name,t in items:
        if packed is None:
            a=t.detach().cpu().contiguous().numpy()
        else:
            size=t.numel()*t.element_size()
            dtype=torch.empty((),dtype=t.dtype,device="cpu").numpy().dtype
            a=packed[offset:offset+size].view(dtype).reshape(tuple(t.shape))
            offset+=size
        h.update(name.encode()+b"\0"+str(a.dtype).encode()+b"\0"+str(a.shape).encode()+b"\0"+a.tobytes())
    return h.hexdigest()

class ModelPrior:
    source="network_prior"
    def __init__(self,model):
        self.model=model.eval()
        self.fingerprint=model_fingerprint(model)
    def __call__(self,rows):
        import torch
        from katatank.nn_model import forward
        device=next(self.model.parameters()).device
        inputs=[torch.from_numpy(x).to(device) for x in map(np.stack,zip(*rows))]
        with torch.inference_mode():
            logits,_,_=forward(self.model,*inputs)
            return torch.softmax(logits[:,0,:],dim=1).cpu().numpy()

class UniformFixture:
    source="uniform_fixture"
    fingerprint="not-a-model"
    def __call__(self,rows):
        a=np.stack([r[2] for r in rows]).astype(np.float64)
        return a/a.sum(axis=1,keepdims=True)

def collect(arena,policy,seed,map_id,sample_stride=1):
    if arena.terminal or arena.tick!=0 or sample_stride<1 or not map_id:
        raise ValueError("expected initial nonterminal game, map ID and positive stride")
    if policy.source not in ("network_prior","uniform_fixture"):
        raise ValueError("unsupported policy source; never label priors as search visits")
    if isinstance(policy,ModelPrior) and model_fingerprint(policy.model)!=policy.fingerprint:
        raise ValueError("stale model fingerprint; create a new ModelPrior")
    a=arena.clone();n=a.n;rng=np.random.default_rng(seed)
    records=[];decision=0
    raw,changes=a.native_state_bytes()
    game_id=hashlib.sha256(raw+bytes(changes)+str(seed).encode()+map_id.encode()+policy.fingerprint.encode()).hexdigest()
    while not a.terminal:
        seats=[i for i in range(n) if a.match.S.tanks[i].alive]
        rows=[encode(a,i) for i in seats]
        probs=np.asarray(policy(rows),dtype=np.float64)
        if probs.shape!=(len(seats),ACTION_COUNT) or not np.isfinite(probs).all() or (probs<0).any():
            raise ValueError("invalid policy")
        # All seat observations and priors are obtained before any action is applied.
        joint=[{} for _ in range(n)]
        for k,(i,row) in enumerate(zip(seats,rows)):
            legal=row[2];p=probs[k]
            if np.any(p[~legal]!=0) or not np.isclose(p.sum(),1,rtol=1e-6,atol=1e-7):
                raise ValueError("invalid legal policy")
            p=p/p.sum()
            chosen=int(rng.choice(ACTION_COUNT,p=p))
            joint[i]=dict(ACTIONS[chosen])
            if decision%sample_stride==0:
                records.append((a.tick,i,row,p.astype(np.float32),chosen))
        before=a.tick;a.advance(joint)
        if a.tick<=before and not a.terminal:raise RuntimeError("nonprogressing referee")
        decision+=1
    if isinstance(policy,ModelPrior) and model_fingerprint(policy.model)!=policy.fingerprint:
        raise RuntimeError("model weights changed during collection")
    points,results=a.scores()
    ranks={r["seat"]:r["rank"] for r in results}
    outcome=np.zeros((n,3),np.float32)
    # Explicit raw pairwise outcome, in WIN, LOSS, TIE order.
    # For official linear placement points, win + tie/2 is the point fraction.
    for i in range(n):
        for j in range(n):
            if i!=j:outcome[i,0 if ranks[i]<ranks[j] else 1 if ranks[i]>ranks[j] else 2]+=1/(n-1)
        if abs(float(outcome[i,0]+outcome[i,2]/2)*100-points[i])>0.0001:
            raise RuntimeError("placement point mismatch")
    tick,seat,features,prior,chosen=zip(*records)
    spatial,global_input,legal,cell,prep=map(np.stack,zip(*features))
    indices=np.array(seat,dtype=np.int16)
    return dict(schema=np.array(SCHEMA),game_id=np.array(game_id),map_id=np.array(map_id),mode=np.array(n),
        source=np.array(policy.source),model_fingerprint=np.array(policy.fingerprint),seed=np.array(seed),
        end_tick=np.array(a.tick),decisions=np.array(decision),sample_stride=np.array(sample_stride),
        tick=np.array(tick,np.int32),seat=indices,spatial=spatial,global_input=global_input,legal=legal,
        cell=cell,prep=prep,prior=np.stack(prior),chosen=np.array(chosen,np.int16),
        terminal_points=np.array([points[i] for i in range(n)],np.float32),
        terminal_ranks=np.array([ranks[i] for i in range(n)],np.int16),pairwise_outcome=outcome[indices])

def validate(data):
    """Fail closed on malformed or inconsistent data; not cryptographic proof
    of origin. Replaying actions is a separate requirement."""
    from katatank.nn_features import SPATIAL,GLOBAL,POS_LEN
    expected=set("schema game_id map_id mode source model_fingerprint seed end_tick decisions sample_stride tick seat spatial global_input legal cell prep prior chosen terminal_points terminal_ranks pairwise_outcome".split())
    if set(data)!=expected or str(data["schema"])!=SCHEMA:raise ValueError("trajectory schema")
    n=int(data["mode"]);end=int(data["end_tick"]);stride=int(data["sample_stride"])
    if n not in (2,4,6) or not 0<end<=7200 or stride<1 or int(data["decisions"])<1:raise ValueError("game metadata")
    source=str(data["source"]);fp=str(data["model_fingerprint"])
    if source not in ("uniform_fixture","network_prior") or (source=="uniform_fixture" and fp!="not-a-model") or (source=="network_prior" and (len(fp)!=64 or any(c not in "0123456789abcdef" for c in fp))):raise ValueError("policy provenance")
    seat=data["seat"];tick=data["tick"];m=len(seat)
    if not m:raise ValueError("empty trajectory")
    shapes={"seat":(m,),"tick":(m,),"spatial":(m,SPATIAL,POS_LEN,POS_LEN),"global_input":(m,GLOBAL),"legal":(m,ACTION_COUNT),"cell":(m,),"prep":(m,),"prior":(m,ACTION_COUNT),"chosen":(m,),"terminal_points":(n,),"terminal_ranks":(n,),"pairwise_outcome":(m,3)}
    for k,shape in shapes.items():
        if data[k].shape!=shape or not np.isfinite(data[k]).all():raise ValueError("shape or nonfinite: "+k)
    for k in ("seat","tick","cell","chosen","terminal_ranks"):
        if data[k].dtype.kind not in "iu":raise ValueError("integer field: "+k)
    if data["legal"].dtype!=np.bool_ or data["prep"].dtype!=np.bool_:raise ValueError("boolean field")
    if (seat<0).any() or (seat>=n).any() or (tick<0).any() or (tick>=end).any() or (tick%4!=0).any() or (tick//4%stride!=0).any() or np.any(tick[1:]<tick[:-1]) or len(set(zip(tick.tolist(),seat.tolist())))!=m:raise ValueError("row identity")
    chosen=data["chosen"];legal=data["legal"];prior=data["prior"];cell=data["cell"];prep=data["prep"]
    if (chosen<0).any() or (chosen>=ACTION_COUNT).any() or not legal[np.arange(m),chosen].all():raise ValueError("illegal chosen action")
    if (prior<0).any() or (prior[~legal]!=0).any() or not np.allclose(prior.sum(1),1,atol=1e-6,rtol=0) or (prior[np.arange(m),chosen]<=0).any():raise ValueError("invalid prior")
    if (cell<0).any() or (cell>=POS_LEN*POS_LEN).any() or not np.all(prep==(tick<60)) or (legal[prep,7:]).any() or (legal[~prep,:7]).any():raise ValueError("phase or cell")
    if not np.all(data["spatial"][:,0].reshape(m,-1)[np.arange(m),cell]==1):raise ValueError("cell outside board mask")
    rank=data["terminal_ranks"];points=data["terminal_points"]
    if (rank<1).any() or (rank>n).any():raise ValueError("rank range")
    pair=np.zeros((n,3),np.float64)
    for i in range(n):
        for j in range(n):
            if i!=j:pair[i,0 if rank[i]<rank[j] else 1 if rank[i]>rank[j] else 2]+=1/(n-1)
    if not np.allclose(points,100*(pair[:,0]+pair[:,2]/2),atol=1e-4,rtol=0) or not np.allclose(data["pairwise_outcome"],pair[seat],atol=1e-6,rtol=0):raise ValueError("terminal labels disagree")
    return data

def save(path,data):
    validate(data)
    with open(path,"xb") as f:np.savez_compressed(f,**data)
def read(path):
    with np.load(path,allow_pickle=False) as z:
        return validate({k:z[k] for k in z.files})

def value_smoke_loss(model,data):
    """Original cross_entropy on actual terminal placement-derived target.
    Not full KataGo Metrics: Go noResult is not a tie, so split pairwise
    ties equally into win and loss, leave noResult zero. Provisional tank
    objective only. No policy loss from priors or sampled actions.
    """
    validate(data)
    import torch
    from katatank.nn_model import forward,verify
    verify()
    from katago.train.metrics_pytorch import cross_entropy
    device=next(model.parameters()).device
    sp,g,l,i,p=[torch.from_numpy(data[k]).to(device) for k in ("spatial","global_input","legal","cell","prep")]
    _,logits,_=forward(model,sp,g,l,i,p)
    pair=torch.from_numpy(data["pairwise_outcome"]).to(device)
    target=torch.stack((pair[:,0]+pair[:,2]*.5,pair[:,1]+pair[:,2]*.5,torch.zeros_like(pair[:,0])),dim=1)
    return cross_entropy(logits,target,1).mean()
