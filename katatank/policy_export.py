"""Single-file NumPy policy for the b7c96 V17 family. No privileged search."""
import argparse,base64,inspect,io,json,hashlib
from pathlib import Path
import numpy as np
from katatank.nn_features import ACTIONS,ACTION_COUNT,TANK_TYPES,BATTLE_ACTIONS,GLOBAL,POS_LEN,SPATIAL,TANK_FIELDS,wall_grid,encode_public,legal_actions
from katatank.trajectory import model_fingerprint
from katatank.contract import PLAYER_COUNTS
from katatank.nn_model import Q_CONFIGS,TRANSFORMER_CONFIGS,tank_model_config,verify

def policy_logits(observation,configuration):
    spatial,g,legal,cell,prep=encode_public(observation,configuration)
    if not legal.any():raise ValueError("no live actions")
    valid=spatial[0].reshape(-1).astype(bool)
    size=int(valid.sum())
    # Masked tokens never contribute keys/values. Keep all convolution
    # neighbors before gathering the valid cells in row-major order.
    patches=np.lib.stride_tricks.sliding_window_view(np.pad(spatial,((0,0),(1,1),(1,1))),(3,3),axis=(1,2))
    patches=patches.transpose(1,2,0,3,4).reshape(POS_LEN**2,-1)[valid]
    x=patches@W["conv_spatial.weight"].reshape(96,-1).T+g@W["linear_global.weight"].T
    cos=W["cos"][valid];sin=W["sin"][valid]
    def silu(z):return z/(1+np.exp(np.clip(-z,-80,80)))
    def rms(z,w):return z/np.sqrt(np.mean(z*z,axis=1,keepdims=True)+np.float32(1e-6))*w
    def rotate(z):
        y=np.empty_like(z)
        y[:,:,0::2]=-z[:,:,1::2];y[:,:,1::2]=z[:,:,0::2]
        return z*cos+y*sin
    for i in range(0,14,2):
        k="blocks."+str(i)+"."
        xn=rms(x,W[k+"norm1.weight"])
        q,key,v=[(xn@W[k+b+"_proj.weight"].T).reshape(size,3,32).transpose(1,0,2) for b in ("q","k","v")]
        attn=(rotate(q)@rotate(key).transpose(0,2,1))*np.float32(32**-.5)
        attn-=attn.max(axis=2,keepdims=True)
        np.exp(attn,out=attn)
        attn/=attn.sum(axis=2,keepdims=True)
        x=x+(attn@v).transpose(1,0,2).reshape(size,96)@W[k+"out_proj.weight"].T
        k="blocks."+str(i+1)+"."
        xn=rms(x,W[k+"norm.weight"])
        h=silu(xn@W[k+"ffn_linear1.weight"].T)*(xn@W[k+"ffn_linear_gate.weight"].T)
        x=x+h@W[k+"ffn_linear2.weight"].T
    x=silu((x-W["norm_trunkfinal.running_mean"])/W["norm_trunkfinal.running_std"]*W["mult"]+W["norm_trunkfinal.beta"])
    p="policy_head."
    pooled=silu(x@W[p+"conv1g.weight"].T+W[p+"biasg.beta"])
    avg=pooled.mean(0)
    features=np.concatenate((avg,avg*np.float32((size**.5-14)/10),pooled.max(0)))
    if prep:
        out=silu(features@W[p+"linear_pass.weight"].T+W[p+"linear_pass.bias"])@W[p+"linear_pass2.weight"].T
    else:
        local=x[int(valid[:cell].sum())]@W[p+"conv1p.weight"].T+features@W[p+"linear_g.weight"].T
        out=silu(local+W[p+"bias2.beta"])@W[p+"conv2p.weight"].T
    if not np.isfinite(out).all():raise ValueError("invalid policy")
    return np.where(legal,out,-np.inf)

def agent(observation,configuration):
    return dict(ACTIONS[int(np.argmax(policy_logits(observation,configuration)))])

def export_policy(model,dest):
    verify()
    if model.training or not any(model.config==tank_model_config(n) for n in (Q_CONFIGS[0],TRANSFORMER_CONFIGS[0])):
        raise ValueError("expected frozen V17 b7c96h3tfrs-fson-silu model")
    state={k:t.detach().cpu().numpy().astype(np.float32,copy=False) for k,t in model.state_dict().items()
           if k.startswith(("conv_spatial.","linear_global.","blocks.","norm_trunkfinal.","policy_head."))}
    for k in list(state):
        if k.startswith("policy_head.") or k=="norm_trunkfinal.beta":
            state[k]=state[k].squeeze()
        if k in ("policy_head.linear_pass2.weight","policy_head.conv2p.weight"):state[k]=state[k][:ACTION_COUNT]
    norm=model.norm_trunkfinal
    state["mult"]=(state.pop("norm_trunkfinal.gamma").reshape(96)+int(norm.gamma_weight_decay_center_1))*(norm.scale if norm.scale is not None else 1)
    for fn in ("cos","sin"):
        state[fn]=getattr(model.blocks[0],fn+"_cached").detach().cpu().numpy()
    if not all(np.isfinite(v).all() for v in state.values()) or (state["norm_trunkfinal.running_std"]<=0).any():
        raise ValueError("invalid inference weights")
    buf=io.BytesIO()
    np.savez_compressed(buf,**state)
    constants=dict(PLAYER_COUNTS=PLAYER_COUNTS,TANK_TYPES=TANK_TYPES,BATTLE_ACTIONS=BATTLE_ACTIONS,ACTIONS=ACTIONS,ACTION_COUNT=ACTION_COUNT,
                   POS_LEN=POS_LEN,GLOBAL=GLOBAL,SPATIAL=SPATIAL,TANK_FIELDS=TANK_FIELDS)
    src="# Local NumPy V17 policy only. Requires NumPy. No search or network access.\nimport base64,io,math\nfrom functools import lru_cache\nimport numpy as np\n"
    src+="".join(k+"="+repr(v)+"\n" for k,v in constants.items())
    src+="FINGERPRINT="+repr(model_fingerprint(model))+"\n"
    src+="with np.load(io.BytesIO(base64.b85decode("+repr(base64.b85encode(buf.getvalue()))+")),allow_pickle=False) as weights:\n    W=dict(weights)\n"
    src+="\n".join(inspect.getsource(fn) for fn in (legal_actions,wall_grid,encode_public,policy_logits,agent))
    payload=src.encode()
    if len(payload)>10_000_000:raise ValueError("export larger than 10 MB")
    compile(src,"policy.py","exec")
    with Path(dest).open("xb") as out:out.write(payload)
    return dict(fingerprint=model_fingerprint(model),bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),scope="PUBLIC_POLICY_ONLY")

if __name__=="__main__":
    from katatank.checkpoint import load_checkpoint
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint");p.add_argument("dest")
    args=p.parse_args()
    t=load_checkpoint(args.checkpoint,device="cpu",allow_v17=True)
    m=t.swa_model.module if t.swa_model is not None and int(t.swa_model.n_averaged)>0 else t.model
    print(json.dumps(export_policy(m.eval(),args.dest)))
