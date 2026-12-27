"""Reuse upstream Model, with explicit tank-only input/output projection changes.
No claim of original training loss or a final continuous-action policy.
"""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCES={
 "python/katago/train/model_pytorch.py":"fb2a85c2d0595f74bac5ee538096441b52a34f4e",
 "python/katago/train/modelconfigs.py":"3e09f3f581f38ea009c8eb3f61c51def202fb80a",
 "python/katago/train/metrics_pytorch.py":"ef32c0345743e222777e1765b1c73cc7418c5821",
 "python/katago/train/data_processing_pytorch.py":"02e61dcb017b7464300e3193bcfe8d44aef37ea3",
}
def verify():
    for path,oid in SOURCES.items():
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
            raise RuntimeError("upstream model source drift: "+path)
    sys.path.insert(0,str(ROOT/"python"))

# Explicit upstream configurations, not a custom reduced transformer.
TRANSFORMER_CONFIGS=("b7c96h3tfrs-fson-silu","b5c192h3nbttfrs-fson-silu")

# Local names for the original optional V17 Q-head flag.
Q_CONFIGS=tuple(name+"-ktq" for name in TRANSFORMER_CONFIGS)

def tank_model_config(name):
    from copy import deepcopy
    from katago.train import modelconfigs
    if name in Q_CONFIGS:
        cfg=deepcopy(modelconfigs.get_config(name[:-4]))
        cfg["predict_q_values"]=True
        return cfg
    return modelconfigs.get_config(name)

def build_model(config_name):
    verify()
    import torch
    from katago.train import modelconfigs,model_pytorch
    from katatank.nn_features import POS_LEN,SPATIAL,GLOBAL,ACTION_COUNT
    cfg=tank_model_config(config_name)
    conv=cfg["version"]==15 and all(b[1] in ("regular","regulargpool") for b in cfg["block_kind"])
    transformer=cfg["version"]==17 and config_name in TRANSFORMER_CONFIGS+Q_CONFIGS
    if not (conv or transformer) or cfg.get("has_intermediate_head") or cfg.get("metadata_encoder"):
        raise ValueError("unverified model configuration for this boundary")
    m=model_pytorch.Model(cfg,POS_LEN)
    # model_pytorch.py:1434-1438. Its optimized flex kernels assume a
    # top-left rectangle. Six-player outlines violate this precondition.
    # Keep the upstream general masked attention for every tank map.
    if transformer:m.use_flex_attention=False
    orig=m.conv_spatial
    m.conv_spatial=torch.nn.Conv2d(SPATIAL,m.c_trunk,orig.kernel_size,padding="same",bias=False)
    m.linear_global=torch.nn.Linear(GLOBAL,m.c_trunk,bias=False)
    m.bin_input_shape=[SPATIAL,POS_LEN,POS_LEN];m.global_input_shape=[GLOBAL]
    # Retain all original policy branches, global pooling and activation.
    # Change only final projections from per-location Go logits to per-action
    # logits; read the tank's cell in battle and the global branch in prep.
    head=m.policy_head
    heads=head.num_policy_outputs
    head.conv2p=torch.nn.Conv2d(m.c_p1,heads*ACTION_COUNT,1,padding="same",bias=False)
    head.linear_pass2=torch.nn.Linear(m.c_p1,heads*ACTION_COUNT,bias=False)
    m.initialize()
    return m

def forward(model,spatial,global_input,legal,cell,prep):
    import torch
    from katatank.nn_features import ACTION_COUNT,POS_LEN
    raw=model(spatial,global_input)
    if len(raw)!=1:raise RuntimeError("unexpected intermediate heads")
    policy=raw[0][0]
    batch=policy.shape[0];heads=model.policy_head.num_policy_outputs
    policy=policy.reshape(batch,heads,ACTION_COUNT,POS_LEN*POS_LEN+1)
    index=torch.where(prep,POS_LEN*POS_LEN,cell).reshape(batch,1,1,1).expand(-1,heads,ACTION_COUNT,1)
    logits=policy.gather(3,index).squeeze(3)
    if not legal.any(dim=1).all():raise ValueError("no legal action (dead or terminal seat)")
    return logits.masked_fill(~legal[:,None,:],-torch.inf),raw[0][1],raw
