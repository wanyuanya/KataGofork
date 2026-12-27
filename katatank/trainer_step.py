"""Bounded single-device steps using the upstream optimizers, Lookahead and SWA."""
import ast
import logging
import math
import subprocess
import textwrap
from typing import Dict,List
from collections import defaultdict
from katatank.nn_model import ROOT,verify,forward,TRANSFORMER_CONFIGS,Q_CONFIGS,tank_model_config
from katatank.nn_features import ACTION_COUNT
SOURCE="python/train.py"
OID="673bc76f8f975cb27e4dae215dbaa2cb2d0e815f"
HELPER="python/katago/train/trainloop_helpers.py"
HELPER_OID="b19e74def8167f3ed1b4c8ff13564408db690420"
OPTIMIZERS=("SGD","AdamW","Muon")
MUON_OID="25527ec4e39369f0accaa6fadbbbb3cf8623ad84"
def upstream_functions(env):
    for path,oid in ((SOURCE,OID),(HELPER,HELPER_OID),("python/katago/train/metrics_logging.py","d2f9d600f0916f9bcb684a3e85f2a25012f7d82f")):
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
            raise RuntimeError("upstream training source mismatch")
    src=(ROOT/SOURCE).read_text();tree=ast.parse(src);lines=src.splitlines(keepends=True)
    for name in ("get_is_muon_suitable","get_weight_decay","get_param_groups","update_and_return_lr_and_wd"):
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
        if len(nodes)!=1:raise RuntimeError("upstream function identity")
        n=nodes[0]
        body=textwrap.dedent("".join(lines[n.lineno-1:n.end_lineno]))
        exec(compile(body,SOURCE+":"+str(n.lineno),"exec"),env)
    if env["use_muon"]:
        for path,oid in (("python/muon/muon.py",MUON_OID),("python/katago/train/perf_config.py","c65b2baddf320273270c068ba6e4f22c427d15b6")):
            if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
                raise RuntimeError("upstream Muon source mismatch")
        from muon.muon import SingleDeviceMuonWithAuxAdam
        env.update(SingleDeviceMuonWithAuxAdam=SingleDeviceMuonWithAuxAdam,
            use_normuon=False,use_aurora=False,aurora_pp_iterations=2,aurora_pp_beta=.5,
            ns_steps=5,use_polar_express=False)
    # Use the complete constructor branch. world_size=1 selects the official
    # single-device class, including its parameter ordering and auxiliary Adam.
    init=textwrap.dedent("".join(lines[959:968]))
    if not init.startswith("if use_adamw:") or not init.rstrip().endswith("momentum=0.9)"):
        raise RuntimeError("upstream optimizer boundary")
    exec(compile(init,SOURCE+":960","exec"),env)
    # Treat this bounded stream as a single epoch, including across resumes.
    update=textwrap.dedent("".join(lines[1894:1898]))
    if not update.startswith('if train_state["global_step_samples"]') or not update.rstrip().endswith('log_if="never")'):
        raise RuntimeError("upstream schedule boundary")
    env["schedule_update"]=compile(update,SOURCE+":1895","exec")
    # Exact lookahead block, using its own existing state variables.
    body=textwrap.dedent("".join(lines[1904:1918]))
    if not body.startswith("in_between_lookaheads = False") or not body.rstrip().endswith("in_between_lookaheads = True"):
        raise RuntimeError("lookahead boundary")
    return compile(body,SOURCE+":1905","exec")

def loss_parts(model,data,td,rows,*,auxiliary=False,trajectory_auxiliary=False,optimistic=False):
    import torch
    from katago.train.metrics_pytorch import Metrics
    source=(data["schema"],data["source"])
    if source not in (("katatank-search-visits-v1","simultaneous_marginal_search"),("katatank-shuffled-rows-v1","verified_search_window")):
        raise ValueError("search data required")
    device=next(model.parameters()).device
    sp,g,l,i,p=[torch.from_numpy(data[k][rows]).to(device) for k in ("spatial","global_input","legal","cell","prep")]
    visits=torch.from_numpy(data["search_visits"][rows]).to(device)
    if (visits<0).any() or (visits[~l]!=0).any() or (visits.sum(1)<=0).any():raise ValueError("invalid visits")
    policy,value,raw=forward(model,sp,g,l,i,p)
    weights=visits
    if "root_policy" in data:
        weights=torch.from_numpy(data["root_policy"][rows]).to(device)
        if (weights.dtype!=torch.int16 or weights.shape!=visits.shape or (weights<0).any()
                or (weights[visits==0]!=0).any() or (weights.sum(1)<=0).any()):
            raise ValueError("invalid root policy target")
    target=weights.float()/weights.sum(1,keepdim=True)
    points=data["row_terminal_points"][rows] if source[0]=="katatank-shuffled-rows-v1" else data["terminal_points"][data["seat"][rows]]
    pts=torch.from_numpy(points/100).to(device)
    v=torch.stack((pts,1-pts,torch.zeros_like(pts)),1)
    t=torch.as_tensor(td[rows],dtype=value.dtype,device=device)
    if not torch.isfinite(v).all() or (v<0).any() or not torch.isfinite(t).all() or (t<0).any() or not torch.allclose(t.sum(2),torch.ones_like(t[:,:,0]),atol=1e-6,rtol=0):raise ValueError("invalid value targets")
    m=Metrics(1,model);m.policy_len=ACTION_COUNT
    w=torch.ones(len(rows),device=device)
    from katatank.loss_policy import tank_loss
    policy_loss=tank_loss(m,"loss_policy_player_samplewise",policy[:,0].masked_fill(~l,-5000.),target,w,w).sum()
    value_loss=tank_loss(m,"loss_value_samplewise",value,v,w,w).sum()
    td_loss=tank_loss(m,"loss_td_value_samplewise",model.postprocess_output(raw)[0][2],t,w,w).sum()
    parts=(policy_loss,value_loss,td_loss)
    # Original version-15 policy coefficient and train.py default value/TD coefficients.
    if model.config.get("predict_q_values"):
        from katatank.q_targets import winloss_loss
        q=torch.from_numpy(data["search_q_wl"][rows]).to(device)
        q_loss=winloss_loss(m,policy,q,visits,l,w).sum()
        parts+=(q_loss,)
    if auxiliary:
        from katatank.auxiliary_targets import auxiliary_losses
        soft,error=auxiliary_losses(m,policy,l,visits,model.postprocess_output(raw)[0],t,w)
        parts+=(8.*soft,error) # original train.py default soft policy coefficient
    if trajectory_auxiliary:
        from katatank.trajectory_targets import trajectory_losses
        parts+=trajectory_losses(m,model,raw,sp,i,p,data,rows,w)
    if optimistic:
        if not auxiliary:raise ValueError("optimistic requires error-head auxiliary training")
        from katatank.optimistic_targets import optimistic_losses
        parts+=optimistic_losses(m,policy,l,target,v,t,model.postprocess_output(raw)[0],w)
    return parts

class TrainerStep:
    def __init__(self,model,batch_size,lr_scale=1.0,*,swa_period=None,auxiliary=False,trajectory_auxiliary=False,optimistic=False,optimizer_name="SGD"):
        import torch
        verify()
        from katago.train.metrics_pytorch import Metrics
        if optimizer_name not in OPTIMIZERS:raise ValueError("unsupported optimizer")
        self.optimizer_name=optimizer_name
        v15=model.config["version"]==15 and model.get_norm_kind()=="fixup"
        v17=any(model.config==tank_model_config(name) for name in TRANSFORMER_CONFIGS+Q_CONFIGS)
        if not (v15 or v17) or batch_size<1 or not math.isfinite(lr_scale) or lr_scale<=0:
            raise ValueError("only V15 fixup or explicit V17 fson branches")
        from katatank.nn_features import SPATIAL,GLOBAL,POS_LEN
        if model.bin_input_shape!=[SPATIAL,POS_LEN,POS_LEN] or model.global_input_shape!=[GLOBAL] or model.policy_head.conv2p.out_channels!=model.policy_head.num_policy_outputs*ACTION_COUNT:
            raise ValueError("tank projection boundary required")
        if type(auxiliary)!=bool:raise ValueError("auxiliary profile must be boolean")
        if type(trajectory_auxiliary)!=bool:raise ValueError("trajectory auxiliary profile must be boolean")
        if type(optimistic)!=bool or (optimistic and not auxiliary):raise ValueError("optimistic requires error-head auxiliary training")
        self.optimistic=optimistic
        self.trajectory_auxiliary=trajectory_auxiliary
        self.auxiliary=auxiliary
        self.adaptive=v17
        self.model=model;self.batch_size=batch_size
        self.state={"global_step_samples":0};self.running={}
        if self.adaptive:
            norms=Metrics.get_model_norms(model)
            self.state["modelnorm_normal_baseline"]=norms["normal"]
            self.state["modelnorm_input_baseline"]=norms["input"]
            if min(norms["normal"],norms["input"])<=0:raise ValueError("invalid initial model norms")
            self.running={"sums":defaultdict(float),"weights":defaultdict(float)}
        self.env=dict(torch=torch,math=math,logging=logging,Dict=Dict,List=List,raw_model=model,train_state=self.state,running_metrics=self.running,
            use_adamw=optimizer_name=="AdamW",use_muon=optimizer_name=="Muon",muon_adam_lr_factor=1.,
            world_size=1,batch_size=batch_size,input_wd_factor=1.,normal_wd_factor=1.,
            normal_attn_wd_factor=1.,get_effective_lr_scale=lambda state:lr_scale,no_lr_warmup=False,
            noreg_lr_factor=1.,head_lr_factor=.5,lookahead_alpha=.5,lookahead_k=6,lookahead_counter=0)
        self.lookahead=upstream_functions(self.env)
        self.optimizer=self.env["optimizer"]
        groups=self.optimizer.param_groups
        flat=[id(p) for g in groups for p in g["params"]]
        if len(flat)!=len(set(flat)) or set(flat)!={id(p) for p in model.parameters()}:raise RuntimeError("invalid upstream parameter grouping")
        self.env["update_and_return_lr_and_wd"]("never")
        self.env["lookahead_cache"]={p:p.detach().clone() for p in model.parameters()}
        self.lr_scale=lr_scale
        self.swa_model=None;self.swa_period=swa_period
        if swa_period is not None:self._enable_swa(swa_period)
    def _enable_swa(self,period):
        from torch.optim.swa_utils import AveragedModel
        if type(period)!=int or period<1:raise ValueError("SWA period")
        lines=(ROOT/SOURCE).read_text().splitlines(keepends=True)
        init=textwrap.dedent("".join(lines[938:941]))
        update=textwrap.dedent("".join(lines[1919:1926]))
        if not init.startswith("new_factor = 1.0 / swa_scale") or not update.startswith("if swa_model is not None and swa_scale is not None:") or not update.rstrip().endswith("swa_model.update_parameters(raw_model)"):
            raise RuntimeError("upstream SWA boundary")
        self.state["swa_sample_accum"]=0.0
        self.env.update(AveragedModel=AveragedModel,swa_scale=8.,swa_period_samples=period)
        exec(compile(init,SOURCE+":939","exec"),self.env)
        self.swa_model=self.env["swa_model"]
        self.swa_update=compile(update,SOURCE+":1920","exec")
    def step(self,data,td,rows):
        import torch
        from katago.train.trainloop_helpers import clip_gradients_and_record
        if len(rows)!=self.batch_size:raise ValueError("fixed batch size")
        self.model.train();self.optimizer.zero_grad(set_to_none=True)
        parts=loss_parts(self.model,data,td,rows,auxiliary=self.auxiliary,trajectory_auxiliary=self.trajectory_auxiliary,optimistic=self.optimistic)
        if self.adaptive:
            from katago.train.metrics_pytorch import Metrics
            from katago.train.metrics_logging import accumulate_metrics
            norm_metrics=Metrics.get_model_norm_metrics(self.model)
        loss=.930*parts[0]+.6*parts[1]+.6*parts[2]+sum(parts[3:])
        if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):raise RuntimeError("nonfinite gradient")
        # train.py 1777-1803, default clip scale and supported norm kinds.
        cap=(2500. if self.optimizer_name=="SGD" else 11000.)*math.sqrt(self.batch_size/256.)/math.sqrt(max(1e-7,self.lr_scale))
        metrics={}
        clip_gradients_and_record(self.model,cap,metrics,self.batch_size)
        self.optimizer.step()
        self.state["global_step_samples"]+=self.batch_size
        if self.adaptive:
            # Original no-lookahead-print accumulation branch. Norms are
            # pre-update as in the original training metrics call. No epoch
            # logging/reset in this bounded research step.
            accumulate_metrics(self.running["sums"],self.running["weights"],norm_metrics,self.batch_size,decay=.995,new_weight=1.)
        self.env["batch_count_this_epoch"]=self.state["global_step_samples"]//self.batch_size
        exec(self.env["schedule_update"],self.env)
        exec(self.lookahead,self.env)
        if self.swa_model is not None:exec(self.swa_update,self.env)
        return {"loss_sum":float(loss.detach()),"samples":self.state["global_step_samples"],"lookahead_counter":self.env["lookahead_counter"]}
