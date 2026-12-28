"""Bounded synchronous local training cycles based on upstream synchronous_loop.sh.
No automatic competition submission, no strength or gatekeeper claim.
"""
import argparse,copy,json,subprocess,re,sys,time
from pathlib import Path
from contextlib import contextmanager
from katatank.nn_model import ROOT,build_model
from katatank.bench_archive import file_sha as sha
from katatank.trajectory import model_fingerprint,archive_arena
from katatank.simultaneous_search import NetworkEvaluator,collect_search_game
from katatank.wave_search import WaveSearch
from katatank.gatekeeper import evaluate_pairs,verify_pairs
from katatank.search_data import save
from katatank.training_window import GameSource,VerifiedWindow
from katatank.two_phase_shuffle import validate_shuffle
from katatank.trainer_step import TrainerStep,OPTIMIZERS
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.td_targets import build_td
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute

UPSTREAM={
 ".github/workflows/build.yml":"301e79e9fbb71c531ddb3023dd24e9e5761d8ef3",
 ".github/workflows/onnx-backend.yml":"1646b19ecffcc75e8362e061f5841cc5e0fb5688",
 "python/selfplay/synchronous_loop.sh":"2120a2abd04517811b1b66db2436533359ea0c19",
 "python/selfplay/train.sh":"eb57ce4920cc02c525ca4257ebd77404918ef98d",
 "python/selfplay/shuffle_and_export_loop.sh":"b1c307f9c152f5463d6835ee43ce9711c1234bd7",
 "python/selfplay/export_model_for_selfplay.sh":"3d2e9061136d0ec766cc4eb806f4b6c36d86cfef"}
def upstream_defaults():
    for path,oid in UPSTREAM.items():
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
            raise RuntimeError("official workflow or loop drift: "+path)
    src=(ROOT/"python/selfplay/synchronous_loop.sh").read_text()
    names=("NUM_GAMES_PER_CYCLE","NUM_THREADS_FOR_SHUFFLING","NUM_TRAIN_SAMPLES_PER_EPOCH","MAX_TRAIN_PER_DATA","NUM_TRAIN_SAMPLES_PER_SWA","BATCHSIZE","SHUFFLE_MINROWS","MAX_TRAIN_SAMPLES_PER_CYCLE","TAPER_WINDOW_SCALE","SHUFFLE_KEEPROWS")
    return {k:int(re.search(r"^"+k+r"=(\d+)\b",src,re.M).group(1)) for k in names}
def run_cycles(trainer,config,output,provider,*,cycles,playouts,depth,min_rows,max_samples,keep_rows,seed=123,max_memory_bytes=512*1024*1024,progress=False,disk_window=False,max_disk_bytes=100*1024**3,leaf_batch=1,gate_maps=(),shuffle_workers=0,shuffle_waves=1,session=None,cache=None,epoch_samples=0,train_ratio=None,root_policy=False,scout_selfplay=False,variable_visits=False):
    """provider(cycle) -> trusted (initial arena, map identifier, game seed).
    Local only; one pass through each selected row per cycle. Prior model
    snapshots are retained to reverify previous data in memory mode.
    Optional balanced gates select a local continuation checkpoint only.
    """
    import torch
    defaults=upstream_defaults()
    if type(cycles)!=int or not 1<=cycles<=100 or type(playouts)!=int or not 1<=playouts<=10000 or type(depth)!=int or not 1<=depth<=32:raise ValueError("cycle/search limits")
    if type(seed)!=int or not 0<=seed<2**32-cycles or max_samples<6*trainer.batch_size:raise ValueError("seed or training budget")
    if trainer.env["lookahead_counter"]!=0:raise ValueError("start at synchronized boundary")
    if type(leaf_batch)!=int or not 1<=leaf_batch<=min(16,playouts):raise ValueError("leaf batch budget")
    validate_shuffle(shuffle_workers,shuffle_waves,disk_window)
    if session is not None and not disk_window:raise ValueError("recovery needs disk window")
    if type(root_policy)!=bool or (trainer.state.get("tank_root_policy") and not root_policy):
        raise ValueError("root policy profile changed")
    from katatank.selfplay_policy import PROFILE
    if type(scout_selfplay)!=bool or (scout_selfplay and not root_policy):raise ValueError("scout self-play requires root policy")
    if "tank_selfplay_profile" in trainer.state and (not scout_selfplay or trainer.state["tank_selfplay_profile"]!=PROFILE):
        raise ValueError("cannot drop or switch the self-play profile")
    if type(variable_visits)!=bool or (variable_visits and (not scout_selfplay or playouts<2)):
        raise ValueError("variable visits require scout self-play and at least two visits")
    if trainer.state.get("tank_variable_visits") and not variable_visits:
        raise ValueError("cannot drop variable visits on resume")
    if variable_visits:trainer.state["tank_variable_visits"]=True
    if scout_selfplay:trainer.state["tank_selfplay_profile"]=PROFILE
    if root_policy:trainer.state["tank_root_policy"]=True
    if type(epoch_samples)!=int or epoch_samples<0 or epoch_samples%(6*trainer.batch_size) or epoch_samples>min(keep_rows,max_samples):
        raise ValueError("budget epoch must contain whole Lookahead blocks")
    if trainer.state.get("tank_train_bucket") and not epoch_samples:raise ValueError("cannot drop active train budget")
    if train_ratio is not None and not epoch_samples:raise ValueError("ratio needs train budget")
    gate_maps=tuple(gate_maps)
    reserved={m for m,a in gate_maps}
    if len(reserved)!=len(gate_maps) or any(a.n not in (2,4,6) or a.terminal or a.tick!=0 for _,a in gate_maps):
        raise ValueError("unique live rotation gate maps required")
    trained=set(trainer.state.get("tank_train_maps",[]))
    reserved.update(trainer.state.get("tank_gate_maps",[]))
    if session is not None:trained.update(session.state["trained"])
    if trained & reserved:raise ValueError("gate map previously trained")
    if gate_maps and trainer.state.get("tank_unknown_history"):raise ValueError("unverified map history for gate")
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    d=out/"native";d.mkdir()
    g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));td=build_td(d)
    sources=[];reports=[];seen=set()
    store=None
    if disk_window:
        from katatank.disk_window import DiskStore
        store=DiskStore(out/"verified-rows",td,trajectory_auxiliary=trainer.trajectory_auxiliary,max_memory_bytes=max_memory_bytes,max_disk_bytes=max_disk_bytes)
    commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    dirty=bool(subprocess.check_output(["git","-C",str(ROOT),"status","--porcelain","--untracked-files=normal"]))
    @contextmanager
    def make_search(e):
        with GraphTable(g) as table,WaveSearch(table,*libs,e,e.fingerprint.encode(),depth,leaf_batch=leaf_batch) as search:
            # Gate games share the tank restriction but receive no self-play noise.
            search.scout_only=scout_selfplay
            yield search
    start_cycle=0
    partial=None
    if session is not None:
        from katatank.training_session import restore_random
        session.restore_store(store)
        if "checkpoint" not in session.state:
            initial_path=out/"initial.ckpt"
            save_checkpoint(trainer,initial_path,config,allow_v17=True)
            session.publish(0,trainer,initial_path,store,seen,trained)
        if session.state["samples"]!=trainer.state["global_step_samples"]:raise ValueError("session samples")
        start_cycle=session.state["cycle"]
        partial=session.state["partial"]
        seen=set(map(tuple,session.state["seen"]))
        restore_random(session.state["rng"],next(trainer.model.parameters()).device)
    for cycle in range(start_cycle,cycles):
        started=time.monotonic()
        folder=out/f"cycle-{cycle:04d}";folder.mkdir()
        incumbent=trainer if partial is None else session.trainer(partial["baseline"])
        use_swa=incumbent.swa_model is not None and int(incumbent.swa_model.n_averaged)>0
        frozen=copy.deepcopy(incumbent.swa_model.module if use_swa else incumbent.model).eval()
        if cache is None:evaluator=NetworkEvaluator(frozen)
        else:
            from katatank.nn_cache import CachedNetworkEvaluator
            evaluator=CachedNetworkEvaluator(frozen,cache)
        def factory(e=evaluator):return make_search(e)
        baseline=folder/"baseline.ckpt"
        trainer.state["tank_gate_maps"]=sorted(reserved)
        trainer.state["tank_train_maps"]=sorted(trained)
        if partial is not None:
            baseline=session.checked(partial["baseline"])
            entries=partial["entries"]
            restore_random(session.state["rng"],next(trainer.model.parameters()).device)
        else:
            if gate_maps or session is not None:save_checkpoint(trainer,baseline,config,allow_v17=True)
            entries=[]
        for idx,(initial,map_id,game_seed) in enumerate(provider(cycle) if partial is None else ()):
            if not isinstance(map_id,str) or not map_id or (map_id,game_seed,evaluator.fingerprint) in seen:raise ValueError("invalid or repeated game manifest")
            if map_id in reserved or (gate_maps and initial.n not in {a.n for _,a in gate_maps}):raise ValueError("training and gate split or mode")
            trained.add(map_id)
            seen.add((map_id,game_seed,evaluator.fingerprint))
            if progress:print(f"cycle={cycle} mode={initial.n} map={map_id} collecting",file=sys.stderr,flush=True)
            start_game=time.monotonic()
            data=collect_search_game(initial,evaluator,factory,playouts,game_seed,selfplay=scout_selfplay,variable_visits=variable_visits)
            collect_seconds=time.monotonic()-start_game
            path=folder/f"game-{idx:06d}.npz";save(path,data,initial,evaluator.fingerprint)
            entries.append(dict(map_id=map_id,seed=game_seed,rows=len(data["seat"]),sha256=sha(path),mode=initial.n,
                end_tick=data["end_tick"],decisions=len(data["joint_replay"]),collect_seconds=collect_seconds,
                playouts_per_second=playouts*len(data["joint_replay"])/collect_seconds))
            rows=len(data["seat"])
            if scout_selfplay:
                battles=~data["prep"]
                spread=(data["search_visits"][battles]>0).sum(axis=1)
                entries[-1].update(profile=PROFILE,battle_rows=len(spread),visited_actions=int(spread.sum()),
                    single_action_rows=int((spread==1).sum()),fire_choices=int(((data["chosen"][battles]-7)%2).sum()))
            if variable_visits:
                from katatank.training_window import retained_rows
                limits=data["visit_limits"]
                entries[-1].update(raw_rows=rows,rows=int(retained_rows(data).sum()),
                    cheap_turns=int(limits[:,3].sum()),visits=int(limits[:,0].sum()),
                    playouts_per_second=float(limits[:,0].sum())/collect_seconds)
            del data
            source=GameSource(path,initial.clone(),evaluator,factory,root_policy=root_policy,selfplay=scout_selfplay,variable_visits=variable_visits)
            if store is None:sources.append(source)
            else:store.add(source)
            if progress:print(f"cycle={cycle} game={idx} rows={rows} saved",file=sys.stderr,flush=True)
        if not entries:raise ValueError("empty generation")
        if progress:print(f"cycle={cycle} preparing window",file=sys.stderr,flush=True)
        if store is None:
            window=VerifiedWindow(sources,td,seed=seed+cycle,min_rows=min_rows,keep_rows=keep_rows,max_memory_bytes=max_memory_bytes,trajectory_auxiliary=trainer.trajectory_auxiliary)
        else:
            window=store.window(seed=seed+cycle,min_rows=min_rows,keep_rows=keep_rows,
                                shuffle_workers=shuffle_workers,shuffle_waves=shuffle_waves)
        before=model_fingerprint(incumbent.model);sample_before=incumbent.state["global_step_samples"]
        trainer.state["tank_train_maps"]=sorted(trained)
        budget=None
        if epoch_samples:
            from katatank.train_budget import allocate
            previous=incumbent.state.get("tank_train_bucket")
            new_rows=sum(row["rows"] for row in entries)
            total=(previous["total_num_data_rows"] if previous else 0)+new_rows
            ratio=defaults["MAX_TRAIN_PER_DATA"] if train_ratio is None else train_ratio
            allowed,budget=allocate(previous,total,epoch_samples,ratio,max_samples,window.kept)
            if partial is not None and trainer.state.get("tank_train_bucket")!=budget:
                raise ValueError("restored training budget mismatch")
            trainer.state["tank_train_bucket"]=budget
            steps=allowed//trainer.batch_size
        else:
            steps=(min(window.kept,max_samples)//(6*trainer.batch_size))*6
        if steps<6:
            if not epoch_samples or partial is not None:raise ValueError("insufficient rows for one complete Lookahead cycle")
            # As in stop-when-train-bucket-limited, no model update. Commit
            # the new data and resume collecting at the next cycle.
            selected=folder/"deferred.ckpt"
            save_checkpoint(trainer,selected,config,allow_v17=True)
            record=dict(cycle=cycle,source_commit=commit,source_dirty=dirty,status="COLLECT_MORE_ROWS",trained_samples=0,
                selected_samples=sample_before,selected_checkpoint=selected.name,selected_sha256=sha(selected),new_games=entries,
                producer_fingerprint=evaluator.fingerprint,next_producer_fingerprint=evaluator.fingerprint,train_bucket=budget)
            (folder/"report.json").write_text(json.dumps(record,indent=2)+"\n")
            if session is not None:session.publish(cycle+1,trainer,selected,store,seen,trained,report=folder/"report.json")
            reports.append(record)
            continue
        if session is not None:
            if partial is None:
                session.save_progress(folder,cycle,trainer,store,seen,trained,window,entries,baseline,steps)
            else:
                session.seek(window,steps,trainer.batch_size,sample_before)
                partial=None
        first=window.cursor//trainer.batch_size if session is not None else 0
        for step in range(first,steps):
            last=window.train_next(trainer)
            if session is not None and step+1<steps and (step+1)%session.options["save_every_steps"]==0:
                session.save_progress(folder,cycle,trainer,store,seen,trained,window,entries,baseline,steps)
            if progress and (step%6==5 or step==steps-1):print(f"cycle={cycle} step={step+1}/{steps} samples={last['samples']} loss_sum={last['loss_sum']:.6g}",file=sys.stderr,flush=True)
        after=model_fingerprint(trainer.model)
        if before==after:raise RuntimeError("no model update")
        ckpt=folder/"candidate.ckpt"
        trainer.state["tank_train_maps"]=sorted(trained)
        save_checkpoint(trainer,ckpt,config,allow_v17=True)
        device=str(next(trainer.model.parameters()).device)
        def restore(path):
            return load_checkpoint(path,device=device,expected_config=config,expected_batch=trainer.batch_size,
                expected_optimizer=trainer.optimizer_name,allow_v17=True)
        restored=restore(ckpt)
        if model_fingerprint(restored.model)!=after:raise RuntimeError("checkpoint identity")
        next_swa=restored.swa_model is not None and int(restored.swa_model.n_averaged)>0
        next_fp=model_fingerprint(restored.swa_model.module if next_swa else restored.model)
        record=dict(cycle=cycle,source_commit=commit,source_dirty=dirty,official_defaults=defaults,model=config,auxiliary=trainer.auxiliary,trajectory_auxiliary=trainer.trajectory_auxiliary,optimistic=trainer.optimistic,producer_fingerprint=evaluator.fingerprint,
            optimizer=trainer.optimizer_name,device=device,playouts=playouts,depth=depth,leaf_batch=leaf_batch,
            max_live_batch_rows=evaluator.max_batch_rows,batch_size=trainer.batch_size,seed=seed+cycle,
            producer_kind="swa" if use_swa else "raw",next_producer_fingerprint=next_fp,next_producer_kind="swa" if next_swa else "raw",
            shuffle_workers=shuffle_workers,shuffle_waves=shuffle_waves,shuffled_rows=window.kept,resumed_at_step=first,
            raw_before=before,raw_after=after,new_games=entries,window_rows=window.used,trained_samples=last["samples"]-sample_before,
            cumulative_samples=last["samples"],checkpoint_sha256=sha(ckpt),swa_snapshots=int(restored.swa_model.n_averaged) if restored.swa_model is not None else 0,
            elapsed_seconds=time.monotonic()-started,window_storage="disk" if store is not None else "memory",verified_disk_bytes=store.disk_bytes if store is not None else 0,status="RESEARCH_CANDIDATE_NOT_GATED")
        record.update(train_bucket=budget,root_policy=root_policy,nn_cache_hits=getattr(evaluator,"hits",0),nn_cache_misses=getattr(evaluator,"misses",0))
        if scout_selfplay:record["selfplay_profile"]=PROFILE
        selected=ckpt
        if gate_maps:
            challenger=NetworkEvaluator(restored.swa_model.module if next_swa else restored.model)
            if progress:print(f"cycle={cycle} rotation gate games={sum(a.n for _,a in gate_maps)}",file=sys.stderr,flush=True)
            gate=evaluate_pairs(gate_maps,challenger,evaluator,make_search,playouts=playouts,seed=seed)
            # Recompute the decisions without the collection cache.
            fresh=(NetworkEvaluator(challenger.model),NetworkEvaluator(frozen))
            better=verify_pairs(gate,gate_maps,next_fp,evaluator.fingerprint,seed,networks=fresh,make_search=make_search,playouts=playouts)
            if better and next_fp==evaluator.fingerprint:raise RuntimeError("identical producer scored differently")
            gate_path=folder/"gate.json"
            gate_path.write_text(json.dumps(gate,indent=2)+"\n")
            record.update(status="LOCAL_GATE_CANDIDATE" if better else "LOCAL_GATE_BASELINE",
                gate_sha256=sha(gate_path),gate_games=gate["games"],gate_candidate_points=gate["candidate_points"],
                gate_baseline_points=gate["baseline_points"],gate_replay_verified=True,decisions_recomputed=True,gate_mode_means=gate.get("mode_means"),challenger_fingerprint=next_fp)
            if not better:
                restored=restore(baseline)
                # Reject weights and optimizer updates, never erase data exposure
                # or refund the computed epochs. Preserve a partial-run baseline.
                restored.state["tank_train_maps"]=sorted(trained)
                restored.state["tank_gate_maps"]=sorted(reserved)
                if budget is not None:restored.state["tank_train_bucket"]=budget
                selected=folder/"baseline.ckpt"
                if session is not None and selected==baseline:
                    selected=folder/"incumbent.ckpt"
                save_checkpoint(restored,selected,config,allow_v17=True)
                record.update(next_producer_fingerprint=evaluator.fingerprint,next_producer_kind=record["producer_kind"])
            record["elapsed_seconds"]=time.monotonic()-started
            if progress:print(f"cycle={cycle} gate={gate['candidate_points']}/{gate['games']} selected={selected.name}",file=sys.stderr,flush=True)
        record.update(selected_checkpoint=selected.name,selected_sha256=sha(selected),selected_samples=restored.state["global_step_samples"])
        tmp=folder/"report.json.tmp";tmp.write_text(json.dumps(record,indent=2)+"\n");tmp.replace(folder/"report.json")
        if session is not None:
            session.publish(cycle+1,restored,selected,store,seen,trained,report=folder/"report.json")
        reports.append(record);trainer=restored
    return trainer,reports

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True);p.add_argument("--out",required=True);p.add_argument("--model",default="b7c96h3tfrs-fson-silu")
    p.add_argument("--cycles",type=int,required=True);p.add_argument("--games-per-mode",type=int,required=True);p.add_argument("--playouts",type=int,required=True);p.add_argument("--depth",type=int,required=True)
    p.add_argument("--min-rows",type=int,required=True);p.add_argument("--max-samples",type=int,required=True);p.add_argument("--keep-rows",type=int,required=True)
    p.add_argument("--batch",type=int,default=128);p.add_argument("--swa-period",type=int,default=80000);p.add_argument("--seed",type=int,default=123)
    p.add_argument("--trajectory-auxiliary",action="store_true",help="Enable opponent policy, future position and variance-time objectives")
    p.add_argument("--optimistic",action="store_true",help="Enable original win/loss branches of optimistic policy; requires --auxiliary")
    p.add_argument("--auxiliary",action="store_true",help="Enable original soft player policy and shortterm value error losses")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--threads",type=int,default=2)
    p.add_argument("--modes",nargs="+",type=int,choices=(2,4,6),default=[2,4,6])
    p.add_argument("--map-start",type=int,default=0)
    p.add_argument("--max-memory-mib",type=int,default=512,help="Verified data array budget, not total process RAM")
    p.add_argument("--disk-window",action="store_true",help="Verify each game once and retain row arrays on disk during this run")
    p.add_argument("--shuffle-workers",type=int,default=0,help="1-12 processes for original disk shuffle, 0 keeps single permutation")
    p.add_argument("--shuffle-waves",type=int,default=1,help="Scatter rows into waves before two-phase shuffle when >1")
    p.add_argument("--max-disk-gib",type=int,default=100,help="Verified row cache plus estimated shuffle scratch")
    p.add_argument("--recoverable",action="store_true",help="Create a persistent single-writer disk run. Reopen using --continue-run DIRECTORY.")
    p.add_argument("--save-every-steps",type=int,default=60,help="Synchronized checkpoint interval, positive multiple of 6")
    p.add_argument("--resume",help="Restore synchronized checkpoint into a NEW window/output directory")
    p.add_argument("--optimizer",choices=OPTIMIZERS,help="Fresh run defaults to SGD. Resume inherits the saved optimizer.")
    p.add_argument("--leaf-batch",type=int,default=1,help="Unique joint leaves per wave, 1 for serial traversal")
    p.add_argument("--root-policy",action="store_true",help="Use the upstream non-LCB final selection and integer policy target on replay")
    p.add_argument("--scout-selfplay",action="store_true",help="Lock scout and use selfplay1 root noise, temperature and LCB targets. Requires --root-policy.")
    p.add_argument("--variable-visits",action="store_true",help="Scale pinned selfplay1 cheap/reduced search limits for paired scout decisions")
    p.add_argument("--epoch-samples",type=int,default=0,help="Original train bucket epoch, multiple of batch * 6. Zero retains the legacy cap.")
    p.add_argument("--max-train-per-data",type=float,help="Original bucket refill per new verified row")
    p.add_argument("--nn-cache-power",type=int,choices=range(1,11),help="Enable native model and batch keyed NN cache")
    p.add_argument("--gate-maps",type=int,default=0,help="Maps per requested mode, every seat tested. Zero disables local selection.")
    p.add_argument("--gate-map-start",type=int,help="First validation index in the train partition, disjoint from self-play")
    return p

def validate_launch(a):
    if a.recoverable:a.disk_window=True
    if getattr(a,"variable_visits",False) and (a.modes!=[2] or not a.scout_selfplay or a.playouts<2):
        raise ValueError("--variable-visits requires --modes 2 --scout-selfplay and >=2 full visits")
    if getattr(a,"scout_selfplay",False) and not a.root_policy:raise ValueError("--scout-selfplay requires --root-policy")
    if a.save_every_steps<6 or a.save_every_steps%6:raise ValueError("checkpoint interval must be a multiple of 6")
    validate_shuffle(a.shuffle_workers,a.shuffle_waves,a.disk_window)
    if not 1<=a.leaf_batch<=min(16,a.playouts):raise ValueError("leaf batch budget")
    if not 0<=a.gate_maps<=500 or bool(a.gate_maps)!=(a.gate_map_start is not None):raise ValueError("gate map range")
    if a.gate_maps:
        if a.gate_map_start<0:raise ValueError("gate map start")
        if max(a.map_start,a.gate_map_start)<min(a.map_start+a.cycles*a.games_per_mode,a.gate_map_start+a.gate_maps):
            raise ValueError("gate and training maps overlap")
    if not 1<=a.threads<=32 or not 1<=a.games_per_mode<=500 or not 1<=a.cycles<=100:raise ValueError("thread/game/cycle budget")
    if len(set(a.modes))!=len(a.modes) or a.map_start<0 or not 64<=a.max_memory_mib<=65536:raise ValueError("mode/map/memory budget")
    if not 1<=a.max_disk_gib<=16384:raise ValueError("disk budget")
    if a.optimistic and not a.auxiliary:raise ValueError("optimistic requires --auxiliary")
    if a.resume and a.map_start==0:raise ValueError("resume requires explicit nonzero map-start to avoid accidental map reuse")
    if not 1<=a.playouts<=10000 or not 1<=a.depth<=32 or a.batch<1 or a.swa_period<1 or a.min_rows<1 or a.keep_rows<6*a.batch or a.max_samples<6*a.batch:raise ValueError("search/training budget")
    if a.epoch_samples<0 or a.epoch_samples%(6*a.batch) or a.epoch_samples>min(a.keep_rows,a.max_samples):raise ValueError("budget epoch")
    if a.max_train_per_data is not None:
        import math
        if not a.epoch_samples or not math.isfinite(a.max_train_per_data) or a.max_train_per_data<=0:raise ValueError("train ratio")
    if not 0<=a.seed<2**32-a.cycles or a.seed+(a.map_start+a.cycles*a.games_per_mode)*6+6>=2**63:raise ValueError("seed budget")
    return a

def launch(a,session=None):
    if session is not None and a.device=="cuda":
        import os
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import torch
    if session is not None and a.device=="cuda":
        # A resumed producer must reproduce a continuous process on this GPU.
        # Reject nondeterministic kernels instead of hiding drift with a tolerance.
        torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed);torch.set_num_threads(a.threads)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA explicitly requested but unavailable")
    if session is not None and "checkpoint" in session.state:
        trainer=session.trainer(session.state["checkpoint"])
    elif a.resume:
        trainer=load_checkpoint(a.resume,device=a.device,expected_config=a.model,expected_batch=a.batch,expected_optimizer=a.optimizer,allow_v17=True)
        if (trainer.auxiliary,trainer.trajectory_auxiliary,trainer.optimistic,trainer.swa_period)!=(a.auxiliary,a.trajectory_auxiliary,a.optimistic,a.swa_period):raise ValueError("resume profile mismatch")
    else:
        model=build_model(a.model).to(a.device);trainer=TrainerStep(model,a.batch,swa_period=a.swa_period,auxiliary=a.auxiliary,trajectory_auxiliary=a.trajectory_auxiliary,optimistic=a.optimistic,optimizer_name=a.optimizer or "SGD")
    print(json.dumps(dict(device=str(next(trainer.model.parameters()).device),cuda_available=torch.cuda.is_available(),modes=a.modes,map_start=a.map_start,restored_samples=trainer.state["global_step_samples"],data_memory_mib=a.max_memory_mib,window="persistent" if session is not None else "new")),file=sys.stderr,flush=True)
    def provider(cycle):
        for n in a.modes:
            for j in range(a.games_per_mode):
                idx=a.map_start+cycle*a.games_per_mode+j
                arena,ident=archive_arena(a.archive,n,idx)
                yield arena,ident,a.seed+idx*6+n
    gates=[]
    for n in a.modes:
        for j in range(a.gate_maps):
            arena,ident=archive_arena(a.archive,n,a.gate_map_start+j)
            gates.append((ident,arena))
    output=a.out if session is None else session.attempt()
    from contextlib import ExitStack
    with ExitStack() as resources:
        cache=None
        if a.nn_cache_power:
            import tempfile
            from katatank.nn_cache import NativeNNCache,build_cache
            lib=build_cache(resources.enter_context(tempfile.TemporaryDirectory()))
            cache=resources.enter_context(NativeNNCache(lib,a.nn_cache_power))
        return run_cycles(trainer,a.model,output,provider,cycles=a.cycles,playouts=a.playouts,depth=a.depth,min_rows=a.min_rows,max_samples=a.max_samples,keep_rows=a.keep_rows,seed=a.seed,max_memory_bytes=a.max_memory_mib*1024*1024,progress=True,disk_window=a.disk_window,max_disk_bytes=a.max_disk_gib*1024**3,leaf_batch=a.leaf_batch,gate_maps=gates,shuffle_workers=a.shuffle_workers,shuffle_waves=a.shuffle_waves,session=session,cache=cache,epoch_samples=a.epoch_samples,train_ratio=a.max_train_per_data,root_policy=a.root_policy,scout_selfplay=getattr(a,"scout_selfplay",False),variable_visits=getattr(a,"variable_visits",False))

def execute(argv):
    if "--continue-run" in argv:
        from katatank.training_session import Session
        p=argparse.ArgumentParser(description="Continue the saved local disk run with its original options")
        p.add_argument("--continue-run",required=True)
        p.add_argument("--extend",type=int,default=0,help="Additional cycles after the saved target is reached")
        r=p.parse_args(argv)
        with Session(r.continue_run) as session:
            a=argparse.Namespace(**session.options)
            if r.extend<0 or (r.extend and session.state["cycle"]!=a.cycles):raise ValueError("extend only a completed run")
            a.cycles+=r.extend
            if session.state["cycle"]>=a.cycles:raise ValueError("target reached, specify --extend N")
            session.options=vars(validate_launch(a))
            return launch(a,session)
    a=validate_launch(parser().parse_args(argv))
    if not a.recoverable:return launch(a)
    from katatank.training_session import Session
    a.archive=str(Path(a.archive).resolve())
    a.out=str(Path(a.out).resolve())
    if a.resume:a.resume=str(Path(a.resume).resolve())
    with Session(a.out,vars(a)) as session:return launch(a,session)

def main():
    _,reports=execute(sys.argv[1:])
    print(json.dumps(reports,indent=2))
if __name__=="__main__":main()
