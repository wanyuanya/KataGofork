"""Independent verifier: never import or execute candidate audit code."""
import hashlib, json, os, subprocess, sys, re
from pathlib import Path

BASE="74ba865fe380a9b5805749a2feae04c693c4bda5"
TREE="27f72b7bb93bed29695f8aafa87fcc6e869647bd"
LAST_VERIFIED="7e39addc265476347b383f5c49d99dd221bcccf3"
ALLOWED=set([".github/workflows/katatank-audit.yml","katatank/BENCHMARK.md","katatank/ENVIRONMENT.md","katatank/README.md","katatank/REFEREE_SOURCE.md","katatank/STATE_BRIDGE.md","katatank/audit.py","katatank/bench_archive.py","katatank/contract.py","katatank/cpp/tank_state.cpp","katatank/cpp/tank_state.hpp","katatank/cpp_bridge.py","katatank/environment.py","katatank/manifest.json","katatank/native_arena.py","katatank/preflight.sh","katatank/referee_build.py","katatank/test_contract.py","katatank/test_cpp_bridge.py","katatank/test_environment.py","katatank/test_native_arena.py","katatank/upstream_interfaces.json","katatank/vendor/referee-source.zip","katatank/INDEPENDENT_AUDIT.md","katatank/PROGRESS.json"])
ALLOWED.update(["katatank/puct_bridge.py","katatank/test_puct_bridge.py","katatank/PUCT_PORT.md"])
ALLOWED.update(["AGENTS.md",".github/copilot-instructions.md","katatank/fpu_bridge.py","katatank/test_fpu_bridge.py","katatank/FPU_PORT.md"])
ALLOWED.update(["katatank/NODE_STATS_PORT.md","katatank/cpp/node_stats_bridge.cpp","katatank/node_stats_bridge.py","katatank/test_node_stats_bridge.py"])
ALLOWED.update(["katatank/GRAPH_PORT.md","katatank/cpp/graph_bridge.cpp","katatank/graph_bridge.py","katatank/test_graph_bridge.py"])
ALLOWED.update(["katatank/JOINT_GRAPH_PORT.md","katatank/edge_bridge.py","katatank/joint_graph.py","katatank/test_joint_graph.py"])
ALLOWED.update(["katatank/CHILD_SELECTION_PORT.md","katatank/child_selection.py","katatank/test_child_selection.py"])
ALLOWED.update(["katatank/BACKUP_PORT.md","katatank/backup_bridge.py","katatank/test_backup_bridge.py"])
ALLOWED.update(["katatank/RECOMPUTE_PORT.md","katatank/cpp/recompute_bridge.cpp","katatank/recompute_bridge.py","katatank/test_recompute_bridge.py"])
ALLOWED.update(["katatank/SEARCH_PATH.md","katatank/search_path.py","katatank/test_search_path.py"])
ALLOWED.update(["katatank/NN_PORT.md","katatank/nn_features.py","katatank/nn_model.py","katatank/nn_smoke.py"])
ALLOWED.update(["katatank/TRAJECTORY_PORT.md","katatank/trajectory.py","katatank/trajectory_smoke.py"])
ALLOWED.update(["katatank/SIMULTANEOUS_PORT.md","katatank/simultaneous_search.py","katatank/test_simultaneous_search.py","katatank/simultaneous_nn_smoke.py"])
ALLOWED.update(["katatank/TD_PORT.md","katatank/td_targets.py","katatank/test_td_targets.py","katatank/td_nn_smoke.py"])
ALLOWED.update(["katatank/TRAINER_PORT.md","katatank/trainer_step.py","katatank/trainer_smoke.py"])
ALLOWED.update(["katatank/CHECKPOINT_PORT.md","katatank/checkpoint.py","katatank/checkpoint_smoke.py"])
ALLOWED.update(["katatank/SEARCH_DATA_PORT.md","katatank/search_data.py","katatank/search_data_smoke.py"])
ALLOWED.update(["katatank/WINDOW_PORT.md","katatank/training_window.py","katatank/window_smoke.py"])
ALLOWED.update(["katatank/TRANSFORMER_PORT.md","katatank/transformer_smoke.py"])
ALLOWED.update(["katatank/V17_TRAINER_PORT.md","katatank/v17_trainer_smoke.py"])
ALLOWED.update(["katatank/NN_CACHE_PORT.md","katatank/nn_cache.py","katatank/nn_cache_smoke.py"])
ALLOWED.update(["katatank/PERSISTENT_BACKUP_PORT.md","katatank/test_persistent_marginal.py"])
ALLOWED.update(["katatank/WAVE_SEARCH_PORT.md","katatank/wave_search.py","katatank/test_wave_search.py"])
ALLOWED.update(["katatank/SYNCHRONOUS_PORT.md","katatank/synchronous_training.py","katatank/cycle_smoke.py"])
ALLOWED.update(["katatank/GATEKEEPER_PORT.md","katatank/gatekeeper.py","katatank/gatekeeper_smoke.py"])
ALLOWED.update(["katatank/Q_PORT.md","katatank/q_targets.py","katatank/q_smoke.py"])
ALLOWED.update(["katatank/PUBLIC_FEATURES_PORT.md","katatank/public_smoke.py"])
ALLOWED.update(["katatank/LOSS_PRESERVATION.md","katatank/loss_policy.py","katatank/loss_policy_smoke.py"])
ALLOWED.update(["katatank/AUXILIARY_PORT.md","katatank/auxiliary_targets.py","katatank/auxiliary_smoke.py"])
ALLOWED.update(["katatank/TRAJECTORY_AUX_PORT.md","katatank/trajectory_targets.py","katatank/trajectory_aux_smoke.py"])
ALLOWED.update(["katatank/pilot_smoke.py"])
ALLOWED.update(["katatank/OPTIMISTIC_PORT.md","katatank/optimistic_targets.py","katatank/optimistic_smoke.py"])
ALLOWED.update(["katatank/DISK_WINDOW_PORT.md","katatank/disk_window.py","katatank/disk_smoke.py"])
ALLOWED.add("katatank/feedback_smoke.py")
ALLOWED.update(["katatank/two_phase_shuffle.py","katatank/shuffle_smoke.py"])
FROZEN={"katatank/disk_smoke.py":"b130c1d61f2175c881d993fede95c273b38bf889","katatank/optimistic_smoke.py":"cc3ccff856055c734adb701e9d59317e22b0c142","katatank/pilot_smoke.py":"0815dcad69e8449052ba6580b8a8cb4199f20bf7","katatank/trajectory_aux_smoke.py":"8d3582353d60fa1d1f222bfa514490c66419c1f7","katatank/auxiliary_smoke.py":"9880df8bdcf3c4558be13fa60eb5211a332bcffe","katatank/loss_policy_smoke.py":"969a22eafa5b79552cd05deff1591449c564639a","katatank/public_smoke.py":"bb42d296cbce5ba4c0e24982bfdd2b1df5deac7d","katatank/q_smoke.py":"2b60ca554ca58ad66e92f5dd9f4f47be0552cd6b","katatank/gatekeeper_smoke.py":"54dadeba7c647bcd499a5d5ddf53fc7cb4248a5c","katatank/cycle_smoke.py":"616277a3ded43dcb42fe81924735bb5b0847e645","katatank/test_wave_search.py":"0b1d727e7651c8eecced949bc6511d91f81cc6db","katatank/test_persistent_marginal.py":"2de5452d31179491816fbe633bd8c898a9acd31b","katatank/nn_cache_smoke.py":"63e5ed7eb425665a97387454c09444f810e844d7","katatank/v17_trainer_smoke.py":"215a195206288c526fb5d93fa08a4938c3367495","katatank/transformer_smoke.py":"c4e466dbb1b27a581dc2c5a0c45f4c91dd8d4c1e","katatank/window_smoke.py":"21849186394b78dce85a14127965be4db3f8e495","katatank/search_data_smoke.py":"6203918663e1eea7e85f6ec5e21648cb0ca4c94d","katatank/checkpoint_smoke.py":"b06a674e8e4919e69e9e418ae1aba5db087dc91d","katatank/trainer_smoke.py":"6686db1dc066311d6449d92c3125e5c20d48e44d","katatank/test_td_targets.py":"1b1da6e85c981668ad881c45f9fa42eb1a6d6834","katatank/td_nn_smoke.py":"d6b99d4c5ebd7e46f96c7ee2b63e5016ad83baed","katatank/test_simultaneous_search.py":"fe8237626a41342deea6152374e4ef43fc1a429e","katatank/simultaneous_nn_smoke.py":"e7b4bf8a59c8bffb21827a89f72a353415da0659","katatank/trajectory_smoke.py":"dd4fa2a30073d5013ac927e52598883ec7ad96ee","katatank/nn_smoke.py":"4dd2d35e7de8b762e00d972bd5b37019ed3100c9","katatank/test_search_path.py":"ed2ab61ddbb31cc4d0380fccdf86a502187611d4","katatank/test_recompute_bridge.py":"ec2d439545a71b72a90c1f423c4dae2707097a48","katatank/test_backup_bridge.py":"8e090865febdbd984a0eae0e14b7f56ea1989de1","katatank/test_child_selection.py":"bd80359b9814d9a7b4720f3acbe3961c22cd40c0","katatank/test_joint_graph.py":"f3c47f075388c9a8446c97b56ce53e4ed97f74af","katatank/test_graph_bridge.py":"cb05524d642e01c30ecf29cefc58bfbdf640775f","katatank/test_node_stats_bridge.py":"a06cfcb9cf6be8242ce60539e932eedae511b84b","katatank/test_fpu_bridge.py":"38cafad432fdb82c462cbede89629e91da23a622","AGENTS.md":"10a66093a28b1f42be48a6bc6db0eba516eefa04",".github/copilot-instructions.md":"47d688e250b89f3e643e5928e93698e22ce6d05d","katatank/test_puct_bridge.py":"99511496a7ed710b74fcee3295ce4721d4db1e30","katatank/referee_build.py":"d6945baefe6cbf1f388ef38ef755104e193f0045","katatank/test_contract.py":"34a3943a1c92fc17af300cdae01923cc0adbe964","katatank/test_cpp_bridge.py":"d45c24a3551ef490c149c992ac6798921ffcdeff","katatank/test_environment.py":"b7a2969d67452669fbea7ba474557dad9a34e84d","katatank/test_native_arena.py":"3454753b76aea3d9c31d7d0d8c8d79cbcee1ff90","katatank/vendor/referee-source.zip":"8250cfa2b277200552a5b1e877679e600594cb14"}
FROZEN["katatank/feedback_smoke.py"]="94ec317bb7dea1442b69de156d335df0cff4d09b"
FROZEN["katatank/shuffle_smoke.py"]="57e6e529eb396b1d8092206e2c2d369590ae6209"
ALLOWED.update(["katatank/training_session.py","katatank/session_smoke.py",".github/workflows/katatank-watch.yml"])
FROZEN["katatank/session_smoke.py"]="8f4717d63bf165ae4604d7103c6609173684fa42"
FROZEN[".github/workflows/katatank-watch.yml"]="03b70f035c2296dff0bdbe2e1ace88258bf8a96d"
ALLOWED.update(["katatank/test_async_search.py", "katatank/rotation_smoke.py", "katatank/async_search.py", "katatank/train_budget.py", "katatank/policy_export.py", "katatank/INTEGRATION_46.md"])
FROZEN["katatank/test_async_search.py"]="4f88b575f6a4e2ca44be108ab3fe63b078ff00ef"
FROZEN["katatank/rotation_smoke.py"]="70f102230e248c2f4e5a969d2ddf4d39fdc61b95"
ALLOWED.update(["katatank/public_search.py","katatank/test_public_search.py","katatank/INTEGRATION_47.md"])
FROZEN["katatank/test_public_search.py"]="f7b482c4aac591debfbe53519cad166a5dfdc057"
REQUIRED_STAGES=("official_source","native_referee","cpp_state_bridge","search_integration","nn_integration","selfplay_training","export","strength_benchmark")

# Revision 50. Preserve all earlier tests and require both the new checks and source anchors.
ALLOWED.update(["katatank/selfplay_policy.py","katatank/test_selfplay_policy.py","katatank/INTEGRATION_50.md"])
FROZEN["katatank/test_selfplay_policy.py"]="e5d847d253b9658c55dcf2c6c461063cf6286787"
PREVIOUS_PORT="971fb8125458696299cf6f436df886860ec35389"

# Revision 51. Exercise the history-driven local training decisions on synthetic data.
ALLOWED.update(["katatank/rsi.py","katatank/test_rsi.py","katatank/INTEGRATION_51.md"])
FROZEN["katatank/test_rsi.py"]="47013e13c9624fa5bbf5a239ddae5d016e55476c"
AUDITED_50="468e1fd17fde778ee9913dbbff43b98f1806dee9"

def git(*args):
    return subprocess.check_output(["git",*args])

def resolve(ref):
    return git("rev-parse",ref).decode().strip()

def objects(ref):
    out={}
    for line in git("ls-tree","-r","-z",ref).split(b"\0"):
        if not line:continue
        meta,path=line.split(b"\t",1)
        mode,kind,oid=meta.decode("ascii").split()
        out[path.decode("utf8")]={"mode":mode,"type":kind,"oid":oid}
    return out

def delta(a,b):
    return {p:{"before":a.get(p),"after":b.get(p)} for p in sorted(set(a)|set(b)) if a.get(p)!=b.get(p)}

def verify(official,fork,port):
    refs={k:resolve(v) for k,v in [("official",official),("fork",fork),("candidate",port)]}
    baseline=objects(BASE);up=objects(official);pristine=objects(fork);candidate=objects(port)
    errors=[]
    if resolve(BASE+"^{tree}")!=TREE:errors.append("wrong official baseline tree")
    if refs["official"]!=refs["fork"]:errors.append("live official and fork commit differ")
    if refs["fork"]!=BASE:errors.append("frozen fork commit changed; explicit rebaseline needed")
    if git("merge-base",BASE,port).decode().strip()!=BASE:errors.append("candidate lacks baseline ancestry")
    if subprocess.run(["git","merge-base","--is-ancestor",LAST_VERIFIED,port]).returncode!=0:
        errors.append("candidate discards last independently recorded checkpoint")
    official_diff=delta(up,pristine)
    changed_original={p:v for p,v in delta(baseline,candidate).items() if p in baseline}
    added=set(candidate)-set(baseline)
    unknown=sorted(added-ALLOWED);missing=sorted(ALLOWED-added)
    if changed_original:errors.append("upstream file modified/deleted without independent scope approval")
    if unknown or missing:errors.append("candidate path set differs from independent allowlist")
    altered_tests={p:{"expected":oid,"actual":candidate.get(p,{}).get("oid")} for p,oid in FROZEN.items() if candidate.get(p,{}).get("oid")!=oid}
    if altered_tests:errors.append("frozen regression test, referee source or compiler adapter changed")
    manifest=json.loads(git("show",port+":katatank/manifest.json"))
    if set(manifest)!=added:errors.append("manifest coverage differs from actual added paths")
    for p,record in manifest.items():
        if record.get("status")!="A" or not record.get("reference") or not record.get("reason"):
            errors.append("invalid manifest record: "+p)
        if p!="katatank/manifest.json" and record.get("object")!=candidate.get(p):
            errors.append("manifest object mismatch: "+p)
    # Explicit official action commits verified to declare Node 24.
    action_pins={"actions/checkout":"d23441a48e516b6c34aea4fa41551a30e30af803","actions/setup-python":"ece7cb06caefa5fff74198d8649806c4678c61a1","actions/upload-artifact":"b7c566a772e6b6bfb58ed0dc250532a479d7789f","github/codeql-action/init":"536ab0cf61cdc964bbc218ac93b5274e7c297b2c","github/codeql-action/analyze":"536ab0cf61cdc964bbc218ac93b5274e7c297b2c"}
    workflow=git("show",port+":.github/workflows/katatank-audit.yml").decode()
    uses=re.findall(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)",workflow,re.M)
    for action,oid in action_pins.items():
        matches=[u for u in uses if u.startswith(action+"@")]
        if not matches or any(u!=action+"@"+oid for u in matches):
            errors.append("unapproved action runtime or ref: "+action)
    for u in uses:
        if u.split("@")[0] not in action_pins and not re.fullmatch(r"wanyuanya/KataGofork/\.github/workflows/katatank-independent\.yml@[a-f0-9]{40}",u):
            errors.append("unapproved workflow dependency: "+u)
    progress=json.loads(git("show",port+":katatank/PROGRESS.json"))
    # Freeze the complete candidate workflow except the self-referential
    # controller hash. Reject a disabled test step even with a fresh manifest.
    pattern=r"katatank-independent\.yml@([0-9a-f]{40})"
    pins=re.findall(pattern,workflow)
    canonical=re.sub(pattern,"katatank-independent.yml@PIN",workflow)
    if hashlib.sha256(canonical.encode()).hexdigest()!="08a17c720b5c4e6ee06be34d212aa16a4c8375701001bf0675eb7bf314adc066":
        errors.append("candidate workflow changed outside approved policy")
    if len(pins)!=1 or pins[0]!=progress.get("controller_commit") or pins[0]!=progress.get("fidelity_audit",{}).get("controller"):
        errors.append("inconsistent audit controller pin")
    if "LIVE_CONTROL" in os.environ and pins!=[os.environ["LIVE_CONTROL"]]:
        errors.append("candidate is not using the live audit controller")
    if progress.get("last_verified_port")!=LAST_VERIFIED or progress.get("fidelity_audit",{}).get("release")!="BLOCKED":
        errors.append("unexpected completion or verification record")
    if progress.get("baseline")!=BASE:errors.append("progress baseline mismatch")
    if progress.get("checkpoint45")!={"run":51940462751,"sha":"dc48640d5e3043f713f006462c17dc204709eeb2","status":"success","executed":11,"skipped":1}:
        errors.append("previous run receipt changed")
    if progress.get("checkpoint46",{}).get("receipt")!={"run":52034289141,"sha":LAST_VERIFIED,"status":"success","executed":11,"skipped":1,"watch":52037141278}:
        errors.append("missing verified 46 receipt")
    if progress.get("checkpoint47",{}).get("promotion")!="BLOCKED" or progress.get("checkpoint46",{}).get("promotion")!="BLOCKED":
        errors.append("unapproved promotion")
    if subprocess.run(["git","merge-base","--is-ancestor",PREVIOUS_PORT,port]).returncode!=0:
        errors.append("missing audited 47 ancestor")
    audit50=progress.get("checkpoint50",{})
    if audit50.get("receipt")!={"run":52040311024,"sha":PREVIOUS_PORT,"status":"success","executed":11,"skipped":1,"watch":52068929053}:
        errors.append("missing verified 47 receipt")
    if audit50.get("promotion")!="BLOCKED" or audit50.get("profile")!="selfplay1-scout-v1":
        errors.append("unapproved scout promotion or profile")
    audit51=progress.get("checkpoint51",{})
    if subprocess.run(["git","merge-base","--is-ancestor",AUDITED_50,port]).returncode!=0:
        errors.append("missing audited 50 ancestor")
    if audit51.get("receipt")!={"run":52077123345,"sha":"468e1fd17fde778ee9913dbbff43b98f1806dee9","status":"success","executed":11,"skipped":1}:
        errors.append("missing verified 50 receipt")
    if audit51.get("promotion")!="BLOCKED" or audit51.get("profile")!="scout-rsi-1":
        errors.append("unapproved training loop claim")
    anchors=json.loads(git("show",port+":katatank/upstream_interfaces.json"))
    pins=anchors.get("interfaces",{})
    required={"cpp/search/searchresults.cpp","cpp/program/play.cpp","cpp/search/search.cpp","python/train.py","python/katago/train/data_processing_pytorch.py","python/katago/train/model_pytorch.py"}
    required.update(["cpp/configs/training/selfplay1.cfg","cpp/core/bsearch.h","cpp/core/global.cpp","cpp/core/global.h","cpp/core/hash.h","cpp/core/md5.cpp","cpp/core/md5.h","cpp/core/os.h","cpp/core/rand.cpp","cpp/core/rand.h","cpp/core/rand_helpers.h","cpp/core/sha2.cpp","cpp/core/sha2.h","cpp/core/test.h","cpp/core/timer.h","cpp/search/searchhelpers.cpp","cpp/search/searchparams.cpp"])
    if anchors.get("baseline")!=BASE or not required<=pins.keys() or any(
            not item.get("evidence") or item.get("oid")!=baseline.get(path,{}).get("oid") for path,item in pins.items()):
        errors.append("broken source references")
    stages=progress.get("stages",{})
    if set(stages)!=set(REQUIRED_STAGES):errors.append("missing or unknown progress stage")
    # Stage 2 scope: no false claims of complete search, training or strength.
    for name in REQUIRED_STAGES[3:]:
        if stages.get(name,{}).get("status")!="pending":
            errors.append("unapproved completion claim: "+name)
    for name in REQUIRED_STAGES[:3]:
        if stages.get(name,{}).get("status")!="passed" or not stages.get(name,{}).get("evidence"):
            errors.append("missing prior test evidence: "+name)
    report={"refs":refs,"official_fork_diff":official_diff,"original_changes":changed_original,
            "added":sorted(added),"unexpected":unknown,"missing":missing,
            "frozen_regression_mismatches":altered_tests,"errors":errors,
            "scope":"source integrity and milestone claim checks only; not behavioral equivalence"}
    print(json.dumps(report,indent=2))
    return int(bool(errors or official_diff))

if __name__=="__main__":
    sys.exit(verify(*sys.argv[1:4]))
