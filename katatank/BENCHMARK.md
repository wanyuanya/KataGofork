# Local archive benchmark
The owner supplied 1_work.zip. Its complete archive SHA-256 is 0e6480792a61afd9307a9c0dc36912699ecdf4d344bebbc405aab9de0053c579.
Verified 29 roster entries against their original SHA-256: arczen, arczen2, chen, N19–N23, 21 TankZero variants. The private opponent code and map data are not copied into this public fork. Run only with trusted local files; the original local referee executes Python strategies in-process, not in the official gVisor sandbox.
4484 unique recorded map hashes: 2P 2368, 4P 1052, 6P 1064. Deterministic hash split for this project: train 1898/839/870; holdout 470/213/194. These maps may have been seen by historical opponents, so not universally blind. Never use holdout for gradient updates or tune to the final test set. The benchmark rotates candidate through all seats on each map, records opponent source hashes, rank, exclusive win, timeout and max call time. Multiplayer lineups sampled without replacement; coverage of every opponent requires appropriate batch size or explicit scheduling. No official online submissions.
Example: python -m katatank.bench_archive --archive /path/to/1_work.zip --hero /path/to/candidate.py --mode 2 --maps 29 --out duel.jsonl
Example: python -m katatank.bench_archive --archive /path/to/1_work.zip --hero arczen2 --mode 4 --maps 1 --only arczen chen v4_1 --out smoke.jsonl
Local smoke results (not KataTank strength): ArcZen2 vs ArcZen, one map b9cefba586fbe9654854, both seats 1W/1L, no timeouts; four-player vs chen, arczen, v4_1, one map 79c9f2e334979b002ddb, four seats ranks 2,1,3,2, no timeouts. Very small sample.
Previous CI run 51894110895: three-way audit and vendor 9 tests passed, but random full-game C++ bridge test failed on a one-bit floating state difference at 2P tick 64. This commit links the exact already-loaded vendor shared library rather than separately compiling a second object. Root cause hypothesis only; require the unchanged byte-equality test to pass before proceeding. No relaxed tolerance.
The legacy archive benchmark above is separate from the new protocol.

## 2P 开发流程和证据

本地 Linux 使用 Python 3.10 或 3.11、GCC、G++、Git、Bubblewrap 与 util-linux。搜索训练还需 NumPy、packaging、CPU 或 GPU 版 PyTorch。公开仓库不包含对手、地图、双方动作、参数文件和用户凭据。以下命令均从仓库根目录执行。MAPS 指向本地 games.zip，OPPONENT 和 HERO 分别是用户提供的原版对手和可信候选文件的路径。

地图包只读 2/ 下的地图、出生位置和种子。按每段墙的端点排序再排序所有墙，计算 SHA-256。模 10 的余数为 0 时留出，为 1 或 2 时用于开发，其余用于训练。本地核对到 1114 张训练图、303 张开发图、156 张留出图。按图分组，换边不换种子。该包与旧 29 人档案相互独立，不能断言旧模型未接触这些图。训练入口不读取开发集和留出集。额外的内部轮换测试使用训练分区内单独预留的索引。

```bash
python -m katatank.bench_archive duel --archive "$MAPS" --baby "$OPPONENT" --hero "$HERO" --maps 6 --out "$TRIAL"
python -m katatank.bench_archive duel --archive "$MAPS" --baby "$OPPONENT" --hero "$HERO" --maps 6 --out "$TRIAL" --verify
python -m katatank.rsi --archive "$MAPS" --baby "$OPPONENT" --trial "$TRIAL" "$HERO" --out "$NEXT"
```

裁判仍用封存的本地 C 代码。候选在本地进程内运行，仅限可信脚本。对手的每局新进程不挂载工作区，不联网，限制地址空间。启动检查原生库和计时器，逐次检查错误列表与原生状态。对手错误或超时中止整个试验，不计胜。候选超时保留为负局。两方收到同帧的各自公开观测。初始车型均为轻骑。串行计时、CPU 配额和公开状态重建存在差异，不能声称通过官网沙箱。原生库仅供离线研究，不能作为现行官网提交物。

每次使用新目录。plan.json 锁定队列、双方文件及裁判版本。逐局保存压缩动作和实测时间，receipt.json 记录回放校验值和胜平负。核验重新运行裁判，不重新生成决策，不证明历史时间的真实性。多次使用 --trial 需按历史顺序保留全部轮次。已有 NEXT 不能被删减、调换或用篡改结果覆盖。仅比较同一开发日程，不合并不同模型。恒定移动、不开火或超时的候选不能入选。留出结果不参与选型。每次会话先重建 NEXT，再处理 next_tasks 和 PROGRESS.json 中的遗留项。私有回放缺失时应记录缺口，不得把 CI 当作实战凭据。

## KataGo 逐回合搜索预算

[官方 play.cpp 第 1180–1337 行](https://github.com/lightvector/KataGo/blob/74ba865fe380a9b5805749a2feae04c693c4bda5/cpp/program/play.cpp#L1180-L1337) 的结构和完整 getSearchLimitsThisMove、playsettings.h 第 47–56 行声明、play.cpp 第 2482–2488 行的随机取整函数均按对象指纹核对并直接编译。读取 selfplay1.cfg，未修改上游文件。以下是小规模管线试验，不能据此判断棋力或对战强度。

```bash
python katatank/audit.py --check-limits
python -m katatank.synchronous_training --model b2c16 --modes 2 --archive "$MAPS" --out "$RUN" \
  --scout-selfplay --root-policy --variable-visits --map-start 2 --cycles 1 --games-per-mode 1 \
  --playouts 12 --depth 4 --leaf-batch 3 --batch 4 --min-rows 24 --max-samples 96 --keep-rows 4096 \
  --swa-period 48 --recoverable --trajectory-auxiliary --auxiliary --epoch-samples 24 \
  --max-train-per-data 2 --threads 1 --shuffle-workers 2 --shuffle-waves 2 --seed 5287 \
  --max-memory-mib 1500 --optimizer AdamW
```

双人同时行动共享每回合预算，历史值取两个席位胜负估计之差的一半。按指定完整预算相对原 600 次等比例调整两项 100 次下限，最少一次。局内决策使用独立可重放的随机流。低预算时关闭根噪声并使用内部节点的首次访问设置。v3 数据逐回合保存访问量、目标权重、噪声开关、快速搜索标记、抽样结果。核对联合访问、逐席动作和整局复搜后，先计算完整时间差分及未来位置标签，再按同一标记保留或丢弃成对样本。原 v1、v2 路径保留。

本次只接入初始权重和取整。尚未接入完整的意外程度加权、快速位置重分析、非对称预算、跨回合原生树复用及分布式训练。围棋提示着法和贴目不用于双人坦克。完整审计缺口见独立控制分支的 audit_control/FIDELITY_GAPS.json。
