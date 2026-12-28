# KataTank migration ledger
Current work is recorded in [PROGRESS.json](PROGRESS.json). The 2P research loop has run locally. Physics equivalence, the full KataGo port and competitive strength remain unverified. See [paired testing](BENCHMARK.md).
Baseline: lightvector/KataGo commit 74ba865fe380a9b5805749a2feae04c693c4bda5, tree 27f72b7bb93bed29695f8aafa87fcc6e869647bd.
Reference: saved PYTHON-ARENA.md (public arena https://117.72.210.134/tanks/); live server version not verified.
Preserve master exactly. Do not merge port back into master.
Stages:
1. Arena boundary (implemented); synthetic tests are not replay validation.
2. Acquire official simulator or authorized replay + actions; differential test every physics tick, map, collision, bullets, zone, pickup, ranking. Unknown fields remain blockers.
3. Adapt C++ game state and simultaneous-action multi-player search (cpp/game, cpp/search); do not reuse alternating Go zero-sum backup for 4/6 players unchanged.
4. Adapt neural inputs/outputs and training targets (cpp/neuralnet, cpp/dataio, python/katago/train); distinguish Go-specific auxiliary targets from transferable losses. No inherited Go weights claimed useful.
5. Retain selfplay/shuffle/train/export/gatekeeper lifecycle; regression test baseline and train only after physical validation.
6. Export <=10 MB single Python file, test 100 ms decision budget, 2/4/6 player strength with fixed seeds and held-out opponents.
Every modification requires path/status, rationale, official reference and tests. Audit does not prove behavioral equivalence; review every diff including existing registered paths.
Local audit: git fetch https://github.com/lightvector/KataGo.git master; python katatank/audit.py FETCH_HEAD origin/master HEAD
Tests: python -m unittest discover -s katatank -v
No account credentials, automatic arena submissions, or private opponent code.


## Owner's strict scope (2026-12-26)
Only replace the game environment with the official Tank Arena environment, retaining KataGo's upstream architecture. No independent AI redesign, algorithm substitutions, new tuning, or simplifications. Preserve original search selection, graph/cache infrastructure, neural architecture and optimization/training pipeline wherever game-independent. Only necessary changes to game-dependent data types, legal actions, state transition, simultaneous-player semantics, features and targets may be proposed, with source evidence and tests. Keep upstream original files unchanged until a specific incompatibility is demonstrated. Do not call any environment official-equivalent without official simulator or differential evidence. Current audit PASS verifies source inventory and interface unit tests, not simulator parity or full training.

## Mandatory continuity and evidence rules
- At each session, read this ledger, the manifest, the last commit and the latest CI outcome before changing code. Compare official upstream, pristine fork and port on every push. The pristine master is immutable.
- CI requires the exact committed Git object fingerprint (mode, type, object ID) for every registered changed file other than the manifest itself. Update a fingerprint only alongside an explained change and reviewable tests. This is an integrity check, not an independent approval or proof of correctness.
- Never infer a passing test or completed training from an architecture description. Record failed tests and missing evidence. Do not confuse local referee parity with live-server parity.
- Keep original KataGo algorithms wherever game-independent. Changes to player model, action space, search backup, neural features/targets and runtime are permitted only to the extent required by Tank Arena, with source references and tests.
- Acceptance: reproducible build, original regression checks, deterministic environment tests, end-to-end selfplay → shuffle → train → export → gatekeeper, resource-limit tests, then held-out matches. Report 2/4/6-player first-place rates separately, seeds, opponents, sample counts and uncertainty. Local training is experimental. Only use 2P for the current study.
- CI covers pushes and PRs targeting katatank. The existing default-branch monitor requests a live check twice an hour. It follows katatank and does not certify a separate PR head. Never modify pristine master.
