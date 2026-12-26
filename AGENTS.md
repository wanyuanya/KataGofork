# KataTank agent contract
- Start by reading katatank/PROGRESS.json, upstream_interfaces.json, manifest.json and the latest actual Actions results. Run bash katatank/preflight.sh.
- Compare live lightvector/KataGo master, pristine wanyuanya/KataGofork master and katatank; pin original commit/tree and each referenced source blob.
- master is a pristine mirror; never change it. review-baseline is a review-only comparison target, never merge into master or automatically merge PRs.
- Preserve KataGo's original game-independent algorithm bodies and training pipeline. Only adapt game-specific interfaces/semantics with explicit source locations and tests. Never silently replace full MCTS with a toy algorithm.
- Read actual source before coding. No guessed parameter, invented result, omitted function, or unproven completion claim.
- Preserve frozen tests and independent audit-control. Any scope expansion needs a deliberately versioned independent policy change, not a weakened test.
- Inspect CI logs, report failed and pending jobs accurately, keep evidence and blockers in PROGRESS.json. Green CI is not full semantic equivalence or strength.
- Use calibrated supplied C referee without rewriting its physics; do not claim private server parity. Local 29-opponent archive including ArcZen2 remains private.
- No secrets, no official arena submission, no automatic merge or force push.
