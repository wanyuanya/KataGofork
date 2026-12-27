# Evidence-driven training decisions

The history loop in `katatank.rsi.cycle(adapter)` reads the complete local
development history on each invocation. Nothing in the conversation is
needed for the next decision. The training adapter, archive, checkpoints,
teacher examples, opponent names and game logs stay on the local computer.
Run the synthetic tests with `python -m unittest katatank.test_rsi -v`.

## Reality

Read actual policy bytes and scores with `measure`. Validate two seats per
map, the exact lineup and seed, 29 opponents, point and rank consistency,
the policy digest and timeouts. Separate the common 58 games from six
additional pairs per opponent on 174 different maps. Never pool wins from
different policies. A repeated export gets one vote when calculating the
opponents with the largest accumulated shortfall. A prior confirmed model
must have a verified trainable checkpoint. Other trials still inform the
schedule, including rejected policies and separate control experiments.

## Situation

Recompute every prior receipt against its prefix of the history. The local
adapter also verifies source freshness at stage boundaries, training steps
and match batches. Expired evidence, a changed roster, missing rounds or
an altered policy must stop the run. A validation error measures agreement
with the teacher on whole validation maps, not competitive strength. Prefer
the least practiced action with the largest remaining class-balanced error.
Choose the difficult opponents for additional *training* maps. Keep all
development schedules out of demonstration generation.

## Impact

The adapter fits a search-free scout policy with the existing V17 network
and upstream policy loss. The local controller, extra public features,
demonstration labels, class sampling and optimizer budget belong to this
experiment. Do not load its weights into the search profile as a continuation.
Re-evaluate the resulting export. More wins, no decrease in points or
winning series, and no timeouts are required before the longer check. Repeat
the comparison with both sets. A failure keeps the incumbent and reduces
the next update. Write the raw score references, parent, objective, outcome
and recomputed next plan together. A subsequent run must reconstruct the
same plan. Only development selection is supported. Timeouts and a search
transition require different evaluation protocols. Neither authorizes
release. The 90 percent and 29 winning-series goals are unachieved.

This policy is a local research addition. The independent audit checks
the frozen tests and the previous run receipt. It cannot see private scores.
