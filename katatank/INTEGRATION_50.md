# Checkpoint 50. Scout training and root exploration

This opt-in profile runs the existing search, native referee, network and trainer.
Use `--scout-selfplay --root-policy` on a new synchronous run. A checkpoint
may enter this profile once. A profiled checkpoint cannot revert to the
old collector. Resume via `--continue-run PATH`, adding `--extend N` to
a completed, recoverable session. Keep training and evaluation maps separate.

## Source and adaptations

* Read the pinned `cpp/configs/training/selfplay1.cfg`. Use the root and
  internal FPU reductions, visited-policy weighting, virtual loss, exploration
  constants and desired child visits on the self-play path. Apply the original
  `cpp/search/searchhelpers.cpp` lines 12–151, 177–212 and 560–564 using
  the original Rand implementation. Use 19 by 19 feature dimensions for
  temperature decay and count one turn per simultaneous decision, including
  preparation. Separate RNG streams per seed, tick, seat and purpose are
  specific to reproducible tank replay. No perturbation of cached network
  output, non-root nodes, gate evaluation or legacy searches.
* `cpp/program/play.cpp` lines 1367–1420 disable LCB for the move and
  restore it for supervision. Compute reduced play weights for both paths.
  Only the labels receive the LCB adjustment from
  `cpp/search/searchhelpers.cpp` lines 574–617 and
  `cpp/search/searchresults.cpp` lines 198–243. Use each seat's marginal
  utility and weight moments, no Go ending score bonus, and the existing
  final reduction, scaling and `cpp/program/play.cpp` lines 936–952
  quantization. Keep move sampling in floating point.
* Start all seats as scout. In preparation restrict search to no switch.
  Retain public feature legality, physics and the old schema. Version 2
  records the play weights separately from visits. Verify legal support,
  chosen actions, joint visits and referee replay. Before shuffling, rerun
  the entire search and derive labels from that verified producer.
* A 32-visit regression with a synthetic 0.999 prior exercises 2, 4 and 6
  seats, seeds 51–53. A two-arm fixture checks the label bonus separately
  from play. Additional checks reject tampered weights and profile mixing.
  Run `python -m unittest katatank.test_selfplay_policy -v` from the root.

## Outstanding work

This profile covers selected upstream algorithms. It still uses bounded
simultaneous marginal search, discrete controls and a reduced training
budget. It does not implement full native asynchronous descent, every Go
score/territory target, randomized playout caps, or the full upstream
distributed pipeline. The original Go code and configuration remain intact.
Use matched games on unseen maps to assess strength. Release stays blocked.
