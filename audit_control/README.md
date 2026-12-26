# KataTank independent audit control
This branch contains an independent Git-object verifier, not the game implementation. The port invokes a reusable GitHub Actions workflow pinned to an immutable commit in this branch. The verifier reads candidate Git objects, checks the latest upstream and frozen fork, compares every original tracked object, enforces an independently declared set of permitted additions and freezes the original regression tests and vendor source hashes. It does not execute or trust candidate audit.py. The port progress ledger cannot claim search, NN, training or strength completion at this stage.
Control policy must be intentionally revised when the allowed scope changes; never weaken tests to obtain green CI. Owner should restrict writes to audit-control, require both CI checks and block force pushes/deletion for master and katatank in GitHub settings. No branch protection has been installed by this connector. This is a separately versioned machine check, not independent human review. On the current account the default branch is katatank. Its scheduled workflow checks the immutable GitHub trees and run evidence without changing master or starting any training.

## Live checks

Port pushes run the controller on immutable Git objects. Pull request merge commits must use the current katatank parent. Staging verifies all probe, lock, inventory and ledger pins against the exact controller tree. The end-of-run job reads GitHub again after slow jobs.

Run python audit_control/live_watch.py for a read-only, authenticated GitHub CLI snapshot. Use --interval 60 --output /path/to/live-github.json for polling while the process is alive. Immutable objects are cached by commit, with new branch heads, run attempt, and required jobs checked each poll. An expired snapshot or read error provides no current clearance. CHECKS_PASSED records CI evidence only. No workflow dispatch, automatic changes, restart service, or promotion.

The inventory enumerates retained functions in python/**/*.py and non-vendored cpp/**/*.cpp and .h files using Python AST and tree-sitter-cpp. Parse warnings are reported per file. Definition hashes and locations support inspection, with no assumption of runtime coverage or semantic equivalence. GPU source dialects and vendor files are covered by Git object identity only.

## Process recovery audit

The controller interrupts a separate interpreter after 16 samples while the last committed cursor is 12. It verifies that a new process produces exactly the same parameters, SWA buffers, optimizer state, counters and training row sequence as continuous CPU training. The restart redoes four uncommitted samples. Neither the private archive nor a live opponent is used.
