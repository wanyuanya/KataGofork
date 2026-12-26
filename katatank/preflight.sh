#!/usr/bin/env bash
# Run before editing/committing: refresh live official and pristine fork.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git fetch --no-tags https://github.com/lightvector/KataGo.git +master:refs/remotes/official/master
git fetch --no-tags https://github.com/wanyuanya/KataGofork.git +master:refs/remotes/pristine/master
python katatank/audit.py refs/remotes/official/master refs/remotes/pristine/master HEAD
