#!/bin/sh
# Fetch, patch and build the battle engine (ClashRoyaleEnv, MIT licence,
# github.com/itzik123/ClashRoyaleAi) into .venv. engine_patch.diff adds card
# levels, single-body placement and reduced spell damage to crown towers.
set -e
cd "$(dirname "$0")"
PIN=ec28641b59e08967dca6b9b8c86d10f2f391182e
mkdir -p third_party && cd third_party
[ -d ClashRoyaleAi ] || git clone https://github.com/itzik123/ClashRoyaleAi.git
cd ClashRoyaleAi && git fetch -q --depth 1 origin $PIN && git checkout -q -f $PIN
git apply ../../engine_patch.diff
../../.venv/bin/pip install .
