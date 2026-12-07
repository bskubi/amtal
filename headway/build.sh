#!/usr/bin/env bash
# The method's headway, without results: mtesc.spec.graphspec at the settings' defaults, checked against the code
# and built into headway/mTESC.html (the page) and headway/mTESC.json (the version, for --compare).
# Run from the package folder after a change to the method or its spec: bash headway/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/headway check mtesc.spec.graphspec
.venv/bin/headway build mtesc.spec.graphspec -o headway/mTESC.html --json headway/mTESC.json --name mTESC
