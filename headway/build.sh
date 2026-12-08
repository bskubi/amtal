#!/usr/bin/env bash
# The method's headway, without results: amtal.spec.graphspec at the settings' defaults, checked against the code
# and built into headway/AMTAL.html (the page) and headway/AMTAL.json (the version, for --compare).
# Run from the package folder after a change to the method or its spec: bash headway/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/headway check amtal.spec.graphspec
.venv/bin/headway build amtal.spec.graphspec -o headway/AMTAL.html --json headway/AMTAL.json --name AMTAL
