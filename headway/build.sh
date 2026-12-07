#!/usr/bin/env bash
# The method's headway, without results: template_mc.spec.graphspec at the settings' defaults, checked against the code
# and built into headway/template-mC.html (the page) and headway/template-mC.json (the version, for --compare).
# Run from the package folder after a change to the method or its spec: bash headway/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/headway check template_mc.spec.graphspec
.venv/bin/headway build template_mc.spec.graphspec -o headway/template-mC.html --json headway/template-mC.json --name template-mC
