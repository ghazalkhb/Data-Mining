#!/bin/sh
# Builds the separate Python 3.11 environment SELA needs (no API calls, no cost).
# Usage, from the repository root:  sh sela_baseline/setup_sela.sh
set -e
SELA_HOME="${SELA_HOME:-$HOME/sela}"
COMMIT=b710365fabc4a150b2a6cb90ca0ec44d01f1e38b   # last MetaGPT commit touching SELA (2024-10-31)
mkdir -p "$SELA_HOME"
if [ ! -d "$SELA_HOME/MetaGPT" ]; then
  git clone https://github.com/FoundationAgents/MetaGPT.git "$SELA_HOME/MetaGPT"
fi
git -C "$SELA_HOME/MetaGPT" checkout -q "$COMMIT"
uv venv -p 3.11 "$SELA_HOME/venv"
VIRTUAL_ENV="$SELA_HOME/venv" uv pip install -e "$SELA_HOME/MetaGPT" \
  -r sela_baseline/requirements.txt --override sela_baseline/overrides.txt
"$SELA_HOME/venv/bin/python" -c "import metagpt.ext.sela; print('SELA environment ready:', '$SELA_HOME/venv')"
