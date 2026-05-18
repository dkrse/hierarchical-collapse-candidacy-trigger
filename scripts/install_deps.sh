#!/bin/bash
# Install all Python dependencies needed by scripts/ and notebooks/.
# Works on host or inside the Jupyter container.
#
# Usage:
#   bash scripts/install_deps.sh                # install into the active env
#   PY=python3.11 bash scripts/install_deps.sh  # pick a specific interpreter
#   VENV=.venv bash scripts/install_deps.sh     # create/use a local venv
#   bash scripts/install_deps.sh --user         # extra pip args are forwarded
#
# On PEP 668 systems (Debian/Ubuntu host Python), pip will refuse to install
# system-wide. The script auto-falls-back to creating "$ROOT/.venv" in that
# case. After install it prints how to activate.
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
REQ="$ROOT/requirements.txt"

run_pip() {
  "$1" -m pip install --quiet --upgrade pip
  "$1" -m pip install --quiet -r "$REQ" "$@"
}

if [ -n "${VENV:-}" ]; then
  VENV_PATH="$ROOT/$VENV"
  echo "Using venv $VENV_PATH"
  [ -d "$VENV_PATH" ] || "$PY" -m venv "$VENV_PATH"
  "$VENV_PATH/bin/python" -m pip install --quiet --upgrade pip
  "$VENV_PATH/bin/python" -m pip install --quiet -r "$REQ" "$@"
  echo "Done. Activate with: source $VENV_PATH/bin/activate"
  exit 0
fi

echo "Installing deps from $REQ using $PY"
set +e
"$PY" -m pip install --quiet --upgrade pip 2>/tmp/pip_err
rc=$?
set -e
if [ $rc -ne 0 ] && grep -q "externally-managed-environment" /tmp/pip_err; then
  echo "Host Python is PEP 668 protected; falling back to venv at $ROOT/.venv"
  VENV_PATH="$ROOT/.venv"
  [ -d "$VENV_PATH" ] || "$PY" -m venv "$VENV_PATH"
  "$VENV_PATH/bin/python" -m pip install --quiet --upgrade pip
  "$VENV_PATH/bin/python" -m pip install --quiet -r "$REQ" "$@"
  echo "Done. Activate with: source $VENV_PATH/bin/activate"
else
  [ $rc -ne 0 ] && cat /tmp/pip_err && exit $rc
  "$PY" -m pip install --quiet -r "$REQ" "$@"
  echo "Done."
fi
