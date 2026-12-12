#!/usr/bin/env bash
# One-time setup of a Kubeflow notebook (or any Linux machine without Docker) for FactorioGNN.
# Safe to run again: it only installs what is missing and then checks everything.
#
#   bash kubeflow/setup.sh
#
# What it does, all inside your home folder (= the notebook's workspace volume, so it survives restarts):
#   1. a Python virtual environment in ~/venvs/factoriognn (keeps the notebook's own packages untouched)
#   2. PyTorch with CUDA + everything from requirements.txt
#   3. the Factorio headless server in ~/factorio (the same build the factoriotools/factorio:2.0.72 image uses)
#   4. checks: GPU, Factorio, CPU/memory limit of the pod, shared memory, free disk
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${FGNN_VENV:-$HOME/venvs/factoriognn}"
FACTORIO_VERSION="2.0.72"
FACTORIO_DIR="${FGNN_FACTORIO_DIR:-$HOME/factorio}"
TORCH_VERSION="2.8.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

echo "== 1/4 Python environment: $VENV"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip

echo "== 2/4 Packages (PyTorch $TORCH_VERSION with CUDA, requirements.txt)"
if ! "$VENV/bin/python" -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('$TORCH_VERSION') and torch.version.cuda else 1)" 2>/dev/null; then
  "$VENV/bin/pip" install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
fi
"$VENV/bin/pip" install --quiet -r "$REPO_DIR/requirements.txt"

# The dashboard is opened through the notebook's own address (https://<host>/notebook/<ns>/<name>/proxy/8501/).
# That needs jupyter-server-proxy in the notebook's Jupyter (not in the venv). --user = home folder, so it stays.
if [[ -x /opt/conda/bin/python3 ]] && ! /opt/conda/bin/python3 -c "import jupyter_server_proxy" 2>/dev/null; then
  /opt/conda/bin/python3 -m pip install --quiet --user jupyter-server-proxy
  echo "   Installed jupyter-server-proxy: stop and start this notebook once (Kubeflow > Notebooks) to activate it."
fi
# Installed is not enough: Jupyter must also load it (a new notebook may not), else /proxy/8501/ redirects to a 404
if [[ -x /opt/conda/bin/jupyter ]] && ! /opt/conda/bin/jupyter server extension list 2>&1 | grep -qi "jupyter_server_proxy.*enabled"; then
  /opt/conda/bin/jupyter server extension enable --user jupyter_server_proxy >/dev/null 2>&1 || true
  echo "   Enabled jupyter-server-proxy: stop and start this notebook once (Kubeflow > Notebooks) to activate it."
fi

echo "== 3/4 Factorio headless $FACTORIO_VERSION: $FACTORIO_DIR"
if ! "$FACTORIO_DIR/bin/x64/factorio" --version 2>/dev/null | grep -q "Version: $FACTORIO_VERSION "; then
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/factorio.tar.xz" "https://factorio.com/get-download/$FACTORIO_VERSION/headless/linux64"
  tar -xJf "$tmp/factorio.tar.xz" -C "$tmp"   # unpacks to $tmp/factorio
  rm -rf "$FACTORIO_DIR"
  mkdir -p "$(dirname "$FACTORIO_DIR")"
  mv "$tmp/factorio" "$FACTORIO_DIR"
  rm -rf "$tmp"
fi

echo "== 4/4 Checks"
"$FACTORIO_DIR/bin/x64/factorio" --version | head -1
"$VENV/bin/python" - <<'EOF'
import os, shutil, torch
ok = torch.cuda.is_available()
print(f"torch {torch.__version__}  CUDA available: {ok}" + (f"  ({torch.cuda.get_device_name(0)})" if ok else
      "  <- no GPU in this notebook/pod: the learner would run on the CPU"))
try:
    quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
    cpus = "no limit" if quota == "max" else f"{int(quota) / int(period):g}"
except OSError:
    cpus = "unknown"
try:
    mem = open("/sys/fs/cgroup/memory.max").read().strip()
    mem = "no limit" if mem == "max" else f"{int(mem) / 2**30:.1f} GiB"
except OSError:
    mem = "unknown"
shm = shutil.disk_usage("/dev/shm").total / 2**30
disk = shutil.disk_usage(os.path.expanduser("~")).free / 2**30
print(f"pod limits: {cpus} CPUs, {mem} memory | /dev/shm {shm:.1f} GiB | free disk in home {disk:.1f} GiB")
print("rough fit: about 1.3 CPUs and 1.5 GiB per actor (with its Factorio server), plus ~4 CPUs / ~10 GiB for the learner")
if shm < 2:
    print("WARNING: /dev/shm is small. Enable 'Shared Memory' for the notebook, the actors send replay data through it.")
EOF
echo
echo "Done. Start the dashboard with:  bash kubeflow/dashboard.sh start"
