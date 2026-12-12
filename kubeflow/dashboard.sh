#!/usr/bin/env bash
# Runs the Streamlit dashboard inside the Kubeflow notebook, set up for Factorio servers without Docker.
# Training is started and stopped from the dashboard as usual; it inherits the settings below.
#
#   bash kubeflow/dashboard.sh start     # starts in the background (keeps running when you close the browser)
#   bash kubeflow/dashboard.sh stop
#   bash kubeflow/dashboard.sh status
#   bash kubeflow/dashboard.sh log       # follow the dashboard's output (training writes to its own log)
#
# Opening it: through the notebook's own address, https://<kubeflow host>${NB_PREFIX}/proxy/8501/
# This needs jupyter-server-proxy in the notebook (kubeflow/setup.sh installs it; restart the notebook once after).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${FGNN_VENV:-$HOME/venvs/factoriognn}"
PORT="${FGNN_DASHBOARD_PORT:-8501}"
PID_FILE="$REPO_DIR/.dashboard_pid"
LOG_DIR="$REPO_DIR/logs"
LOG_FILE="$LOG_DIR/dashboard.log"

# Read by RunConfig (FGNN_<FIELD> overrides user_config.json) in the dashboard, training and every actor
export FGNN_SERVER_BACKEND=process
export FGNN_FACTORIO_BINARY="${FGNN_FACTORIO_BINARY:-$HOME/factorio/bin/x64/factorio}"
export PYTHONUNBUFFERED=1

running() { [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

case "${1:-status}" in
  start)
    if running; then echo "Dashboard already running (PID $(cat "$PID_FILE"))."; exit 0; fi
    [[ -x "$VENV/bin/streamlit" ]] || { echo "Run 'bash kubeflow/setup.sh' first."; exit 1; }
    mkdir -p "$LOG_DIR"
    cd "$REPO_DIR"
    # setsid: own session, so closing the terminal tab doesn't end the dashboard or the training it starts.
    # CORS/XSRF off: requests arrive through the notebook's proxy, under another address than Streamlit expects.
    setsid nohup "$VENV/bin/streamlit" run dashboard/StreamlitUpdate.py \
      --server.port "$PORT" --server.address 127.0.0.1 --server.headless true \
      --server.enableCORS false --server.enableXsrfProtection false \
      --browser.gatherUsageStats false >"$LOG_FILE" 2>&1 < /dev/null &
    echo $! >"$PID_FILE"
    sleep 3
    if running; then
      echo "Dashboard running (PID $(cat "$PID_FILE")), log: $LOG_FILE"
      echo "Open: https://<kubeflow host>${NB_PREFIX:-/notebook/<namespace>/<notebook>}/proxy/$PORT/"
    else
      echo "Dashboard did not start, last lines of $LOG_FILE:"; tail -20 "$LOG_FILE"; exit 1
    fi
    ;;
  stop)
    if running; then kill "$(cat "$PID_FILE")"; echo "Dashboard stopped (training, if running, keeps running)."; fi
    rm -f "$PID_FILE"
    ;;
  status)
    if running; then echo "Dashboard running (PID $(cat "$PID_FILE"))."; else echo "Dashboard not running."; fi
    ;;
  log)
    tail -f "$LOG_FILE"
    ;;
  *)
    echo "usage: $0 start|stop|status|log"; exit 1
    ;;
esac
