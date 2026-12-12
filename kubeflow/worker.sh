#!/usr/bin/env bash
# A worker notebook (CPU node): runs actors + Factorio servers for the learner notebook (GPU node).
# It waits on standby for training runs of the learner and joins each one; see kubeflow/README.md, run 2.
#
#   bash kubeflow/worker.sh setkey               # once: paste the learner's cluster key (from 'worker.sh key' there)
#   bash kubeflow/worker.sh start <address>      # e.g. jimbo-hub:5555 or 10.1.2.3:5555 (remembered)
#   bash kubeflow/worker.sh start                # same address as last time
#   bash kubeflow/worker.sh stop                 # actors finish cleanly, servers stop
#   bash kubeflow/worker.sh status | log
#   bash kubeflow/worker.sh key                  # on the LEARNER notebook: show (and first create) the key
#
# Actors per notebook: from its CPUs and memory (about 1.3 CPUs and 1.5 GiB each). Fixed number:
#   FGNN_WORKER_ACTORS=20 bash kubeflow/worker.sh start
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${FGNN_VENV:-$HOME/venvs/factoriognn}"
PID_FILE="$REPO_DIR/.worker_pid"
LOG_DIR="$REPO_DIR/logs"
LOG_FILE="$LOG_DIR/worker.log"
ADDRESS_FILE="$HOME/.fgnn_learner_address"
KEY_FILE="$HOME/.fgnn_cluster_key"

export FGNN_SERVER_BACKEND=process
export FGNN_FACTORIO_BINARY="${FGNN_FACTORIO_BINARY:-$HOME/factorio/bin/x64/factorio}"
export PYTHONUNBUFFERED=1

running() { [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

case "${1:-status}" in
  start)
    if running; then echo "Worker already running (PID $(cat "$PID_FILE")). 'stop' first to change it."; exit 0; fi
    if [[ -n "${2:-}" ]]; then echo "$2" >"$ADDRESS_FILE"; fi
    [[ -f "$ADDRESS_FILE" ]] || { echo "usage: $0 start <learner address>, e.g. jimbo-hub:5555"; exit 1; }
    [[ -f "$KEY_FILE" ]] || { echo "No cluster key yet: run '$0 setkey' first."; exit 1; }
    [[ -x "$VENV/bin/python" ]] || { echo "Run 'bash kubeflow/setup.sh' first."; exit 1; }
    export FGNN_LEARNER_ADDRESS="$(cat "$ADDRESS_FILE")"
    mkdir -p "$LOG_DIR"
    cd "$REPO_DIR"
    rm -f .stop_worker
    # setsid: own session, so closing the terminal tab doesn't end the worker
    setsid nohup "$VENV/bin/python" worker.py >"$LOG_FILE" 2>&1 < /dev/null &
    echo $! >"$PID_FILE"
    sleep 5
    if running; then
      echo "Worker running (PID $(cat "$PID_FILE")) for the learner at $FGNN_LEARNER_ADDRESS, log: $LOG_FILE"
      grep -h "actors" "$LOG_FILE" | head -2 || true
    else
      echo "Worker did not start, last lines of $LOG_FILE:"; tail -20 "$LOG_FILE"; exit 1
    fi
    ;;
  stop)
    if running; then
      touch "$REPO_DIR/.stop_worker"
      echo "Stopping: actors end their episode and stop their servers (up to ~2 minutes)..."
      for _ in $(seq 1 120); do running || break; sleep 1; done
      # The whole process group: setsid made worker.py its leader, and its actors and their Factorio servers
      # are in it too. Killing only worker.py left the actors playing on (they talk to the learner, not to it)
      if running; then echo "Still running, killing it and its actors."; kill -- -"$(cat "$PID_FILE")" 2>/dev/null || true; fi
      echo "Worker stopped."
    fi
    rm -f "$PID_FILE" "$REPO_DIR/.stop_worker"
    ;;
  status)
    if running; then
      echo "Worker running (PID $(cat "$PID_FILE")) for $(cat "$ADDRESS_FILE" 2>/dev/null)."
      echo "Factorio servers: $(pgrep -c -f 'factorio.*--start-server' || echo 0)"
      tail -3 "$LOG_FILE"
    else
      echo "Worker not running."
    fi
    ;;
  log)
    tail -f "$LOG_FILE"
    ;;
  key)
    # On the learner notebook. The learner would also create it at its first cluster run.
    if [[ ! -f "$KEY_FILE" ]]; then
      (umask 077; python3 -c "import secrets; print(secrets.token_hex(32))" >"$KEY_FILE")
      echo "Created a new cluster key in $KEY_FILE."
    fi
    echo "Cluster key (paste it into each worker notebook with 'bash kubeflow/worker.sh setkey'):"
    cat "$KEY_FILE"
    ;;
  setkey)
    # On a worker notebook. Read without echo, so it doesn't end up in the terminal or the shell history.
    read -rsp "Paste the cluster key from the learner notebook, then Enter: " key; echo
    [[ ${#key} -ge 32 ]] || { echo "That is too short to be the key."; exit 1; }
    (umask 077; echo "$key" >"$KEY_FILE")
    echo "Saved to $KEY_FILE."
    ;;
  *)
    echo "usage: $0 start [address]|stop|status|log|key|setkey"; exit 1
    ;;
esac
