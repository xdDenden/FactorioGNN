"""
The dashboard: start/stop training, edit the run's settings, watch the learner and every actor live, and look
at the metrics of past runs (metrics_view.py, below the live view).

    streamlit run dashboard/StreamlitUpdate.py      (from the repo folder, or via launcher.py)

It only reads and writes files in the repo folder (user_config.json, dashboard_state.json, actor_*_state.json,
metrics/runs/...), so training keeps running when the dashboard is closed, and a second dashboard on the same
folder shows the same thing.
"""
import datetime
import glob
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.request

import pandas as pd
import streamlit as st

# This file lives in dashboard/, but everything it starts and reads is relative to the repo folder
# (a PyInstaller build already runs in the folder it was started from, so it stays there)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO_DIR, os.path.dirname(os.path.abspath(__file__))]  # RunConfig etc., and metrics_view
if not getattr(sys, "frozen", False):
    os.chdir(REPO_DIR)

try:
    import docker  # only needed for SERVER_BACKEND = "docker"
except ImportError:
    docker = None
from RunConfig import Config  # noqa: E402 (needs the repo on sys.path first)
from checkpoints import autosave_info  # noqa: E402
from run_metrics import read_run_info, run_progress, run_finished  # noqa: E402
from metrics_view import render_metrics  # noqa: E402

st.set_page_config(page_title="Factorio AI Dashboard", layout="wide")

TRAIN_PID_FILE = ".train.pid"
STOP_TRAIN_FILE = ".stop_train"
PLAY_PID_FILE = ".play.pid"
STOP_PLAY_FILE = ".stop_play"
PLAY_STATE_FILE = "play_state.json"  # written by tools/play.py while it plays

# The ngrok tunnel belongs to this browser session (Streamlit reruns this whole script on every click)
if "ngrok_proc" not in st.session_state:
    st.session_state.ngrok_proc = None
if "ngrok_url" not in st.session_state:
    st.session_state.ngrok_url = None
if "ngrok_password" not in st.session_state:
    st.session_state.ngrok_password = None


# ---------------------------------------------------------------- helpers
def is_docker_running() -> bool:
    if docker is None:
        return False
    try:
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False


def format_time(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))


def file_age(path):
    """Seconds since path was written, 0 if it's missing."""
    try:
        return max(0.0, time.time() - os.path.getmtime(path))
    except OSError:
        return 0.0


def finish_estimate(elapsed_s, fraction, state_age_s=0.0):
    """
    (seconds left, finish time in UTC): ONE estimate that both ETA tiles show, so they always agree.
    elapsed_s is from when the learner last wrote its state; the time since then counts as elapsed too,
    so the estimate refers to NOW (and keeps counting while the learner doesn't write).
    """
    elapsed = elapsed_s + state_age_s
    remaining = elapsed * (1 - fraction) / fraction
    return remaining, datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=remaining)


def in_browser_time(dt):
    """An aware datetime in the timezone of the browser looking at the dashboard. The server's own clock
    can be on another timezone (Kubeflow pods run on UTC: a finish time an hour off in Germany >_<)."""
    try:
        import zoneinfo  # Windows needs the tzdata package for names, the offset below covers that
        if st.context.timezone:
            return dt.astimezone(zoneinfo.ZoneInfo(st.context.timezone))
    except Exception:
        pass
    if st.context.timezone_offset is not None:  # minutes, JS sign: UTC+1 is -60
        return dt.astimezone(datetime.timezone(-datetime.timedelta(minutes=st.context.timezone_offset)))
    return dt.astimezone()  # no browser info (e.g. tests): the server's timezone


def load_json(path):
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None  # missing, or caught mid-write: the next refresh gets it


def is_pid_running(pid_file: str):
    """(alive, pid) of the process in pid_file, on every OS. A dead one's pid file is removed."""
    if not os.path.exists(pid_file):
        return False, None
    try:
        with open(pid_file, "r") as f:
            pid = int(f.read().strip())
        if sys.platform.startswith("win"):
            out = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}"],
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW
            ).decode(errors="ignore")
            if str(pid) in out:
                return True, pid
        else:
            # A process this dashboard started stays a zombie after it ends until we collect it, and kill(pid, 0)
            # succeeds on zombies: Stop would always wait its full time and then kill. Collect it first
            # (ChildProcessError: not our child, e.g. started by an earlier dashboard, nothing to collect)
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    raise ProcessLookupError
            except ChildProcessError:
                pass
            os.kill(pid, 0)  # signal 0 kills nothing, it only checks that the process exists
            return True, pid
    except Exception:
        pass

    try:
        os.remove(pid_file)
    except OSError:
        pass
    return False, None


def start_background_process(cmd, pid_file: str, stop_file: str):
    """Starts cmd in its own process group (so Stop can end the whole tree) and writes its pid to pid_file."""
    if os.path.exists(stop_file):
        try:
            os.remove(stop_file)
        except OSError:
            pass

    kwargs = {}
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True  # new process group, pgid == pid

    proc = subprocess.Popen(cmd, **kwargs)
    with open(pid_file, "w") as f:
        f.write(str(proc.pid))
    return proc.pid


def stop_background_process(pid_file: str, stop_file: str, cleanup_containers_prefix: str = None, wait_s: float = 10):
    """
    1. Writes the stop file (.stop_train), so every loop finishes its step and exits cleanly.
    2. Waits up to wait_s seconds for that.
    3. Still running (e.g. stuck while a container boots)? Kills the whole process group.
    4. Removes leftover Docker containers whose name starts with the prefix.
    """
    with open(stop_file, "w") as f:
        f.write("stop")

    running, pid = is_pid_running(pid_file)
    if running and pid:
        for _ in range(int(wait_s * 2)):
            time.sleep(0.5)
            still_alive, _ = is_pid_running(pid_file)
            if not still_alive:
                break

        still_alive, _ = is_pid_running(pid_file)
        if still_alive:
            try:
                if sys.platform.startswith("win"):
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                    time.sleep(1.0)
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                pass

    for fpath in (pid_file, stop_file):
        if os.path.exists(fpath):
            try:
                os.remove(fpath)
            except OSError:
                pass

    # An actor killed mid-boot never got to remove its container, so sweep them here
    if cleanup_containers_prefix and docker is not None:
        try:
            client = docker.from_env()
            for container in client.containers.list(all=True):
                if container.name.startswith(cleanup_containers_prefix):
                    try:
                        container.stop(timeout=2)
                        container.remove(force=True)
                    except Exception:
                        pass
        except Exception:
            pass


def get_launch_cmd(mode="train", extra_args=()):
    """
    The command that starts training (mode "train") or tools/play.py (mode "play", extra_args are its options):
    through launcher.py (or the packaged launcher binary) if there is one.
    """
    if getattr(sys, "frozen", False):  # running inside a PyInstaller bundle: it's our own executable
        return [sys.executable, "--mode", mode, *extra_args]
    if os.path.exists("launcher.py"):
        return [sys.executable, "launcher.py", "--mode", mode, *extra_args]
    return [sys.executable, "train_dqn.py" if mode == "train" else os.path.join("tools", "play.py"), *extra_args]


def fetch_ngrok_public_url():
    """The public URL of the running ngrok tunnel (from ngrok's local API on port 4040), or None."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels", timeout=2) as response:
            data = json.loads(response.read().decode())
            tunnels = data.get("tunnels", [])
            if tunnels:
                return tunnels[0].get("public_url")
    except Exception:
        return None
    return None


# Load current config
cfg = Config()
# The "process" backend starts Factorio itself (pods without Docker), so it doesn't need Docker running
# A cluster learner starts no actors at all (they run in worker notebooks), so it doesn't need Docker either
docker_ok = cfg.SERVER_BACKEND == "process" or bool(getattr(cfg, "CLUSTER_MODE", False)) or is_docker_running()

if not docker_ok:
    st.error(
        "**Docker is not running or cannot be reached!** "
        "Please start Docker Desktop (Windows/macOS) or the `docker` service (Linux) "
        "before launching training.",
    )
# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.title("Control Center")

    # --- 1. TRAINING CONTROL ---
    st.subheader("1. DQN Training (`train_dqn`)")
    train_running, train_pid = is_pid_running(TRAIN_PID_FILE)

    # Start Train = a new run, Resume = finish the run of the autosave (train_dqn.main, checkpoints.py)
    saved = None if train_running else autosave_info(cfg.AUTOSAVE_PATH)
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        if st.button("Start Train", disabled=(train_running or not docker_ok), width="stretch", type="primary",
                     help="A NEW run with the settings in Startup Parameters. An autosave of an earlier run is "
                          "moved to old_runs/<its run id>/ first (not deleted, its weights stay playable)."):
            cmd = get_launch_cmd()
            pid = start_background_process(cmd, TRAIN_PID_FILE, STOP_TRAIN_FILE)
            st.toast(f"Started a new run (PID {pid})!", icon="🚀")
            st.rerun()
    with col_t2:
        if st.button("Stop Train", disabled=(not train_running), width="stretch"):
            with st.spinner("Stopping actors and cleaning up Factorio containers..."):
                stop_background_process(TRAIN_PID_FILE, STOP_TRAIN_FILE, cleanup_containers_prefix="factorio_actor_")
            st.toast("Stopped train_dqn and cleaned up containers.", icon="🛑")
            st.rerun()

    if saved is not None:
        run_id = saved.get("run_id")
        info = read_run_info(run_id) if run_id else None
        budget = int(((info or {}).get("config") or {}).get("RUN_TOTAL_EPISODES") or 0)
        progress = run_progress(run_id) if info else None
        played = round(progress["episodes"]) if progress else None  # not a whole number with restarts
        finished = bool(info) and run_finished(progress, info.get("config") or {}, cfg.NUM_ACTORS)
        if run_id is None:
            what = f"an autosave from before run tracking ({saved.get('saved', '?')}), as a new run"
        elif info is None:
            what = f"run {run_id} (its metrics folder is missing: current settings, episodes from 0)"
        else:
            what = f"run {run_id}: {played}" + (f" / {budget}" if budget else "") + " episodes"
        if st.button("Resume", disabled=(not docker_ok or finished), width="stretch",
                     help="Finishes the run the autosave belongs to: its weights, replay buffer, settings and "
                          "episode count. For a run that crashed or was stopped."):
            pid = start_background_process(get_launch_cmd(extra_args=("--resume",)), TRAIN_PID_FILE, STOP_TRAIN_FILE)
            st.toast(f"Resuming {run_id or 'the autosave'} (PID {pid})!", icon="⏯️")
            st.rerun()
        st.caption(("Already finished: " if finished else "Resume would continue ") + what
                   + f", saved {saved.get('saved', '?').replace('T', ' ')}.")

    if train_running:
        st.success(f"🟢 Training Active (PID: {train_pid})")
    else:
        st.caption("⚪ Training Idle")

    st.divider()

    # --- 2. PLAY (watch trained weights, no training) ---
    st.subheader("2. Play (`tools/play.py`)")
    play_running, play_pid = is_pid_running(PLAY_PID_FILE)
    # Exported weights first (newest on top); autosaves work too but load slowly (they hold the replay buffer)
    # (old_runs/<run>/: what Start Train archived, see checkpoints.archive_autosaves)
    weight_files = sorted(glob.glob("jimbo_dqn_weights*.pth"), key=os.path.getmtime, reverse=True) + \
        sorted(glob.glob(os.path.join("sweep_weights", "*", "*.pth")), key=os.path.getmtime, reverse=True) + \
        sorted(glob.glob(os.path.join("old_runs", "*", "jimbo_dqn_weights.pth")), key=os.path.getmtime,
               reverse=True) + \
        sorted(glob.glob("autosave*.pth"), key=os.path.getmtime, reverse=True) + \
        sorted(glob.glob(os.path.join("uploaded_weights", "*.pth")), key=os.path.getmtime, reverse=True)
    uploaded_weights = st.file_uploader("Upload weights (.pth)", type=["pth"], disabled=play_running)
    chosen_weights = st.selectbox("Or pick local weights", options=weight_files or ["(none found)"],
                                  disabled=play_running or not weight_files,
                                  help="Newest first. jimbo_dqn_weights_* are the exports of every autosave.")
    pool_maps = sorted((f for f in os.listdir(cfg.SAVES_POOL) if f.endswith(".zip")),
                       key=lambda n: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", n)]) \
        if os.path.isdir(cfg.SAVES_POOL) else []  # natural order: 2.zip before 10.zip
    play_map = st.selectbox("Map", options=["(all maps in turn)"] + pool_maps, disabled=play_running)
    pc1, pc2 = st.columns(2)
    play_eps = pc1.number_input("Epsilon", min_value=0.0, max_value=1.0, value=0.02, step=0.01, format="%.2f",
                                disabled=play_running, help="0 = exactly the greedy eval. 0.02 = a random action "
                                                            "now and then, so it can't get stuck repeating one.")
    play_episodes = pc2.number_input("Episodes", min_value=0, value=0, step=1, disabled=play_running,
                                     help="0 = until Stop Play.")
    play_old = st.checkbox("Weights from before 23 Dec 2026", disabled=play_running,
                           help="They never learned to walk to a place by name (WALK_TO_PLACES) and would pick one at "
                                "random, so with this he only walks to cells in view, as they were trained.")
    play_backend_ok = cfg.SERVER_BACKEND == "process" or is_docker_running()

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("Play", disabled=(play_running or not play_backend_ok), width="stretch", type="primary"):
            target = None
            if uploaded_weights is not None:
                os.makedirs("uploaded_weights", exist_ok=True)
                target = os.path.join("uploaded_weights", os.path.basename(uploaded_weights.name))
                with open(target, "wb") as f:
                    f.write(uploaded_weights.getbuffer())
            elif weight_files:
                target = chosen_weights
            if not target:
                st.error("No weights yet: train first or upload a .pth file.")
            else:
                args = ["--weights", os.path.abspath(target), "--epsilon", str(play_eps),
                        "--episodes", str(int(play_episodes))]
                if play_map != "(all maps in turn)":
                    args += ["--map", play_map]
                if play_old:
                    args.append("--cells-only")
                pid = start_background_process(get_launch_cmd("play", args), PLAY_PID_FILE, STOP_PLAY_FILE)
                st.toast(f"Started play (PID {pid})!", icon="🎮")
                st.rerun()
    with col_p2:
        if st.button("Stop Play", disabled=not play_running, width="stretch"):
            with st.spinner("Stopping the play server..."):
                # Stop during a map change waits for the new server to finish booting (~20 s) before play.py
                # sees it, so give it longer than training's 10 s before killing it
                stop_background_process(PLAY_PID_FILE, STOP_PLAY_FILE, cleanup_containers_prefix="factorio_play",
                                        wait_s=45)
                if os.path.exists(PLAY_STATE_FILE):
                    os.remove(PLAY_STATE_FILE)
            st.toast("Stopped play.", icon="🛑")
            st.rerun()

    if play_running:
        ps = load_json(PLAY_STATE_FILE) or {}
        st.success(f"🟢 Playing (PID: {play_pid})")
        if ps:
            st.caption(f"{os.path.basename(ps.get('weights', ''))} on {ps.get('map')}: step {ps.get('step')}/"
                       f"{ps.get('max_steps')}, reward {ps.get('reward')}, {ps.get('episodes', 0)} episodes done")
            if ps.get("last"):
                last = ps["last"]
                st.caption(f"Last episode: {last['map']} reward {last['reward']}, working {last['working']}, "
                           f"edges {last['edges']}, production {last['production']}")
            if ps.get("backend") == "docker":
                st.caption(f"Watch: Factorio > Multiplayer > Connect to address > `{ps.get('join')}` "
                           "(new server each map: reconnect after a map change)")
        else:
            st.caption("Starting the server...")
    elif not play_backend_ok:
        st.caption("⚪ Play needs Docker running (or SERVER_BACKEND = process)")
    else:
        st.caption("⚪ Play Idle")

    st.divider()

    # --- 3. NGROK REMOTE TUNNEL ---
    # Anyone with the URL could otherwise start and stop training and change every setting, so the tunnel asks
    # for a login. A fresh password per tunnel, shown only here (ngrok wants 8-128 characters)
    st.subheader("3. Remote Observation (`ngrok`)")
    ngrok_proc = st.session_state.ngrok_proc
    ngrok_running = ngrok_proc is not None and ngrok_proc.poll() is None
    existing_tunnel = fetch_ngrok_public_url()

    col_n1, col_n2 = st.columns(2)
    with col_n1:
        if st.button("Launch Ngrok", disabled=(ngrok_running or existing_tunnel is not None), width="stretch"):
            password = secrets.token_urlsafe(12)
            try:
                st.session_state.ngrok_proc = subprocess.Popen(
                    ["ngrok", "http", "8501", "--basic-auth", f"jimbo:{password}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                st.session_state.ngrok_password = password
                time.sleep(2.0)  # the tunnel needs a moment before the API reports it
                st.session_state.ngrok_url = fetch_ngrok_public_url()
                st.rerun()
            except FileNotFoundError:
                st.error("`ngrok` executable not found in PATH! Please install ngrok.")
    with col_n2:
        if st.button("Stop Ngrok", disabled=not (ngrok_running or existing_tunnel is not None), width="stretch"):
            if st.session_state.ngrok_proc:
                st.session_state.ngrok_proc.terminate()
                st.session_state.ngrok_proc = None
            st.session_state.ngrok_url = None
            st.session_state.ngrok_password = None
            st.rerun()

    active_url = existing_tunnel or st.session_state.ngrok_url
    if active_url:
        st.success("🟢 Tunnel Online:")
        st.code(active_url, language=None)
        if st.session_state.ngrok_password:
            st.caption("Login (user / password):")
            st.code(f"jimbo\n{st.session_state.ngrok_password}", language=None)
        else:
            st.caption("This tunnel wasn't started from this browser session, so its password isn't known here. "
                       "Stop it and launch a new one to get a login.")
    elif ngrok_running:
        st.info("Starting Ngrok tunnel... (Refresh in a moment)")
    else:
        st.caption("⚪ Ngrok Offline (Port 8501)")

    st.divider()
    auto_refresh = st.toggle("Auto Refresh Telemetry", value=True,
                             help="The live numbers (progress, actors, workers). The charts below them have their "
                                  "own switch, Live updates, next to them.")


# ==========================================
# MAIN PAGE: CONFIGURATION & LIVE TELEMETRY
# ==========================================
st.title("Factorio AI Dashboard & Launcher")

main_tabs = st.tabs(["Live Telemetry", "Startup Parameters (`RunConfig`)"])

# ------------------------------------------
# TAB 1: RUNCONFIG PARAMETER EDITOR
# ------------------------------------------
with main_tabs[1]:
    st.header("Startup Parameters (`RunConfig`)")
    st.caption("Modify parameters below and click **Save Parameters**. Saved settings persist across restarts in `user_config.json`.")

    with st.form("runconfig_form"):
        c_rcon, c_rl1, c_rl2 = st.columns(3)

        with c_rcon:
            st.subheader("RCON & Distributed")
            rcon_host = st.text_input("RCON_HOST", value=cfg.RCON_HOST)
            rcon_port = st.number_input("RCON_PORT (Base)", value=int(cfg.RCON_PORT), step=1,
                                        help="Actor i's server answers RCON on RCON_PORT + i.")
            game_port = st.number_input("GAME_PORT (Base)", value=int(cfg.GAME_PORT), step=1,
                                        help="Actor i's server uses GAME_PORT + i for the game itself (UDP).")
            rcon_pw = st.text_input("RCON_PASSWORD", value=cfg.RCON_PASSWORD, type="password")
            num_actors = st.number_input("NUM_ACTORS", min_value=1, max_value=1024, value=int(cfg.NUM_ACTORS), step=1,
                                         help="Actors on this machine. Ignored with CLUSTER_MODE (workers bring them).")
            cluster_mode = st.checkbox("CLUSTER_MODE (learner only: actors come from worker notebooks)",
                                       value=bool(cfg.CLUSTER_MODE),
                                       help="See kubeflow/README.md. Workers join with kubeflow/worker.sh.")
            run_total_episodes = st.number_input("RUN_TOTAL_EPISODES (cluster)", min_value=0,
                                                 value=int(cfg.RUN_TOTAL_EPISODES), step=100,
                                                 help="Training episodes of the whole run, whichever worker plays "
                                                      "them. 0 = until Stop.")
            learner_port = st.number_input("LEARNER_PORT (cluster)", min_value=1024, max_value=65535,
                                           value=int(cfg.LEARNER_PORT), step=1)
            chunk_size = st.number_input("CHUNK_SIZE", min_value=1, value=int(cfg.CHUNK_SIZE), step=1)
            sync_interval = st.number_input("SYNC_INTERVAL", min_value=1, value=int(cfg.SYNC_INTERVAL), step=1)

        with c_rl1:
            st.subheader("RL Hyperparameters")
            max_timesteps = st.number_input("MAX_TIMESTEPS", min_value=10, value=int(cfg.MAX_TIMESTEPS), step=100)
            ticks_per_step = st.number_input(
                "TICKS_PER_STEP", min_value=0, value=int(cfg.TICKS_PER_STEP), step=10,
                help="Game ticks per agent step (60 ticks = 1 s). 0 = game runs freely (step length varies with load).",
            )
            num_episodes = st.number_input("NUM_EPISODES (Per Actor)", min_value=1, value=int(cfg.NUM_EPISODES), step=1)
            gamma = st.number_input("GAMMA", min_value=0.0, max_value=1.0, value=float(cfg.GAMMA), format="%.4f",
                                    help="How much later rewards count now. He looks about 1 / (1 - GAMMA) steps ahead: "
                                         "0.995 = 200 steps, 0.998 = 500 steps.")
            value_rescale = st.checkbox("VALUE_RESCALE", value=bool(getattr(cfg, "VALUE_RESCALE", True)),
                                        help="The network learns a squeezed version of the values, so a longer view "
                                             "(GAMMA 0.998) doesn't blow up the errors it has to correct. Off = as in all "
                                             "runs until 24 Dec 2026.")
            lr = st.number_input("LR (Learning Rate)", min_value=1e-7, max_value=1.0, value=float(cfg.LR), format="%.6f")
            batch_size = st.number_input("BATCH_SIZE", min_value=1, value=int(cfg.BATCH_SIZE), step=8)
            buffer_size = st.number_input("BUFFER_SIZE", min_value=100, value=int(cfg.BUFFER_SIZE), step=1000)
            random_seed = st.number_input("Random_Seed", value=int(cfg.Random_Seed), step=1,
                                          help="Not used yet: nothing is seeded, so runs differ either way.")

        with c_rl2:
            st.subheader("Exploration & Checkpoints")
            eps_start = st.number_input("EPSILON_START", min_value=0.0, max_value=1.0, value=float(cfg.EPSILON_START), format="%.3f")
            eps_end = st.number_input("EPSILON_END", min_value=0.0, max_value=1.0, value=float(cfg.EPSILON_END), format="%.3f",
                                      help="Only used when PER_ACTOR_EPSILON is off.")
            eps_decay = st.number_input("EPSILON_DECAY", min_value=1, value=int(cfg.EPSILON_DECAY), step=1000)
            per_actor_eps = st.checkbox("PER_ACTOR_EPSILON (Ape-X: a different exploration floor per actor)",
                                        value=bool(cfg.PER_ACTOR_EPSILON))
            eps_base = st.number_input("EPSILON_BASE", min_value=0.0, max_value=1.0, value=float(cfg.EPSILON_BASE), format="%.3f",
                                       help="Actor i floor = BASE ** (1 + ALPHA * i / (N-1)).")
            eps_alpha = st.number_input("EPSILON_ALPHA", min_value=0.0, value=float(cfg.EPSILON_ALPHA), step=0.5)
            target_update = st.number_input("TARGET_UPDATE", min_value=1, value=int(cfg.TARGET_UPDATE), step=10)
            num_autosaves = st.number_input("NUM_AUTOSAVES", min_value=1, value=int(cfg.NUM_AUTOSAVES), step=1)
            num_weightautosave = st.number_input("NUM_WEIGHTAUTOSAVE", min_value=1, value=int(cfg.NUM_WEIGHTAUTOSAVE), step=1)
            autosave_interval = st.number_input("AUTOSAVE_INTERVAL_SEC", min_value=60.0,
                                                value=float(cfg.AUTOSAVE_INTERVAL_SEC), step=300.0,
                                                help="Seconds between autosaves (one more is always written on Stop).")

        st.divider()
        c_model, c_paths, c_debug = st.columns(3)

        with c_model:
            st.subheader("Model Architecture")
            hidden_dim = st.number_input("HIDDEN_DIM", min_value=16, value=int(cfg.HIDDEN_DIM), step=16)
            lstm_hidden_dim = st.number_input("LSTM_HIDDEN_DIM", min_value=16, value=int(cfg.LSTM_HIDDEN_DIM), step=16)
            cell_views = [9, 7, 5]
            cell_view = st.selectbox("CELL_VIEW", cell_views,
                                     index=cell_views.index(cfg.CELL_VIEW) if cfg.CELL_VIEW in cell_views else 0,
                                     format_func=lambda v: f"{v} x {v} tiles",
                                     help="How far he looks around a tile when he picks one to build on. 9 x 9 is just enough "
                                          "for assembler, inserter, assembler. 5 x 5 = as before 25 Dec 2026, there the spot "
                                          "for an assembler was out of sight. Weights remember their own view.")
            st.subheader("Sequence Replay & Eval")
            seq_len = st.number_input("SEQ_LEN", min_value=1, value=int(cfg.SEQ_LEN), step=5,
                                      help="Trained steps per replay sequence. BATCH_SIZE // SEQ_LEN sequences per update.")
            burn_in = st.number_input("BURN_IN", min_value=0, value=int(cfg.BURN_IN), step=5,
                                      help="Steps replayed only to warm up the LSTM state (no gradient).")
            n_step = st.number_input("N_STEP", min_value=1, value=int(cfg.N_STEP), step=1, help="n-step returns.")
            prio_alpha = st.number_input("PRIORITY_ALPHA", min_value=0.0, max_value=1.0, value=float(cfg.PRIORITY_ALPHA),
                                         step=0.1, format="%.2f",
                                         help="Prioritized replay: sequences the net predicts badly are trained on "
                                              "more often. 0 = uniform replay.")
            prio_beta = st.number_input("PRIORITY_BETA", min_value=0.0, max_value=1.0, value=float(cfg.PRIORITY_BETA),
                                        step=0.1, format="%.2f",
                                        help="How much the importance weights correct for the prioritized sampling.")
            prio_per_kit = st.checkbox("PRIORITY_PER_KIT", value=bool(getattr(cfg, "PRIORITY_PER_KIT", True)),
                                       help="Priorities only compete within a kit and every kit gets its buffer share "
                                            "of each batch. Off = one pool, where the full kit's bigger rewards win.")
            replay_cap = st.number_input("MAX_REPLAY_RATIO", min_value=0.0, value=float(cfg.MAX_REPLAY_RATIO), step=1.0,
                                         help="Max trained steps per new actor step. The learner waits for actor data "
                                              "beyond it, so updates/s follows the actors. 0 = no cap.")
            eval_every = st.number_input("EVAL_EVERY_EPISODES", min_value=0, value=int(cfg.EVAL_EVERY_EPISODES), step=1,
                                         help="Actor 0 plays one greedy episode on a held-out map every N episodes (0 = off).")
            eval_holdout = st.number_input("EVAL_HOLDOUT_MAPS", min_value=0, value=int(cfg.EVAL_HOLDOUT_MAPS), step=1,
                                           help="Maps kept out of training for evaluation.")
            eval_actors = st.number_input("EVAL_ACTORS (cluster)", min_value=0, value=int(cfg.EVAL_ACTORS), step=1,
                                          help="Actors that play nothing but greedy episodes on the held-out maps.")
            eval_sweep = st.number_input("EVAL_SWEEP_EVERY (cluster)", min_value=0, value=int(cfg.EVAL_SWEEP_EVERY),
                                         step=50, help="Every N training episodes of the run, every training actor "
                                                       "plays one greedy episode (0 = off).")
            eval_eps = st.number_input("EVAL_EPSILON", min_value=0.0, max_value=1.0, value=float(cfg.EVAL_EPSILON),
                                       format="%.3f", help="Random actions during greedy evals, so a WAIT loop can't "
                                                           "last the whole episode (0 = fully greedy).")
            eval_fixed = st.number_input("EVAL_FIXED_SHARE", min_value=0.0, max_value=1.0, step=0.25,
                                         value=float(getattr(cfg, "EVAL_FIXED_SHARE", 0.5)), format="%.2f",
                                         help="Of the greedy evals the averaged network doesn't play: the share that "
                                              "keeps one version of the network for the whole episode (in a sweep: the "
                                              "one saved in sweep_weights/). The rest follows the learner's newest "
                                              "weights, like all evals before 21 Dec 2026.")
            average_weights = st.number_input("AVERAGE_WEIGHTS", min_value=0.0, max_value=1.0, step=0.05, format="%.2f",
                                              value=float(getattr(cfg, "AVERAGE_WEIGHTS", 0.1)),
                                              help="The averaged network (weight_average.py): a running mean over about "
                                                   "the last this-much of the training (0.10 = the last tenth). Doesn't "
                                                   "change the training. It plays its share of the greedy evals and is "
                                                   "what gets saved as jimbo_dqn_weights.pth. 0 = off.")
            eval_averaged = st.number_input("EVAL_AVERAGED_SHARE", min_value=0.0, max_value=1.0, step=0.01, format="%.2f",
                                            value=float(getattr(cfg, "EVAL_AVERAGED_SHARE", 0.34)),
                                            help="Share of the greedy evals the averaged network plays. The others are "
                                                 "split by EVAL_FIXED_SHARE, so 0.34 and 0.50 are a third each.")
            kit_schedule = st.text_input("KIT_SCHEDULE", value=cfg.KIT_SCHEDULE,
                                         help="Starting kit per training episode over the run's progress: "
                                              "'<progress>:<kit>=<weight>,...;...' with kits empty, stone, materials, "
                                              "vanilla, full. '0:empty=1' = always from nothing (the default "
                                              "since the stages), '0:full=1' = always the full kit. See curriculum.py.")
            restart_share = st.number_input("RESTART_SHARE", min_value=0.0, max_value=1.0, step=0.1, format="%.2f",
                                            value=float(getattr(cfg, "RESTART_SHARE", 0.0)),
                                            help="Restarts (restarts.py): how much of the training steps may start "
                                                 "from saved game states he reached himself instead of from nothing, at "
                                                 "most. Early in a run it's far less. 0 = off, every episode from "
                                                 "nothing.")
            restart_steps = st.number_input("RESTART_STEPS", min_value=1, value=int(getattr(cfg, "RESTART_STEPS", 1500)),
                                            step=100, help="Steps of an episode that starts from a saved game state. It "
                                                           "counts as RESTART_STEPS / MAX_TIMESTEPS of an episode.")
            walk_places = st.checkbox("WALK_TO_PLACES", value=bool(getattr(cfg, "WALK_TO_PLACES", True)),
                                      help="moveto can also go to the nearest X by name (an ore, his furnace, his drill) "
                                           "in one decision. Off = only to cells in view, exactly as before 23 Dec 2026.")
            explore_walk = st.number_input("EXPLORE_WALK_TO", min_value=0.0, max_value=1.0, step=0.05, format="%.2f",
                                           value=float(getattr(cfg, "EXPLORE_WALK_TO", 0.2)),
                                           help="How many of the random walks go to such a place, the rest to a random "
                                                "cell in view.")
            inserter_rung = st.checkbox("INSERTER_RUNG", value=bool(getattr(cfg, "INSERTER_RUNG", True)),
                                        help="His first inserter that moves something pays once per game, like the first "
                                             "drill, furnace and assembler do, and with restarts he can practise from an "
                                             "assembler that an inserter feeds. Off = as before 25 Dec 2026.")
            factory_pay = st.checkbox("FACTORY_PAY", value=bool(getattr(cfg, "FACTORY_PAY", True)),
                                      help="Plates pay less the more of their kind he has made (half after 300, a sixth "
                                           "after 1500), what assemblers make pays more. Off = as before 25 Dec 2026.")
            stage4 = st.checkbox("STAGE4", value=bool(getattr(cfg, "STAGE4", True)),
                                 help="A fourth stage: ten green circuits from an assembler that gets its copper cable from "
                                      "another assembler through an inserter. Off = stage 3 is the last one.")
            stage_features = st.checkbox("STAGE_FEATURES", value=bool(getattr(cfg, "STAGE_FEATURES", True)),
                                         help="The stage, its progress and the next missing item are part of the "
                                              "observation (stages.py). Off = ablation, the block stays zero.")
            stage_rewards = st.checkbox("STAGE_REWARDS", value=bool(getattr(cfg, "STAGE_REWARDS", True)),
                                        help="Progress inside a stage pays on a new record, finishing a stage pays a "
                                             "bonus. Off = ablation (the stage columns are still recorded).")

        with c_paths:
            st.subheader("Paths")
            saves_pool = st.text_input("SAVES_POOL", value=cfg.SAVES_POOL)
            autosave_path = st.text_input("AUTOSAVE_PATH", value=cfg.AUTOSAVE_PATH)
            weights_path = st.text_input("WEIGHTS_PATH", value=getattr(cfg, "WEIGHTS_PATH", "jimbo_dqn_weights.pth"))
            state_file = st.text_input("STATE_FILE", value=cfg.STATE_FILE)

        with c_debug:
            st.subheader("UI & Debugging")
            update_interval = st.number_input("UPDATE_INTERVAL_SEC", min_value=1.0, value=float(cfg.UPDATE_INTERVAL_SEC), step=0.5)
            verbose = st.checkbox("VERBOSE (Prints individual steps)", value=bool(cfg.VERBOSE))

        submitted = st.form_submit_button("Save Parameters for Current & Next Startup", width="stretch", type="primary")
        if submitted:
            cfg.RCON_HOST = rcon_host
            cfg.RCON_PORT = int(rcon_port)
            cfg.GAME_PORT = int(game_port)
            cfg.RCON_PASSWORD = rcon_pw
            cfg.NUM_ACTORS = int(num_actors)
            cfg.CLUSTER_MODE = bool(cluster_mode)
            cfg.RUN_TOTAL_EPISODES = int(run_total_episodes)
            cfg.LEARNER_PORT = int(learner_port)
            cfg.CHUNK_SIZE = int(chunk_size)
            cfg.SYNC_INTERVAL = int(sync_interval)
            cfg.MAX_TIMESTEPS = int(max_timesteps)
            cfg.TICKS_PER_STEP = int(ticks_per_step)
            cfg.NUM_EPISODES = int(num_episodes)
            cfg.GAMMA = float(gamma)
            cfg.VALUE_RESCALE = bool(value_rescale)
            cfg.LR = float(lr)
            cfg.BATCH_SIZE = int(batch_size)
            cfg.BUFFER_SIZE = int(buffer_size)
            cfg.Random_Seed = int(random_seed)
            cfg.EPSILON_START = float(eps_start)
            cfg.EPSILON_END = float(eps_end)
            cfg.EPSILON_DECAY = int(eps_decay)
            cfg.PER_ACTOR_EPSILON = bool(per_actor_eps)
            cfg.EPSILON_BASE = float(eps_base)
            cfg.EPSILON_ALPHA = float(eps_alpha)
            cfg.SEQ_LEN = int(seq_len)
            cfg.BURN_IN = int(burn_in)
            cfg.N_STEP = int(n_step)
            cfg.MAX_REPLAY_RATIO = float(replay_cap)
            cfg.PRIORITY_ALPHA = float(prio_alpha)
            cfg.PRIORITY_BETA = float(prio_beta)
            cfg.PRIORITY_PER_KIT = bool(prio_per_kit)
            cfg.EVAL_EVERY_EPISODES = int(eval_every)
            cfg.EVAL_HOLDOUT_MAPS = int(eval_holdout)
            cfg.EVAL_ACTORS = int(eval_actors)
            cfg.EVAL_SWEEP_EVERY = int(eval_sweep)
            cfg.EVAL_EPSILON = float(eval_eps)
            cfg.EVAL_FIXED_SHARE = float(eval_fixed)
            cfg.AVERAGE_WEIGHTS = float(average_weights)
            cfg.EVAL_AVERAGED_SHARE = float(eval_averaged)
            cfg.KIT_SCHEDULE = kit_schedule.strip()
            cfg.RESTART_SHARE = float(restart_share)
            cfg.RESTART_STEPS = int(restart_steps)
            cfg.WALK_TO_PLACES = bool(walk_places)
            cfg.EXPLORE_WALK_TO = float(explore_walk)
            cfg.INSERTER_RUNG = bool(inserter_rung)
            cfg.FACTORY_PAY = bool(factory_pay)
            cfg.STAGE4 = bool(stage4)
            cfg.STAGE_FEATURES = bool(stage_features)
            cfg.STAGE_REWARDS = bool(stage_rewards)
            cfg.TARGET_UPDATE = int(target_update)
            cfg.NUM_AUTOSAVES = int(num_autosaves)
            cfg.NUM_WEIGHTAUTOSAVE = int(num_weightautosave)
            cfg.AUTOSAVE_INTERVAL_SEC = float(autosave_interval)
            cfg.HIDDEN_DIM = int(hidden_dim)
            cfg.LSTM_HIDDEN_DIM = int(lstm_hidden_dim)
            cfg.CELL_VIEW = int(cell_view)
            cfg.SAVES_POOL = saves_pool
            cfg.AUTOSAVE_PATH = autosave_path
            cfg.WEIGHTS_PATH = weights_path
            cfg.STATE_FILE = state_file
            cfg.UPDATE_INTERVAL_SEC = float(update_interval)
            cfg.VERBOSE = bool(verbose)

            try:  # a typo here would crash every actor at its first episode
                from curriculum import parse_schedule
                parse_schedule(cfg.KIT_SCHEDULE)
            except ValueError as e:
                st.error(f"Not saved: KIT_SCHEDULE is invalid ({e}).")
            else:
                cfg.save()
                st.success(" Parameters saved to `user_config.json`! The next training run starts with these settings.")


# ------------------------------------------
# TAB 0: LIVE TELEMETRY (Non-blocking Fragment)
# ------------------------------------------
refresh_interval = cfg.UPDATE_INTERVAL_SEC if auto_refresh else None
# The charts are the expensive part for the browser (a Plotly redraw of every panel), and with 80 actors an episode
# finishes every few seconds, so they'd redraw at the telemetry rate. They look for new episodes every 30 s
# instead, and their own "Live updates" switch (metrics_view.render_metrics) freezes them to keep the zoom.
# (Until Dec 2026 there was also a "Chart refresh" slider in the sidebar: two controls for the same charts.)
CHART_REFRESH_SEC = 30


def episode_length(actor_state, hparams):
    """Steps of the episode this actor is playing: a restart from a saved game state is shorter (restarts.py)."""
    full = hparams.get("MAX_TIMESTEPS", cfg.MAX_TIMESTEPS)
    return min(full, hparams.get("RESTART_STEPS", full)) if actor_state.get("start") else full


def actor_table(actor_ids, hparams):
    """One row per actor (what used to be a tab each: 80 tabs = 80 charts + tables redrawn every refresh)."""
    rows, now = [], time.time()
    for i in actor_ids:
        path = f"actor_{i}_state.json"
        a = load_json(path) or {}
        try:
            age = now - os.path.getmtime(path)
        except OSError:
            age = None
        rows.append({"Actor": i, "Map": a.get("current_map"), "Starts from": (a.get("start") or "nothing") if a else None,
                     "Episode": a.get("episode"),
                     "Step": max(0.0, min(a.get("step", 0) / episode_length(a, hparams), 1.0)) if a else None,
                     "Reward so far": a.get("episode_reward"), "Epsilon": a.get("epsilon"),
                     "Steps / s": a.get("steps_per_sec"), "Updated (s ago)": age})
    return pd.DataFrame(rows)


def restart_table(rungs):
    """The reverse curriculum right now (restarts.RestartPool.status): where training episodes start, and why."""
    st.header("Restarts")
    if len(rungs) < 2:
        st.info("No saved game states yet: the first one comes with the first training episode that finishes stage 1.")
        return
    st.dataframe(pd.DataFrame([{"Starts from": r["rung"], "Saves": r["saves"], "Maps": r["maps"],
                                "Episodes so far": r["tries"], "Got further": r["further"],
                                "Share of the steps": r["share"]} for r in rungs]),
                 hide_index=True, width="stretch", column_config={
                     "Got further": st.column_config.NumberColumn(format="percent"),
                     "Share of the steps": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")})
    st.caption("Where the next training episodes start. Got further: of the last 60 that started there, how many reached "
               "a later rung. The less often that happens, the more it's practised (restarts.py).")


def actor_detail(i, hparams, episodes_per_actor, cluster_info):
    actor_state = load_json(f"actor_{i}_state.json")
    if not actor_state:
        st.info(f"Waiting for actor {i} to start exploring and report in...")
        return
    ac1, ac2, ac3, ac4 = st.columns(4)
    ac1.metric("Current Map", actor_state.get("current_map", "Unknown"))
    ac2.metric("Epsilon (Exploration)", f"{actor_state.get('epsilon', 0.0):.4f}")
    ac3.metric("Total Actor Steps", f"{actor_state.get('total_actor_steps', 0):,}")
    ac4.metric("Iterations / Sec", actor_state.get("steps_per_sec", 0.0))

    current_step = actor_state.get("step", 0)
    ep1, ep2 = st.columns(2)
    if cluster_info:
        ep1.metric("Episode of this actor", f"{actor_state.get('episode', 1)}")
    else:
        # (restarts count for less than one, so there can be more episodes than NUM_EPISODES)
        ep1.metric("Episode", f"{actor_state.get('episode', 1)}",
                   help=f"Counted so far: {actor_state.get('episodes_completed', 0):g} of {episodes_per_actor}")
    ep2.metric("Current Episode Reward", round(actor_state.get("episode_reward", 0.0), 3))

    length = episode_length(actor_state, hparams)
    progress_val = max(0.0, min(current_step / length, 1.0))
    st.progress(progress_val, text=f"Episode Progress (Step {current_step} / {length}"
                                   + (f", started from {actor_state['start']})" if actor_state.get("start") else ")"))

    reward_breakdown = actor_state.get("reward_breakdown")
    if reward_breakdown:
        st.subheader("Reward Breakdown (Current Episode)")
        breakdown_df = pd.DataFrame(reward_breakdown).T
        breakdown_df.index = breakdown_df.index.str.replace("_", " ").str.title()
        breakdown_df.columns = ["Total Reward", "Trigger Count"]
        rb_col1, rb_col2 = st.columns(2)
        with rb_col1:
            st.dataframe(breakdown_df, width='content')
        with rb_col2:
            st.bar_chart(breakdown_df["Total Reward"])

@st.fragment(run_every=refresh_interval)
def render_live_telemetry():
    state = load_json(cfg.STATE_FILE) or {}

    num_actors = state.get("num_actors", 0)
    if num_actors == 0:
        actor_files = glob.glob("actor_*_state.json")
        num_actors = len(actor_files)

    hparams = state.get("hyperparameters", {}) if state else {}
    max_timesteps = hparams.get("MAX_TIMESTEPS", cfg.MAX_TIMESTEPS)
    episodes_per_actor = hparams.get("NUM_EPISODES", cfg.NUM_EPISODES)

    cluster_info = state.get("cluster") if state else None
    if cluster_info:
        # Cluster learner: actors come and go, the run's length is RUN_TOTAL_EPISODES across all of them
        actor_ids = list(cluster_info.get("actor_ids", []))
        num_actors = len(actor_ids)
        total_episodes = int(cluster_info.get("budget", 0))
        episodes_done = float(cluster_info.get("episodes_done", 0))  # restarts count for less than one
        progress_units = episodes_done
        for i in actor_ids:
            a = load_json(f"actor_{i}_state.json") or {}
            progress_units += max(0.0, min(a.get("step", 0) / max_timesteps, 1.0))
        overall_fraction = min(1.0, progress_units / total_episodes) if total_episodes > 0 else 0.0
    else:
        actor_ids = list(range(num_actors))
        total_episodes = episodes_per_actor * num_actors
        episodes_done = 0
        progress_units = 0.0
        for i in actor_ids:
            a = load_json(f"actor_{i}_state.json") or {}
            completed = min(a.get("episodes_completed", 0), episodes_per_actor)
            episodes_done += completed
            progress_units += completed
            if completed < episodes_per_actor:
                progress_units += max(0.0, min(a.get("step", 0) / max_timesteps, 1.0))
        overall_fraction = progress_units / total_episodes if total_episodes > 0 else 0.0

    if not (state or num_actors > 0):
        st.info("No active telemetry files found yet. Configure your parameters in the **Startup Parameters** tab or click Start Train in the sidebar.")
        return

    if total_episodes > 0:
        st.header("Total Completion")
        elapsed_total = state.get("elapsed_total", 0) if state else 0

        st.progress(
            min(overall_fraction, 1.0),
            text=f"{round(episodes_done)} / {total_episodes} episodes completed "
                 f"({overall_fraction * 100:.1f}%) across {num_actors} actors"
        )

        e1, e2, e3 = st.columns(3)
        if overall_fraction >= 1.0:
            e1.metric("ETA", "Complete")
        elif overall_fraction > 0.01 and elapsed_total > 0:
            remaining, finish_at = finish_estimate(elapsed_total, overall_fraction, file_age(cfg.STATE_FILE))
            e1.metric("ETA (Time Remaining)", format_time(remaining))
            e2.metric("Estimated Finish", in_browser_time(finish_at).strftime("%a %H:%M"),
                      help="In your browser's timezone (the server's clock may run on another one, e.g. UTC "
                           "on Kubeflow).")
        else:
            e1.metric("ETA (Time Remaining)", "Calculating...",
                      help="Needs ~1% of total progress before an estimate is meaningful.")
        if cluster_info:
            e3.metric("Actors playing now", f"{num_actors}")
        else:
            e3.metric("Episodes Per Actor", f"{episodes_per_actor}")
        st.divider()
    elif cluster_info:
        st.header("Run")
        st.metric("Training episodes played", f"{round(episodes_done):,}",
                  help="RUN_TOTAL_EPISODES = 0: the run lasts until you press Stop.")

    if cluster_info:
        st.header("Cluster Workers")
        workers = cluster_info.get("workers", [])
        if workers:
            wdf = pd.DataFrame(workers)[["host", "actors", "running", "alive", "last_seen_s", "joined", "worker"]]
            wdf.columns = ["Host", "Actors", "Playing now", "Connected", "Last heartbeat (s)", "Joined", "Worker id"]
            st.dataframe(wdf, hide_index=True, width="stretch")
            st.caption(f"Start more workers any time; they join the running training.")
        else:
            st.info("No worker has joined yet. In a CPU notebook run `bash kubeflow/worker.sh start <address>` "
                    "(see kubeflow/README.md).")
        st.divider()

    if state.get("restarts"):
        restart_table(state["restarts"])
        st.divider()

    if state:
        st.header("Learner Status")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Steps Ingested", f"{state.get('steps_ingested', 0):,}")
        c2.metric("Network Updates Done", f"{state.get('updates_done', 0):,}")
        c3.metric("Replay Buffer", f"{state.get('buffer_size', 0):,}")

        raw_qsize = state.get('queue_size', 0)
        display_qsize = f"{raw_qsize:,}" if isinstance(raw_qsize, (int, float)) else str(raw_qsize)
        c4.metric("MP Queue Size", display_qsize)
        c5.metric("Current Loss", state.get("current_loss", 0.0))

        st.subheader("Performance")
        t1, t2, t3 = st.columns(3)
        t1.metric("Iterations / Sec (Learner GPU)", state.get("updates_per_sec", 0))
        t2.metric("Elapsed (Total)", format_time(state.get("elapsed_total", 0)))
        queue_health = "Healthy" if state.get('updates_per_sec', 0) > 0 else "Stalled"
        t3.metric("Training Status", queue_health)

        st.divider()
        st.subheader("Bottleneck Analysis (System Flow)")
        b1, b2, b3 = st.columns(3)
        ingest_rate = state.get("ingestion_rate", 0)
        train_rate = state.get("training_rate", 0)
        utd = state.get("utd_ratio", 0)

        b1.metric("Actor Ingestion Rate", f"{ingest_rate} steps/sec")
        b2.metric("GPU Training Rate", f"{train_rate} samples/sec")

        safe_qsize_for_math = raw_qsize if isinstance(raw_qsize, (int, float)) else 0
        cap = state.get("replay_ratio_cap", 0) or 0
        waiting = state.get("learner_waiting_share", 0) or 0
        if cap and waiting > 0.05:
            # Expected with the cap: the actors set the pace and updates/s follows them
            bottleneck = f"🟡 Actor Limited (capped at {cap:g}x, learner waits {waiting:.0%})"
        elif utd > 8:
            bottleneck = "🔴 Actor Limited (GPU Starving)"
        elif safe_qsize_for_math > 100:
            bottleneck = "🔴 Learner Limited (CPU Waiting)"
        else:
            bottleneck = "🟢 Balanced Pipeline"

        b3.metric("Update To Data (UTD) Ratio", f"{utd}x", delta=bottleneck, delta_color="off")
        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Architecture")
            st.info("Actors stream chunks of steps to Host RAM queue.\n\nLearner unrolls chunks, batches, trains on GPU, and pushes weights back to CPU.")
        with col2:
            st.subheader("Active Hyperparameters")
            with st.expander("View Config Variables"):
                st.json(state.get("hyperparameters", {}))
    else:
        st.warning("Waiting for live data from the Learner...")

    if actor_ids:
        st.header("Actors")
        table = actor_table(actor_ids, hparams)
        st.dataframe(table, hide_index=True, width="stretch", height=min(400, 38 + 35 * len(table)),
                     column_config={
                         "Step": st.column_config.ProgressColumn("Step", min_value=0.0, max_value=1.0, format="percent"),
                         "Reward so far": st.column_config.NumberColumn(format="%.2f"),
                         "Epsilon": st.column_config.NumberColumn(format="%.4f"),
                         "Updated (s ago)": st.column_config.NumberColumn(format="%.0f")})
        if st.session_state.get("live_actor") not in actor_ids:  # that actor left the run
            st.session_state.pop("live_actor", None)
        picked = st.selectbox("Details for actor", actor_ids, key="live_actor")
        actor_detail(picked, hparams, episodes_per_actor, cluster_info)


# Own fragment, so a telemetry refresh doesn't redraw the charts (and a chart refresh doesn't re-read the actors)
render_metrics_live = st.fragment(run_every=CHART_REFRESH_SEC)(render_metrics)

with main_tabs[0]:
    render_live_telemetry()
    st.divider()
    render_metrics_live()