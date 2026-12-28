"""
The dashboard: start/stop training, edit the run's settings, see how the current run is doing, and look at the metrics
of past runs. The buttons are in here, the rest has a file each: the run's progress on top and the Live details
(live_view.py), the Charts (metrics_view.py) and the Startup Parameters (settings_view.py).

    streamlit run dashboard/StreamlitUpdate.py      (from the repo folder, or via launcher.py)

It only reads and writes files in the repo folder (user_config.json, dashboard_state.json, actor_*_state.json,
metrics/runs/...), so training keeps running when the dashboard is closed, and a second dashboard on the same
folder shows the same thing.
"""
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

import streamlit as st

# This file lives in dashboard/, but everything it starts and reads is relative to the repo folder
# (a PyInstaller build already runs in the folder it was started from, so it stays there)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO_DIR, os.path.dirname(os.path.abspath(__file__))]  # RunConfig etc., and the views
if not getattr(sys, "frozen", False):
    os.chdir(REPO_DIR)

try:
    import docker  # only needed for SERVER_BACKEND = "docker"
except ImportError:
    docker = None
from RunConfig import Config  # noqa: E402 (needs the repo on sys.path first)
from checkpoints import autosave_info  # noqa: E402
from run_metrics import read_run_info, run_progress, run_finished  # noqa: E402
import live_view  # noqa: E402
import settings_view  # noqa: E402
from live_view import load_json  # noqa: E402
from metrics_view import SURFACE, render_metrics, theme  # noqa: E402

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


def start_training(resume=False):
    if train_running:  # the second half of a double click: it was sent before the button got greyed out
        return
    pid = start_background_process(get_launch_cmd(extra_args=("--resume",) if resume else ()),
                                   TRAIN_PID_FILE, STOP_TRAIN_FILE)
    st.session_state["ask_unsaved"] = False
    st.toast(f"{'Resuming the run' if resume else 'Started a new run'} (PID {pid})!", icon="⏯️" if resume else "🚀")
    st.rerun()


# Load current config
cfg = Config()
# On the cluster the dashboard is opened through the notebook's own address anyway, and nobody can join a Factorio server that
# runs inside a pod
in_a_pod = "KUBERNETES_SERVICE_HOST" in os.environ or "NB_PREFIX" in os.environ
on_cluster = bool(cfg.CLUSTER_MODE) or in_a_pod
# The "process" backend starts Factorio itself (pods without Docker), so it doesn't need Docker running
servers_ok = cfg.SERVER_BACKEND == "process" or is_docker_running()
# A cluster learner starts no actors at all (they run in worker notebooks), so it doesn't need Docker either
train_ok = servers_ok or bool(cfg.CLUSTER_MODE)
train_running, _ = is_pid_running(TRAIN_PID_FILE)
play_running, _ = is_pid_running(PLAY_PID_FILE)


# ==========================================
# SIDEBAR
# ==========================================
def training_controls():
    """Start Train = a new run, Resume = finish the run of the autosave (train_dqn.main, checkpoints.py)."""
    st.subheader("Training", anchor=False)
    start, stop = st.columns(2)
    if start.button("Start Train", disabled=(train_running or not train_ok), width="stretch", type="primary",
                    help="A NEW run with the saved Startup Parameters. An autosave of an earlier run is "
                         "moved to old_runs/<its run id>/ first (not deleted, its weights stay playable)."):
        if settings_view.unsaved():
            st.session_state["ask_unsaved"] = True
        else:
            start_training()
    if stop.button("Stop Train", disabled=(not train_running), width="stretch"):
        with st.spinner("Stopping actors and cleaning up Factorio containers..."):
            stop_background_process(TRAIN_PID_FILE, STOP_TRAIN_FILE, cleanup_containers_prefix="factorio_actor_")
        st.session_state["training_over"] = time.time()
        st.toast("Stopped train_dqn and cleaned up containers.", icon="🛑")
        st.rerun()
    if not train_ok:
        st.warning("Docker isn't running. Start Docker Desktop (Windows/macOS) or the `docker` service (Linux) first.")

    changed = settings_view.unsaved()
    if st.session_state.get("ask_unsaved") and changed and not train_running:
        with st.container(border=True):
            st.markdown(f"**Not saved yet:** {', '.join(changed)}. Start with these changes?")
            if st.button("Save and start", type="primary", width="stretch"):
                problem = settings_view.save()
                if problem:
                    st.error(problem)
                else:
                    start_training()
            if st.button("Start without them", width="stretch"):
                start_training()

    saved = None if train_running else autosave_info(cfg.AUTOSAVE_PATH)
    if saved is None:
        return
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
    if st.button("Resume", disabled=(not train_ok or finished), width="stretch",
                 help="Finishes the run the autosave belongs to: its weights, replay buffer, settings and "
                      "episode count. For a run that crashed or was stopped."):
        start_training(resume=True)
    if finished:
        st.caption(f"Nothing to resume: the last run is finished ({played:,} episodes).")
    else:
        st.caption(f"Resume would continue {what}, saved {saved.get('saved', '?').replace('T', ' ')}.")


def play_controls():
    """Watch trained weights play on their own server (tools/play.py), no training."""
    st.subheader("Play", anchor=False, help="Runs a trained network on its own Factorio server, without training.")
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
                                  disabled=play_running or not weight_files or uploaded_weights is not None,
                                  help="Newest first. jimbo_dqn_weights_* are the exports of every autosave.")
    pool_maps = sorted((f for f in os.listdir(cfg.SAVES_POOL) if f.endswith(".zip")),
                       key=lambda n: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", n)]) \
        if os.path.isdir(cfg.SAVES_POOL) else []  # natural order: 2.zip before 10.zip
    play_map = st.selectbox("Map", options=["(all maps in turn)"] + pool_maps, disabled=play_running)
    with st.expander("More options"):
        pc1, pc2 = st.columns(2)
        play_eps = pc1.number_input("Epsilon", min_value=0.0, max_value=1.0, value=0.02, step=0.01, format="%.2f",
                                    disabled=play_running, help="0 = exactly the greedy eval. 0.02 = a random action "
                                                                "now and then, so it can't get stuck repeating one.")
        play_episodes = pc2.number_input("Episodes", min_value=0, value=0, step=1, disabled=play_running,
                                         help="0 = until Stop Play.")
        play_old = st.checkbox("Weights from before 23 Dec 2026", disabled=play_running,
                               help="They never learned to walk to a place by name (WALK_TO_PLACES) and would pick one at "
                                    "random, so with this he only walks to cells in view, as they were trained.")

    start, stop = st.columns(2)
    if start.button("Play", disabled=(play_running or not servers_ok), width="stretch", type="primary"):
        target = None
        if uploaded_weights is not None:
            os.makedirs("uploaded_weights", exist_ok=True)
            target = os.path.join("uploaded_weights", os.path.basename(uploaded_weights.name))
            with open(target, "wb") as f:
                f.write(uploaded_weights.getbuffer())
        elif weight_files:
            target = chosen_weights
        if play_running:
            pass  # the second half of a double click, see start_training
        elif not target:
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
    if stop.button("Stop Play", disabled=not play_running, width="stretch"):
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
        play_status()
    elif not servers_ok:
        st.caption("Play needs Docker running (or SERVER_BACKEND = process).")


@st.fragment(run_every=5)
def play_status():
    if not is_pid_running(PLAY_PID_FILE)[0]:
        st.rerun()  # it's done: the buttons have to know
    ps = load_json(PLAY_STATE_FILE) or {}
    if not ps:
        st.caption("Starting the server...")
        return
    score = f"production score **{ps['score']:,}**, " if "score" in ps else ""  # a play.py from before it had one
    st.success(f"**{os.path.basename(ps.get('weights', ''))}** on {ps.get('map')}: step {ps.get('step')} of "
               f"{ps.get('max_steps')}, reward {ps.get('reward')}, {score}{ps.get('episodes', 0)} episodes done")
    if ps.get("last"):
        last = ps["last"]
        score = (f", production score {last['score']:,} ({last['machines']:,} by machines), with the prices in FLE's code "
                 f"{last['fle_score']:,} ({last['fle_machines']:,})") if "score" in last else ""
        st.caption(f"Last episode: {last['map']} reward {last['reward']}, working {last['working']}, "
                   f"edges {last['edges']}, production (weighted) {last['production']}{score}")
    if ps.get("backend") == "docker":
        st.caption(f"Watch: Factorio > Multiplayer > Connect to address > `{ps.get('join')}` "
                   "(new server each map: reconnect after a map change)")


def tunnel_controls():
    """
    An ngrok tunnel to this dashboard. Anyone with the URL could otherwise start and stop training and change every setting, so
    the tunnel asks for a login. A fresh password per tunnel, shown only here (ngrok wants 8-128 characters).
    """
    st.subheader("Remote observation", anchor=False, help="Opens this dashboard to the internet with ngrok, behind a login.")
    ngrok_proc = st.session_state.ngrok_proc
    ngrok_running = ngrok_proc is not None and ngrok_proc.poll() is None
    existing_tunnel = fetch_ngrok_public_url()

    start, stop = st.columns(2)
    if start.button("Launch Ngrok", disabled=(ngrok_running or existing_tunnel is not None), width="stretch"):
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
    if stop.button("Stop Ngrok", disabled=not (ngrok_running or existing_tunnel is not None), width="stretch"):
        if st.session_state.ngrok_proc:
            st.session_state.ngrok_proc.terminate()
            st.session_state.ngrok_proc = None
        st.session_state.ngrok_url = None
        st.session_state.ngrok_password = None
        st.rerun()

    active_url = existing_tunnel or st.session_state.ngrok_url
    if active_url:
        st.success("Tunnel online:")
        st.code(active_url, language=None)
        if st.session_state.ngrok_password:
            st.caption("Login (user / password):")
            st.code(f"jimbo\n{st.session_state.ngrok_password}", language=None)
        else:
            st.caption("This tunnel wasn't started from this browser session, so its password isn't known here. "
                       "Stop it and launch a new one to get a login.")
    elif ngrok_running:
        st.info("Starting Ngrok tunnel... (Refresh in a moment)")


with st.sidebar:
    training_controls()
    if play_running or not (on_cluster and cfg.SERVER_BACKEND == "process"):
        st.divider()
        play_controls()
    if not on_cluster or st.session_state.ngrok_proc is not None:
        st.divider()
        tunnel_controls()


# ==========================================
# MAIN PAGE
# ==========================================
# Small things Streamlit has no setting for: less empty space around the page, the settings' save bar stays in view while
# scrolling, the number fields have no "x" that takes away the room for the number, the names of the picked runs aren't cut off
# after 15 letters, the presets fit on one line and the "Live" switch stands level with the buttons next to it
st.html(f"""<style>
[data-testid="stMainBlockContainer"] {{padding: 4rem 3.5rem 3rem;}}
[data-testid="stLayoutWrapper"]:has(> .st-key-savebar) {{position: sticky; top: 3.75rem; z-index: 50;
    background: {SURFACE[theme()]};}}
[data-testid="stNumberInputContainer"] div:has(> [title="Clear value"]) {{display: none;}}
.st-key-mv_runs [data-baseweb="tag"], .st-key-mv_runs [data-baseweb="tag"] span {{max-width: 100%;}}
.st-key-mv_preset button {{padding: 0 0.6rem;}}
.st-key-mv_live {{margin-bottom: 0.4rem;}}
</style>""")


def current_run():
    return live_view.read_run(cfg, train_running, live_view.written(TRAIN_PID_FILE), st.session_state.get("training_over", 0.0))


@st.fragment(run_every=cfg.UPDATE_INTERVAL_SEC)
def progress():
    running, _ = is_pid_running(TRAIN_PID_FILE)
    if running != train_running:  # it ended by itself, or another dashboard started or stopped it: the buttons have to know
        if not running:
            st.session_state["training_over"] = time.time()
        st.rerun()
    run = current_run()
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("Factorio AI Dashboard", anchor=False, width="content")
        if run.phase in ("starting", "running"):
            st.badge("Training", icon=":material/play_circle:", color="green")
    live_view.render_progress(run)


@st.fragment(run_every=cfg.UPDATE_INTERVAL_SEC)
def details():
    live_view.render_details(cfg, current_run())


# Every part is a fragment of its own, so a refresh of the live numbers doesn't redraw the charts, and changing a setting
# touches neither. The charts are the expensive part for the browser (a Plotly redraw of every panel), and with 80 actors an
# episode finishes every few seconds: they look for new ones every 30 s, and their "Live" switch freezes them.
CHART_REFRESH_SEC = 30
charts = st.fragment(run_every=CHART_REFRESH_SEC)(render_metrics)

progress()
charts_tab, details_tab, settings_tab = st.tabs(["Charts", "Live details", "Startup Parameters"])
with details_tab:
    details()
with settings_tab:
    settings_view.render_settings()
with charts_tab:  # last, because it takes the longest
    charts()
