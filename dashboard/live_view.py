"""
(This whole file was written by Claude, not by me!)

The run that's going right now: how far it is (render_progress, above the tabs) and what the learner, the restarts, the workers
and the actors are doing (render_details, the Live details tab).

All of it comes from files the training writes into the repo folder every few seconds, the learner's STATE_FILE and one
actor_<id>_state.json per actor (run_metrics.py). So it doesn't matter who started the training, and nothing in here can disturb it.
"""
import csv
import datetime
import glob
import json
import os
import time
from types import SimpleNamespace

import pandas as pd
import streamlit as st

from metrics_view import BEFORE, RUNGS, short
from run_metrics import read_run_info
from settings_view import render_active

SILENT_SEC = 30  # a learner this dashboard didn't start counts as gone after this long without a sign of life


# ---------------------------------------------------------------- helpers
def load_json(path, again=True):
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except OSError:
        return None  # missing
    except json.JSONDecodeError:  # caught mid-write
        if not again:
            return None
        time.sleep(0.05)
        return load_json(path, again=False)


def written(path):
    """When path was written last, 0 if it's missing."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def duration(seconds):
    """4 h 02 min, 12 min, 40 s: exact enough to read, and it doesn't flicker with every refresh."""
    seconds = max(0, int(seconds))
    days, hours, minutes = seconds // 86400, seconds % 86400 // 3600, seconds % 3600 // 60
    if days:
        return f"{days} d {hours} h"
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min" if minutes else f"{seconds} s"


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


def finish_estimate(elapsed_s, done, before=0.0):
    """
    (seconds left, finish time in UTC). done: the share of the run that's played, before: the share it had when this learner
    started (a resumed run), elapsed_s: how long this learner has been running, up to now.
    """
    remaining = elapsed_s * (1 - done) / (done - before)
    return remaining, datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=remaining)


@st.cache_data(show_spinner=False)
def _episodes_until(run_id, moment):
    """Training episodes this run had played by then (counted like RUN_TOTAL_EPISODES: a restart by its episode_share)."""
    total = 0.0
    for path in glob.glob(os.path.join("metrics", "runs", run_id, "episodes_actor_*.csv")):
        try:
            with open(path, newline="") as f:
                total += sum(float(r.get("episode_share") or 1) for r in csv.DictReader(f) if (r.get("timestamp") or "") < moment)
        except (OSError, ValueError):
            continue
    return total


def episodes_before():
    """
    What a resumed run had played before this learner took over, else 0. The learner's clock starts at 0 again then, so
    without this the time left came out hours too short.
    """
    runs = glob.glob(os.path.join("metrics", "runs", "*", "learner.csv"))
    if not runs:
        return 0.0
    run_id = os.path.basename(os.path.dirname(max(runs, key=written)))
    resumed = (read_run_info(run_id) or {}).get("resumed")
    return _episodes_until(run_id, resumed[-1]) if resumed else 0.0


# ---------------------------------------------------------------- reading the run
def read_run(cfg, running, started, over=0.0):
    """
    What the live files say. running, started: is the training that this dashboard started up, and since when. over: when this
    page saw one end. phase is
      "none"     nothing has run here yet
      "over"     no training is running, state is what the last one left behind
      "starting" it's up, but the learner hasn't written anything yet (what's there is from the run before)
      "running"
    """
    state, at = load_json(cfg.STATE_FILE), written(cfg.STATE_FILE)
    if running:
        phase = "running" if state and at >= started else "starting"
    else:
        silent = max(SILENT_SEC, 6 * cfg.UPDATE_INTERVAL_SEC)
        phase = "none" if not state else "running" if time.time() - at < silent and at > over else "over"
    run = SimpleNamespace(phase=phase, state=state or {}, at=at, cluster=(state or {}).get("cluster"), actors={},
                          done=0.0, total=0, fraction=0.0)
    if phase in ("none", "starting"):
        return run

    settings = run.state.get("hyperparameters") or {}
    steps = settings.get("MAX_TIMESTEPS", cfg.MAX_TIMESTEPS)
    ids = list(run.cluster.get("actor_ids", [])) if run.cluster else range(run.state.get("num_actors", 0))
    # (on one machine the actors' files of the last run are still there until they have booted their servers)
    since = at - run.state.get("elapsed_total", 0)
    run.actors = {i: load_json(f"actor_{i}_state.json") or {} if written(f"actor_{i}_state.json") >= since else {} for i in ids}
    if run.cluster:
        # Actors come and go, the run's length is RUN_TOTAL_EPISODES across all of them
        run.total = int(run.cluster.get("budget", 0))
        run.done = float(run.cluster.get("episodes_done", 0))  # restarts count for less than one
        units = run.done + sum(min(a.get("step", 0) / steps, 1.0) for a in run.actors.values())
    else:
        each, units = settings.get("NUM_EPISODES", cfg.NUM_EPISODES), 0.0
        run.total = each * len(run.actors)
        for a in run.actors.values():
            played = min(a.get("episodes_completed", 0), each)
            run.done += played
            units += played + (min(a.get("step", 0) / steps, 1.0) if played < each else 0.0)
    if phase == "over":  # what the actors were in the middle of doesn't count anymore
        units = run.done
    run.fraction = min(1.0, units / run.total) if run.total else 0.0
    return run


def episode_length(actor_state, settings, cfg):
    """Steps of the episode this actor is playing: a restart from a saved game state is shorter (restarts.py)."""
    full = settings.get("MAX_TIMESTEPS", cfg.MAX_TIMESTEPS)
    return min(full, settings.get("RESTART_STEPS", full)) if actor_state.get("start") else full


# ---------------------------------------------------------------- above the tabs
def numbers(*items):
    """A row of (name, value, explanation or None). In a narrow window it goes on in the next line instead of cutting them off."""
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        for name, value, meaning in items:
            st.metric(name, value, help=meaning, width=140)


def render_progress(run):
    state = run.state
    if run.phase == "none":
        st.caption("No run yet. Check the Startup Parameters and press Start Train.")
        return
    if run.phase == "starting":
        st.info("Starting: the learner is loading. The numbers come up here in a moment.", icon=":material/hourglass_top:")
        return
    played = f"{run.done:,.0f}" + (f" of {run.total:,} episodes" if run.total else " episodes")
    steps = state.get("steps_ingested", 0)
    if run.phase == "over":
        when = in_browser_time(datetime.datetime.fromtimestamp(run.at, datetime.timezone.utc))
        st.caption(f"No run is going. The last one ended {when:%a %d %b, %H:%M} after {played} and {short(steps)} steps "
                   f"({duration(state.get('elapsed_total', 0))}).")
        return

    elapsed = state.get("elapsed_total", 0) + max(0.0, time.time() - run.at)  # since then it counts too
    with st.container(border=True, key="progress"):
        if run.total:
            st.progress(run.fraction, text=f"**{played}** ({run.fraction:.0%})")
        first = [("Episodes", played.split()[0], "RUN_TOTAL_EPISODES is 0: it runs until you press Stop.")]
        if run.fraction >= 1.0:
            first = [("Time left", "done", None)]
        elif run.total:
            before = min(run.fraction, episodes_before() / run.total)
            first = [("Time left", "...", "Needs about 1% of the run before it can tell.")]
            if run.fraction - before > 0.01 and elapsed > 0:
                remaining, finish_at = finish_estimate(elapsed, run.fraction, before)
                first = [("Time left", duration(remaining), None),
                         ("Done at", in_browser_time(finish_at).strftime("%a %H:%M"), "In your own time zone.")]
        numbers(*first, ("Running for", duration(elapsed), None), ("Training steps", short(steps), None),
                ("Steps per second", f"{state.get('ingestion_rate', 0):,.0f}", "All actors together."),
                ("Actors playing", len(run.actors), None))
        if time.time() - run.at > 60:
            st.caption(f"The learner's last sign of life was {duration(time.time() - run.at)} ago. It's silent while it saves.")


# ---------------------------------------------------------------- the Live details tab
def pace(state):
    """Who is waiting for whom, in one sentence."""
    ratio, cap = state.get("utd_ratio", 0), state.get("replay_ratio_cap", 0) or 0
    waiting, queue = state.get("learner_waiting_share", 0) or 0, state.get("queue_size", 0)
    if cap and waiting > 0.05:  # expected with the cap: the actors set the pace and the updates follow them
        return f":green[**The actors set the pace.**] The learner is at its limit of {cap:g} trained steps per new one and " \
               f"waits {waiting:.0%} of the time. More actors would make the run faster."
    if isinstance(queue, (int, float)) and queue > 100:  # (macOS can't count its queue)
        return f":red[**The learner can't keep up:**] {queue:,} packages from the actors are waiting. More actors won't help."
    if ratio > 8:
        return f":orange[**The learner is short of new games**] and trains on every step {ratio:g} times. More actors would help."
    return ":green[**Learner and actors keep up with each other.**]"


def _starts_from(rung):
    return RUNGS.get(rung) or BEFORE.get(rung) or rung or "nothing"


def restart_table(rungs):
    """The reverse curriculum right now (restarts.RestartPool.status): where training episodes start, and why."""
    st.subheader("Where the games start", anchor=False,
                 help="Practice games start from states he reached himself, or from up to so many steps before that "
                      "(restarts.py). Got further: how many of the last 60 from there reached a later point. The less often "
                      "that happens, the more it's practised.")
    if len(rungs) < 2:
        st.caption("Always from nothing so far. The first saved state comes with the first episode that finishes stage 1.")
        return
    st.dataframe(pd.DataFrame([{"Starts from": _starts_from(r["rung"]), "Saves": r["saves"], "Episodes": r["tries"],
                                "Got further": r["further"], "Share of the steps": r["share"]} for r in rungs]),
                 hide_index=True, width="stretch", height=38 + 35 * len(rungs), placeholder="", column_config={
                     "Starts from": st.column_config.TextColumn(width=290), "Saves": st.column_config.NumberColumn(width=55),
                     "Episodes": st.column_config.NumberColumn(width=70),
                     "Got further": st.column_config.NumberColumn(format="percent", width=85),
                     "Share of the steps": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")})


def worker_table(workers):
    st.subheader("Workers", anchor=False, help="Start more any time (kubeflow/worker.sh), they join the run by themselves.")
    if not workers:
        st.info("No worker has joined yet. In a CPU notebook run `bash kubeflow/worker.sh start <address>` "
                "(see kubeflow/README.md).")
        return
    st.dataframe(pd.DataFrame([{"Host": w["host"], "Connected": w["alive"], "Playing": f"{w['running']} of {w['actors']}",
                                "Last heard": f"{duration(w['last_seen_s'])} ago"} for w in workers]),
                 hide_index=True, width="stretch", height=38 + 35 * min(len(workers), 13),
                 column_config={"Host": st.column_config.TextColumn(width="medium")})


def actor_table(actors, settings, cfg):
    now, rows = time.time(), []
    for i, a in actors.items():
        at = written(f"actor_{i}_state.json")
        rows.append({"Actor": i, "Map": (a.get("current_map") or "").removesuffix(".zip"),
                     "Starts from": _starts_from(a.get("start")) if a else None, "Episode": a.get("episode"),
                     "Step": max(0.0, min(a.get("step", 0) / episode_length(a, settings, cfg), 1.0)) if a else None,
                     "Reward so far": a.get("episode_reward"), "Epsilon": a.get("epsilon"), "Steps/s": a.get("steps_per_sec"),
                     "Last heard (s ago)": now - at if at else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(420, 38 + 35 * len(rows)), column_config={
        "Step": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
        "Reward so far": st.column_config.NumberColumn(format="%.1f"),
        "Epsilon": st.column_config.NumberColumn(format="%.3f"),
        "Steps/s": st.column_config.NumberColumn(format="%.1f"),
        "Last heard (s ago)": st.column_config.NumberColumn(format="%.0f")})


def render_details(cfg, run):
    state = run.state
    if run.phase != "running":
        st.caption("Nothing to see here while no run is going." if run.phase != "starting" else "The run is just starting.")
        return
    settings = state.get("hyperparameters") or {}

    st.subheader("Learner", anchor=False)
    st.markdown(pace(state))
    size, sequence = settings.get("BUFFER_SIZE", 0), settings.get("SEQ_LEN", 1)
    filled = state.get("buffer_size", 0) * sequence
    numbers(("Updates", short(state.get("updates_done", 0)), None),
            ("Updates per second", f"{state.get('updates_per_sec', 0):g}", None),
            ("Trained per step", f"{state.get('utd_ratio', 0):g}x", "How often every new step is trained on. MAX_REPLAY_RATIO is "
                                                                    "the limit."),
            ("Replay memory", f"{filled / size:.0%}" if size else short(filled),
             f"{short(filled)} of {short(size)} steps." if size else None),
            ("Loss", f"{state.get('current_loss', 0):.4f}", None))

    tables = [(restart_table, state.get("restarts")), (worker_table, run.cluster and run.cluster.get("workers", []))]
    tables = [(draw, rows) for draw, rows in tables if rows is not None]
    if tables:
        st.space("small")
        for column, (draw, rows) in zip(st.columns([3, 2] if len(tables) == 2 else 1, gap="medium"), tables):
            with column:
                draw(rows)

    st.space("small")
    st.subheader("Active hyperparameters", anchor=False)
    render_active(settings)

    st.space("small")
    st.subheader("Actors", anchor=False)
    with st.expander("What every actor is doing", expanded=len(run.actors) <= 12):
        if run.actors:
            actor_table(run.actors, settings, cfg)
        else:
            st.caption("Nobody is playing yet.")
