"""
(This whole file was written by Claude, not by me!)

The Startup Parameters tab: the settings of the next run, sorted by what they do.

CARDS and RARELY are the whole screen as a table: a card per topic, and in it the fields of RunConfig.Config with their limits
and an explanation. A new field goes in there, or into NOT_SHOWN with the reason. tools/test_dashboard.py notices if one is
forgotten.

Nothing counts before it's saved: the bar on top says what isn't yet, and Start Train asks (StreamlitUpdate.py).
"""
import os
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Optional

import pandas as pd
import streamlit as st

from RunConfig import Config

KEY = "set_"  # + the field's name = its widget's key in the session state


# ---------------------------------------------------------------- what's on the screen
@dataclass(frozen=True)
class S:
    """One setting: a field of Config. The type of its default decides the widget (switch, number, text, or a list)."""
    name: str
    help: str = ""
    low: Any = None
    high: Any = None
    step: Any = None
    format: Optional[str] = None
    options: Optional[dict] = None  # {value: text}: a list to pick from
    when: Optional[Callable] = None  # shown only if this is true, it gets a function name -> value on the screen
    secret: bool = False

    @property
    def kind(self):
        return type(DEFAULTS[self.name])

    def fit(self, value):
        """The value as the widget can show it: right type, inside the limits, one of the options."""
        value = self.kind(value)
        if self.options:
            return value if value in self.options else next(iter(self.options))
        if self.kind in (int, float):
            value = value if self.low is None else max(value, self.kind(self.low))
            value = value if self.high is None else min(value, self.kind(self.high))
        return value


@dataclass(frozen=True)
class Card:
    title: str
    text: str
    settings: list = field(default_factory=list)  # S, or a tuple of S that stand side by side


DEFAULTS = {f.name: f.default for f in fields(Config)}


def cluster(value):
    return value("CLUSTER_MODE")


def one_machine(value):
    return not value("CLUSTER_MODE")


# Left the run itself, in the middle the network and how it learns, right how he plays
COLUMNS = [[
    Card("Run", "How long it is and who plays.", [
        S("CLUSTER_MODE", "On: this is only the learner, the actors come from worker notebooks (kubeflow/worker.sh). "
                          "Off: the learner and all actors run on this machine."),
        S("RUN_TOTAL_EPISODES", "Training episodes of the whole run, whichever worker plays them. A restart is shorter and "
                                "counts for less than one. 0 = until Stop.", low=0, step=100, when=cluster),
        (S("NUM_ACTORS", "How many Factorio servers play at the same time on this machine.", low=1, high=1024, step=1,
           when=one_machine),
         S("NUM_EPISODES", "Training episodes of every actor.", low=1, step=1, when=one_machine)),
        (S("MAX_TIMESTEPS", "Steps of an episode.", low=10, step=100),
         S("TICKS_PER_STEP", "Game ticks per step, 60 ticks are a second. 0 = the game runs freely, then a step takes as long "
                             "as the computer needs.", low=0, step=10)),
    ]),
    Card("Stages and rewards", "What he works towards and what pays.", [
        S("STAGE_FEATURES", "He sees the stage he's in, how far he is and which item is missing next (stages.py). Off = "
                            "ablation, that part of his view stays empty."),
        S("STAGE_REWARDS", "Progress inside a stage pays on every new record, finishing a stage pays a bonus. Off = ablation, "
                           "the stages are still recorded."),
        S("STAGE4", "The fourth stage: ten green circuits from an assembler that gets its copper cable from another assembler "
                    "through an inserter. Off = stage 3 is the last one."),
        S("INSERTER_RUNG", "His first inserter that moves something pays once per game, like the first drill, furnace and "
                           "assembler do. With restarts he can also practise from an assembler that an inserter feeds. Off = "
                           "as before 25 Dec 2026."),
        S("CONNECT_PAY", "Points for the right spot, once per game: an inserter between a furnace and an assembler that has "
                         "power and needs its plates, whether it has moved any yet or not. 0 = off, as before 27 Dec 2026.",
          low=0.0, step=1.0, format="%.1f"),
        S("FACTORY_PAY", "Plates pay less the more of their kind he has made (half after 300, a sixth after 1500), what "
                         "assemblers make pays more. Off = as before 25 Dec 2026."),
        S("KIT_SCHEDULE", "What he starts with, over the run's progress: `<progress>:<kit>=<weight>,...;...` with the kits "
                          "empty, stone, materials, vanilla and full. `0:empty=1` = always nothing (the default since the "
                          "stages), `0:full=1` = always the full kit. See curriculum.py."),
    ]),
    Card("Restarts", "Practice games from saved states he reached himself.", [
        S("RESTART_SHARE", "How much of the training steps may be practice games, at most. Early in a run it's far less. "
                           "0 = off, every episode starts from nothing.", low=0.0, high=1.0, step=0.1, format="%.2f"),
        S("RESTART_STEPS", "Steps of a practice game. It counts as RESTART_STEPS / MAX_TIMESTEPS of an episode.", low=1,
          step=100, when=lambda value: value("RESTART_SHARE") > 0),
        S("RUN_UP", "From stage 2 on the running game is remembered every this many steps. When he gets somewhere new, the game "
                    "from up to 1, 2, 4 and 8 times as many steps before goes in as well, so he can practise how he got there: "
                    "from close first, from further back once he makes it. 0 = off, the default again since 27 Dec 2026: the "
                    "run with it wasn't better.",
          low=0, step=10, when=lambda value: value("RESTART_SHARE") > 0),
    ]),
    Card("Saving", "So a crash doesn't cost the run.", [
        S("AUTOSAVE_INTERVAL_SEC", "Seconds between autosaves. There's one more at every Stop.", low=60.0, step=300.0,
          format="%.0f"),
        S("NUM_AUTOSAVES", "How many small checkpoints are kept (autosave_u*.pth).", low=1, step=1),
        S("NUM_WEIGHTAUTOSAVE", "How many weights files are kept (jimbo_dqn_weights_u*.pth).", low=1, step=1),
    ]),
], [
    Card("What he sees and can do", "The network and its actions.", [
        S("CELL_VIEW", "How far he looks around a tile when he picks one to build on. 9 x 9 is just enough for assembler, "
                       "inserter, assembler. 5 x 5 = as before 25 Dec 2026, there the spot for an assembler was out of sight. "
                       "Weights remember their own view.", options={9: "9 x 9 tiles", 7: "7 x 7 tiles", 5: "5 x 5 tiles"}),
        S("RELATIONS", "Which relations between his machines are in the graph he sees (RQ1): squares = who is near whom, "
                       "connections = who is connected to whom. Rewards and metrics don't change. In every variant he still "
                       "sees the tiles around the one he picks. Weights remember theirs.",
          options={"both": "both (as always)", "squares": "only the squares", "connections": "only the connections",
                   "none": "none"}),
        S("WALK_TO_PLACES", "He can walk to the nearest X by name (an ore, his furnace, his drill) in one decision. Off = only "
                            "to tiles in view, as before 23 Dec 2026."),
        S("CONNECT_ACTION", "A tenth action from stage 3 on: he picks an inserter, an assembler or a power pole, one of his "
                            "machines and a side of it, and it gets built where it connects. He can still build anywhere. "
                            "Weights remember it. Off = as always until 30 Dec 2026."),
        S("SUPPLY", "Coal and ore without his hands, from stage 3 on: a drill on the coal can fill a wooden chest, electric drills "
                    "that feed a furnace count and pay, and he can walk to the nearest tree. CONNECT can place an electric drill and "
                    "a chest too. Weights remember it. Off = as always until now."),
        (S("HIDDEN_DIM", "Size of the network that reads the factory.", low=16, step=16),
         S("LSTM_HIDDEN_DIM", "Size of his memory.", low=16, step=16)),
    ]),
    Card("Learning", "What the learner does with the games.", [
        S("GAMMA", "How much later rewards count now. He looks about 1 / (1 - GAMMA) steps ahead: 0.995 = 200 steps, 0.998 = "
                   "500 steps.", low=0.0, high=1.0, step=0.001, format="%.4f"),
        S("VALUE_RESCALE", "The network learns a squeezed version of the values, so looking further ahead (GAMMA 0.998) doesn't "
                           "blow up the errors it has to correct. Off = as until 24 Dec 2026."),
        S("LR", "Learning rate.", low=1e-7, high=1.0, step=1e-5, format="%.6f"),
        (S("BATCH_SIZE", "Trained steps per update, that's BATCH_SIZE / SEQ_LEN sequences.", low=1, step=8),
         S("N_STEP", "How many real rewards are added up before the network's own estimate takes over.", low=1, step=1)),
        (S("SEQ_LEN", "Trained steps per sequence.", low=1, step=5),
         S("BURN_IN", "Steps before them that only warm up his memory.", low=0, step=5)),
        S("TARGET_UPDATE", "Updates between two copies to the target network. The actors get the new weights then too.", low=1,
          step=10),
        S("MAX_REPLAY_RATIO", "Most trained steps per new step. The learner waits for the actors beyond it. 0 = no limit.",
          low=0.0, step=1.0, format="%.1f"),
    ]),
    Card("Replay memory", "The games the learner trains on.", [
        S("BUFFER_SIZE", "How many steps it holds. With 1,500,000 the whole learner notebook used 15 to 25 GB of memory.", low=100, step=1000),
        (S("PRIORITY_ALPHA", "How much more often the surprising sequences are trained on. 0 = all the same.", low=0.0, high=1.0,
           step=0.1, format="%.2f"),
         S("PRIORITY_BETA", "How much that is corrected for, so they don't pull the network too far.", low=0.0, high=1.0,
           step=0.1, format="%.2f")),
        S("PRIORITY_PER_KIT", "Sequences only compete with others of the same starting kit. Off = one pool, where the full kit "
                              "wins because it pays more."),
        S("RARE_SHARE", "Rare moments get a small memory of their own, and at most this much of every batch comes from it: the "
                        "steps around every new rung from an assembler with power on, and around the first inserter in the "
                        "right spot. The big memory has forgotten them after ~25 minutes. 0 = off, as before 27 Dec 2026.",
          low=0.0, high=0.5, step=0.05, format="%.2f"),
    ]),
], [
    Card("Exploration", "How often an actor does something random.", [
        (S("EPSILON_START", "Share of random actions at the start (1 = all of them).", low=0.0, high=1.0, step=0.05,
           format="%.3f"),
         S("EPSILON_DECAY", "Steps an actor takes to get from there down to its own floor.", low=1, step=1000)),
        S("PER_ACTOR_EPSILON", "Every actor keeps its own share of random actions, so some always explore and others mostly "
                               "play what they know (Ape-X). Off = all go down to EPSILON_END."),
        (S("EPSILON_BASE", "The highest floor, the one of the first actor. Actor i gets BASE ** (1 + ALPHA * i / (N - 1)).",
           low=0.0, high=1.0, step=0.05, format="%.3f", when=lambda value: value("PER_ACTOR_EPSILON")),
         S("EPSILON_ALPHA", "How far the floors are apart: the higher, the less the last actors explore.", low=0.0, step=0.5,
           format="%.2f", when=lambda value: value("PER_ACTOR_EPSILON"))),
        S("EPSILON_END", "Share of random actions after the decay, the same for all actors.", low=0.0, high=1.0, step=0.01,
          format="%.3f", when=lambda value: not value("PER_ACTOR_EPSILON")),
        S("EXPLORE_WALK_TO", "How many of the random walks go to a place by name, the rest to a random tile in view.", low=0.0,
          high=1.0, step=0.05, format="%.2f", when=lambda value: value("WALK_TO_PLACES")),
    ]),
    Card("Evaluation", "Games without exploring, on maps he never trains on.", [
        S("EVAL_SWEEP_EVERY", "Every so many training episodes of the run, every actor plays one of these games. 0 = off.",
          low=0, step=50, when=cluster),
        S("EVAL_ACTORS", "Actors that play nothing else.", low=0, step=1, when=cluster),
        S("EVAL_EVERY_EPISODES", "Actor 0 plays one of these games every so many of its episodes. 0 = off.", low=0, step=1,
          when=lambda value: not value("CLUSTER_MODE") or value("EVAL_ACTORS") == 0),
        S("EVAL_HOLDOUT_MAPS", "Maps that are kept out of the training for this.", low=0, step=1),
        S("EVAL_EPSILON", "Random actions in these games, so he can't wait forever in one spot. 0 = none.", low=0.0, high=1.0,
          step=0.01, format="%.3f"),
        S("AVERAGE_WEIGHTS", "The averaged network: a running mean over about the last this-much of the training (0.10 = the "
                             "last tenth). It doesn't change the training. It's what gets saved as jimbo_dqn_weights.pth. "
                             "0 = off.", low=0.0, high=1.0, step=0.05, format="%.2f"),
        S("EVAL_AVERAGED_SHARE", "Share of these games that the averaged network plays.", low=0.0, high=1.0, step=0.01,
          format="%.2f", when=lambda value: value("AVERAGE_WEIGHTS") > 0),
        S("EVAL_FIXED_SHARE", "Of the others: the share that one saved network plays from start to end (in a sweep the one in "
                              "sweep_weights/). The rest follows the learner's newest weights, as all did before 21 Dec 2026.",
          low=0.0, high=1.0, step=0.25, format="%.2f"),
    ]),
]]
RARELY = [
    Card("Files", "", [
        S("SAVES_POOL", "The folder with the maps, one is picked per episode."),
        S("AUTOSAVE_PATH", "The newest checkpoint, with the replay memory."),
        S("WEIGHTS_PATH", "The weights to play with."),
        S("STATE_FILE", "The learner's live numbers for this dashboard."),
    ]),
    Card("Factorio servers", "", [
        S("RCON_HOST", "Where the servers of the actors are."),
        (S("RCON_PORT", "The first actor's port for commands, actor i uses RCON_PORT + i.", step=1),
         S("GAME_PORT", "The first actor's port for the game itself (UDP), actor i uses GAME_PORT + i.", step=1)),
        S("RCON_PASSWORD", "The password for the commands.", secret=True),
    ]),
    Card("Technical", "", [
        (S("CHUNK_SIZE", "Steps an actor collects before it sends them to the learner.", low=1, step=1),
         S("SYNC_INTERVAL", "Steps after which an actor asks for newer weights.", low=1, step=1)),
        S("UPDATE_INTERVAL_SEC", "Seconds between two updates of the live numbers.", low=1.0, step=0.5, format="%.1f"),
        S("LEARNER_PORT", "The port the workers connect to.", low=1024, high=65535, step=1, when=cluster),
        S("VERBOSE", "Prints every single action and the game's answer. That's a lot."),
    ]),
]
# Fields that aren't on the screen. They keep their value from RunConfig.py, user_config.json or FGNN_<FIELD>
NOT_SHOWN = {
    "Random_Seed": "does nothing yet: nothing is seeded",
    "RESTART_KEEP": "fine as it is", "PRIORITY_ETA": "fine as it is", "EXPLORE_DECONSTRUCT_WEIGHT": "fine as it is",
    "EMPTY_CACHE_EVERY": "fine as it is", "LEARNER_LOG_SEC": "fine as it is", "EXPERIMENT_NAME": "a name, not a setting",
    **dict.fromkeys(("SERVER_BACKEND", "FACTORIO_BINARY", "FACTORIO_BIND_ADDRESS", "LEARNER_ADDRESS", "CLUSTER_KEY_FILE",
                     "WORKER_ACTORS", "CPU_PER_ACTOR", "MEM_PER_ACTOR_GIB"), "set by the start scripts in kubeflow/"),
}


def _flat(cards):
    return [s for card in cards for item in card.settings for s in (item if isinstance(item, tuple) else (item,))]


CARDS = [card for column in COLUMNS for card in column] + RARELY
SETTINGS = {s.name: s for s in _flat(CARDS)}


# ---------------------------------------------------------------- what's on the screen and what's saved
def locked(name):
    """FGNN_<FIELD> is set: it wins over user_config.json, so changing the field here would do nothing."""
    return Config.ENV_PREFIX + name in os.environ


def _draft():
    """
    {field: value} of what's on the screen. Streamlit forgets a widget as soon as it isn't drawn once (a setting that only
    counts for a cluster, or the whole tab when a button in the sidebar restarts the page), this doesn't.
    """
    draft, seen = st.session_state.setdefault("settings_draft", {}), st.session_state.get("settings_seen", {})
    for name in SETTINGS:
        if KEY + name in st.session_state:
            value = st.session_state[KEY + name]
            draft[name] = seen[name] if value is None else value  # (None: a number that was emptied, back to the saved one)
    return draft


def on_screen(name):
    s, value = SETTINGS[name], _draft()[name]
    return s.fit(value.strip() if name == "KIT_SCHEDULE" and value else value)


def _sync(cfg):
    """
    Fills the widgets. A field nobody touched follows the file (another tab may have saved something), a changed one keeps its
    value until Save or Discard.
    """
    draft, seen = _draft(), st.session_state.setdefault("settings_seen", {})
    for name, s in SETTINGS.items():
        saved = s.fit(getattr(cfg, name))
        if name not in draft or draft[name] == seen.get(name):
            draft[name] = saved
        st.session_state[KEY + name] = draft[name]
        seen[name] = saved


def unsaved(cfg=None):
    """
    {field: (saved, on the screen)} of everything that was changed here and not saved. (Not of what another window has saved
    since this one was drawn, and also of a saved value outside the limits: the screen can only show the nearest one.)
    """
    cfg, draft, seen = cfg or Config(), _draft(), st.session_state.get("settings_seen", {})
    out = {}
    for name in SETTINGS:
        saved = getattr(cfg, name)
        if name in draft and not locked(name) and on_screen(name) != saved and (
                draft[name] != seen.get(name) or SETTINGS[name].fit(saved) != saved):
            out[name] = (saved, on_screen(name))
    return out


def save():
    """What was changed on the screen goes into user_config.json. Returns what's wrong if it can't, else None."""
    cfg = Config()
    for name, (_, value) in unsaved(cfg).items():
        setattr(cfg, name, value)
    from curriculum import parse_schedule  # (here and not on top: it needs the game's side, looking at charts doesn't)
    try:  # a typo here would crash every actor at its first episode
        parse_schedule(cfg.KIT_SCHEDULE)
    except ValueError as e:
        return f"Not saved: KIT_SCHEDULE is invalid ({e})."
    cfg.save()
    if unsaved():
        return "Not saved: user_config.json couldn't be written."
    return None


def discard():
    cfg = Config()
    for name, s in SETTINGS.items():
        st.session_state[KEY + name] = s.fit(getattr(cfg, name))


def say(value):
    """A value as short text: on/off instead of True/False, no 0.30000000000000004."""
    if isinstance(value, bool):
        return "on" if value else "off"
    return f"{value:g}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else str(value)


# ---------------------------------------------------------------- drawing it
def _widget(s):
    fixed = locked(s.name)
    common = {"key": KEY + s.name, "disabled": fixed,
              "help": s.help + (f" **Fixed by {Config.ENV_PREFIX}{s.name} here.**" if fixed else "")}
    if s.options:
        st.selectbox(s.name, list(s.options), format_func=s.options.get, **common)
    elif s.kind is bool:
        st.toggle(s.name, **common)
    elif s.kind in (int, float):
        limits = {k: None if v is None else s.kind(v) for k, v in (("min_value", s.low), ("max_value", s.high),
                                                                   ("step", s.step))}
        st.number_input(s.name, value=None, format=s.format, **limits, **common)  # (None: what it is when it's emptied)
    else:
        st.text_input(s.name, type="password" if s.secret else "default", **common)


def _card(card):
    with st.container(border=True):
        st.subheader(card.title, anchor=False)
        if card.text:
            st.caption(card.text)
        for item in card.settings:
            row = [s for s in (item if isinstance(item, tuple) else (item,)) if s.when is None or s.when(on_screen)]
            if len(row) == 1:
                _widget(row[0])
            elif row:
                for column, s in zip(st.columns(len(row)), row):
                    with column:
                        _widget(s)


def _save_clicked():
    st.session_state["settings_problem"] = save()
    st.session_state["settings_saved"] = st.session_state["settings_problem"] is None


def _discard_clicked():
    st.session_state["settings_problem"] = None
    discard()


@st.fragment
def render_settings():
    """The whole tab. A fragment: changing a number only redraws this and not the charts."""
    cfg = Config()
    _sync(cfg)
    changed = unsaved(cfg)
    if st.session_state.get("ask_unsaved") and not changed:
        st.session_state["ask_unsaved"] = False
        st.rerun()  # the question next to Start Train is settled
    with st.container(border=True, key="savebar", horizontal=True, vertical_alignment="center"):
        with st.container():
            if changed:
                what = ", ".join(f"{name} {'(new)' if SETTINGS[name].secret else f'{say(old)} → {say(new)}'}"
                                 for name, (old, new) in list(changed.items())[:6])
                more = f" and {len(changed) - 6} more" if len(changed) > 6 else ""
                st.markdown(f":orange[**Not saved yet:**] {what}{more}")
            else:
                st.markdown("Everything is saved. The next run starts with these settings.")
        st.button("Discard", on_click=_discard_clicked, disabled=not changed)
        st.button("Save", type="primary", on_click=_save_clicked, icon=":material/save:")
    if st.session_state.get("settings_problem"):
        st.error(st.session_state["settings_problem"])
    if st.session_state.pop("settings_saved", False):
        st.toast("Saved. The next run starts with these settings.", icon=":material/check:")
    for column, cards in zip(st.columns(len(COLUMNS)), COLUMNS):
        with column:
            for card in cards:
                _card(card)
    with st.expander("Rarely changed: files, servers, technical"):
        for column, card in zip(st.columns(len(RARELY)), RARELY):
            with column:
                _card(card)


def render_active(active):
    """
    The settings the current run really uses (from the learner's state file) next to what's saved now: did everything stick?
    """
    cfg = Config()
    rows = [{"Setting": name, "This run": say(active[name]), "Topic": card.title,
             "Saved now": "same" if active[name] == getattr(cfg, name) else say(getattr(cfg, name))}
            for card in CARDS for name in (s.name for s in _flat([card])) if name in active]
    different = [r for r in rows if r["Saved now"] != "same"]
    if not rows:
        return
    if different:
        st.markdown(f":orange[**{len(different)} setting{'s are' if len(different) > 1 else ' is'} different**] in this run "
                    "than what's saved now: " + ", ".join(f"{r['Setting']} {r['This run']} (saved: {r['Saved now']})"
                                                          for r in different[:8]) + ("..." if len(different) > 8 else ""))
    else:
        st.markdown(":green[**This run uses exactly what's saved**] in Startup Parameters.")
    with st.expander("All settings of this run"):
        st.dataframe(pd.DataFrame(different + [r for r in rows if r not in different]), hide_index=True, width="stretch",
                     height=420, column_order=["Setting", "This run", "Saved now", "Topic"])
