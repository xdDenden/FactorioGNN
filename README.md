# FactorioHGNN

**FactorioHGNN** teaches an agent (we call it *Jimbo* :3) to build factories in *Factorio* with a
**Hypergraph Neural Network** trained by distributed deep Q-learning. Instead of reasoning in tokens like an LLM,
the agent sees the factory as what it is: a graph of machines, belts, inserters and power poles, where one
connection can link several machines at once (a hyperedge).

> [!WARNING]
> **This is a research project, not a product. In general, please don't install it.**
> It is pre-alpha, changes all the time, and assumes a fair amount of machine setup (Docker or a Kubernetes
> cluster, a GPU, lots of RAM). The scope is deliberately small: vanilla Factorio 2.0.72, no mods besides our own
> bridge, and the current goal stops at red circuits (electronic circuits). The setup sections below exist so the authors
> and reviewers can reproduce runs, not as an invitation to run it at home. If you do anyway: have fun, and
> expect sharp edges ^^

## Contents

- [Research context](#research-context)
- [How the system works](#how-the-system-works)
- [Repository layout](#repository-layout)
- [Security](#security)
- [Setting up locally (Mac, Windows, Linux)](#setting-up-locally-mac-windows-linux)
- [Setting up on Kubeflow](#setting-up-on-kubeflow)
- [Configuration reference](#configuration-reference)
- [License](#license)

---

## Research context

This repository is the implementation for my bachelors thesis or possible paper !!!

It will be measured against the **Factorio Learning Environment (FLE)** by Jack Hopkins et al., a benchmark that shows
how frontier LLMs struggle with the spatial reasoning and long horizon planning Factorio needs. We do not use the
FLE gym environment itself, but our production score is built to be comparable with theirs once we get our agent to do useful things. We intend for this project to be a fun comparison to Jack Hopkins project. No malice intended

- FLE repository: [JackHopkins/factorio-learning-environment](https://github.com/JackHopkins/factorio-learning-environment)
- FLE paper: [Factorio Learning Environment (arXiv)](https://arxiv.org/abs/2503.09617)

---

## How the system works

![FactorioHGNN architecture: each actor runs a Factorio server and the HGNN in a step loop, sends replay sequences to the learner and gets new weights back; the dashboard reads the learner's files](docs/architecture.svg)


### 1. The game side

Every actor runs its **own Factorio headless server** with a small mod, `rcon_bridge/` (Lua). The mod adds RCON
commands such as `/scan_entities`, `/char_info`, `/build`, `/mine`, `/insert_into`, `/take`, `/c_recipe`, `/deconstruct`,
`/placeable` (the game's own "would this building fit here?" check) and `/advance` (run exactly N ticks).
`rcon_bridge/rcon_bridge.py` is the Python client for those commands.

The server is started either as a `factoriotools/factorio:2.0.72` **Docker container** (Mac/Windows, default) or
as a plain **child process** of the actor (`SERVER_BACKEND = "process"`, for Kubernetes pods and Linux boxes
without Docker). Both use the same files, flags and mods. Each actor gets its own folder
`factorio_data/actor_<id>/` and its own ports (RCON `RCON_PORT + id`, game `GAME_PORT + id`, by default
`27015 + id` and `34197 + id`).

Each episode loads a random map from `SAVES_POOL/` (50 prepared "AiPlayground" maps), resets the character with
an empty inventory (the starting kits in `rcon_bridge/rcon_bridge.py` are shelved, see *Stages* and *Starting kits*
below), and plays `MAX_TIMESTEPS` agent steps. Some training episodes go on from a saved game state instead (see
*Restarts*). With `TICKS_PER_STEP = 50`, every step is exactly
50 game ticks, so game time per step is the same on fast and slow machines. This can be adjusted up or down but with caution. Lower values mean each step gets learned on faster and batching is less effective but this will reduce speed significantly. Higher values will increase the gap between a tick ingame and the learner, learning on that data. The discount function we have accounts for this but we havent done research on what the perfect middleground is. We have decided on a default of 50 for now.

### 2. What the agent sees

`environment.py` (`FactorioEnv`) turns each game state into a graph:

- **Nodes**: every building, every ore patch centre (found by DBSCAN + convex hulls in `OrePatchDetector.py`)
  and the player. Each node has 233 features: position, energy, crafting state, machine contents
  and one ot type, status, mining target, recipe and rotation. The player node carries the inventory, and every node carries the task (the stage, its progress
  and the next missing item, see *Stages*).
- **Two hypergraphs**, concatenated into one incidence matrix `H`:
  - `H_grid`: spatial neighbourhoods (everything in the same 10×10 tile cell),
  - `H_func`: functional links from `Edging.py`: belts, inserters, pipes, power wires and power supply areas,
    i.e. "what actually feeds what". It is only rebuilt when the set of buildings changes.
- **Which of the two he gets to see** is a setting for my thesis (`RELATIONS`, from Dec 28 2026): `both` (default), `squares`,
  `connections` or `none`. It changes nothing but the matrix the network gets: both are still built, because rewards, restarts
  and metrics need the connections. Weights remember their variant, and `tools/play.py` builds the matching graph. Even with
  `none` he isn't blind to neighbours: he sees the 9×9 tiles around the tile he picks, and stage, progress and next item in
  every machine's features are partly computed from the connections. So a comparison shows what the graph adds on top of that
  (details: `docs/next_steps_v2.md`, *RQ1*). `python tools/test_relations.py --show` prints the four matrices of one small factory.
- **The view window** is 17×17 tiles around the player. Every positional action targets one of these 289 cells. This is to allow the agent to have a reach without encountering numeric variance issues.

### 3. The network

`FactorioHGNN.py`: two hypergraph convolutions (with a skip connection so identical neighbourhoods can still be
told apart), to attention pooling to one graph vector to an **LSTMCell** for memory across steps, into four Q-heads that
pick an action **autoregressively**:

1. **action** (9): `moveto, mine, craft, build, insert_into` (5 fuel or 10 of anything else per action),
   `take, change_recipe, wait, deconstruct` (picks one of his buildings back up, contents and all, but not one he
   placed in the last 100 steps). With `CONNECT_ACTION` there's a tenth one, `connect` (see *Connecting*)
2. **item** (53), conditioned on the action. For `moveto` it's where to go: "a cell in view", or the nearest stone, coal,
   iron ore, copper ore or machine of his by name (see *Walking to a place*)
3. **map cell** (17×17), scored per cell: every node's embedding is placed on the view cell it stands on, the
   [LSTM state, action, item] vector is added to every cell, and two 3×3 convolutions score each cell from what
   is on it and around it
4. **rotation** (4), conditioned on action, item and the chosen cell. For `connect` it's the side of the machine

`ActionMasking.py` removes everything the game would reject before the network chooses: only craftable
recipes (intermediates included: 9 plates + 5 stone can craft a burner drill, the game makes the gears itself), only items a machine accepts, only cells where the building really fits (from `/placeable`), only
rotations that fit on the chosen cell, and so on. The same masks are applied to the learning targets.

#### Walking to a place

Since Dec 23 2026 (`WALK_TO_PLACES`) `moveto` can go to **the nearest X**: one decision, and Factorio's own pathfinder brings
him there.

- **An ore field** (stone, coal, iron ore, copper ore), unless he already stands at it.
- **One of his machines**, the nearest of those that need him most: a furnace with finished plates before one with only ore
  in it, a burner drill that is out of coal or blocked before a running one. Not if one of those is in view already: what
  is in view he can feed and empty from where he stands.
- **A cell in view**, as before, for building and short moves.

*When* to go and *where to* is still learned, *how to get there* isn't any more. Why: getting somewhere used to be about ten
walks in a row, all in the same direction, each one decided anew and none of them paid. No network of any run learned
that well. The saved networks of run 20261221_163551 reached an ore they were told to go to in 21-32% of the tries (test on
47 maps), those of run 20261223_004638 in 5-18%: they walked back and forth between the ore fields. With the walks done for
it, the last network of that run finished stage 1 on 8 of 12 maps instead of 1. Paying him for every tile closer didn't
teach it in tests, an arrow to the target in the input only slowly (`docs/next_steps_v2.md`).

It's an *option* (Sutton, Precup & Singh 1999), handwritten like the planner, and it doesn't tell him anything new: every
field and machine is a node in his graph anyway. `EXPLORE_WALK_TO` (0.2) of the random walks go to a place, the rest to a
random cell in view. `WALK_TO_PLACES = False` is exactly the old behaviour, for an ablation and for weights from before
(`python tools/play.py --cells-only`). `python tools/test_walk.py` checks all of it without a game, with `--live` on a
real server (~1 min).

#### Connecting

With `CONNECT_ACTION` (off by default) he has a tenth action from stage 3 on. He picks something from his inventory, one of his
machines and a side of it, and `connecting.py` knows which tile that is:

| He picks | It goes |
|---|---|
| an inserter | between this assembler and the furnace or assembler on that side, if there's exactly one tile between them. It feeds this one |
| an assembler | next to this furnace or assembler, with one tile in between for an inserter |
| a power pole | next to this machine, if that's enough to bring it power |

It's only offered where the game would accept it. Which machines, which recipe and when is still his decision, and `build` stays as
it is: he can put everything anywhere. For the rewards a `connect` is a `build` like any other. It's handwritten, like *Walking to
a place*. Why it exists and what its first run did is in `docs/next_steps_v3.md`.

Weights remember whether they were trained with it (they have one output more), so `tools/play.py` notices by itself. Runs with it
have a few more columns: `actions_connect`, `connects_*` and `connect_steps`. `python tools/test_connect.py` checks all of it without
a game, with `--live` on a real server (~1 min).

#### Coal and ore without his hands

With `SUPPLY` (off by default) there's a way out of digging and carrying everything himself, from stage 3 on:

- **A coal mine**: a burner drill on the coal with a wooden chest behind it. 5 pieces of coal in the drill bring 33 into the chest, and
  one `take` brings them all. He can only take things out of a chest, what goes in is the drill's job.
- **Electric drills** in front of the furnaces: no coal for the drill, and twice as fast. Without the switch the environment doesn't notice when one
  feeds a furnace.
- He can walk to **the nearest tree** by name (chests and poles are made of wood), and to his chest.
- With `CONNECT_ACTION`, `connect` can place both: an electric drill so that it drops into this furnace, a chest where this coal drill drops.

Each of these pays once per game when it first works, coal out of a chest pays a bit per piece, and the plates from electric drills fade
on a count of their own (*Reward*). If coal is short, the planner points at the chest, or at what a coal mine still needs if he has
everything for it on him. Weights remember the switch.
`python tools/test_supply.py` checks all of it without a game, with `--live` on a real server (~1 min).

### 4. Training

`train_dqn.py` is an **Ape-X / R2D2-style** setup (the learner's maths is in `dqn_update.py`, the replay in
`replay.py`):

- **Actors** (CPU, one process each) play episodes with epsilon-greedy exploration. Every actor has its own
  exploration floor (Ape-X), so some keep exploring while others mostly exploit. Greedy evaluation episodes
  run on held out maps: on one machine actor 0 plays one every `EVAL_EVERY_EPISODES`; in the cluster
  `EVAL_ACTORS` actors play nothing else, and every `EVAL_SWEEP_EVERY` episodes of the run every actor plays one.
  They come in three kinds, a third each (`EVAL_AVERAGED_SHARE`, `EVAL_FIXED_SHARE`, column `eval_weights`):
  - *Saved network*: **one version of the network** for the whole episode, in a sweep the one the learner saves to
    `sweep_weights/<run id>/sweep_<n>_v<version>.pth` at that moment, so every file has its own score.
  - *Averaged network*: the same with the **averaged network** (next point), saved as `..._average.pth`.
  - *Greedy eval*: pulls the newest weights as they come, as every eval did until Dec 21 2026: ~14 versions in one
    4000-step eval, which shows the training, not a network you can save and play.
- The **averaged network** (`weight_average.py`, from Dec 24 2026) is a second copy that follows the trained one slowly, a
  mean over about the last tenth of the training (`AVERAGE_WEIGHTS`, 0 = off). A single saved network can be stuck in a
  habit: one of run 20261223_190131 finished stage 2 in 61% of its games, the newest weights at that time in 96%.
  Averaging takes such habits out. It never touches the training, a run learns exactly the same with and without it. It
  is what `jimbo_dqn_weights.pth` holds. `python tools/test_average.py` checks it without a game.
- Episodes are cut into overlapping **sequences** (burn-in + `SEQ_LEN` trained steps + `N_STEP` look-ahead) and
  sent to the learner as compact sparse tensors.
- The **learner** (GPU if there is one: CUDA or Apple MPS) samples sequences, replays the LSTM through time and
  trains with **n-step double DQN** targets. A replay ratio cap (`MAX_REPLAY_RATIO`) stops it from overfitting
  to a small buffer when it is faster than the actors.
- The learner's CPU never waits for the GPU in the middle of an update: it hands over a whole one and packs the next batch
  while the GPU works (`dqn_update.start_update`, since Dec 25 2026). Before, it stopped ~25 times per update for an answer, and
  the A100 was busy only 43% of the time. Every number stays the same, only the new priorities of an update arrive one
  batch later. `python tools/bench_learner.py` shows who sets the pace, the CPU or the GPU, and `python tools/test_learner.py`
  checks the numbers against a slow and simple version. If you change something in `dqn_update.py`: no `.item()`,
  `.tolist()` or `x[mask]` in there.
- Weights flow back to the actors every `SYNC_INTERVAL` steps.

#### Stages (from nothing to a small factory)

Since Dec 18 2026 every episode starts with an empty inventory, and the way to a factory is cut into stages (`stages.py`,
the fourth one since Dec 25):

| Stage | Goal | Finished when |
|---|---|---|
| 1 gather | resources for a few drills and furnaces, plus coal | iron for 4 drills (36 plates, as plates, gears or drills), stone for 4 drills + 4 furnaces (40, as stone, furnaces or drills) and 40 coal in the inventory |
| 2 automate | burner drill to furnace chains for iron AND copper | 10 iron plates and 10 copper plates made by automated chains |
| 3 assemble | an assembling machine with power that runs by itself | 10 items made by an assembler that has power and is fed by an inserter, not by hand (it stops after 3 if nothing takes them out, so the output has to be emptied too) |
| 4 circuits | two assemblers in a row that make green circuits | 10 circuits from an assembler that gets its copper cable from another assembler, through an inserter. The iron and copper plates may still come by hand, the ore fields are 71 tiles apart |

Two things tell the agent where it is, both hand-written domain knowledge and both switchable for an ablation:

- **In the observation** (`STAGE_FEATURES`): the stage, its progress and the **next missing item**, on every node.
  The item comes from a small planner over the recipe tree, which is known exactly: no furnace to `stone`, then
  `stone-furnace`, then `coal`, `iron-ore`, `iron-plate`, ... So what to get next is given, how to get it is
  learned (h-DQN with a scripted meta-controller).
- **In the reward** (`STAGE_REWARDS`): progress inside a stage pays on every new record (4 / 8 / 8 / 8 per stage),
  and finishing a stage pays once (4 / 8 / 8 / 12), which is the reward for reaching the next stage's starting state
  that skill chaining uses. Every part of a stage has its own record that never goes down, so using up coal or
  plates costs nothing and getting them again pays nothing. In stage 2 each metal pays in four rungs: standing at
  the ore with drill, furnace and coal, a drill that mines it, a linked furnace, the plates. Once one metal has its
  10 plates, its automation pays half until the other metal has them too (`ahead_factor`): without that, staying at
  a running iron chain paid more than ever going for copper.

**Power is handed out, not built (for now).** When stage 3 starts, the mod gives him ONE `electric-energy-interface`
(the base game's endless generator, `/power_tier` in `control.lua`) and counts assemblers and electric drills as
researched. He still has to place it and connect his machines with poles. Until then everything that only makes
sense with power or beyond the drill to furnace chain is locked in the masks (`ActionMasking.LOCKED_UNTIL_STAGE3`:
poles, assemblers, electric drills, inserters, belts). Boilers, steam engines, pumps, pipes and labs stay locked in
every stage for now (`LOCKED_FOR_NOW`), and so are stone bricks (`LOCKED_ORES`: no stone into furnaces, no drills
on stone). Stone is still mined by hand for furnaces and drills.

A later stage's goal also finishes the earlier ones (automating without the stockpile is fine). The headline
number was **`stage2_done`** (the share of greedy episodes that automate iron and copper from nothing) until run
20261223_190131 got it to 98%, now it's **`stage3_done`** and `stage4_done`.
`python tools/test_stages.py` checks all of this without a game.

#### From a fed assembler to a factory

By run 20261224_130807 he had stage 2 (99% of the games), power (9%) and an assembler that worked (5%), but an inserter
that feeds one came up in 3 of 588 practice games and never from nothing. Three changes since Dec 25 2026, each with its own switch
for an ablation (all three off = exactly as before). None of them tells him where an inserter goes:

- **The missing step** (`INSERTER_RUNG`). His first inserter that moves *anything* pays once per game, like the first
  drill, furnace and assembler always did. Before, an inserter was a thing that does nothing: he had placed 210 in 28
  recorded games and not one ever worked. "An inserter feeds the assembler" is also a rung of its own now (*Restarts*),
  so a lucky hit is a place to practise from and not the end of it.
- **Factory pay** (`FACTORY_PAY`). Plates pay less the more of their kind he has made: half after 300, a sixth after 1500.
  What assemblers make pays more. One more drill for the 3000th plate used to beat everything new, which is why he built
  fewer assemblers the better his plant got (81% of the games, then 38%). And what he puts into an assembler himself is
  counted: it never makes automated products, also not next to an inserter that has moved something once.
- **Stage 4** (`STAGE4`), the table above: the first product made of both metals, and nobody carries anything between
  the two machines. Two more rungs lead there: an assembler makes cable, an inserter hands it to the next one.

New columns: `inserters_worked`, `first_inserter_step`, `assembler_made_*`, `circuits_chained` and `chain_depth`, the
most machines in a row that hand things on by themselves (drill to furnace is 2, green circuits from there are 4). The
dashboard's *Factory* preset has them in order.

**Learning to aim** (from Dec 27 2026). After three runs with all of that, stage 3 was still stuck at 1 to 4% of the games from
nothing: there is a tile where an inserter would connect a furnace and an assembler in a quarter of the time he has power, and 1
of 317 inserters went there. The right decision hardly ever paid. Of 95 inserters that stood right 76 never got anything done,
because he had stuffed the assembler by hand (then an inserter adds nothing), the power was gone or the furnace was empty. Two
changes, each with its own switch:

- **The connection pays** (`CONNECT_PAY`, 5 points, once per game), as soon as an inserter stands between a furnace and an
  assembler that has power and needs its plates, whether it moves any yet or not. It's the link that already paid in stage 2,
  one step further up. No rule and no nudge: he can still build it anywhere and has to find the spot himself (with
  `CONNECT_ACTION` he can also just pick the machine and the side).
- **A memory for rare moments** (`RARE_SHARE`, `replay.RareMoments`). In the replay such a moment is 5 sequences of 75,000,
  and gone after ~25 minutes. So the steps around every new rung from an assembler with power on, and around the first
  connection, go into a small store of their own as well, which nothing else pushes out. Up to 20% of every batch comes from
  there, the same for every kind of moment, however common it is. It's only ever his own games.

New column: `first_connection_step`. The dashboard's *Factory* preset has the share of the games with an inserter in the right
spot, *Replay* what comes out of the memory. `python tools/test_rare.py` checks the memory without a game.

`python tools/test_factory.py` plays the whole way with a scripted player and his own legal actions, from the first power
pole to green circuits, and then again from every save on the way: without a server in a made up world (~15 s), with
`--live` on a real one (~2 min).

**The made up world** (`tools/factory_world.py`) is a small factory site that answers like the Factorio server. Everything
else in it is the real code: environment, masks, rewards, restarts, actors and learner. It starts where stage 3 does and
plays ~800 steps per second on a desktop PC, so an idea for the later stages can be compared to how it is now in minutes:

```bash
python tools/factory_world.py train before --minutes 9 --set INSERTER_RUNG=False FACTORY_PAY=False STAGE4=False
python tools/factory_world.py train now --minutes 9
python tools/factory_world.py show
```

#### Restarts (a reverse curriculum)

An episode from nothing has to do the whole chain, so the later a part comes, the less he gets to practise it: late in
run 20261221_163551 half of the episodes had iron running by itself, 4% ever stood at the copper with a kit, 1%
finished stage 2. Since Dec 23 2026 (`restarts.py`) some training episodes start further up, from game states he
reached himself:

- **Saving:** when a training episode reaches a new rung of the ladder below, the server saves the game right there
  (`/save_state`, ~0.1 s, ~370 KB). The newest `RESTART_KEEP` (3) saves per rung and map are kept in
  `restart_saves/<run id>/` on the learner, for all actors of the run.
- **... and how he got there** (`RUN_UP`, from Dec 26 2026, off again since Dec 27: run 20261226_002749 wasn't better with it): a
  save at a rung only teaches what comes after it. With `RUN_UP` 40, from stage 2
  on the running game is remembered every 40 steps (~0.06 s), and when he reaches a new rung, the game as it was up to 40, 80,
  160 and 320 steps before goes in as well (folders `before_assembler_fed/`, `before_assembler_fed_x2/`, ...). One lucky hit
  becomes many tries at the step itself. No rule and no nudge, he can still do anything from there. He starts from close first,
  and from further back once he makes it from closer every other time. How it goes from each is counted on its own.
- **Starting from a save:** such an episode is `RESTART_STEPS` (1500) steps long. What was paid before the save doesn't
  pay again, what comes after it pays as always, and the LSTM is warmed up on the last 16 to 20 observations from
  before the save. With the same actions it pays exactly the same as the original episode, step by step.
- **Which rung** follows how often he gets further from it (the last 60 episodes that started there). A rung he mostly
  fails from is practised a lot, a mastered one only now and then, so the practice moves to wherever the chain breaks.
- **`RESTART_SHARE` is the most they can get**, early in a run it's far less. The default is 0 (off) again since run
  20261223_004638 (0.5), where the start of the game got lost while the later parts were practised. Greedy evals always start from nothing, and nothing is saved on the held-out maps.

| Rung | He has just ... |
|---|---|
| 1 `stage1` | finished stage 1 |
| 2 `first_metal` | got 10 plates of one metal (nearly always iron) from an automated chain |
| 3 `second_ore` | come to the other ore with a drill, a furnace and coal |
| 4 `second_linked` | got a drill there that feeds a working furnace |
| 5 `stage2` | finished stage 2, the energy interface is in his inventory |
| 6 `powered` | connected an assembler to power |
| 7 `assembler_ran` | got an assembler to make something |
| 8 `assembler_fed` | got an inserter to feed it (`INSERTER_RUNG`) |
| 9 `stage3` | finished stage 3 |
| 10 `cables_made` | got an assembler to make copper cable (9 to 11 with `STAGE4`) |
| 11 `cables_fed` | got an inserter to hand it to the next assembler, which makes circuits |

A restart counts as `RESTART_STEPS / MAX_TIMESTEPS` (0.3) of an episode in `RUN_TOTAL_EPISODES`, so a run has the same
number of steps with and without them. In the metrics, restarts have `start_save` set (`before_...` for one from shortly
before a rung) and the rung they began at in `start_rung`; the dashboard draws them as curves of their own (off at first, the
*Restarts* and *Run-ups* presets switch them on), so the normal training curves are still episodes from nothing and compare to
runs without restarts. In the replay each
starting rung is a priority group of its own, like the kits were. `RESTART_SHARE = 0` switches all of it off.

`python tools/test_restarts.py` checks this without a game, `python tools/test_restarts.py --live` on a real server
(~1 min): it saves the game halfway, loads it on a fresh server, and the same actions have to pay exactly the same.

#### Starting kits (shelved)

The kits below were the first attempt at the same problem (Dec 16-17 2026) and still work: set `KIT_SCHEDULE` back
to a mix and the evals follow it. The default is now `"0:empty=1"`.

Run 20261215_212044 (tagged) learned burner drill → furnace automation, but with a starter kit of 50 drills,
50 furnaces and 500 coal. To get there from an empty inventory, every training episode started with one of five
kits, each one step further back down the chain:

| Kit | Inventory | What is left to do |
|---|---|---|
| `full` | 50 drills, 50 furnaces, 500 coal, 100 plates, 250 wood, 250 belts, 100 burner inserters | place, fuel, connect |
| `vanilla` | 1 drill, 1 furnace, 8 plates, 1 wood (what a new Factorio game gives you) | find fuel, place, connect |
| `materials` | 20 stone, 20 iron plates | craft drill + furnace, then as above |
| `stone` | 20 stone | craft a furnace, mine ore, smelt the plates for a drill |
| `empty` | nothing | mine stone, coal and ore by hand first |

`KIT_SCHEDULE` (`curriculum.py`) sets the mix over the run's progress: the kit default was 40/30/15/10/5 % (full → empty)
at the start, sliding to an even split at half the run. The mix depends only on progress, never on how the agent
is doing, so every representation variant gets the same schedule. Greedy evals play every kit of the schedule in
turn (actor i plays kit `(i + sweep) % kits`), so each sweep measures the whole staircase. The headline number was
the **empty kit**: greedy episodes with automation, automated products, and the step of the first one.
`learner.csv` logs each kit's share of the buffer and of the trained-on sequences.
`RUN_TOTAL_EPISODES = 0` (run until Stop) has no progress, so the schedule stays at its first mix.

### 5. Reward

The reward is defined in one place, the `REWARD` table at the top of `environment.py`, with the reasoning for
every number next to it. The guiding rule: **pay for what the factory does, not for what it looks like.** Every
term is tied to something the game itself reports (a machine *working*, a product *finished*, an item obtained):
working machines per step, new records of *working* connections (log scale), first time bonuses per machine type
and recipe, finished products valued by how far up the chain they are (plates less and less, see *From a fed assembler to a
factory*), small *one time* milestones (the first time an item is *gained* in an episode, so a kit item still pays when he
mines or crafts more of it),
early hand-crafting (only furnace, gear and drill until he has a drill), two one-time chain bonuses (first crafted burner drill, first automated product), and tiny
costs for failed actions, waiting in an idle factory, mining more of what he already has a stack of, and picking
buildings back up. On top of that come the stage rewards (see *Stages*). The comments there also document what the agent
exploited before (unpowered assembler spam, recipe switching, ...) and how each loophole was closed.

The comparable, unshaped numbers (working machines, products finished, failure rates, ...) are logged per
episode next to the shaped return, and those are what experiments are compared on.

### 6. Monitoring

`dashboard/StreamlitUpdate.py` is the control panel. The buttons are on the left, the progress of the current run (time left,
steps, speed) always on top, and below it are three tabs:

- **Charts** (`metrics_view.py`): the metrics of this run and of past ones, up to four next to each other. The presets go from
  how far he gets (*Stages*, *Factory*, *Restarts*, *Run-ups*) over what he does to how the learner is doing. Point at a title with ⓘ to
  see what it means.
- **Live details** (`live_view.py`): who is waiting for whom, where the games start, the workers and actors, and whether the
  run really uses the settings that are saved.
- **Startup Parameters** (`settings_view.py`): the settings of the next run, sorted by what they do. Nothing counts before
  *Save*: the bar on top says what isn't saved yet, and *Start Train* asks. A new setting in `RunConfig.py` needs a line in
  there, `python tools/test_dashboard.py` notices if it's missing.

The colours are in `.streamlit/config.toml`.
Every run writes
its own folder `metrics/runs/<run_id>/` (episode CSVs per actor, `learner.csv`, `run_info.json`), so a run can be
copied to another machine as a whole.

### 7. One machine vs. a cluster

- **One machine** (default): learner and all actors run on the same machine and talk through a
  `multiprocessing` queue and shared memory.
- **Cluster** (`CLUSTER_MODE = True`): the learner runs alone in a GPU pod, and any number of **worker** pods
  (`worker.py`) run actors and join or leave at any time. They talk over TCP through a key-authenticated
  `multiprocessing` manager (`cluster.py`). See [Setting up on Kubeflow](#setting-up-on-kubeflow).

---

## Repository layout

| Path | What it is |
|---|---|
| `train_dqn.py` | Entry point for training: the actor loop, the learner loop, start-up |
| `stages.py` | The four stages: what finishes each, progress, and the planner for the next missing item |
| `restarts.py` | Restarts from saved game states: the ladder, the pool of saves, which rung to practise |
| `weight_average.py` | The averaged network: what gets saved and plays a third of the greedy evals |
| `curriculum.py` | Starting kit schedule (`KIT_SCHEDULE`) for training episodes, kit rotation for evals (shelved) |
| `replay.py` | What a replay sequence looks like: sparse packing, `SequenceBuilder`, `SequenceReplay` |
| `dqn_update.py` | One learner step: packing a batch, LSTM unroll, masked n-step double DQN |
| `checkpoints.py` | Autosaves and resuming |
| `run_metrics.py` | Dashboard files, `metrics/runs/<run_id>/`, the pod's CPU and memory |
| `worker.py` | Cluster worker: runs actors for a learner in another pod |
| `cluster.py` | Cluster transport: learner-side `Hub`, worker side `RemoteLink`, cluster key |
| `Actor.py` | Starts and stops one actor's Factorio server (Docker or process) |
| `environment.py` | `FactorioEnv`: observations, reward, per-episode metrics |
| `FactorioHGNN.py` | The network and the feature/hypergraph builders |
| `ActionMasking.py` | Legal action masks for every head |
| `connecting.py` | The action `connect`: which tile it means to connect something to one of his machines |
| `Edging.py` | Functional edges (belts, inserters, pipes, power) between buildings |
| `OrePatchDetector.py` | Ore patches and forests from raw tile positions |
| `features.py`, `parsers.py`, `mappings.py` | Raw game data → feature rows; id tables for items, machines, recipes, research |
| `GNNtoFactorio.py` | Turns a chosen action into RCON commands |
| `RunConfig.py` | All settings (`Config`), loaded from `user_config.json` and `FGNN_*` environment variables |
| `dashboard/` | `StreamlitUpdate.py` (the dashboard and its buttons), `metrics_view.py` (Charts), `live_view.py` (progress and Live details), `settings_view.py` (Startup Parameters) |
| `.streamlit/config.toml` | How the dashboard looks |
| `launcher.py` | One entry point for the dashboard and training (also used for PyInstaller builds) |
| `rcon_bridge/` | The Factorio mod (Lua) and its Python RCON client |
| `SAVES_POOL/` | The training and evaluation maps |
| `server-settings.json` | Template for every actor's Factorio server settings |
| `kubeflow/` | Scripts and a detailed runbook for Kubeflow |
| `tools/bench_learner.py` | Benchmark of one learner update, without Factorio: its parts, and how fast it is in training |
| `tools/test_learner.py` | Checks that the fast learner works with exactly the same numbers as a slow and simple one |
| `tools/bench_ticks.py` | What `TICKS_PER_STEP` costs: times every part of an agent step on a real server |
| `tools/goal_probe.py` | Does he follow the goal? Greedy episodes with a weights file, goal adherence, goal-swap test |
| `tools/test_stages.py` | Checks the stages (`stages.py`) on a made-up episode, without Factorio |
| `tools/test_restarts.py` | Checks the restarts (`restarts.py`), with `--live` on a real server |
| `tools/test_rescale.py` | Checks the squeezed values (`VALUE_RESCALE`): the way there and back, and that the update learns the right value |
| `tools/test_average.py` | Checks the averaged network (`weight_average.py`) and who plays with which weights, without Factorio |
| `tools/test_walk.py` | Checks walking to a place by name (`WALK_TO_PLACES`), with `--live` on a real server |
| `tools/test_supply.py` | Checks coal chests and electric drills (`SUPPLY`). `--live` plays the whole thing on a real server |
| `tools/test_connect.py` | Checks connecting (`CONNECT_ACTION`): the places against trying every tile, the masks, the learner, old weights. `--live` asks a real server |
| `tools/test_dashboard.py` | Clicks through the dashboard without a browser: do the settings stick, are the live numbers right, does every chart draw |
| `tools/test_view.py` | Checks how far he sees around a tile (`CELL_VIEW`), that old weights still play the same, and that he can learn an assembler's spot with it |
| `tools/test_factory.py` | A scripted player goes from an assembler to green circuits, with `--live` on a real server |
| `tools/test_relations.py` | Checks the four graph variants (`RELATIONS`): same game, same rewards and metrics, only the graph differs. `--show` prints it |
| `tools/test_rare.py` | Checks the memory for rare moments (`RARE_SHARE`): what goes in, how much of a batch it is, and that a crash doesn't cost it |
| `tools/factory_world.py` | A made up factory site under the real code: tries ideas for stage 3 and 4 in minutes, without a server |
| `tools/play.py` | Watch trained weights play on their own server (the dashboard's Play section) |
| `tools/graph_export.py` | Exports a running server's factory as a yEd graph (GraphML with icons) |
| `docs/` | The diagrams in this README (Graphviz sources + SVGs) and the building icons |

Created at runtime (not part of the repo): `factorio_data/` (per-actor servers), `metrics/runs/`,
`factory_world/` (runs in the made up world), `restart_saves/<run_id>/` (saved game states, up to ~2 GB per run, not needed anymore once a run is over),
`autosave*.pth` and `jimbo_dqn_weights*.pth` (checkpoints), `user_config.json` (your saved settings),
`dashboard_state.json` and `actor_*_state.json` (live dashboard data).

---

## Security

> [!CAUTION]
> **With the Docker backend, every actor's Factorio server is reachable from your whole network.** Docker
> publishes the RCON port (`27015 + id`) and the game port (`34197 + id`) on all network interfaces, and the
> RCON password is the default one in `RunConfig.py`, which is public in this repo. Anyone on the same network
> (a café, a university Wi-Fi, ...) can connect to RCON and control those servers while training runs.
> Only run it on a network you trust or behind a firewall that blocks those ports, and set your own
> `RCON_PASSWORD` in the dashboard's *Startup Parameters* (*Rarely changed*).

The `process` backend (Kubeflow, Linux without Docker) listens on `127.0.0.1` only, and the cluster port is
protected by the cluster key, see [Things worth knowing on Kubeflow](#things-worth-knowing-on-kubeflow).

---

## Setting up locally (Mac, Windows, Linux)

> Again: research code, not meant for general installation. This is how *we* run it.

### What you need

| | |
|---|---|
| **Python** | 3.11 or newer (we use 3.13 on the Mac) |
| **Docker** | Docker Desktop (Mac/Windows) or `dockerd` (Linux). Linux without Docker: see [Without Docker](#linux-without-docker) |
| **GPU** | Optional but strongly recommended for the learner: NVIDIA with CUDA, or Apple Silicon (MPS) |
| **CPU / RAM** | About **1.3 CPU cores and 1.5 GiB RAM per actor** (incl. its Factorio server), plus ~4 cores and ~10 GiB for the learner. Start with 2 actors and go up |
| **Disk** | A few GB free |
| **Factorio** | Nothing to install: the Docker image `factoriotools/factorio:2.0.72` brings the headless server |

### 1. Get the code and a Python environment

```bash
git clone https://github.com/xdDenden/FactorioGNN.git
cd FactorioGNN
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

### 2. Install PyTorch (depends on your machine), then everything else

PyTorch is not in `requirements.txt` because the right build depends on the hardware:

```bash
# Mac (Apple Silicon, MPS):
pip install torch==2.8.0

# Windows / Linux with an NVIDIA GPU:
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

```bash
pip install -r requirements.txt
```

Check that the GPU is visible (`True` for CUDA; on a Mac check `torch.backends.mps.is_available()` instead):

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If the learner ends up on the CPU, `train_dqn.py` prints a big warning box at start-up. The usual cause on
Windows/Linux is a CPU-only PyTorch from a plain `pip install torch`.

### 3. Docker

Start Docker Desktop and pull the Factorio image once (otherwise the first actor start waits for the download
and may time out):

```bash
docker pull factoriotools/factorio:2.0.72
```

Each actor starts a container called `factorio_actor_<id>` and maps RCON to host port `RCON_PORT + id` and the
game port to `GAME_PORT + id` (UDP), by default `27015 + id` and `34197 + id`. Make sure those ports are free,
and read [Security](#security) first.

### 4. Start the dashboard 

```bash
streamlit run dashboard/StreamlitUpdate.py
```
We do recommend using the launcher.py as its easier and more convenient but not using the dashboard or the launcher is still possible.
 `python launcher.py` opens at <http://localhost:8501>.

- **Startup Parameters** tab: set `NUM_ACTORS` (start small, e.g. 2), `NUM_EPISODES`, `MAX_TIMESTEPS` and so on,
  then save. Settings are stored in `user_config.json`.
- **Start Train** on the left launches `train_dqn.py` in the background.
- Then the run's progress shows up on top, and the **Charts** fill up with every finished episode.

### 5. Or train without the dashboard

```bash
python train_dqn.py
```

A quick smoke test (2 actors, 100-step episodes) that exercises the whole loop in a few minutes:

```bash
FGNN_NUM_ACTORS=2 FGNN_MAX_TIMESTEPS=100 python train_dqn.py
```

Good signs: `Server is ONLINE and responding`, then `Episode N done` lines.

### 6. Stopping and resuming

- Stop with the dashboard's **Stop** button, `Ctrl+C`, or by creating the file `.stop_train` in the repo folder.
  Every actor finishes cleanly and removes its container; the learner writes a final autosave.
- **Start Train always starts a new run** with the settings in *Startup Parameters*. If an autosave of an earlier
  run is there, it is moved to `old_runs/<its run id>/` first (nothing is deleted; its weights stay pickable in
  *Play*).
- **Resume finishes the run the autosave belongs to** (after a crash or a Stop): its networks, optimizer, replay
  buffer, run id (the same metrics folder), settings (from its `run_info.json`, except what belongs to this
  machine) and episode count, so it ends at its `RUN_TOTAL_EPISODES`. The button says which run it would continue
  and how far it got. Without the dashboard: `python launcher.py --mode train --resume`.
- Learning between the last autosave (hourly, `AUTOSAVE_INTERVAL_SEC`) and a crash is lost; the episodes played in
  that time still count, because the episode count comes from the run's metrics folder.

### 7. What you get

| | |
|---|---|
| `metrics/runs/<run_id>/` | `episodes_actor_<i>.csv`, `eval_actor_0.csv`, `learner.csv`, `run_info.json` |
| `autosave.pth` | newest full checkpoint (with replay buffer) |
| `autosave_u<updates>_<time>.pth` | rolling small checkpoints (`NUM_AUTOSAVES`) |
| `autosave_run.json` | which run the autosave belongs to (what Resume continues) |
| `old_runs/<run_id>/` | the autosave of an earlier run, moved there by Start Train |
| `sweep_weights/<run_id>/` | the network and its average at every eval sweep (~4 MB each), with their own scores in `eval_actor_*.csv` |
| `restart_saves/<run_id>/` | the saved game states that restarts begin from, and how the episodes from each rung ended (`outcomes_*.csv`) |
| `jimbo_dqn_weights.pth` (+ rolling copies) | weights only, to play with: the averaged network (the trained one with `AVERAGE_WEIGHTS` 0) |

### 8. Watching Jimbo play

The dashboard's **Play** section (or `python tools/play.py`) runs a trained network on its own Factorio server,
without training: pick a weights file (newest first), a map or all maps in turn, epsilon (0 = exactly the greedy
eval, default 0.02) and how many episodes. Join it in Factorio via Multiplayer > Connect to address >
`localhost:35196` (GAME_PORT + 999; every map starts a new server, so reconnect after a map change). It runs
next to a training without touching it; nothing it plays goes into the replay buffer or the metrics. Weights
from an older version of the network (other features or actions) only play on the commit they were trained with.

While he plays you can read Factorio's **production score** (FLE calls it "PS"): every 50 steps in the terminal and in the
dashboard's Play section, from 0 at the start of each game. At the end of an episode it also says how much of it machines
made, the rest he mined and crafted by hand. It only exists here, training doesn't know about it. Before you compare it:

- FLE's code doesn't use the prices from their paper. For every further ingredient it takes a factor of 2, the paper (and
  the game) 1.025, so a burner drill is worth 282 instead of 81. The number while he plays uses the paper's prices. The end
  of an episode has both, the second one is the one to compare with FLE's results.
- The game's own script would be wrong for him. Our servers have Space Age, which makes an iron plate cheaper than its ore,
  and what he crafts by hand or gets out of trees and rocks isn't in the game's statistics. `tools/play.py` takes the prices
  of the base game and adds the rest (`ProductionScore`).

### Linux without Docker

Set `SERVER_BACKEND` to `process` and point `FACTORIO_BINARY` at a Factorio 2.0.72 headless install.
`kubeflow/setup.sh` works on any Linux machine and sets up a venv, PyTorch with CUDA and Factorio headless in
your home folder:

```bash
bash kubeflow/setup.sh
```

```bash
FGNN_SERVER_BACKEND=process ~/venvs/factoriognn/bin/python train_dqn.py
```

In this mode RCON and the game port listen on `127.0.0.1` only, and on Linux a server is ended automatically if
its actor process dies.

### Remote viewing

The dashboard's sidebar can open an **ngrok** tunnel so you can watch a run from elsewhere. Be careful: whoever
has that link and the login can also start/stop training and change settings @hussarrar. The tunnel always asks
for a login: user `jimbo` and a fresh random password for every tunnel, shown in the sidebar of the dashboard
that started it. Needs ngrok v3 (`ngrok version`). On the cluster the dashboard doesn't offer it (nor *Play*, nobody can join
a server inside a pod): there you open it through the notebook's own address.

---

## Setting up on Kubeflow

This is how we train at scale on a university Kubeflow cluster. Pods can't run Docker, so every actor starts its
Factorio server as a normal child process (`SERVER_BACKEND = "process"`). Everything is driven by the scripts
in `kubeflow/`, and the much more detailed runbook with troubleshooting lives in
[`kubeflow/README.md`](kubeflow/README.md). The sizes below are what fit *our* cluster; yours will differ.

There are two ways to run:

- **Run 1, one notebook**: learner + 25–30 actors in one big notebook with a GPU. Simplest.
- **Run 2, a cluster**: the learner in a small GPU notebook, actors in any number of CPU notebooks. Needed when
  GPU nodes limit the CPUs per notebook (ours: 16), which isn't enough for many actors.

### The scripts

| Script | What it does |
|---|---|
| `kubeflow/setup.sh` | One time setup: venv in `~/venvs/factoriognn`, PyTorch with CUDA, packages, Factorio headless in `~/factorio`, jupyter-server-proxy, checks |
| `kubeflow/dashboard.sh start\|stop\|status\|log` | Runs the dashboard in the background; training started from it uses the process backend |
| `kubeflow/worker.sh setkey\|start\|stop\|status\|log\|key` | Run 2: worker notebooks and the shared cluster key |
| `kubeflow/nettest.py serve\|check` | Run 2: can the notebooks reach each other, and how fast |
| `kubeflow/learner-service.yaml` | Run 2: a fixed address `jimbo-hub:5555` for the learner |
| `kubeflow/usage.sh` | CPU (incl. throttling), memory, shared memory, disk, servers, GPU: how many actors fit |

### Step 1: code and setup (every notebook, once)

In the notebook's terminal:

```bash
git clone -b Kubeflow https://github.com/xdDenden/FactorioGNN.git ~/FactorioGNN
```

```bash
bash ~/FactorioGNN/kubeflow/setup.sh
```

The first run takes a few minutes (PyTorch alone is ~3 GB). Everything lands in your home folder, which is the
notebook's workspace volume, so it survives restarts. Later updates: `cd ~/FactorioGNN && git pull`.

### Step 2: smoke test

```bash
cd ~/FactorioGNN && FGNN_SERVER_BACKEND=process FGNN_NUM_ACTORS=2 FGNN_MAX_TIMESTEPS=60 ~/venvs/factoriognn/bin/python train_dqn.py
```

Look for `Server is ONLINE and responding` and `Episode N done`, then stop with `Ctrl+C`.

### Run 1: everything in one notebook

**Create the notebook.** Only one notebook can mount a workspace volume at a time, so delete the test notebook
first (the volume stays) and attach its volume to the new one:

| Field | Value |
|---|---|
| Image | JupyterLab, e.g. `kubeflownotebookswg/jupyter-pytorch-full:v1.8.0` (CUDA PyTorch comes from `setup.sh`) |
| CPU / memory | e.g. **40** CPUs, **64** Gi (rule of thumb: 1.3 CPUs + 1.5 GiB per actor, + ~4 CPUs / ~10 GiB for the learner) |
| GPUs | 1 |
| Workspace volume | attach the existing one (`kubectl get pvc` lists it) |
| Advanced options | **Enable Shared Memory**: actors read the policy weights through `/dev/shm` |

**Start the dashboard:**

```bash
bash ~/FactorioGNN/kubeflow/dashboard.sh start
```

It prints the link, `https://<kubeflow host>/notebook/<namespace>/<notebook>/proxy/8501/` (keep the trailing
slash). It goes through the notebook's own Jupyter via jupyter-server-proxy; if it shows a 404, stop and start
the notebook once so Jupyter loads the proxy, then start the dashboard again. Training is started, stopped and
configured in the dashboard as on a local install. `dashboard.sh stop` only stops the dashboard, never a running
training.

**Scale up in steps** so a limit shows up before it costs a run: start with `NUM_ACTORS = 8`, wait until all
servers are online, check

```bash
bash ~/FactorioGNN/kubeflow/usage.sh
```

then stop, go to 16, then 28 (Resume continues the same run each time). Watch for:

- **CPU throttled** above ~20% of periods means too many actors for the CPU limit.
- **Memory** near the limit so Kubernetes kills the whole notebook there. Keep 10–15% free.
- **Learner waiting share / UTD ratio** in the dashboard: more actors only help while the learner keeps up. If
  the learner never waits and the replay ratio stays below `MAX_REPLAY_RATIO`, the GPU is the limit. So this should always be above 1 and wont exceed 8.
- **Shm** (`/dev/shm`) must not fill up.

### Run 2: learner on a GPU node, actors on CPU nodes

![Run 2: the learner notebook (GPU node) runs train_dqn.py with CLUSTER_MODE and the dashboard; worker notebooks on CPU nodes connect through the Service jimbo-hub:5555, send replay data, episode rows and live status, and get new weights and the stop signal back](docs/cluster.svg)

How a cluster run behaves:

- Workers can join and leave during the whole run. A new worker joins within seconds; a vanished one is
  dropped after 60 s without heartbeat.
- The run length is **`RUN_TOTAL_EPISODES`** (training episodes of the whole run, whoever plays them; 0 = until
  Stop). `NUM_ACTORS` and `NUM_EPISODES` don't apply to the learner in this mode.
- Actor ids are handed out by the learner in joining order. Exploration floors are spread over the ids with the
  golden ratio, so any number of actors covers the whole range, and late joiners start their epsilon decay at
  the current average instead of at 1.0.
- All training settings come from the learner; workers only keep machine settings (Factorio binary, ports,
  actor count). A worker with different training code is refused, so `git pull` in every notebook.

**1. Learner notebook** (e.g. `factoriognn-learner`, 10 CPUs, 24 Gi, 1 GPU, the existing volume):

```bash
cd ~/FactorioGNN && git pull && bash kubeflow/dashboard.sh start
```

```bash
bash ~/FactorioGNN/kubeflow/worker.sh key
```

The second command creates the **cluster key** once and shows it. Workers need it to connect; without it the
learner refuses every connection (everything sent over the wire is pickled, and pickle can run code, so the key
handshake happens before anything is unpickled). It lives in `~/.fgnn_cluster_key`, never in git.

**2. A fixed address for the learner** (recommended, the pod IP changes on every restart). The Service assumes
the learner notebook is called `factoriognn-learner`; otherwise edit the `statefulset:` selector in
`kubeflow/learner-service.yaml`. 

```bash
kubectl auth can-i create services
```

```bash
kubectl apply -f ~/FactorioGNN/kubeflow/learner-service.yaml
```

Without permission to create Services, use the learner's pod IP (`hostname -i`) and update it after restarts.

**3. Worker notebooks**, each with its **own new volume** (a volume attaches to one node only), no GPU (that puts
it on a CPU node), e.g. 40 CPUs / 64 Gi, Shared Memory on. Once per worker:

```bash
git clone -b Kubeflow https://github.com/xdDenden/FactorioGNN.git ~/FactorioGNN && bash ~/FactorioGNN/kubeflow/setup.sh
```

```bash
bash ~/FactorioGNN/kubeflow/worker.sh setkey
```

(`setkey` asks for the key from step 1; it is not echoed.)

**4. Test the network once.** Kubeflow puts an Istio proxy next to every notebook, which can block traffic
between notebooks. On the learner (leave it running):

```bash
python3 ~/FactorioGNN/kubeflow/nettest.py serve
```

On a worker, with the address and test key that `serve` printed:

```bash
python3 ~/FactorioGNN/kubeflow/nettest.py check <address> <test key>
```

Expect `OK`, a round trip of a few ms and well above 25 MB/s upload; check `jimbo-hub:5555` too. A timeout or
"connection refused" with the right address means the namespace blocks pod-to-pod traffic: ask the cluster
admins to allow TCP port 5555 between the namespace's notebooks (Istio AuthorizationPolicy).

**5. Run it.**

1. Learner dashboard: tick **`CLUSTER_MODE`**, set **`RUN_TOTAL_EPISODES`**, save, start training. The log shows
   `Learner listening on port 5555`; without workers it just waits.
2. Each worker:
   ```bash
   bash ~/FactorioGNN/kubeflow/worker.sh start jimbo-hub:5555
   ```
   The worker sizes its actor count from its CPUs and memory SO SET YOUR LIMITS FOR CPU AND RAM BEFOREHAND!!!!! (or `FGNN_WORKER_ACTORS=20`), stays on standby
   between runs and joins the next run by itself. Later, `worker.sh start` without an address reuses the last one.
3. The dashboard shows the run's progress on top, and the workers and actors under **Live details**.
4. **Stop** in the dashboard ends the run everywhere: workers hear it within 5 s, actors finish and stop their
   servers, the learner saves. `worker.sh stop` only takes that one worker out.

### Things worth knowing on Kubeflow

- **Security:** in process mode RCON and the game port listen on `127.0.0.1` only, and nobody can join the
  servers (empty whitelist). The learner port is protected by the cluster key.
- **Threads:** inside a pod Python sees every core of the node (e.g. 128) although the pod may use only 40.
  `train_dqn.py` reads the real cgroup limit and gives each actor 1 thread and the learner a handful.
- **Settings without editing files:** any `FGNN_<FIELD>=value` environment variable overrides that `Config`
  field for the dashboard, the training and every actor (e.g. `FGNN_NUM_ACTORS=28`).
- **Long runs:** if the notebook is stopped (maintenance, idle culling, memory limit), training stops too. Press
  **Resume** (not Start Train) to finish that run from its autosave.
- **Logs:** `~/FactorioGNN/logs/dashboard.log` and `~/FactorioGNN/logs/worker.log`.

---

## Configuration reference

All settings live in the `Config` dataclass in `RunConfig.py`, each with a comment. They are read in this order:

1. the defaults in `RunConfig.py`,
2. `user_config.json` (written by the dashboard's *Startup Parameters* tab),
3. `FGNN_<FIELD>` environment variables (handy for pods, jobs and one off tests).

The ones you'll touch most:

| Setting | Meaning |
|---|---|
| `NUM_ACTORS`, `NUM_EPISODES` | actors on this machine and episodes each (one-machine mode) |
| `RCON_PORT`, `GAME_PORT`, `RCON_PASSWORD` | base ports of the actors' servers (actor i uses base + i), RCON password |
| `MAX_TIMESTEPS`, `TICKS_PER_STEP` | steps per episode, game ticks per step |
| `SERVER_BACKEND`, `FACTORIO_BINARY` | `docker` or `process`, and where the headless binary is |
| `LR`, `GAMMA`, `BATCH_SIZE`, `BUFFER_SIZE`, `TARGET_UPDATE` | the usual DQN knobs. He looks about 1 / (1 - `GAMMA`) steps ahead |
| `VALUE_RESCALE` | the network learns squeezed values (`dqn_update.squeeze`), made for a longer view like `GAMMA` 0.998 (default on, off = as until Dec 24 2026) |
| `SEQ_LEN`, `BURN_IN`, `N_STEP` | sequence replay layout |
| `EPSILON_*`, `PER_ACTOR_EPSILON` | exploration schedule and per-actor floors |
| `MAX_REPLAY_RATIO` | max trained steps per new actor step (0 = no cap) |
| `EVAL_EVERY_EPISODES`, `EVAL_HOLDOUT_MAPS` | greedy evaluation cadence and held-out maps |
| `EVAL_ACTORS`, `EVAL_SWEEP_EVERY` | cluster: eval-only actors, and every how many run episodes all actors play one greedy episode |
| `AVERAGE_WEIGHTS`, `EVAL_AVERAGED_SHARE` | the averaged network: over how much of the training (default 0.1, 0 = off), and its share of the greedy evals (0.34) |
| `EVAL_FIXED_SHARE` | share of the other greedy evals played by one fixed version of the network (default 0.5) |
| `EVAL_EPSILON` | random actions in greedy evals (default 0.01, so one WAIT loop can't eat a whole eval episode) |
| `KIT_SCHEDULE` | starting kit mix over the run's progress, e.g. `0:full=1` = always the full kit (see *Starting kits*) |
| `WALK_TO_PLACES`, `EXPLORE_WALK_TO` | `moveto` can go to the nearest X by name (off = only cells in view), and how many of the random walks do that |
| `CONNECT_ACTION` | a tenth action from stage 3 on: an inserter, an assembler or a power pole goes where it connects to one of his machines (default off) |
| `SUPPLY` | coal chests, electric drills that count, and walks to a tree by name, from stage 3 on (default off, see *Coal and ore without his hands*) |
| `CELL_VIEW` | how many tiles around a tile he looks at when he picks one: 9 (default, = 9×9), 7 or 5 (as until Dec 25 2026) |
| `RELATIONS` | which relations between his machines he gets to see (RQ1): `both` (default), `squares`, `connections` or `none` |
| `INSERTER_RUNG`, `FACTORY_PAY`, `STAGE4` | from a fed assembler to green circuits: the first working inserter pays and is a place to practise from, plates pay less the more he has made, the fourth stage (all default on, off = as until Dec 24 2026) |
| `CONNECT_PAY` | points for the first inserter between a furnace and an assembler that has power and needs its plates, once per game, whether it moves any yet or not (default 5, 0 = off as until Dec 26 2026) |
| `RARE_SHARE` | how much of every batch, at most, comes from the memory for rare moments (default 0.2, 0 = off as until Dec 26 2026) |
| `RESTART_SHARE`, `RESTART_STEPS`, `RESTART_KEEP` | restarts from saved game states: most of the steps they can get (0 = off, the default), their length, saves kept per rung and map |
| `RUN_UP` | with restarts: every how many steps the running game is remembered, so the way to a new rung can be practised too, from up to 1, 2, 4 and 8 times that many steps before it (default 0 = off; 40 in run 20261226_002749) |
| `AUTOSAVE_INTERVAL_SEC`, `NUM_AUTOSAVES` | how often the learner saves, and how many rolling checkpoints are kept |
| `CLUSTER_MODE`, `RUN_TOTAL_EPISODES`, `LEARNER_ADDRESS`, `WORKER_ACTORS` | cluster mode |

---

## License

MIT, see [LICENSE](LICENSE).
