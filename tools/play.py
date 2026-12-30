"""
Watch Jimbo play: episodes with a trained network on one Factorio server of its own, nothing is learned.

    python tools/play.py                                  # newest weights, every map in turn, until Stop
    python tools/play.py --weights jimbo_dqn_weights_u4112_x.pth --map 3.zip --episodes 1 --epsilon 0.2

Same episode code as training's greedy evaluation (train_dqn.run_episode with collect=False), so the agent here
is the agent in the eval curves. Nothing goes to the replay buffer, the autosave or metrics/runs/.
--epsilon 0 is exactly the eval; the default 0.02 adds a random action now and then, so a greedy agent that got
stuck repeating a failing action gets out of it therefore use it at your own risk
--cells-only for weights from before Dec 23 2026: they never learned to walk to a place by name (Config.WALK_TO_PLACES)
and would pick one at random.

Watching (Docker backend, Mac/Windows): Factorio > Multiplayer > Connect to address > localhost:<port>, the port is
printed at the start (GAME_PORT + 999). With the process backend (Kubeflow) nobody can join the server (it only
listens inside the pod), so there it's for the printed episode results.

Production score: every 50 steps it also says what Factorio's own production score is, from 0 at the start of each game (see
ProductionScore). At the end of a game there's a second one with the prices in FLE's code: that's the one to compare with the
"PS" of the Factorio Learning Environment. Only here, training doesn't know about it.

Stop: Ctrl+C, the dashboard's Stop Play, or `touch .stop_play`. Training's Stop doesn't touch it and vice versa.
Also started by the dashboard (Play section) via `launcher.py --mode play`.
"""
import argparse
import glob
import json
import math
import os
import signal
import sys
import time
from collections import Counter

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)  # SAVES_POOL, factorio_data/, rcon_bridge/ are relative to the repo

import torch  # noqa: E402

import Actor  # noqa: E402
import train_dqn as T  # noqa: E402
from FactorioHGNN import FactorioHGNN  # noqa: E402
from mappings import CONNECT  # noqa: E402
from RunConfig import Config  # noqa: E402

STOP_PLAY_FILE = ".stop_play"
PLAY_STATE_FILE = "play_state.json"  # the dashboard's Play section reads it
PLAY_SLOT = 999  # ports GAME_PORT/RCON_PORT + 999 and factorio_data/actor_999: clear of training's actors 0..N

# run_episode stops on train_dqn.should_stop(), which looks for STOP_TRAIN_FILE. Pointed at our own file in this
# process only, so Stop Play ends play and Stop Train ends training, each without the other
T.STOP_TRAIN_FILE = STOP_PLAY_FILE


# What one item is worth in Factorio's production score (the game's own script, core/lualib/production-score.lua): raw materials
# have a fixed price, everything else costs its ingredients, plus a bit for the crafting time and for every further ingredient.
# Same rule as in Appendix A of the FLE paper (Hopkins et al. 2025, arXiv 2503.09617). The numbers are the original script's, on
# a 2.0.72 server WITHOUT Space Age. Our servers have it, and there plates can come from lava: an iron plate would be worth less
# (2.44) than the ore in it (3.1), and smelting would cost him points
PRICES = {
    "iron-ore": 3.1, "copper-ore": 3.6, "coal": 3, "stone": 2.4, "wood": 3.2, "raw-fish": 100, "wooden-chest": 7.4258, "water": 0.001,
    "steam": 0.0001, "crude-oil": 0.2, "iron-plate": 5.6267, "copper-plate": 6.3229, "steel-plate": 43.1613,
    "stone-brick": 7.9441, "iron-gear-wheel": 12.6136, "iron-stick": 3.1876, "copper-cable": 3.5582,
    "electronic-circuit": 18.3459, "storage-tank": 361.6696, "transport-belt": 10.0221, "fast-transport-belt": 78.3839,
    "underground-belt": 57.4756, "fast-underground-belt": 329.6912, "splitter": 176.8154, "fast-splitter": 535.2651,
    "burner-inserter": 20.4281, "inserter": 40.891, "long-handed-inserter": 65.2428, "fast-inserter": 97.1552,
    "bulk-inserter": 696.716, "small-electric-pole": 5.794, "medium-electric-pole": 115.7437, "big-electric-pole": 274.9589,
    "pipe": 6.5885, "pipe-to-ground": 49.7146, "boiler": 43.3093, "steam-engine": 205.3344, "burner-mining-drill": 80.6423,
    "electric-mining-drill": 197.7081, "offshore-pump": 48.8374, "pumpjack": 578.0163, "stone-furnace": 13.4046,
    "steel-furnace": 372.3714, "assembling-machine-1": 182.5564, "assembling-machine-2": 424.7167,
    "oil-refinery": 1289.7302, "chemical-plant": 470.5697, "lab": 387.9304, "plastic-bar": 3.6053, "sulfur": 2.6694,
    "advanced-circuit": 75.9152, "engine-unit": 92.3542, "automation-science-pack": 27.207,
    "logistic-science-pack": 66.0706, "chemical-science-pack": 255.0227, "pump": 162.3943,
}
# FLE's code doesn't do what the paper says: it takes 2 instead of 1.025 for every further ingredient ("to heavily bias in favour
# of complex recipes", fle/env/tools/agent/score/server.lua, already in March 2025). The paper's own example fits the 2: 40
# plastic bars are 352 points there, 355 with these prices, 144 with the ones above. So these are the ones to compare with
# FLE's results. Computed with their script, also without Space Age
# im not sure why the FLE's code seems to apparently not much their own formula
# but this is verifiably true
FLE_PRICES = {
    **PRICES,
    "steam": 0.001, "electronic-circuit": 34.2397, "storage-tank": 681.8022, "transport-belt": 18.9142,
    "fast-transport-belt": 167.6361, "underground-belt": 154.3597, "fast-underground-belt": 827.2422, "splitter": 1111.4511,
    "fast-splitter": 6363.6071, "burner-inserter": 38.2124, "inserter": 212.8576, "long-handed-inserter": 930.5558,
    "fast-inserter": 1177.2976, "bulk-inserter": 18431.5916, "small-electric-pole": 10.8232,
    "medium-electric-pole": 428.9367, "big-electric-pole": 1028.6439, "pipe-to-ground": 95.5488, "boiler": 82.0739,
    "steam-engine": 766.0665, "burner-mining-drill": 281.5704, "electric-mining-drill": 904.5893, "offshore-pump": 92.7054,
    "pumpjack": 4675.3289, "steel-furnace": 702.3203, "assembling-machine-1": 871.6764, "assembling-machine-2": 9003.8834,
    "oil-refinery": 20258.5081, "chemical-plant": 3903.5063, "lab": 2202.3902, "plastic-bar": 8.8831, "sulfur": 8.4252,
    "advanced-circuit": 421.4196, "engine-unit": 295.7195, "automation-science-pack": 45.6701,
    "logistic-science-pack": 493.1684, "chemical-science-pack": 3806.5533, "pump": 1402.297,
}


class ProductionScore:
    """
    The production score of the running game: made used of every item and fluid, times its price, from 0 at the start of the
    game. Drills, furnaces, assemblers and the ore he mines by hand are in Factorio's production statistics. Two things aren't:
    what he gets out of trees and rocks, and what he crafts by hand (only the ingredients are, as used, so every craft would
    cost him points). FLE adds both to the statistics itself. Here they're noted when they happen: they go through
    receiver.mine and .craft, and the game stands still meanwhile (TICKS_PER_STEP > 0). It only looks, nothing in the game
    changes.
    """
    # made, used: the statistics. A craft gets into them when it's done, so what's still in his queue counts for neither:
    # queued_out is what will come out of it, queued_in what went in. has: his inventory and what lies on the ground around
    # him, because picking up what a drill has dropped makes nothing new
    LOOK = ("/sc local s, r = game.surfaces[1], {made = {}, used = {}, queued_out = {}, queued_in = {}, has = {}} "
            "local function add(what, name, n) r[what][name] = (r[what][name] or 0) + n end "
            "local ai, c = game.forces.AI, s.find_entities_filtered{name = 'character', force = 'AI'}[1] "
            "for _, stats in pairs{ai.get_item_production_statistics(s), ai.get_fluid_production_statistics(s)} do "
            "for name, n in pairs(stats.input_counts) do add('made', name, n) end "
            "for name, n in pairs(stats.output_counts) do add('used', name, n) end end "
            "if c then for _, craft in pairs(c.crafting_queue or {}) do local recipe = prototypes.recipe[craft.recipe] "
            "for _, p in pairs(recipe.products) do add('queued_out', p.name, (p.amount or 0) * craft.count) end "
            "for _, p in pairs(recipe.ingredients) do add('queued_in', p.name, p.amount * craft.count) end end "
            "for _, item in pairs(c.get_main_inventory().get_contents()) do add('has', item.name, item.count) end "
            "for _, e in pairs(s.find_entities_filtered{type = 'item-entity', position = c.position, radius = 14}) do "
            "add('has', e.stack.name, e.stack.count) end end "
            "rcon.print(helpers.table_to_json(r))")

    def __init__(self, receiver):
        self.receiver, self._send_mine, self._send_craft = receiver, receiver.mine, receiver.craft
        receiver.mine, receiver.craft = self._mine, self._craft
        self.mined, self.not_counted = Counter(), Counter()  # by hand, and what of it isn't in the statistics
        self.crafted, self.crafted_from = Counter(), Counter()  # by hand, the ones still in the queue too
        self.no_price = set()
        self.start = self._look()

    def _look(self):
        try:
            reply = self.receiver._send_command_with_retry(self.LOOK)
        except Exception:  # noqa: BLE001 - a late reply closes the connection, and only the next call opens a new one
            reply = self.receiver._send_command_with_retry(self.LOOK)
        return {what: Counter(n) for what, n in json.loads(reply).items()}

    def _mine(self, x, y):
        before = self._look()
        try:
            return self._send_mine(x, y)
        finally:  # also when the reply got lost: the game has done it all the same
            after = self._look()
            got = after["has"] - before["has"]
            self.mined += got
            self.not_counted += got - (after["made"] - before["made"])

    def _craft(self, item, amount):
        before = self._look()
        try:
            return self._send_craft(item, amount)
        finally:
            after = self._look()
            self.crafted += after["queued_out"] - before["queued_out"]  # with the gears etc. it has to make first
            self.crafted_from += after["queued_in"] - before["queued_in"]

    def now(self, *price_lists):
        """
        (the score, the part of it that machines made) for each of the price lists (default: PRICES). The machines' part is what
        FLE calls the automated score: without what he mined and crafted by hand. A furnace he feeds by hand is a machine too.
        """
        seen, out = self._look(), []
        for name in (seen["made"] + self.crafted + self.not_counted).keys() - PRICES.keys() - self.no_price:
            self.no_price.add(name)
            print(f"[Play] No price for {name}, so it isn't in the production score (PRICES in tools/play.py).")
        for prices in price_lists or (PRICES,):
            def worth(counts):
                return sum(prices.get(name, 0) * n for name, n in counts.items())
            crafted = worth(self.crafted) - worth(seen["queued_out"])
            by_hand = worth(self.mined) + crafted - worth(self.crafted_from) + worth(seen["queued_in"])
            score = (worth(seen["made"]) - worth(seen["used"]) - worth(self.start["made"]) + worth(self.start["used"])
                     + worth(self.not_counted) + crafted)
            out.append((math.floor(round(score, 6)), math.floor(round(score - by_hand, 6))))
        return out


class PlayLink:
    """
    run_episode's link with nothing behind it: the weights are loaded once and nothing is sent anywhere. It gets asked for
    weights right before the first step of a game, that's where the production score begins (score).
    """

    def __init__(self, actor):
        self.actor, self.score = actor, None

    def sync(self, model):
        if self.actor.cfg.TICKS_PER_STEP <= 0:  # the game never stands still: what he does by hand couldn't be told apart
            return
        if self.score is None or self.score.receiver is not self.actor.env.receiver:  # every game has a server of its own
            self.score = ProductionScore(self.actor.env.receiver)

    def read_score(self, *price_lists):
        """ProductionScore.now(), or None: then only the score is missing, run_episode notices a dead server by itself."""
        try:
            return self.score.now(*price_lists) if self.score else None
        except Exception as e:  # noqa: BLE001
            print(f"[Play] No production score, the server doesn't answer: {e}")
            return None

    def send(self, blob):
        pass


def newest_weights():
    """The newest exported weights; an autosave only if there are none (it can be GBs because of its buffer)."""
    for pattern in ("jimbo_dqn_weights*.pth", "autosave*.pth"):
        files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
        if files:
            return files[0]
    return None


def load_policy(path, cfg):
    """
    A plain state_dict (jimbo_dqn_weights_*.pth) or a full checkpoint (autosave*.pth): its averaged network, or its
    'policy_net' if it has none (weight_average.py). cfg gets what they were trained with (CONNECT_ACTION, SUPPLY).
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj
    if isinstance(obj, dict) and "policy_net" in obj:
        state = obj["average"]["net"] if obj.get("average") else obj["policy_net"]
    cfg.CONNECT_ACTION = len(state.get("action_head.2.bias", ())) > CONNECT  # one output more than without it
    cfg.SUPPLY = "supply" in state
    model = FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM, n_actions=CONNECT + cfg.CONNECT_ACTION,
                         supply=cfg.SUPPLY)
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        # Either other sizes in the settings, or weights from an older version of the network (other features or
        # actions, e.g. a 7-action file from before WAIT): those only run on the code they were trained with
        raise SystemExit(f"[Play] {path} doesn't fit the current network. Either it was trained with other sizes "
                         f"(now HIDDEN_DIM={cfg.HIDDEN_DIM}, LSTM_HIDDEN_DIM={cfg.LSTM_HIDDEN_DIM}), or with an "
                         f"older version of the code (other features/actions): play it from that commit.\n{e}")
    model.eval()
    return model


def write_state(**state):
    try:
        with open(PLAY_STATE_FILE, "w") as f:
            json.dump({"time": time.time(), **state}, f)
    except OSError:
        pass


def _terminated(signum, frame):
    raise KeyboardInterrupt  # -> main's finally: actor.stop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Watch a trained Jimbo play (no training).")
    ap.add_argument("--weights", help="a .pth file (default: the newest jimbo_dqn_weights*.pth)")
    ap.add_argument("--map", help="one map from SAVES_POOL, e.g. 3.zip (default: all maps in turn)")
    ap.add_argument("--episodes", type=int, default=0, help="episodes to play (default 0 = until Stop)")
    ap.add_argument("--epsilon", type=float, default=0.02, help="random-action rate (0 = the greedy eval)")
    ap.add_argument("--cells-only", action="store_true", help="weights from before Dec 23 2026: no walks by name")
    args = ap.parse_args(argv)

    cfg = Config()
    if args.cells_only:
        cfg.WALK_TO_PLACES = False
    weights = args.weights or newest_weights()
    if not weights or not os.path.exists(weights):
        raise SystemExit(f"[Play] No weights file ({weights or 'none found'}). Train first or pass --weights.")
    if args.map and not os.path.exists(os.path.join(cfg.SAVES_POOL, args.map)):
        raise SystemExit(f"[Play] {args.map} is not in {cfg.SAVES_POOL}.")
    if os.path.exists(STOP_PLAY_FILE):  # left over from the last Stop
        os.remove(STOP_PLAY_FILE)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cpu")  # one small graph per step, like the actors; keeps the GPU for training
    model = load_policy(weights, cfg)
    cfg.RELATIONS = model.sees  # the graph is built like the one they were trained with, whatever the settings say
    print(f"[Play] Weights: {weights} (saved {time.strftime('%d.%m. %H:%M', time.localtime(os.path.getmtime(weights)))}), "
          f"epsilon {args.epsilon}, looks at {model.cell_view}x{model.cell_view} tiles to pick one, relations: {model.sees}"
          + (", can connect" if model.can_connect else "") + (", knows coal chests" if model.has_supply else ""))

    maps = T.MapScheduler(cfg.SAVES_POOL, maps=[args.map] if args.map else None)
    actor = Actor.ActorWorker(PLAY_SLOT, cfg)
    actor.container_name = "factorio_play"  # not factorio_actor_*: training's Stop cleans those up
    join = f"localhost:{actor.game_port}"
    if cfg.SERVER_BACKEND == "process":
        print("[Play] Process backend: the server only listens inside this machine/pod, nobody can join it.")
    else:
        print(f"[Play] Watch it: Factorio > Multiplayer > Connect to address > {join} (once the map has loaded)")

    # The dashboard's Stop Play kills us if the stop file isn't seen in time: still stop the server on the way out
    signal.signal(signal.SIGTERM, _terminated)

    link = PlayLink(actor)
    played, results = 0, []
    try:
        while not T.should_stop() and (args.episodes <= 0 or played < args.episodes):
            target_save = maps.get_next_map()
            print(f"\n[Play] Map {target_save}")

            def on_step(t, epsilon, episode_reward, info, done):
                if t % 50 == 0 or done:
                    now = link.read_score()
                    score = {"score": now[0][0]} if now else {}
                    print(f"[Play] step {t + 1}/{cfg.MAX_TIMESTEPS}  reward {episode_reward:.2f}"
                          + (f"  production score {now[0][0]:,}" if now else ""), flush=True)
                    write_state(weights=weights, map=target_save, step=t + 1, max_steps=cfg.MAX_TIMESTEPS,
                                reward=round(episode_reward, 2), **score, episodes=played, join=join,
                                backend=cfg.SERVER_BACKEND, last=results[-1] if results else None)

            try:
                result = T.run_episode(PLAY_SLOT, actor, model, link, device, cfg, target_save,
                                       epsilon_fn=lambda t: args.epsilon, collect=False, on_step=on_step)
            except Exception as e:  # noqa: BLE001 - a crashed server: next map, like the actors do
                if T.should_stop():
                    break
                print(f"[Play] Episode crashed ({e}), next map in 5 s.")
                time.sleep(5)
                continue
            if result is None:
                continue
            steps, reward, _, m = result
            played += 1
            now = link.read_score(PRICES, FLE_PRICES)
            score = dict(zip(("score", "machines", "fle_score", "fle_machines"), now[0] + now[1])) if now else {}
            results.append({"map": target_save, "steps": steps, "reward": round(reward, 2),
                            "working": m["working_machines_final"], "edges": m["functional_edges_final"],
                            "production": m["production_weighted"], **score})
            print(f"[Play] Episode {played} done on {target_save}: reward={reward:.2f}, "
                  f"working={m['working_machines_final']}, edges={m['functional_edges_final']}, "
                  f"production={m['production_weighted']}, failed={m['failed_action_rate']:.2%}\n"
                  + ("    production score {score:,} ({machines:,} by machines), with the prices in FLE's code {fle_score:,} "
                     "({fle_machines:,})\n".format(**score) if score else "")
                  + f"    top failures: {m['top_failure_reasons']}", flush=True)
            write_state(weights=weights, map=target_save, step=steps, max_steps=cfg.MAX_TIMESTEPS,
                        reward=round(reward, 2), **({"score": score["score"]} if score else {}), episodes=played, join=join,
                        backend=cfg.SERVER_BACKEND, last=results[-1])
    except KeyboardInterrupt:
        print("\n[Play] Ctrl+C.")
    finally:
        actor.stop()
        for path in (STOP_PLAY_FILE, PLAY_STATE_FILE):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        print(f"[Play] Done after {played} episodes, server stopped.")


if __name__ == "__main__":
    main()
