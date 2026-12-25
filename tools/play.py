"""
Watch Jimbo play: episodes with a trained network on one Factorio server of its own, nothing is learned.

    python tools/play.py                                  # newest weights, every map in turn, until Stop
    python tools/play.py --weights jimbo_dqn_weights_u4112_x.pth --map 3.zip --episodes 1 --epsilon 0

Same episode code as training's greedy evaluation (train_dqn.run_episode with collect=False), so the agent here
is the agent in the eval curves. Nothing goes to the replay buffer, the autosave or metrics/runs/.
--epsilon 0 is exactly the eval; the default 0.02 adds a random action now and then, so a greedy agent that got
stuck repeating a failing action gets out of it (the old Play script did the same).
--cells-only for weights from before Dec 23 2026: they never learned to walk to a place by name (Config.WALK_TO_PLACES)
and would pick one at random.

Watching (Docker backend, Mac/Windows): Factorio > Multiplayer > Connect to address > localhost:<port>, the port is
printed at the start (GAME_PORT + 999). With the process backend (Kubeflow) nobody can join the server (it only
listens inside the pod), so there it's for the printed episode results.

Stop: Ctrl+C, the dashboard's Stop Play, or `touch .stop_play`. Training's Stop doesn't touch it and vice versa.
Also started by the dashboard (Play section) via `launcher.py --mode play`.
"""
import argparse
import glob
import json
import os
import signal
import sys
import time

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)  # SAVES_POOL, factorio_data/, rcon_bridge/ are relative to the repo

import torch  # noqa: E402

import Actor  # noqa: E402
import train_dqn as T  # noqa: E402
from FactorioHGNN import FactorioHGNN  # noqa: E402
from RunConfig import Config  # noqa: E402

STOP_PLAY_FILE = ".stop_play"
PLAY_STATE_FILE = "play_state.json"  # the dashboard's Play section reads it
PLAY_SLOT = 999  # ports GAME_PORT/RCON_PORT + 999 and factorio_data/actor_999: clear of training's actors 0..N

# run_episode stops on train_dqn.should_stop(), which looks for STOP_TRAIN_FILE. Pointed at our own file in this
# process only, so Stop Play ends play and Stop Train ends training, each without the other
T.STOP_TRAIN_FILE = STOP_PLAY_FILE


class PlayLink:
    """run_episode's link with nothing behind it: the weights are loaded once and nothing is sent anywhere."""

    def sync(self, model):
        pass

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
    'policy_net' if it has none (weight_average.py).
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj
    if isinstance(obj, dict) and "policy_net" in obj:
        state = obj["average"]["net"] if obj.get("average") else obj["policy_net"]
    model = FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM)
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
    print(f"[Play] Weights: {weights} (saved {time.strftime('%d.%m. %H:%M', time.localtime(os.path.getmtime(weights)))}), "
          f"epsilon {args.epsilon}, looks at {model.cell_view}x{model.cell_view} tiles to pick one")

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

    link = PlayLink()
    played, results = 0, []
    try:
        while not T.should_stop() and (args.episodes <= 0 or played < args.episodes):
            target_save = maps.get_next_map()
            print(f"\n[Play] Map {target_save}")

            def on_step(t, epsilon, episode_reward, info, done):
                if t % 50 == 0 or done:
                    print(f"[Play] step {t + 1}/{cfg.MAX_TIMESTEPS}  reward {episode_reward:.2f}", flush=True)
                    write_state(weights=weights, map=target_save, step=t + 1, max_steps=cfg.MAX_TIMESTEPS,
                                reward=round(episode_reward, 2), episodes=played, join=join,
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
            results.append({"map": target_save, "steps": steps, "reward": round(reward, 2),
                            "working": m["working_machines_final"], "edges": m["functional_edges_final"],
                            "production": m["production_weighted"]})
            print(f"[Play] Episode {played} done on {target_save}: reward={reward:.2f}, "
                  f"working={m['working_machines_final']}, edges={m['functional_edges_final']}, "
                  f"production={m['production_weighted']}, failed={m['failed_action_rate']:.2%}\n"
                  f"    top failures: {m['top_failure_reasons']}", flush=True)
            write_state(weights=weights, map=target_save, step=steps, max_steps=cfg.MAX_TIMESTEPS,
                        reward=round(reward, 2), episodes=played, join=join, backend=cfg.SERVER_BACKEND,
                        last=results[-1])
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
