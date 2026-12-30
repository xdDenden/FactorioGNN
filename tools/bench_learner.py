"""
(Written entirely by Claude, not by me!)
Learner speed benchmark: times one gradient update part by part, without Factorio or actors.

    python tools/bench_learner.py                       # synthetic replay, small + large factory
    python tools/bench_learner.py --replay autosave.pth # real sequences from a checkpoint (its autosave_buffer/)
    python tools/bench_learner.py --device cpu          # force a device

Run it on each machine and compare the tables: it shows whether the time goes into the CPU (Python, batch
building), the copy to the GPU, or the GPU itself.
"""
import argparse, os, platform, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import dqn_update as T
import replay as R
from FactorioHGNN import FactorioHGNN, FEATURE_DIM
from RunConfig import Config
from mappings import CONNECT, ID_TO_ITEM
N_ITEMS = len(ID_TO_ITEM)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def synthetic_seqs(count, nodes, edges, cfg, rng):
    """Sequences shaped like the real ones (one-hot node features, few hyperedges per node, real mask layout)."""
    L = cfg.BURN_IN + cfg.SEQ_LEN + cfg.N_STEP
    n_act = CONNECT + bool(cfg.CONNECT_ACTION)
    out = []
    for _ in range(count):
        st_nodes, st_H, st_masks = [], [], []
        for _ in range(L):
            n = max(2, int(nodes * rng.uniform(0.8, 1.0)))
            e = max(2, int(edges * rng.uniform(0.8, 1.0)))
            x = torch.zeros(n, FEATURE_DIM)
            x[:, :8] = torch.rand(n, 8)
            for k in range(4):
                x[torch.arange(n), 8 + torch.randint(0, FEATURE_DIM - 8, (n,))] = 1.0
            H = torch.zeros(n, e, dtype=torch.bool)
            H[torch.arange(n), torch.randint(0, e, (n,))] = True            # grid cell
            for _ in range(3):
                H[torch.randint(0, n, (n,)), torch.randint(0, e, (n,))] = True  # functional edges
            am = np.ones(n_act, bool); im = rng.random((n_act, N_ITEMS)) < 0.3; sm = rng.random((n_act, 289)) < 0.5
            isp = {(3, int(i)): rng.random(289) < 0.2 for i in rng.choice(N_ITEMS, 12, replace=False)}
            isp.update({(4, int(i)): rng.random(289) < 0.05 for i in rng.choice(N_ITEMS, 8, replace=False)})
            irot = {int(i): rng.random((4, 289)) < 0.2 for i in list(k[1] for k in isp if k[0] == 3)[:4]}
            st_nodes.append(R.pack_sparse(x.half()))
            st_H.append(R.pack_H(H))
            masks = (am, im, sm, isp, irot)
            if n_act > CONNECT:
                sides = {int(i): rng.random((4, 289)) < 0.2 for i in rng.choice(N_ITEMS, 4, replace=False)}
                isp.update({(CONNECT, i): s.any(0) for i, s in sides.items()})
                masks += (sides,)
            st_masks.append(R.pack_masks(masks))
        acts = []
        for _ in range(L):
            a = int(rng.integers(0, n_act))
            acts.append((a, int(rng.integers(0, N_ITEMS)), int(rng.integers(0, 4)), int(rng.integers(0, 289))))
        out.append({"v": R.SEQ_FORMAT_VERSION, "nodes": st_nodes, "H": st_H, "masks": st_masks,
                    "actions": torch.tensor(acts), "rewards": torch.rand(L) * 0.1,
                    "h0": torch.zeros(1, cfg.LSTM_HIDDEN_DIM), "c0": torch.zeros(1, cfg.LSTM_HIDDEN_DIM),
                    "burn_in": cfg.BURN_IN, "train_len": cfg.SEQ_LEN})
    return out


def timed_update(policy, target, opt, seqs, cfg, dev, parts):
    """Times batch building and the unroll on their own, then a full dqn_update.sequence_update; the rest of the
    update (targets, masked greedy value, losses, backward, optimizer step) is the difference."""
    t = time.perf_counter
    sync(dev); t0 = t()
    batch = T.build_sequence_batch(T.pack_batch(seqs, cfg), dev)
    sync(dev); t1 = t()
    with torch.no_grad():
        T.unroll(policy, batch, cfg.BURN_IN)
        T.unroll(target, batch, cfg.BURN_IN)
    sync(dev); t2 = t()
    T.sequence_update(policy, target, opt, seqs, cfg, dev)
    sync(dev); t3 = t()
    build, unroll, full = t1 - t0, t2 - t1, t3 - t2
    parts["build batch + adjacency"].append(build)
    parts["graph encoder + LSTM unroll (x2 nets)"].append(unroll)
    parts["targets, losses, backward, step"].append(max(0.0, full - build - unroll))
    parts["TOTAL per update"].append(full)
    return batch


def in_training(policy, target, opt, draw, cfg, dev, count):
    """
    How the learner really does it (train_dqn.learner_loop): the next batch is packed while the GPU works on the last one.
    ms per update: (all of it, packing on the CPU, handing it to the GPU, waiting for the GPU). If the last one is ~0 the CPU
    sets the pace, otherwise the GPU does. (Handing over takes longer too when the GPU has enough to do already.)
    """
    t, spent, last = time.perf_counter, [0.0, 0.0, 0.0], None
    sync(dev); start = t()
    for _ in range(count):
        t0 = t(); packed = T.pack_batch(draw(), cfg)
        t1 = t(); update = T.start_update(policy, target, opt, packed, cfg, dev)
        t2 = t()
        if last is not None:
            last.result()
        last = update
        spent = [a + b for a, b in zip(spent, (t1 - t0, t2 - t1, t() - t2))]
    last.result()
    return [1000 * x / count for x in (t() - start, *spent)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", help="checkpoint with a replay buffer (autosave.pth)")
    ap.add_argument("--device", help="cuda / mps / cpu (default: what training would use)")
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads for torch (default: what the cluster learner uses in a pod, else all)")
    args = ap.parse_args()

    # Same thread count as the training learner (train_dqn.limit_threads_to_container(learner_only=True)): in a
    # pod torch would otherwise start one thread per NODE core (64+) under a ~12-CPU quota and get throttled,
    # which makes the CPU part of building a batch look several times slower than it is in training
    from run_metrics import container_cpu_limit
    limit = container_cpu_limit()
    if args.threads:
        torch.set_num_threads(args.threads)
    elif limit < (os.cpu_count() or 1):
        torch.set_num_threads(max(1, min(8, limit - 2)))

    cfg = Config()
    if args.device:
        dev = torch.device(args.device)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"python {platform.python_version()} | torch {torch.__version__} | {platform.system()} {platform.machine()} | "
          f"cpu threads {torch.get_num_threads()} (CPU limit {limit}) | device {dev}"
          + (f" ({torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda})" if dev.type == "cuda" else ""))
    if dev.type == "cpu" and not args.device:
        print(f"!! No GPU in use (torch {torch.__version__}, {'CUDA ' + torch.version.cuda if torch.version.cuda else 'CPU-only build'}). "
              "With an NVIDIA card this PyTorch can't use it and training runs on the CPU.")
        # Kubeflow: plain `python3` is Jupyter's own Python (CPU torch); the training venv from setup.sh has CUDA
        venv_python = os.path.expanduser("~/venvs/factoriognn/bin/python")
        if os.path.exists(venv_python) and not os.path.samefile(sys.executable, venv_python):
            print(f"!! This is {sys.executable}, not the training venv. Run: {venv_python} tools/bench_learner.py")
    seqs_per_batch = max(1, cfg.BATCH_SIZE // cfg.SEQ_LEN)
    rng = np.random.default_rng(0); random.seed(0); torch.manual_seed(0)

    if args.replay:
        ckpt = torch.load(args.replay, weights_only=False)
        cfg.CONNECT_ACTION = len(ckpt["policy_net"]["action_head.2.bias"]) > CONNECT  # what's in the file, not in the settings
        if "memory" in ckpt:  # before Dec 14 2026 the buffer was inside the file
            buf = list(ckpt["memory"])
        else:                 # now it's in parts next to it (checkpoints._save_buffer)
            import checkpoints
            buf = (checkpoints._load_buffer(args.replay) or ([], None))[0]
        buf = [s for s in buf if isinstance(s, dict) and s.get("v") == R.SEQ_FORMAT_VERSION]
        cases = [(f"replay {os.path.basename(args.replay)} ({len(buf)} sequences)", buf)]
    else:
        cases = [("small factory (40 nodes x 80 hyperedges)", synthetic_seqs(24, 40, 80, cfg, rng)),
                 ("large factory (250 nodes x 1200 hyperedges)", synthetic_seqs(24, 250, 1200, cfg, rng))]

    for name, buf in cases:
        buf = [R.flatten_sequence(q) for q in buf]  # as the replay stores them
        policy, target = (FactorioHGNN(hidden_dim=cfg.HIDDEN_DIM, lstm_hidden_dim=cfg.LSTM_HIDDEN_DIM,
                                       cell_view=cfg.CELL_VIEW, n_actions=CONNECT + bool(cfg.CONNECT_ACTION)).to(dev)
                          for _ in range(2))
        target.load_state_dict(policy.state_dict())
        opt = torch.optim.Adam(policy.parameters(), lr=cfg.LR)
        parts = {k: [] for k in ("build batch + adjacency", "graph encoder + LSTM unroll (x2 nets)",
                                 "targets, losses, backward, step", "TOTAL per update")}
        for i in range(args.updates + 3):
            b = timed_update(policy, target, opt, random.sample(buf, min(seqs_per_batch, len(buf))), cfg, dev, parts)
            if i < 3:  # warm-up (kernel compilation, allocator)
                for v in parts.values():
                    v.clear()
        G, N, E = b["graph_shape"]  # graphs, max nodes, max hyperedges
        mb = (b["X"].numel() + G * N * N) * 4 / 1e6  # node features + adjacency
        print(f"\n{name}: {seqs_per_batch} sequences/update, {G} graphs of up to {N} nodes x {E} hyperedges "
              f"(X + A = {mb:.0f} MB) on {dev}")
        for k, v in parts.items():
            print(f"  {k:38s} {1000 * np.median(v):8.1f} ms")
        total, pack, hand, wait = in_training(policy, target, opt, lambda: random.sample(buf, min(seqs_per_batch, len(buf))),
                                              cfg, dev, max(10, args.updates))
        print(f"  {'IN TRAINING, one after the other':38s} {total:8.1f} ms = {1000 / total:.1f} updates/s "
              f"(CPU packs {pack:.1f}, hands over {hand:.1f}, waits for the GPU {wait:.1f})")


if __name__ == "__main__":
    main()
