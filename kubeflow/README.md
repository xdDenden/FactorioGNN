# Training on Kubeflow (run 1: one notebook, 25–30 actors)

Everything runs in one Kubeflow notebook: the learner on the notebook's GPU, every actor as a process,
and each actor's Factorio server as a normal program started by the actor. Pods can't run Docker, so the
actors use `SERVER_BACKEND = "process"` instead of one Docker container per actor. That backend uses the
same files, flags and mods as the `factoriotools/factorio:2.0.72` container. Mac and Windows keep using Docker
(the default).

## What is where

| | |
|---|---|
| `kubeflow/setup.sh` | one-time setup: Python environment, PyTorch with CUDA, packages, Factorio headless, checks |
| `kubeflow/dashboard.sh` | starts/stops the dashboard; training started from it runs without Docker |
| `kubeflow/usage.sh` | CPU (incl. throttling), memory, shared memory, disk, servers, GPU: how many actors fit |
| `~/venvs/factoriognn` | the Python environment (on the workspace volume, survives restarts) |
| `~/factorio` | Factorio headless 2.0.72 |
| `~/FactorioGNN/logs/dashboard.log` | output of the dashboard and of the training it starts |

## 1. Get the code into the notebook

On your own computer: commit and push the `Kubeflow` branch. Then in the notebook's terminal:

```bash
git clone -b Kubeflow https://github.com/xdDenden/FactorioGNN.git ~/FactorioGNN
```
```bash
bash ~/FactorioGNN/kubeflow/setup.sh
```

The first run takes a few minutes (PyTorch is about 3 GB). Later code changes: `cd ~/FactorioGNN && git pull`.

## 2. Smoke test (fits the small test notebook)

Two actors, 60-step episodes. Every episode restarts the servers, so a few minutes test the whole path:

```bash
cd ~/FactorioGNN && FGNN_SERVER_BACKEND=process FGNN_NUM_ACTORS=2 FGNN_MAX_TIMESTEPS=60 ~/venvs/factoriognn/bin/python train_dqn.py
```

Good signs: `Server is ONLINE and responding`, then `Episode N done` lines. Stop with Ctrl+C. It leaves a
run folder in `metrics/runs/`, which you can delete.

## 3. The notebook for run 1

Only one notebook can use the workspace volume at a time. So first delete the test notebook in
*Notebooks*: the volume and everything on it stay. Then create a new notebook:

| Field | Value |
|---|---|
| Name | e.g. `factoriognn-train` |
| Type / image | JupyterLab, `kubeflownotebookswg/jupyter-pytorch-full:v1.8.0` (CUDA PyTorch comes from setup.sh) |
| Minimum CPU | **40** |
| Minimum memory | **64** Gi |
| GPUs | 1, NVIDIA Shared 80GB |
| Workspace volume | **Attach existing volume**: the one the test notebook used (`kubectl get pvc` lists it) |
| Advanced options | **Enable Shared Memory** on |

Rough sizing: each actor with its server needs about 1.3 CPUs and 1.5 GiB. The learner needs about
4 CPUs and 10 GiB. 28 actors ≈ 40 CPUs / 52 GiB.

## 4. Dashboard

```bash
bash ~/FactorioGNN/kubeflow/dashboard.sh start
```

It prints the link: `https://kubeflow.fh-swf.cloud/notebook/<namespace>/<notebook>/proxy/8501/`
(with the trailing slash). That goes through the notebook's own Jupyter (jupyter-server-proxy, which
setup.sh installs). If the link gives a 404, stop and start the notebook once so Jupyter loads the proxy,
then start the dashboard again.

Training is started, stopped and configured in the dashboard as at home. The dashboard keeps running when
you close the browser or the terminal. `dashboard.sh stop` ends only the dashboard, never a running training.

## 5. Scaling to 25–30 actors

Go up in steps, so a limit shows before it costs a run:

1. In the dashboard, set `NUM_ACTORS` to **8**, start, wait until all servers are online, then:
   ```bash
   bash ~/FactorioGNN/kubeflow/usage.sh
   ```
2. Stop, set **16**, start, check again. Then **28**. Training continues from the autosave each time.

What to watch:

- **CPU throttled** above ~20% of periods: the actors want more CPU than the notebook has. Use fewer
  actors or a notebook with more CPUs.
- **Memory** near the limit: Kubernetes kills the whole notebook at the limit (everything stops, and the
  autosave is the restart point). Keep 10–15% free.
- **Dashboard bottleneck label / learner waiting share:** with `MAX_REPLAY_RATIO = 8`, more actors only
  help while the learner keeps up. The GPU is shared with other users (others were already using 25 GB and
  83% of it during the checks), so its speed varies. If the learner never waits and the replay ratio stays
  below the cap, the GPU is the limit, not the actors.
- **Afterwards:** the *Health* preset in the dashboard's metrics shows the UTD ratio, the learner's time per
  update and its waiting share over the whole run (from `metrics/runs/<run>/learner.csv`, a row every 30 s).
  A stretch where UTD drops below the cap while the time per update rises = the shared GPU was busy.
- **Shm** (`/dev/shm`): PyTorch's shared memory (the policy weights the actors read). It must not fill up.
## Notes

- **Stopping:** the dashboard's Stop button, or `touch ~/FactorioGNN/.stop_train`. Each actor stops its own
  Factorio server. If an actor crashes, its server is ended too (Linux parent-death signal).
- **Security:** RCON and the game port listen on 127.0.0.1 only (`FACTORIO_BIND_ADDRESS`), so nothing is
  reachable from other pods on the cluster. Nobody can join the servers (empty whitelist).
- **Settings without editing `user_config.json`:** `FGNN_<FIELD>=value` overrides any `RunConfig` field
  for the dashboard, the training and every actor, e.g. `FGNN_NUM_ACTORS=28`.
- **Threads:** inside a pod, Python sees all cores of the node (e.g. 128) although the pod may only use 40.
  `train_dqn.py` reads the real limit and gives each actor 1 thread and the learner up to 4.
  Without a CPU limit (Mac/Windows) nothing changes.
- **Long runs:** if the notebook gets stopped (node maintenance, idle culling, memory limit), the training
  stops too and continues from the autosave when started again. For runs that should survive this on their
  own, the next step is a Kubernetes Job with the same setup.
