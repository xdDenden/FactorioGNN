# Training on Kubeflow

Run 1 (sections 1–5): everything in one notebook. Run 2 (section 6): the learner in a small GPU notebook
and the actors in any number of CPU notebooks, because GPU nodes allow at most 16 CPUs per notebook.

## Run 1: one notebook, 25–30 actors

Everything runs in one Kubeflow notebook: the learner on the notebook's GPU, every actor as a process,
and each actor's Factorio server as a normal program started by the actor. Pods can't run Docker, so the
actors use `SERVER_BACKEND = "process"` instead of one Docker container per actor. That backend uses the
same files, flags and mods as the `factoriotools/factorio:2.0.72` container. Mac and Windows keep using Docker
(the default).

## What is where

| | |
|---|---|
| `kubeflow/setup.sh` | one time setup: Python environment, PyTorch with CUDA, packages, Factorio headless, checks |
| `kubeflow/dashboard.sh` | starts/stops the dashboard; training started from it runs without Docker |
| `kubeflow/worker.sh` | run 2: worker notebooks (actors for a learner in another notebook), cluster key |
| `kubeflow/nettest.py` | run 2: can the notebooks reach each other, how fast |
| `kubeflow/learner-service.yaml` | run 2: fixed address `jimbo-hub:5555` for the learner |
| `kubeflow/usage.sh` | CPU (incl. throttling), memory, shared memory, disk, servers, GPU: how many actors fit |
| `~/venvs/factoriognn` | the Python environment (on the workspace volume, survives restarts) |
| `~/factorio` | Factorio headless 2.0.72 |
| `~/FactorioGNN/logs/dashboard.log` | output of the dashboard and of the training it starts |

## 1. Get the code into the notebook

In the notebook's terminal:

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

Obviously this sizing will be different on your cluster, therefore rough sizing: each actor with its server needs about 1.3 CPUs and 1.5 GiB. The learner needs about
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
  Factorio server. If an actor crashes, its server is ended too (Linux parent death signal).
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

## 6. Run 2: learner on a GPU node, actors in CPU notebooks

GPU nodes at my university allow at most 16 CPUs per notebook, which is not enough for 50+ actors. The CPU nodes (2× EPYC 7532,
128 threads each) have room. So the run is split:

```
learner notebook (GPU node)                     worker notebooks (CPU nodes), 1..n, start/stop any time
  1 GPU, 8–12 CPUs, ~24 Gi                        e.g. 40 CPUs, 64 Gi each -> ~29 actors
  train_dqn.py with CLUSTER_MODE on               bash kubeflow/worker.sh start jimbo-hub:5555
  dashboard, autosaves, metrics/runs/...   <----  replay data, episode rows, live status
                                           ---->  new weights, "stop"
```

- The learner keeps accepting data from new workers during the whole run. Start another worker notebook and
  it joins within seconds; delete one and its actors just disappear from the dashboard.
- Each worker picks its number of actors from its own CPUs and memory (about 1.3 CPUs + 1.5 GiB per actor,
  1 CPU and 2 GiB stay free). `FGNN_WORKER_ACTORS=20 bash kubeflow/worker.sh start` fixes it instead.
- Run length is **RUN_TOTAL_EPISODES** (dashboard form): training episodes of the whole run, whoever plays
  them. 0 = until you press Stop. `NUM_ACTORS` and `NUM_EPISODES` don't matter for the learner in this mode.
- Actor IDs are handed out by the learner (0, 1, 2, ... in joining order). Exploration floors are spread over
  the IDs with the golden ratio, so any number of actors covers the whole range. A worker that joins late
  starts its epsilon decay at the current average of the others, not at 1.0.
- The workers' settings (episode length, epsilon, rewards, model) come from the learner. Only machine
  settings (Factorio binary, ports, actor count) are their own. Worker and learner must have the same code
  (`git pull` in each): a worker with different training code is refused with a message.

### 6.1 Learner notebook


| Field | Value |
|---|---|
| Name | e.g. `factoriognn-learner` |
| Image | as before |
| CPU / memory | **10** CPUs, **24** Gi (stays under the 16 CPU limit) |
| GPUs | 1, NVIDIA Shared 80GB |
| Workspace volume | attach the existing one |

Then in its terminal:

```bash
cd ~/FactorioGNN && git pull && bash kubeflow/dashboard.sh start
```
```bash
bash ~/FactorioGNN/kubeflow/worker.sh key
```

The second command creates the **cluster key** (once) and shows it. Workers need it to connect; without it
the learner refuses every connection. It stays in `~/.fgnn_cluster_key`, never in git.

**Fixed address for the learner** (recommended, the pod IP changes with every restart). The file assumes the
learner notebook is called `factoriognn-learner`; otherwise change the `statefulset:` line in
`kubeflow/learner-service.yaml`. Don't rename the Service to the notebook's name: Kubeflow already uses that
name for the notebook's own Service (the browser link), and `kubectl apply` would change that one instead.

```bash
kubectl auth can-i create services
```
```bash
kubectl apply -f ~/FactorioGNN/kubeflow/learner-service.yaml
```

Workers then use `jimbo-hub:5555`. If you may not create Services, use the learner's pod IP
(`hostname -i`, or the address the learner prints when training starts) and update it after restarts.

### 6.2 Worker notebooks

Each worker notebook needs its **own new volume** (a volume attaches to one node only). Create a notebook:

| Field | Value |
|---|---|
| Name | e.g. `factoriognn-worker-1` |
| Image | as for the learner |
| CPU / memory | e.g. **40** CPUs, **64** Gi (≈29 actors). Bigger or smaller works too |
| GPUs | **none** (that puts it on a CPU node) |
| Workspace volume | new, 20 Gi |
| Advanced options | Enable Shared Memory on |

In its terminal, once:

```bash
git clone -b Kubeflow https://github.com/xdDenden/FactorioGNN.git ~/FactorioGNN && bash ~/FactorioGNN/kubeflow/setup.sh
```
```bash
bash ~/FactorioGNN/kubeflow/worker.sh setkey
```

`setkey` asks for the key that `worker.sh key` showed on the learner (paste, Enter; it is not displayed).

### 6.3 Test the connection (once, before the first run)

Kubeflow puts a network proxy (Istio) next to each notebook, which can block traffic between notebooks. On
the learner (keep it running):

```bash
python3 ~/FactorioGNN/kubeflow/nettest.py serve
```

On a worker, the line `serve` printed (address and a test key):

```bash
python3 ~/FactorioGNN/kubeflow/nettest.py check <address> <test key>
```

Expect `OK`, a round trip of a few ms, and well above 25 MB/s upload. With the Service, check
`jimbo-hub:5555` too. If it fails with a timeout or connection refused although the address is
right, the namespace blocks pod to pod traffic: ask the cluster admins to allow TCP port 5555 between the
notebooks of the namespace (Istio AuthorizationPolicy).

### 6.4 Running

1. Learner dashboard: tick **CLUSTER_MODE**, set **RUN_TOTAL_EPISODES**, save, start the training. The log
   shows `Learner listening on port 5555`. Without workers it waits.
2. Each worker:
   ```bash
   bash ~/FactorioGNN/kubeflow/worker.sh start jimbo-hub:5555
   ```
   The worker stays on standby: when a run ends it waits for the next one and joins it by itself. Later
   `bash ~/FactorioGNN/kubeflow/worker.sh start` remembers the address.
3. The dashboard's *Overall Progress* shows the run's episodes and a **Cluster Workers** table (actors per
   worker, last heartbeat). One tab per playing actor.
4. **Stop:** the dashboard's Stop button ends the run everywhere: workers hear it within 5 s, their actors
   finish and stop their servers, the learner saves. `worker.sh stop` takes only that worker out of the run.

`bash kubeflow/worker.sh status` / `log` on a worker; `bash kubeflow/usage.sh` works in both notebooks.

### What can go wrong

- **Worker log says the code differs:** `git pull` in both notebooks, start the worker again.
- **Learner rejected the key:** run `worker.sh setkey` again with the learner's current key.
- **Worker can't reach the learner:** it keeps waiting and says so every 5 minutes. Check the address
  (`kubectl get svc`, the learner's log) and run the network test.
- **Learner notebook restarts:** the workers notice within 30 s, stop their actors and wait. Start the
  training in the dashboard again; it continues from the autosave and the workers join by themselves.
- **Worker notebook disappears:** after 60 s without heartbeat the learner counts its actors as gone.
  Episodes they were playing are lost (their replay data until then is kept). If it was the actor that
  plays the greedy evaluations, the next actor that joins takes over.
- **Threads:** in CLUSTER_MODE the learner uses up to 8 CPU threads (it has no actors next to it).
