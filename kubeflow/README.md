# Training on Kubeflow: the extra notes

The steps themselves (setup, smoke test, Run 1 in one notebook, Run 2 as a cluster) are in the main README under
[Setting up on Kubeflow](../README.md#setting-up-on-kubeflow). This page has what doesn't fit there: the exact
notebook settings we use, what our cluster looks like, and what to do when something goes wrong.

## Where things are in a notebook

| | |
|---|---|
| `~/FactorioGNN` | the code (`git pull` for updates, in every notebook) |
| `~/venvs/factoriognn` | the Python environment (on the workspace volume, survives restarts) |
| `~/factorio` | Factorio headless 2.0.72 |
| `~/FactorioGNN/logs/dashboard.log` | output of the dashboard and of the training it starts |
| `~/FactorioGNN/logs/worker.log` | output of a worker (Run 2) |
| `~/.fgnn_cluster_key` | the cluster key (Run 2), never in git |

The smoke test restarts the servers every episode, so a few minutes test the whole path. It leaves a run folder
in `metrics/runs/`, which you can delete.

## Our cluster

Sizes below fit *our* university cluster; yours will differ.

- **GPU nodes** allow at most **16 CPUs per notebook**, which is not enough for 50+ actors. That's why Run 2 exists.
- **CPU nodes** (2× EPYC 7532, 128 threads each) have plenty of room for worker notebooks.
- **The GPU is shared** ("NVIDIA Shared 80GB"): during our checks others were already using 25 GB and 83% of it,
  so the learner's speed varies with what everyone else is doing.
- Rough sizing: each actor with its server needs about 1.3 CPUs and 1.5 GiB, the learner about 4 CPUs and
  10 GiB. 28 actors ≈ 40 CPUs / 52 GiB.

## Notebook settings

Only one notebook can use a workspace volume at a time: delete the test notebook first (the volume and everything
on it stay), then attach its volume to the new one (`kubectl get pvc` lists it).

**Run 1** (everything in one notebook):

| Field | Value |
|---|---|
| Name | e.g. `factoriognn-train` |
| Type / image | JupyterLab, `kubeflownotebookswg/jupyter-pytorch-full:v1.8.0` (CUDA PyTorch comes from setup.sh) |
| Minimum CPU | **40** |
| Minimum memory | **64** Gi |
| GPUs | 1, NVIDIA Shared 80GB |
| Workspace volume | **Attach existing volume** |
| Advanced options | **Enable Shared Memory** on |

**Run 2, learner:**

| Field | Value |
|---|---|
| Name | `factoriognn-learner` (the Service file expects this name, see below) |
| Image | as for Run 1 |
| CPU / memory | **10** CPUs, **24** Gi (stays under the 16 CPU limit) |
| GPUs | 1, NVIDIA Shared 80GB |
| Workspace volume | attach the existing one |

**Run 2, each worker** (its **own new volume**: a volume attaches to one node only):

| Field | Value |
|---|---|
| Name | e.g. `factoriognn-worker-1` |
| Image | as for the learner |
| CPU / memory | e.g. **40** CPUs, **64** Gi (≈29 actors). Bigger or smaller works too |
| GPUs | **none** (that puts it on a CPU node) |
| Workspace volume | new, 20 Gi |
| Advanced options | Enable Shared Memory on |

The dashboard link is `https://kubeflow.fh-swf.cloud/notebook/<namespace>/<notebook>/proxy/8501/` (with the
trailing slash).

## The learner's Service

`kubeflow/learner-service.yaml` gives the learner the fixed address `jimbo-hub:5555`. It selects the notebook
called `factoriognn-learner`; for another name change the `statefulset:` line. **Don't rename the Service to the
notebook's own name:** Kubeflow already uses that name for the notebook's Service (the browser link), and
`kubectl apply` would change that one instead.

Without permission to create Services: use the learner's pod IP (`hostname -i`, or the address the learner
prints when training starts) and update it after every restart.

## Good to know

- **Stopping:** the dashboard's Stop button, or `touch ~/FactorioGNN/.stop_train`. Each actor stops its own
  Factorio server. If an actor crashes, its server is ended too (Linux parent death signal). `worker.sh stop`
  waits up to 2 minutes, then ends the worker together with its actors and servers.
- **Threads:** the learner gets up to 4 CPU threads next to its actors, and up to 8 in CLUSTER_MODE (no actors
  next to it). Every actor gets 1. Without a CPU limit (Mac/Windows) nothing changes.
- **Long runs:** if the notebook gets stopped (node maintenance, idle culling, memory limit), the training stops
  too. Press **Resume** in the dashboard to finish that run from its autosave (same run id, settings and episode
  count); **Start Train** would start a new run and move the autosave to `old_runs/`. For runs that should survive
  this on their own, the next step would be a Kubernetes Job with the same setup.
- **After a run:** the *Health* preset in the dashboard's metrics shows the UTD ratio, the learner's time per
  update and its waiting share over the whole run (from `metrics/runs/<run>/learner.csv`, a row every 30 s).
  A stretch where UTD drops below the cap while the time per update rises = the shared GPU was busy.
- **Checking on things:** `bash kubeflow/worker.sh status` / `log` on a worker, `bash kubeflow/dashboard.sh
  status` / `log` on the learner, `bash kubeflow/usage.sh` in any notebook.

## What can go wrong

- **Dashboard link gives a 404:** stop and start the notebook once so Jupyter loads jupyter-server-proxy, then
  start the dashboard again.
- **Worker log says the code differs:** `git pull` in both notebooks, start the worker again. (Comments don't
  count, only code changes do.)
- **Learner rejected the key:** run `worker.sh setkey` again with the learner's current key.
- **Worker can't reach the learner:** it keeps waiting and says so every 5 minutes. Check the address
  (`kubectl get svc`, the learner's log) and run the network test (`kubeflow/nettest.py`). "Connected, but the
  learner does not answer" means a pod IP instead of the Service: Istio holds back traffic on ports it doesn't
  know are plain TCP.
- **Network test times out or is refused with the right address:** the namespace blocks pod-to-pod traffic. Ask
  the cluster admins to allow TCP port 5555 between the namespace's notebooks (Istio AuthorizationPolicy).
- **Learner notebook restarts:** the workers notice within 30 s, stop their actors and wait. Press **Resume** in
  the dashboard; it continues the run from its autosave and the workers join by themselves (after a `git pull`,
  restart them too).
- **Worker notebook disappears:** after 60 s without heartbeat the learner counts its actors as gone. Episodes
  they were playing are lost (their replay data until then is kept). If one of them was an eval-only actor
  (`EVAL_ACTORS`), the next actor that joins takes over that role.
- **Memory near the limit:** Kubernetes kills the whole notebook at the limit (everything stops, the autosave
  is the restart point). Keep 10–15% free.
