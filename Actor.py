"""
One actor's Factorio server: start it, wait until the mod answers, load a map, stop it.

Every actor has its own folder factorio_data/actor_<id>/ (saves, config, mods: a fresh copy of rcon_bridge/),
its own ports (RCON_PORT + id, GAME_PORT + id) and, per episode, a fresh server with the episode's map.
Restarting the server for every episode is slower than /reset, but nothing can leak from one map into the next.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from environment import FactorioEnv
from RunConfig import Config
TEMPLATE_PATH = os.path.abspath("./server-settings.json")
SAVE_TIMEOUT_SEC = 30.0  # save_game: normally the file is there after ~0.1 s


class ActorWorker:
    def __init__(self, actor_id, cfg=None):
        """actor_id: per machine (a cluster worker numbers its actors from 0). cfg: the run's Config."""
        self.cfg = cfg if cfg is not None else Config()
        self.actor_id = actor_id
        self.rcon_port = int(self.cfg.RCON_PORT) + actor_id
        self.game_port = int(self.cfg.GAME_PORT) + actor_id
        self.container_name = f"factorio_actor_{self.actor_id}"

        self.base_dir = os.path.abspath(f"./factorio_data/actor_{self.actor_id}")
        self.save_dir = os.path.join(self.base_dir, "saves")
        self.config_dir = os.path.join(self.base_dir, "config")

        self.container = None  # Docker backend: the running container
        self.server_proc = None  # process backend: the running Factorio server (subprocess.Popen)
        self.env = None

    def spin_up_container(self, new_game=True):
        """
        Starts this actor's Factorio server and waits until the rcon_bridge mod answers.
        new_game=False: the save in the folder is a game to go on with (load_game), so nothing may /reset it.
        cfg.SERVER_BACKEND picks how:
          "docker"  - one factoriotools/factorio container per actor (Mac/Windows, Docker Desktop).
          "process" - the Factorio headless binary as a child process (Kubernetes pods, any Linux box without
                      Docker). Same files, same flags and the same mods as the container, see _start_process.
        Both use the actor's folder factorio_data/actor_<id>/ as Factorio's data folder.
        """
        cfg = self.cfg
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.config_dir, exist_ok=True)

        # A fresh copy of the mod every time, so an edited control.lua is live with the next episode
        actor_mods_dir = os.path.join(self.base_dir, "mods")
        os.makedirs(actor_mods_dir, exist_ok=True)
        source_mod_dir = os.path.abspath("./rcon_bridge")
        target_mod_dir = os.path.join(actor_mods_dir, "rcon_bridge")
        if os.path.exists(target_mod_dir):
            shutil.rmtree(target_mod_dir)
        shutil.copytree(source_mod_dir, target_mod_dir, ignore=shutil.ignore_patterns("__pycache__", "*.py"))

        # The RCON password has to be in place before the server boots (the image reads config/rconpw)
        rconpw_path = os.path.join(self.config_dir, "rconpw")
        with open(rconpw_path, "w") as f:
            f.write(cfg.RCON_PASSWORD)

        with open(TEMPLATE_PATH) as f:
            server_settings = json.load(f)

        server_settings["name"] = f"Factorio_RL_Actor_{self.actor_id}"
        if cfg.SERVER_BACKEND == "process":
            # No LAN broadcast from a shared cluster node; the server is only reached over RCON on localhost
            server_settings["visibility"] = {"public": False, "lan": False}

        with open(os.path.join(self.config_dir,"server-settings.json"), "w") as f:
            json.dump(server_settings, f, indent=2)

        if cfg.SERVER_BACKEND == "process":
            self._start_process(cfg)
        else:
            self._start_docker()

        self._wait_until_ready(cfg, new_game)

    # ------------------------------------------------------------------ process backend
    def _start_process(self, cfg):
        """
        Runs Factorio headless as a child process, set up exactly like the factoriotools/factorio:2.0.72
        container does it (its docker-entrypoint.sh): the actor folder is Factorio's write-data folder,
        mods from <actor>/mods with the same mod list (base + the Space Age DLC mods the image enables via
        DLC_SPACE_AGE=true + rcon_bridge), settings from <actor>/config, the map from <actor>/saves.
        Differences on purpose: RCON and the game port listen on 127.0.0.1 only (other users of the cluster
        can't reach them), and nobody can join (empty whitelist), as with the container.
        """
        binary = os.path.abspath(os.path.expanduser(cfg.FACTORIO_BINARY))
        if not os.path.isfile(binary):
            raise FileNotFoundError(
                f"[actor {self.actor_id}] Factorio headless not found at {binary}. Download it with "
                f"kubeflow/setup.sh or set FACTORIO_BINARY (env FGNN_FACTORIO_BINARY).")
        self._stop_process()  # a server left over from an earlier start of this actor

        # Factorio's own config: where its data is (read-data = the install, write-data = this actor's folder).
        # Without it, all servers would share the install folder and refuse to start next to each other (lock file).
        config_ini = os.path.join(self.config_dir, "config.ini")
        with open(config_ini, "w") as f:
            f.write("[path]\nread-data=__PATH__executable__/../../data\n"
                    f"write-data={self.base_dir}\n\n[other]\ncheck-updates=false\n")

        # Same mods as the container: docker-dlc.sh enables the three DLC mods, the save needs them
        mods_dir = os.path.join(self.base_dir, "mods")
        mod_list = {"mods": [{"name": m, "enabled": True}
                             for m in ("base", "elevated-rails", "quality", "space-age", "rcon_bridge")]}
        with open(os.path.join(mods_dir, "mod-list.json"), "w") as f:
            json.dump(mod_list, f, indent=2)

        whitelist = os.path.join(self.config_dir, "server-whitelist.json")
        with open(whitelist, "w") as f:
            f.write("[]")

        saves = sorted(n for n in os.listdir(self.save_dir) if n.endswith(".zip") and not n.endswith(".tmp.zip"))
        if not saves:
            raise FileNotFoundError(f"[actor {self.actor_id}] no map in {self.save_dir}")

        bind = cfg.FACTORIO_BIND_ADDRESS
        cmd = [binary,
               "--config", config_ini,
               "--bind", f"{bind}:{self.game_port}",
               "--rcon-bind", f"{bind}:{self.rcon_port}",
               "--rcon-password", cfg.RCON_PASSWORD,
               "--server-settings", os.path.join(self.config_dir, "server-settings.json"),
               "--server-whitelist", whitelist, "--use-server-whitelist",
               "--mod-directory", mods_dir,
               "--start-server", os.path.join(self.save_dir, saves[-1])]

        print(f"[actor {self.actor_id}] Starting Factorio server (process) on RCON port {self.rcon_port}...")
        self._server_log_path = os.path.join(self.base_dir, "server-stdout.log")
        log = open(self._server_log_path, "w")
        try:
            self.server_proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                cwd=self.base_dir, preexec_fn=_die_with_parent)
        finally:
            log.close()  # the child keeps its own handle

    def _stop_process(self):
        proc, self.server_proc = self.server_proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()  # Factorio quits cleanly on SIGTERM
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    # ------------------------------------------------------------------ docker backend
    def _start_docker(self):
        import docker  # only needed for this backend (not installed on Kubernetes)
        client = docker.from_env()

        # A container with our name left over from a crashed run would block the name and the ports
        try:
            old_container = client.containers.get(self.container_name)
            old_container.stop(timeout=3)
            old_container.remove(force=True)
            time.sleep(1)
        except docker.errors.NotFound:
            pass  # no leftover container from a previous run, which is the normal case ^^
        except docker.errors.APIError as e:
            if e.response.status_code != 409:  # 409 = it's already being removed
                print(f"[actor {self.actor_id}] Cleanup warning: {e}")

        print(f"[actor {self.actor_id}] Spinning up container on port {self.rcon_port}...")

        # Heads-up: a bare host port publishes on ALL network interfaces, so anyone on the same network can reach
        # this RCON port (and the password is in the repo). See "Security" in the README.
        self.container = client.containers.run(
            "factoriotools/factorio:2.0.72",
            name=self.container_name,
            ports={
                '27015/tcp': self.rcon_port,
                '34197/udp': self.game_port
            },
            volumes={self.base_dir: {'bind': '/factorio', 'mode': 'rw'}},
            detach=True,
            remove= False
            )

    # ------------------------------------------------------------------ both backends
    def _server_exited(self):
        if self.server_proc is not None:
            return self.server_proc.poll() is not None
        if self.container is not None:
            self.container.reload()
            return self.container.status == 'exited'
        return False

    def _server_logs(self):
        if self.server_proc is not None or getattr(self, "_server_log_path", None):
            try:
                with open(self._server_log_path, errors="replace") as f:
                    return "".join(f.readlines()[-80:])
            except OSError as e:
                return f"(no log: {e})"
        return self.container.logs().decode('utf-8')

    def _wait_until_ready(self, cfg, new_game=True):
        """
        Polls until the mod itself answers (/char_info returns JSON), which is later than "RCON accepts
        connections": the save has to be loaded and the mod initialised first. Raises with the server's last log
        lines if it doesn't get there in ~2.5 minutes or the server exits.
        A fresh map has no character before the first /reset. A saved game (new_game=False) has one, and /reset
        would kill it.
        """
        print(f"[actor {self.actor_id}] Waiting for Factorio server to boot...")
        time.sleep(8)  # never ready earlier than that, no point hammering it

        import rcon_bridge.rcon_bridge as bridge

        max_retries = 60
        server_ready = False
        last_error = ""

        for attempt in range(max_retries):
            if self._server_exited():
                last_error = "Server crashed/exited prematurely."
                break

            time.sleep(2)
            test_receiver = None

            try:
                test_receiver = bridge.Rcon_reciever(cfg.RCON_HOST, cfg.RCON_PASSWORD, self.rcon_port)
                test_receiver.connect()

                # The raw reply, not char_info(): we want to see what Factorio actually says while booting
                if new_game:
                    test_receiver.reset()
                    time.sleep(2)
                raw_response = test_receiver._send_command_with_retry("/char_info")

                # Empty reply / unknown command / not JSON yet: all normal while the save and the mod load
                if not raw_response or raw_response.strip() == "":
                    last_error = "RCON alive but game still initializing"
                    continue

                if "Unknown command" in raw_response:
                    last_error = "Mod not ready yet"
                    continue

                try:
                    json.loads(raw_response)
                except json.JSONDecodeError:
                    last_error = f"Non-JSON response (still booting): {raw_response[:100]}"
                    continue

                server_ready = True
                print(f"[actor {self.actor_id}] Server is ONLINE and responding.")
                if new_game:
                    test_receiver.reset()
                break

            except Exception as e:
                # Connection refused and friends: also just "still booting"
                last_error = f"RCON connection failed (still booting): {str(e)}"
            finally:
                if test_receiver:
                    try:
                        test_receiver.disconnect()
                    except Exception:
                        pass

        if not server_ready:
            print(f"\n--- SERVER CRASH LOGS FOR actor {self.actor_id} ---")
            try:
                print(self._server_logs())
            except Exception as log_e:
                print(f"Could not fetch logs: {log_e}")
            print("------------------------------------------\n")

            raise Exception(f"Factorio server of actor {self.actor_id} failed to boot. Last error: {last_error}")

    def init_environment(self):
        """A FactorioEnv on this actor's RCON port, with the run's settings (TICKS_PER_STEP, ...)."""
        self.env = FactorioEnv(self.cfg, rcon_port=self.rcon_port, actor_id=self.actor_id)

    def stop(self):
        """Gracefully stops the server: removes the container (docker) or ends the process (process)."""
        a_id = getattr(self, 'actor_id', 'Unknown')  # also works on a half-initialised actor

        if getattr(self, 'server_proc', None) is not None:
            try:
                self._stop_process()
            except Exception as e:
                print(f"[Actor {a_id}] Error while stopping the Factorio process: {e}")
        elif hasattr(self, 'container') and self.container is not None:
            print(f"[Actor {a_id}] Halting and deleting container...")
            try:
                self.container.stop(timeout=3)
                self.container.remove(force=True)
                self.container = None
                print(f"[Actor {a_id}] Container successfully deleted.")
            except Exception as e:
                print(f"[Actor {a_id}] Error during container deletion: {e}")
        else:
            print(f"[Actor {a_id}] No container found to delete")


    def load_map(self, map_source_path):
        """
        Starts a fresh server on this map: stops the previous episode's server, puts ONLY this map into the
        actor's saves folder (the server loads the newest save it finds) and opens a new FactorioEnv on it.
        """
        self._empty_save_dir()
        shutil.copy2(map_source_path, os.path.join(self.save_dir, os.path.basename(map_source_path)))
        self.spin_up_container()
        self.init_environment()

    def load_game(self, save):
        """
        Like load_map, but the server goes on with a saved game state (restarts.py). save: the bytes save_game()
        returned, from whichever actor. Next is env.restore(), not env.reset().
        """
        self._empty_save_dir()
        with open(os.path.join(self.save_dir, "restart.zip"), "wb") as f:
            f.write(save)
        self.spin_up_container(new_game=False)
        self.init_environment()

    def save_game(self, name="saved_state"):
        """
        The running game as the bytes of a Factorio save. The game stands still between two agent steps
        (TICKS_PER_STEP > 0), so the save is exactly the state the last observation shows. Waits for the server to
        finish writing: no tick may pass before that.
        """
        path = os.path.join(self.save_dir, f"{name}.zip")
        if os.path.exists(path):
            os.remove(path)
        reply = self.env.receiver.save_state(name)
        if "OK" not in reply:
            raise RuntimeError(f"/save_state failed: {reply.strip()[:100]}")
        deadline = time.time() + SAVE_TIMEOUT_SEC
        while not (os.path.exists(path) and zipfile.is_zipfile(path)):  # half a zip isn't one: the index comes last
            if time.time() > deadline:
                raise TimeoutError(f"no {name}.zip after {SAVE_TIMEOUT_SEC:.0f} s")
            time.sleep(0.01)  # he saves every Config.RUN_UP steps, and it's usually done after ~0.03 s
        with open(path, "rb") as f:
            save = f.read()
        os.remove(path)
        return save

    def _empty_save_dir(self):
        """Stops the running server and leaves an empty saves folder for the next one."""
        # Close RCON and stop the old server BEFORE touching the save files it may still be writing
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
        if self.container is not None or self.server_proc is not None:
            self.stop()

        if os.path.exists(self.save_dir):
            shutil.rmtree(self.save_dir)
        os.makedirs(self.save_dir, exist_ok=True)


# Resolved when the module loads, not in the child: after fork only async-signal-safe work is allowed, and an
# import there can deadlock on a lock another thread of the actor held at fork time.
try:
    import ctypes
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True) if sys.platform.startswith("linux") else None
except OSError:
    _LIBC = None


def _die_with_parent():
    """
    Runs in the Factorio child just before it starts (Linux only): the kernel sends it SIGTERM when the actor
    process dies, so a crashed or killed actor never leaves a server running in the pod.
    """
    if _LIBC is not None:
        _LIBC.prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG
