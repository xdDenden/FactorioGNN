import RunConfig
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from OrePatchDetector import OrePatchDetector
from environment import FactorioEnv
from RunConfig import Config
from rcon_bridge.rcon_bridge import Rcon_reciever
TEMPLATE_PATH = os.path.abspath("./server-settings.json")

class ActorWorker:
    def __init__(self, actor_id, base_rcon_port=27015, base_game_port=34197):
        self.actor_id = actor_id
        self.rcon_port = base_rcon_port + actor_id
        self.container_name = f"factorio_actor_{self.actor_id}"
        self.save_dir = os.path.abspath(f"./factorio_data/actor_{self.actor_id}/saves")
        self.game_port = base_game_port + actor_id

        # 1. Expand the directory structure
        self.base_dir = os.path.abspath(f"./factorio_data/actor_{self.actor_id}")
        self.save_dir = os.path.join(self.base_dir, "saves")
        self.config_dir = os.path.join(self.base_dir, "config")

        self.container = None  # Docker backend: the running container
        self.server_proc = None  # process backend: the running Factorio server (subprocess.Popen)
        self.env = None

    def spin_up_container(self):
        """
        Starts this actor's Factorio server and waits until the rcon_bridge mod answers.
        cfg.SERVER_BACKEND picks how:
          "docker"  - one factoriotools/factorio container per actor (Mac/Windows, Docker Desktop).
          "process" - the Factorio headless binary as a child process (Kubernetes pods, any Linux box without
                      Docker). Same files, same flags and the same mods as the container, see _start_process.
        Both use the actor's folder factorio_data/actor_<id>/ as Factorio's data folder.
        """
        cfg = Config()

        # 2. Ensure directories exist
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.config_dir, exist_ok=True)

        # INJECT THE MOD INTO THE actor'S FOLDER
        actor_mods_dir = os.path.join(self.base_dir, "mods")
        os.makedirs(actor_mods_dir, exist_ok=True)

        source_mod_dir = os.path.abspath("./rcon_bridge")
        target_mod_dir = os.path.join(actor_mods_dir, "rcon_bridge")

        # Copy the mod into this specific actor's isolated mods folder
        if os.path.exists(target_mod_dir):
            shutil.rmtree(target_mod_dir)  # Refresh it just in case
        shutil.copytree(source_mod_dir, target_mod_dir)

        # 3. Inject the RCON password BEFORE the container boots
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

        self._wait_until_ready(cfg)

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

        # 3c. Clean up any existing container quietly
        try:
            old_container = client.containers.get(self.container_name)
            old_container.stop(timeout=3)
            old_container.remove(force=True)
            time.sleep(1)
        except docker.errors.NotFound:
        # Normal on initial startup ! disregard completely!
            pass
        except docker.errors.APIError as e:
            if e.response.status_code != 409:
                print(f"[actor {self.actor_id}] Cleanup warning: {e}")

        # 4. START NEW CONTAINER
        print(f"[actor {self.actor_id}] Spinning up container on port {self.rcon_port}...")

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

    def _wait_until_ready(self, cfg):
        print(f"[actor {self.actor_id}] Waiting for Factorio server to boot...")
        time.sleep(8)

        # 5. SMART POLLING LOOP
        import rcon_bridge.rcon_bridge as bridge

        max_retries = 60
        server_ready = False
        last_error = ""

        for attempt in range(max_retries):
            # Check if the server actually died before even trying RCON
            if self._server_exited():
                last_error = "Server crashed/exited prematurely."
                break  # Break out of the polling loop completely

            time.sleep(2)
            test_receiver = None

            try:
                test_receiver = bridge.Rcon_reciever(cfg.RCON_HOST, cfg.RCON_PASSWORD, self.rcon_port)
                test_receiver.connect()

                # Bypass the JSON parser temporarily to see what Factorio is ACTUALLY saying
                test_receiver.reset()
                time.sleep(2)
                raw_response = test_receiver._send_command_with_retry("/char_info")

                # CASE 1: Mod not ready yet (NOT a crash)
                if not raw_response or raw_response.strip() == "":
                    last_error = "RCON alive but game still initializing"
                    continue

                # CASE 2: Mod not loaded yet (also NOT a crash)
                if "Unknown command" in raw_response:
                    last_error = "Mod not ready yet"
                    continue

                # CASE 3: Try JSON validation only if it actually looks valid
                try:
                    json.loads(raw_response)
                except json.JSONDecodeError:
                    last_error = f"Non-JSON response (still booting): {raw_response[:100]}"
                    continue

                # SUCCESS
                server_ready = True
                print(f"[actor {self.actor_id}] Server is ONLINE and responding.")
                test_receiver.reset()
                break

            except Exception as e:
                # Catching general exceptions here (like connection refused) as normal booting behavior
                last_error = f"RCON connection failed (still booting): {str(e)}"
            finally:
                # Safely disconnect only if test_receiver was instantiated
                if test_receiver:
                    try:
                        test_receiver.disconnect()
                    except Exception:
                        pass

        # FINALLY evaluate if the server failed AFTER the loop concludes
        if not server_ready:
            print(f"\n--- SERVER CRASH LOGS FOR actor {self.actor_id} ---")
            try:
                print(self._server_logs())
            except Exception as log_e:
                print(f"Could not fetch logs: {log_e}")
            print("------------------------------------------\n")

            raise Exception(f"Factorio server of actor {self.actor_id} failed to boot. Last error: {last_error}")

    def init_environment(self):
        """Initializes the FactorioEnv specifically for this actor's port."""
        cfg = Config()
        # Pass the dynamic port to the environment
        self.env = FactorioEnv(cfg, rcon_port=self.rcon_port)
        self.env.actor_id = self.actor_id


    def stop(self):
        """Gracefully stops the server: removes the container (docker) or ends the process (process)."""
        # Safely get the actor_id
        a_id = getattr(self, 'actor_id', 'Unknown')

        if getattr(self, 'server_proc', None) is not None:
            try:
                self._stop_process()
            except Exception as e:
                print(f"[Actor {a_id}] Error while stopping the Factorio process: {e}")
        # Safely check if the container attribute actually exists and holds a container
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


    def prepare_map_and_ores(self, map_source_path):
        """Handles independent map loading and actor environment setup."""
        # Close old RCON socket and stop previous episode's container cleanly BEFORE touching save files
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
        if self.container is not None or self.server_proc is not None:
            self.stop()

        # 1. Clean and setup unique save directory
        if os.path.exists(self.save_dir):
            shutil.rmtree(self.save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        # Copy map to this actor's specific folder
        map_filename = os.path.basename(map_source_path)
        shutil.copy2(map_source_path, os.path.join(self.save_dir, map_filename))

        # 2. Spin up container and init env
        self.spin_up_container()
        self.init_environment()
        return []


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
