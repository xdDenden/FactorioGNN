"""
Can two notebooks (pods) of the namespace reach each other, and how fast? Run this BEFORE the first cluster run.
Only the Python standard library, so it works with the notebook's own python3 as well as the venv.

In the learner notebook (keep it running):
    python3 ~/FactorioGNN/kubeflow/nettest.py serve
It prints its addresses and a one-time test key.

In a worker notebook:
    python3 ~/FactorioGNN/kubeflow/nettest.py check <address printed by serve> <test key>

It checks the same things the training needs: a TCP connection through Kubeflow's network layer (Istio), the
key handshake of Python's multiprocessing manager, round-trip time, and how many MB/s go each way
(the actors send ~25 MB/s to the learner at 400 steps/s; the learner sends a few MB of weights now and then).
"""
import os
import secrets
import socket
import sys
import threading
import time
from multiprocessing.managers import BaseManager

PORT = 5555


class Echo:
    def ping(self):
        return time.time()

    def upload(self, blob):
        return len(blob)

    def download(self, size):
        return os.urandom(size)


class _Server(BaseManager):
    pass


class _Client(BaseManager):
    pass


_Client.register("echo")


def addresses():
    host = socket.gethostname()
    ips = set()
    try:
        ips.update(info[4][0] for info in socket.getaddrinfo(host, None, socket.AF_INET))
    except OSError:
        pass
    return host, sorted(ips)


def serve(port):
    key = secrets.token_hex(8)
    echo = Echo()
    _Server.register("echo", callable=lambda: echo)
    server = _Server(address=("0.0.0.0", port), authkey=key.encode()).get_server()
    host, ips = addresses()
    print(f"Listening on port {port} (pod {host}). In the other notebook run one of:")
    for ip in ips:
        print(f"    python3 ~/FactorioGNN/kubeflow/nettest.py check {ip}:{port} {key}")
    print(f"    python3 ~/FactorioGNN/kubeflow/nettest.py check jimbo-hub:{port} {key}   "
          "(through the Service from kubeflow/learner-service.yaml: use this one on Kubeflow)")
    print("Stop with Ctrl+C.", flush=True)
    server.serve_forever()


def check(address, key):
    host, _, port = address.rpartition(":")
    host, port = (host, int(port)) if host else (address, PORT)
    print(f"Connecting to {host}:{port} ...")
    t0 = time.time()

    def stuck():
        print(f"FAILED: connected, but no answer in 20 s. Kubeflow's network proxy (Istio) holds back the "
              f"learner's first bytes when it doesn't know port {port} is plain TCP (the learner speaks first). "
              "Use the Service address (jimbo-hub:5555, kubeflow/learner-service.yaml declares the port as TCP) "
              "instead of the pod IP.", flush=True)
        os._exit(1)

    watchdog = threading.Timer(20, stuck)
    watchdog.daemon = True
    watchdog.start()
    try:
        client = _Client(address=(host, port), authkey=key.encode())
        client.connect()
    except Exception as e:  # noqa: BLE001 - report every kind of failure the same way
        print(f"FAILED to connect after {time.time() - t0:.1f}s: {type(e).__name__}: {e}")
        print("  ConnectionRefused / timeout: wrong address, serve not running, or the network blocks pod-to-pod "
              "traffic (Istio AuthorizationPolicy). AuthenticationError: wrong test key.")
        sys.exit(1)
    watchdog.cancel()
    echo = client.echo()
    print(f"Connected in {1000 * (time.time() - t0):.0f} ms.")

    rtts = []
    for _ in range(20):
        t = time.perf_counter()
        echo.ping()
        rtts.append(1000 * (time.perf_counter() - t))
    print(f"Round trip: median {sorted(rtts)[10]:.1f} ms, max {max(rtts):.1f} ms")

    blob = os.urandom(1 << 20)
    t = time.perf_counter()
    for _ in range(50):
        echo.upload(blob)
    print(f"Upload (actors -> learner): {50 / (time.perf_counter() - t):.0f} MB/s  (needed: ~25 MB/s for 400 steps/s)")

    t = time.perf_counter()
    for _ in range(10):
        echo.download(5 << 20)
    print(f"Download (learner -> actors): {50 / (time.perf_counter() - t):.0f} MB/s")
    print("OK: the notebooks can reach each other.")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "serve":
        serve(int(sys.argv[2]) if len(sys.argv) > 2 else PORT)
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(2)
