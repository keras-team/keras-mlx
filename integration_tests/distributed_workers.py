"""Runs a test script as several processes on one machine."""

import os
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np


def _free_ports(n):
    sockets = [socket.socket() for _ in range(n)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


def run_workers(script, *args, num_processes):
    """Run `script OUT_DIR *args` per process and return what each saved.

    Every process writes its results to `OUT_DIR/{rank}.npz`.
    """
    addresses = ",".join(
        f"127.0.0.1:{port}" for port in _free_ports(num_processes)
    )
    with tempfile.TemporaryDirectory() as out_dir:
        workers = []
        logs = []
        try:
            for rank in range(num_processes):
                env = dict(
                    os.environ,
                    KERAS_DISTRIBUTION_JOB_ADDRESSES=addresses,
                    KERAS_DISTRIBUTION_NUM_PROCESSES=str(num_processes),
                    KERAS_DISTRIBUTION_PROCESS_ID=str(rank),
                    # A script doesn't see keras in the cwd.
                    PYTHONPATH=os.pathsep.join(sys.path),
                )
                env.pop("MLX_HOSTFILE", None)
                env.pop("MLX_RANK", None)
                # A file, not a pipe, so a full pipe can't block the ring.
                logs.append(open(os.path.join(out_dir, f"{rank}.log"), "w+"))
                workers.append(
                    subprocess.Popen(
                        [sys.executable, script, out_dir, *args],
                        env=env,
                        stdout=logs[-1],
                        stderr=subprocess.STDOUT,
                    )
                )
            # A dead worker leaves the others on the ring, so poll them all.
            deadline = time.monotonic() + 300
            running = list(zip(workers, logs))
            while running:
                for worker, log in list(running):
                    if worker.poll() is None:
                        continue
                    running.remove((worker, log))
                    log.seek(0)
                    if worker.returncode != 0:
                        raise AssertionError(log.read())
                if running and time.monotonic() > deadline:
                    raise AssertionError("The workers did not finish in time.")
                time.sleep(0.05)
        finally:
            # A worker left alone waits on the ring until it times out.
            for worker in workers:
                worker.kill()
                worker.wait()
            for log in logs:
                log.close()
        results = []
        for rank in range(num_processes):
            with np.load(os.path.join(out_dir, f"{rank}.npz")) as result:
                results.append(dict(result))
    return results
