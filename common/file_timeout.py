"""Reading cache files with a time limit.

On the shared CephFS volume a single file can stop answering reads: on 2026-12-15
one Ego4D reverse-cache .npz hung every read for 50+ minutes while its neighbours read
normally, and both B2 runs (job-216 rank2, job-217) waited on such a read forever with
the GPU idle. A read stuck in the kernel cannot be interrupted, so the read runs in a
daemon thread and the caller stops waiting after `timeout_s` and gets TimeoutError,
which the training loops already treat as "skip this item". The stuck thread is left
behind; it holds only the one file.
"""
import io
import threading

import numpy as np

DEFAULT_TIMEOUT_S = 120  # a cache file is <= ~20 MB and normally reads in well under a second


def read_bytes_with_timeout(path, timeout_s=DEFAULT_TIMEOUT_S):
    result = {}

    def _read():
        try:
            with open(path, "rb") as f:
                result["data"] = f.read()
        except BaseException as e:  # handed to the caller below
            result["error"] = e

    t = threading.Thread(target=_read, name="file-read", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"reading {path} took over {timeout_s}s (storage not answering)")
    if "error" in result:
        raise result["error"]
    return result["data"]


def np_load_with_timeout(path, timeout_s=DEFAULT_TIMEOUT_S):
    """np.load(path) for an .npz/.npy, with the file read under a time limit."""
    return np.load(io.BytesIO(read_bytes_with_timeout(path, timeout_s)))
