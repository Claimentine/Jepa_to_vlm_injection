"""Long-lived video-decode worker processes.

Decoding runs outside the training process because a native ffmpeg/decord call on a
bad clip can hang forever and only killing its process stops it. It used to start one
process per clip; a spawned Python re-imports torch and transformers first, which took
~16 s of a ~17 s decode on a 1-CPU pod and left the GPU idle (job-217, 2026-12-14).
Here a worker is started once and reused. One that times out, dies, or runs out of
memory is killed, and the next decode gets a fresh one.

Each submitted task has a worker to itself, so the pool holds as many workers as there
are decodes in flight at once.
"""
import atexit
import multiprocessing as mp

_CTX = mp.get_context("spawn")
STARTUP_TIMEOUT_S = 600   # imports only; not charged to any clip's decode timeout
TASKS_PER_WORKER = 500    # recycle, in case the native decoders leak


def _worker_main(conn, memory_limit_bytes):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (memory_limit_bytes, memory_limit_bytes))
    except Exception:
        pass  # no RLIMIT_AS on this platform
    conn.send(("ready", None))
    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        if task is None:
            return
        fn, args = task
        try:
            reply = ("ok", fn(*args))
        except Exception as e:
            reply = ("err", e)
        try:
            conn.send(reply)
        except Exception as e:  # e.g. an exception object that can't be pickled
            conn.send(("err", RuntimeError(f"{type(e).__name__}: {e}; reply was {str(reply[1])[:300]}")))


class _Worker:
    def __init__(self, memory_limit_bytes):
        self.conn, child = _CTX.Pipe(duplex=True)
        self.proc = _CTX.Process(target=_worker_main, args=(child, memory_limit_bytes), daemon=True)
        self.proc.start()
        child.close()
        self.ready = False
        self.n_tasks = 0

    def wait_ready(self):
        if not self.ready:
            if not self.conn.poll(STARTUP_TIMEOUT_S):
                raise RuntimeError(f"decode worker did not start within {STARTUP_TIMEOUT_S}s")
            self.conn.recv()
            self.ready = True

    def kill(self):
        self.conn.close()
        self.proc.kill()
        self.proc.join(10)


class Task:
    """A submitted call; DecodePool.result(task) waits for it (once)."""
    __slots__ = ("worker",)

    def __init__(self, worker):
        self.worker = worker


class DecodePool:
    def __init__(self, memory_limit_bytes):
        self.memory_limit_bytes = memory_limit_bytes
        self.idle = []

    def submit(self, fn, *args):
        """Starts fn(*args) (a module-level function) in a worker; returns at once."""
        while self.idle:
            w = self.idle.pop()
            if w.proc.is_alive():
                break
            w.kill()
        else:
            w = _Worker(self.memory_limit_bytes)
        w.n_tasks += 1
        try:
            w.conn.send((fn, args))
        except Exception:
            w.kill()
            raise
        return Task(w)

    def result(self, task, timeout_s, what):
        w, keep = task.worker, False
        try:
            w.wait_ready()
            if not w.conn.poll(timeout_s):
                raise TimeoutError(f"video decode exceeded {timeout_s}s on {what}")
            status, payload = w.conn.recv()  # EOFError if the worker died
            keep = not isinstance(payload, MemoryError) and w.n_tasks < TASKS_PER_WORKER
        except EOFError:
            raise RuntimeError(f"decode worker died on {what}") from None
        finally:
            if keep:
                self.idle.append(w)
            else:
                w.kill()
        if status == "err":
            raise payload
        return payload

    def close(self):
        while self.idle:
            self.idle.pop().kill()


_POOL = None


def get_pool(memory_limit_bytes=20 * 1024 ** 3):
    global _POOL
    if _POOL is None:
        _POOL = DecodePool(memory_limit_bytes)
        atexit.register(_POOL.close)
    return _POOL
