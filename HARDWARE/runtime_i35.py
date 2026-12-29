"""Linux hardware controller lifecycle. No device access during import."""
from contextlib import contextmanager
from datetime import datetime
import csv
import queue
from time import perf_counter_ns as ns
import os
import threading
import sys

_pool = frozenset()


def configure():
    global _pool
    if hasattr(os,'sched_getaffinity'):
        _pool = frozenset(os.sched_getaffinity(0))
        pin(6)
        if hasattr(sys,'setswitchinterval'):
            sys.setswitchinterval(.001)


def pin(cpu):
    if cpu in _pool:
        try:
            os.sched_setaffinity(0,{cpu})
        except OSError as exc:
            print(f'CPU affinity unavailable: {exc}',file=sys.stderr)


@contextmanager
def on_cpu(cpu):
    if cpu not in _pool:
        yield
        return
    previous = os.sched_getaffinity(0)
    try:
        pin(cpu)
        yield
    finally:
        os.sched_setaffinity(0,previous)


@contextmanager
def singleton(root):
    import fcntl
    pidfile=root/'console.pid'
    with (root/'.controller.lock').open('a+') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('THUBO controller already running')
        pid=str(os.getpid())
        tmp=root/('.console-'+pid+'.tmp')
        tmp.write_text(pid+'\n')
        tmp.replace(pidfile)
        try:
            yield
        finally:
            if pidfile.exists() and pidfile.read_text().strip()==pid:
                pidfile.unlink()


def archive(path,log,**data):
    def write():
        import numpy as np
        try:
            pin(7)
            np.savez_compressed(path,**data)
        except Exception as exc:
            log(str(exc))
    threading.Thread(target=write,name='i35-log',daemon=False).start()


class PolicyCsvLog:
    """Write policy telemetry away from the real-time servo thread."""

    def __init__(self, path, columns):
        self.path = path
        self.rows = queue.Queue()
        self.error = None
        self.thread = threading.Thread(
            target=self._write, args=(tuple(columns),), name='i35-policy-log', daemon=True
        )
        self.thread.start()

    def put(self, row):
        self.rows.put_nowait(tuple(row))

    def _write(self, columns):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('w', newline='', encoding='utf-8', buffering=1) as file:
                writer = csv.writer(file)
                writer.writerow(columns)
                while True:
                    row = self.rows.get()
                    if row is None:
                        break
                    writer.writerow(row)
                    file.flush()
        except Exception as exc:
            self.error = str(exc)

    def close(self):
        self.rows.put_nowait(None)
        self.thread.join(timeout=2.)
