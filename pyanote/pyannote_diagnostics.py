"""Report elapsed and process CPU time while pyannote is outside ASR callbacks."""

from contextlib import contextmanager
import logging
from threading import Event, Lock, Thread
from time import perf_counter, process_time

logger = logging.getLogger("pyanote")


@contextmanager
def monitor_pyannote(stt, stage, *, interval=10.0):
    original_apply = stt.apply
    had_instance_apply = "apply" in vars(stt)
    lock = Lock()
    stop = Event()
    callbacks = active = 0
    phase_start, phase_cpu = perf_counter(), process_time()

    def report(phase):
        logger.debug(
            "Pyannote %s %s (outside ASR: %.3fs wall, %.3fs process CPU)",
            stage,
            phase,
            perf_counter() - phase_start,
            process_time() - phase_cpu,
        )

    def tracked_apply(*args, **kwargs):
        nonlocal callbacks, active, phase_start, phase_cpu
        with lock:
            callbacks += 1
            if not active:
                report(f"before ASR callback {callbacks}")
            active += 1
        try:
            return original_apply(*args, **kwargs)
        finally:
            with lock:
                active -= 1
                if not active:
                    phase_start, phase_cpu = perf_counter(), process_time()

    def heartbeat():
        while not stop.wait(interval):
            with lock:
                if not active and perf_counter() - phase_start >= interval:
                    phase = "waiting for first ASR callback"
                    if callbacks:
                        phase = f"since ASR callback {callbacks} returned"
                    report(phase)

    thread = Thread(target=heartbeat, name="pyannote-progress")
    stt.apply = tracked_apply
    try:
        thread.start()
        yield
    finally:
        stop.set()
        if thread.ident is not None:
            thread.join()
        if had_instance_apply:
            stt.apply = original_apply
        else:
            del stt.apply
        with lock:
            if not active:
                report(f"at pipeline exit ({callbacks} ASR callbacks)")
