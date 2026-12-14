"""A time limit for long runs (Kaggle kills a session after about 12 hours).

run_all.py --max-hours 10.5 sets the deadline. Before the training starts a new stage we
check if there is still time to finish it. If not, we stop cleanly, so the notebook ends
normally and Kaggle keeps the output. The finished stages are skipped next time (--resume).
"""
import os
import time

ENV = "BIRADS_DEADLINE"
STOP_CODE = 3          # exit code the scripts use for "stopped because of the time limit"


class OutOfTime(Exception):
    """Raised when there is not enough time left to start or finish a stage."""


def set_deadline(hours: float) -> None:
    os.environ[ENV] = str(time.time() + hours * 3600)


def time_left():
    """seconds left, or None if no limit was set"""
    if ENV not in os.environ:
        return None
    return float(os.environ[ENV]) - time.time()


def check(estimate_seconds: float, what: str) -> None:
    """Stop (by raising OutOfTime) if there are fewer seconds left than the estimate."""
    left = time_left()
    if left is not None and left < estimate_seconds:
        raise OutOfTime(f"only {left / 60:.0f} min left, {what} needs about {estimate_seconds / 60:.0f} min")
