import os
import time

import pytest

from birads import deadline


def test_no_deadline_never_stops():
    os.environ.pop(deadline.ENV, None)
    deadline.check(10 ** 9, "anything")


def test_stops_when_not_enough_time_left():
    deadline.set_deadline(0.001)              # about 3.6 seconds
    with pytest.raises(deadline.OutOfTime):
        deadline.check(3600, "a stage")
    deadline.check(0.1, "tiny job")           # this one still fits
    os.environ.pop(deadline.ENV, None)
