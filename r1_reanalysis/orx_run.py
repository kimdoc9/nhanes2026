"""No-op stand-in for the progress reporter imported by reanalysis.py; it does not affect results."""
from contextlib import contextmanager


class _Run:
    def step(self, *args, **kwargs):
        pass

    @contextmanager
    def phase(self, *args, **kwargs):
        yield self


def plan(*args, **kwargs):
    pass


def progress(*args, **kwargs):
    return _Run()
