"""P/D codec: hip / native assets + python bindings."""

from kvserve.codec.pd import python as python  # noqa: F401

__all__ = ["python", "hadamard", "SplitFrames", "SplitOptions"]


def __getattr__(name: str):
    if name in ("hadamard", "SplitFrames", "SplitOptions"):
        from kvserve.codec.pd import python as pd_python

        return getattr(pd_python, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
