"""Setuptools / SGLang plugin entry: ``load()`` → :func:`kvserve.sglang.enable.enable`."""
from __future__ import annotations


def load():
    """Called by entry point ``sglang.plugin`` / ``kvserve.sglang`` when registered."""
    from kvserve.sglang.enable import enable

    return enable()


def register():
    """Alias for environments that expect ``register`` instead of ``load``."""
    return load()
