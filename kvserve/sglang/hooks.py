"""Import hooks so ``enable()`` wins even if SGLang loads modules later.

Install a ``MetaPathFinder`` that redirects selected ``sglang.srt.*`` names to
product modules/files. Call :func:`install_finder` before importing those
names when possible; the finder also covers first-time imports after enable.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

# fullname -> ("pkg", "kvserve....") | ("file", Path)
_TARGETS: dict[str, tuple[str, str | Path]] = {}
# fullname -> callbacks run after the *stock* module body executes
_AFTER: dict[str, list] = {}
_FINDER: "KvserveOverlayFinder | None" = None
_BUSY: set[str] = set()


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        prod = importlib.import_module(self.target)
        sys.modules[module.__name__] = prod


class _AfterLoader(importlib.abc.Loader):
    """Exec the stock module, then hand the loaded module to callbacks.

    This is how a takeover can patch a class *inside* a module it does not own
    (wrap `__init__`, add a method) without replacing that module -- which would
    create a second set of classes and break every `isinstance` across the
    boundary.
    """

    def __init__(self, inner, callbacks):
        self._inner = inner
        self._callbacks = list(callbacks)

    def create_module(self, spec):
        make = getattr(self._inner, "create_module", None)
        return make(spec) if make is not None else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        for callback in self._callbacks:
            callback(module)


class KvserveOverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):  # noqa: ARG002
        if fullname in _BUSY:
            return None
        info = _TARGETS.get(fullname)
        if info is None:
            return self._find_passthrough(fullname, path)
        kind, src = info
        _BUSY.add(fullname)
        try:
            if kind == "pkg":
                return importlib.util.spec_from_loader(
                    fullname, _AliasLoader(str(src)), origin=str(src)
                )
            path_ = Path(src)
            if not path_.is_file():
                raise FileNotFoundError(path_)
            return importlib.util.spec_from_file_location(fullname, path_)
        finally:
            _BUSY.discard(fullname)

    def _find_passthrough(self, fullname, path):
        """Wrap a stock module's loader so `after_import` callbacks can run."""
        callbacks = _AFTER.get(fullname)
        if not callbacks or fullname in sys.modules:
            return None
        for finder in list(sys.meta_path):
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            _BUSY.add(fullname)
            try:
                spec = find_spec(fullname, path)
            finally:
                _BUSY.discard(fullname)
            if spec is None or spec.loader is None:
                continue
            if not isinstance(spec.loader, importlib.abc.Loader):
                continue
            spec.loader = _AfterLoader(spec.loader, callbacks)
            return spec
        return None


def install_finder() -> KvserveOverlayFinder:
    global _FINDER
    if _FINDER is None:
        _FINDER = KvserveOverlayFinder()
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
        log.debug("KVSERVE overlay finder installed on sys.meta_path")
    return _FINDER


def clear_targets() -> None:
    _TARGETS.clear()


def clear_after_import() -> None:
    _AFTER.clear()


def after_import(fullname: str, callback) -> bool:
    """Run ``callback(module)`` once, right after ``fullname`` is imported.

    If the module is already imported the callback runs immediately. Returns
    True when it ran eagerly (the caller can then skip further work).

    Use this to patch a class in a module the product does not own: the loader
    executes the stock module body first, so the patch lands on the real class
    object rather than a re-imported copy.
    """
    if fullname in sys.modules:
        callback(sys.modules[fullname])
        return True
    callbacks = _AFTER.setdefault(fullname, [])
    if callback not in callbacks:
        callbacks.append(callback)
    return False


def pending_after_import() -> dict[str, int]:
    return {name: len(cbs) for name, cbs in _AFTER.items()}


def set_target(fullname: str, kind: str, src: str | Path) -> None:
    if kind not in ("pkg", "file"):
        raise ValueError(f"kind must be pkg|file, got {kind!r}")
    _TARGETS[fullname] = (kind, src)


def set_targets(mapping: dict[str, tuple[str, str | Path]]) -> None:
    for fullname, (kind, src) in mapping.items():
        set_target(fullname, kind, src)


def targets() -> dict[str, tuple[str, str | Path]]:
    return dict(_TARGETS)


def module_looks_product(module) -> bool:
    """True when the module comes from the kvserve product (repo mount or wheel).

    Two accepted shapes:
    * repo-mounted runs put the tree at ``/kvserve`` (legacy path check);
    * pip-installed runs live in ``site-packages/kvserve`` (module name check).
    """
    name = getattr(module, "__name__", "") or ""
    if name == "kvserve" or name.startswith("kvserve."):
        return True
    path = (getattr(module, "__file__", None) or "").replace("\\", "/")
    if not path:
        return False
    return "/kvserve/" in path or path.rstrip("/").endswith("/kvserve")


def warn_if_already_imported(fullnames: Iterable[str]) -> list[str]:
    """Return names already imported from outside the product tree."""
    late: list[str] = []
    for name in fullnames:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        if module_looks_product(mod):
            continue
        origin = getattr(mod, "__file__", None) or repr(mod)
        log.warning(
            "KVSERVE_ENABLE late: %s already imported (%s). "
            "Import kvserve.sglang (with KVSERVE_ENABLE=1) before sglang so "
            "in-process references bind to the product overlay.",
            name,
            origin,
        )
        late.append(name)
    return late
