"""Boot helpers: opt-in activation of the kvserve adapter.

Two entry points share this package:

* ``kvserve-launch`` (console script) → :func:`kvserve.boot.entry.main`
  Enable the adapter **before** SGLang is imported, then run SGLang's main.
* ``kvserve_boot.pth`` (optional file, not installed by default)
  → :func:`kvserve.boot.bootstrap.install` on every interpreter start.

Both are no-ops unless ``KVSERVE_ENABLE`` is truthy, so an image that ships this
package still runs stock SGLang when the switch is off.
"""

from kvserve.boot.bootstrap import install, should_install

__all__ = ["install", "should_install"]
