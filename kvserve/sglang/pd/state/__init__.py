"""Aux state transfer / pool wiring.

Strategies (geometry, labels, switches) live in :mod:`kvserve.profiles.qwen.aux_*`;
this package only owns transfer, Triton kernels and thread pools (docs/11-12).
"""
from kvserve.profiles.qwen.aux_policy import (  # noqa: F401
    AUX_POLICY,
    AUX_STATE,
    GDN_EARLY,
    GDN_INT4,
    QSA_INT4,
    QSA_REPLICA,
    aux_mode,
    describe,
)
