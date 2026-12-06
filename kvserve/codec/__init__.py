"""KVServe compression codec (model-agnostic core + injectable profiles)."""

from kvserve.codec.loader import native_root
from kvserve.codec.layout import MixHQStrategy, PageLayout, SimpleMixHQStrategy, SimplePageLayout

__all__ = [
    "CodecSession",
    "PageLayout",
    "MixHQStrategy",
    "SimplePageLayout",
    "SimpleMixHQStrategy",
    "SplitFrames",
    "native_root",
]


def __getattr__(name: str):
    if name == "CodecSession":
        from kvserve.codec.session import CodecSession

        return CodecSession
    if name == "SplitFrames":
        from kvserve.codec.pd.python.split_frames import SplitFrames

        return SplitFrames
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
