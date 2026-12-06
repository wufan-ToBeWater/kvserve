"""GDN early-restore policy: ordering rules only (threads live in sglang/pd/state)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EarlyRestorePolicy:
    label: str = "gdn-early-restore-v1"
    max_workers: int = 1
    thread_prefix: str = "qwen-gdn-restore"
    publish_on: str = "final_sender_notice"
    cancel_discards_jobs: bool = True


GDN_EARLY = EarlyRestorePolicy()
