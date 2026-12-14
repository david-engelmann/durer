"""Autonomous outer RSI orchestration loop (`durer loop`)."""

from __future__ import annotations

from durer.loop.report import generate_html_report
from durer.loop.runner import run_loop, run_multiseed_loop
from durer.loop.self_hpo import HarnessPatch, SelfHPOController
from durer.loop.state import LoopLedger
from durer.loop.witness import (
    Ring1AdapterAuditor,
    build_local_witness_provider,
    inspect_adapter_mech_audit,
    load_ed25519_private_key,
)

__all__ = [
    "HarnessPatch",
    "LoopLedger",
    "Ring1AdapterAuditor",
    "SelfHPOController",
    "build_local_witness_provider",
    "generate_html_report",
    "inspect_adapter_mech_audit",
    "load_ed25519_private_key",
    "run_loop",
    "run_multiseed_loop",
]
