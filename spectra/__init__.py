"""SPECTRA: Structured Pinpoint Evidence Compilation over Trajectories."""

from .arena_adapter import SpectraArenaMemory
from .clients import ChatCompletionClient, EmbeddingClient
from .compiler import assemble_pointer_context, verify_premise_gate
from .dom_parser import extract_state_artifacts, normalize_trajectory
from .lme_adapter import SpectraMemory
from .mab_adapter import SpectraMABMemory
from .navigator import NAVIGATOR_SYSTEM_PROMPT, run_pointer_navigation
from .store import TrajectoryStore

__version__ = "0.2.0"

__all__ = [
    "ChatCompletionClient",
    "EmbeddingClient",
    "NAVIGATOR_SYSTEM_PROMPT",
    "SpectraArenaMemory",
    "SpectraMABMemory",
    "SpectraMemory",
    "TrajectoryStore",
    "assemble_pointer_context",
    "extract_state_artifacts",
    "normalize_trajectory",
    "run_pointer_navigation",
    "verify_premise_gate",
]
