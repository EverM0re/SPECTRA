"""SPECTRA: Structured Pointer Evidence Compilation over Trajectories."""

from .clients import ChatCompletionClient, EmbeddingClient
from .compiler import assemble_pointer_context, verify_premise_gate
from .dom_parser import extract_state_artifacts, normalize_trajectory
from .lme_adapter import SpectraMemory
from .navigator import NAVIGATOR_SYSTEM_PROMPT, run_pointer_navigation
from .store import TrajectoryStore

__version__ = "0.1.0"

__all__ = [
    "ChatCompletionClient",
    "EmbeddingClient",
    "NAVIGATOR_SYSTEM_PROMPT",
    "SpectraMemory",
    "TrajectoryStore",
    "assemble_pointer_context",
    "extract_state_artifacts",
    "normalize_trajectory",
    "run_pointer_navigation",
    "verify_premise_gate",
]
