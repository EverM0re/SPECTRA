#!/usr/bin/env python3
"""Bundle SPECTRA's core modules into a single-file LongMemEval-V2 leaderboard artifact (`leaderboard/spectra_memory.py`).

Why: LongMemEval-V2's `leaderboard/build_submission_step_2_build_package.py` requires
a single Python code file (`Directories are rejected`). This builder emits a 100%
self-contained `spectra_memory.py` with zero external local imports so reviewers can
import and execute all 6 configurations (`small`/`medium` x `fast`/`balanced`/`thorough`)
directly from an unpacked leaderboard archive or inside the official LongMemEval-V2 repo.
"""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "spectra"
OUT = ROOT / "leaderboard" / "spectra_memory.py"

MODULE_ORDER = [
    "clients.py",
    "dom_parser.py",
    "store.py",
    "navigator.py",
    "compiler.py",
    "lme_adapter.py",
]

HEADER = '''"""SPECTRA: Self-Contained Official LongMemEval-V2 Memory Module (`small` & `medium` tiers).

Paper: SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory
Repository: https://github.com/EverM0re/SPECTRA

Supports all six official leaderboard operating configurations out-of-the-box:
  - `small` (`window_radius=0`):
      * `fast`: 0-controller hybrid L0/L1/L2 seed retrieval + 28K verbatim packing
      * `balanced`: K<=2 budget-conditioned 4B pointer navigation + 28K completeness-gated packing
      * `thorough`: K<=3 budget-conditioned 4B pointer navigation + 28K/48K exception-aware dual-budget packing
  - `medium` (`window_radius=1`, 3-step transition-window indexing):
      * `fast`: 0-controller hybrid L0/L1/L2 seed retrieval + 88K verbatim packing
      * `balanced`: K<=2 dual-disjoint 4B pointer navigation + 88K completeness-gated packing
      * `thorough`: K<=3 dual-disjoint 4B pointer navigation + 88K completeness-gated packing
"""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

import numpy as np
'''

FOOTER = '''

# Optional automatic registration with the official LongMemEval-V2 harness when available
try:
    from memory_modules.memory import Memory as _LMEBaseMemory, register_memory as _lme_register_memory

    @_lme_register_memory
    class SpectraOfficialMemory(SpectraMemory, _LMEBaseMemory):  # type: ignore[misc]
        """Official LongMemEval-V2 `@register_memory` entry point (`memory_type = "spectra"`)."""

        memory_type = "spectra"

        def __init__(self, memory_params: dict[str, Any] | None = None) -> None:
            _LMEBaseMemory.__init__(self, memory_params or {})
            SpectraMemory.__init__(self, memory_params or {})

except ImportError:
    class SpectraOfficialMemory(SpectraMemory):  # type: ignore[no-redef]
        """Standalone fallback when `memory_modules.memory` is not on PYTHONPATH."""

        memory_type = "spectra"
'''


def strip_module_imports(src: str) -> str:
    lines = src.splitlines()
    out: list[str] = []
    in_paren_import = False
    skip_top_docstring = True
    doc_delim: str | None = None

    for line in lines:
        s = line.strip()
        if skip_top_docstring:
            if doc_delim is None and (s.startswith('"""') or s.startswith("'''")):
                delim = s[:3]
                if s.count(delim) >= 2 and len(s) > 3:
                    skip_top_docstring = False
                    continue
                doc_delim = delim
                continue
            elif doc_delim is not None:
                if doc_delim in s:
                    skip_top_docstring = False
                continue
            elif s:
                skip_top_docstring = False

        if in_paren_import:
            if ")" in line:
                in_paren_import = False
            continue
        if s.startswith("from __future__ import"):
            continue
        if re.match(r"^from\s+\.[A-Za-z0-9_]+\s+import\s*\(", s):
            if ")" not in s:
                in_paren_import = True
            continue
        if re.match(r"^from\s+\.[A-Za-z0-9_]+\s+import\b", s):
            continue
        if re.match(
            r"^(import\s+(base64|hashlib|json|math|mimetypes|os|re|sys|threading|time|uuid|numpy\s+as\s+np)|"
            r"from\s+(collections|pathlib|typing|urllib\.[a-z]+)\s+import\b)",
            s,
        ):
            continue
        out.append(line)
    return "\n".join(out).strip()


def main() -> None:
    sections: list[str] = [HEADER.rstrip()]
    for fname in MODULE_ORDER:
        body = strip_module_imports((PKG / fname).read_text(encoding="utf-8"))
        sections.append(f"\n\n# {'=' * 76}\n# Bundled from spectra/{fname}\n# {'=' * 76}\n{body}")
    sections.append(FOOTER.rstrip() + "\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(sections), encoding="utf-8")
    print(f"[build_singlefile_lme] Wrote standalone {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
