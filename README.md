# SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory

**SPECTRA** is a lightweight long-horizon agentic memory framework that reformulates trajectory recall from lossy free-text summarization into **structured pointer evidence compilation**. Instead of asking a compact controller model to rewrite retrieved interaction logs into summary prose, SPECTRA pairs a deterministic offline **Three-Layer State-Transition Store** with a budget-conditioned **4B Pointer Navigator** that outputs ranked trajectory pointers for **online zero-prose verbatim compilation** under a **completeness-constrained premise gate**.

---

## Key Features

- **Three-Layer State-Transition Trajectory Store (`spectra/store.py`, `spectra/dom_parser.py`)**
  - **L0 Session Manifests**: Task goals, domains, visited surfaces, and terminal outcomes (`success` / `failure`).
  - **L1 Header-Bound Structural Units & UI Control Inventories**: Accessibility-tree tables, fieldsets, and lists kept bound to their column headers alongside observed UI control inventories $\mathcal{I}(s)$.
  - **L2 Symbolic State Diffs & Source-Linked Static Notes**: Deterministic step-level transition deltas $\Delta_{m,t}$ paired with trajectory-level workflow and troubleshooting notes.
- **Budget-Conditioned Multi-Step Pointer Navigation (`spectra/navigator.py`)**
  - Supports three runtime operating points from a single deployment: `fast` ($K=0$, zero-controller hybrid seed compilation), `balanced` ($K \le 2$), and `thorough` ($K \le 3$).
- **Online Zero-Prose Compilation & Completeness-Constrained Premise Gate (`spectra/compiler.py`)**
  - Packs intact verbatim L1/L2 units without query-time controller prose, activates exception-aware dual-budget expansion on troubleshooting queries, and verifies container completeness before flagging flawed user premises.
- **Leakage-Free Post-Training (`scripts/train_navigator.py`, `scripts/verify_rollouts.py`)**
  - Dual Quality Gate rollout filtering, Action-Preserving 16K Observation Trimming, Turn-Balanced Token-Sliced LoRA SFT ($\lambda_{\text{exp}} = 1.35$), and Prefix-Aligned Step-DPO.

---

## Repository Structure

```text
SPECTRA/
├── spectra/
│   ├── dom_parser.py      # Accessibility-tree parser, header-bound L1 units, UI inventory & L2 diffs
│   ├── store.py           # Three-Layer State-Transition Store & hybrid dense+BM25 search
│   ├── navigator.py       # Budget-conditioned multi-step pointer navigator (4 read-only tools)
│   ├── compiler.py        # Zero-prose pointer compiler & completeness-constrained premise gate
│   ├── lme_adapter.py     # Drop-in LongMemEval-V2 Memory interface (SpectraMemory)
│   ├── clients.py         # OpenAI-compatible embedding & chat completion clients
│   └── cli.py             # Command-line query interface
├── scripts/
│   ├── verify_rollouts.py # Dual Quality Gate (Gate A deterministic rules + Gate B reader entailment)
│   └── train_navigator.py # Intact-16K Turn-Balanced LoRA SFT + Prefix-Aligned Step-DPO trainer
├── examples/
│   ├── sample_trajectories.jsonl
│   └── quickstart_demo.py # Offline zero-server runnable demo
├── pyproject.toml
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/EverM0re/SPECTRA.git
cd SPECTRA
pip install -r requirements.txt
pip install -e .
```

*(For lightweight inference/demo usage without model training, only `numpy` is required: `pip install numpy && pip install -e .`)*

---

## 30-Second Quickstart (No GPU Required)

Run the self-contained demo over the bundled Web & ServiceNow trajectories in `examples/sample_trajectories.jsonl`:

```bash
python examples/quickstart_demo.py
```

Or query the sample trajectories directly from the CLI in `fast` lexical mode:

```bash
python -m spectra.cli \
  --trajectories examples/sample_trajectories.jsonl \
  --question "On the Orders grid, what filter was removed and how did the record count change?" \
  --mode fast \
  --lexical-only
```

---

## Running with Local vLLM / OpenAI-Compatible Servers

1. **Serve the Embedding Model, 4B Pointer Navigator, and Frozen Reader** (e.g., with `vllm`):

```bash
# Dense retriever (port 8001)
vllm serve Qwen/Qwen3-Embedding-8B --task embed --port 8001

# 4B Pointer Navigator (port 8002)
vllm serve /path/to/spectra-qwen3.5-4b --port 8002 --max-model-len 32768

# Frozen Reader (port 8003)
vllm serve Qwen/Qwen3.5-9B --port 8003 --max-model-len 65536
```

2. **Query SPECTRA End-to-End**:

```bash
export SPECTRA_EMBEDDING_URL="http://127.0.0.1:8001/v1"
export SPECTRA_NAVIGATOR_URL="http://127.0.0.1:8002/v1"

python -m spectra.cli \
  --trajectories examples/sample_trajectories.jsonl \
  --question "After submitting hardware order REQ0013560, what value is shown in the 'Approval History' fieldset?" \
  --mode thorough \
  --reader-url http://127.0.0.1:8003/v1 \
  --reader-model Qwen/Qwen3.5-9B
```

3. **Python / LongMemEval-V2 Adapter Usage**:

```python
import json
from spectra import SpectraMemory

# Set window_radius=0, budget_chars=28000 for 100-trajectory Small haystacks;
# Set window_radius=1, budget_chars=88000 for 500-trajectory Medium haystacks.
memory = SpectraMemory({
    "domain": "web",
    "operating_point": "thorough",   # "fast" | "balanced" | "thorough"
    "embedding_url": "http://127.0.0.1:8001/v1",
    "embedding_model": "Qwen/Qwen3-Embedding-8B",
    "navigator_url": "http://127.0.0.1:8002/v1",
    "navigator_model": "Qwen/Qwen3.5-4B",
    "window_radius": 0,
    "budget_chars": 28000,
})

with open("examples/sample_trajectories.jsonl", encoding="utf-8") as f:
    for line in f:
        memory.insert(json.loads(line))

compiled_context = memory.query(
    "On the Orders grid, what changed after removing the Sarah Miller filter?"
)
```

---

## Navigator Post-Training (Turn-Balanced 16K SFT + Prefix-Aligned Step-DPO)

1. **Filter Teacher Rollouts via the Dual Quality Gate**:

```bash
python scripts/verify_rollouts.py \
  --trajectories /path/to/disjoint_train_trajectories.jsonl \
  --rollouts-in /path/to/raw_teacher_rollouts.jsonl \
  --verified-out outputs/verified_sft_rollouts.jsonl
```

2. **Train Stage 3 Turn-Balanced LoRA SFT & Stage 4 Prefix-Aligned Step-DPO**:

```bash
python scripts/train_navigator.py \
  --base-model Qwen/Qwen3.5-4B \
  --sft-jsonl outputs/verified_sft_rollouts.jsonl \
  --dpo-jsonl /path/to/prefix_aligned_step_dpo.jsonl \
  --output-dir checkpoints/spectra-4b \
  --explore-turn-weight 1.35 \
  --sft-epochs 2 \
  --dpo-epochs 1 \
  --dpo-beta 0.10 \
  --dpo-nll-alpha 0.15 \
  --max-seq-len 16384 \
  --merge-weights
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
