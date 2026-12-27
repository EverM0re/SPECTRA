# SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory

**SPECTRA** is a lightweight long-horizon agentic memory framework that reformulates trajectory recall from lossy free-text summarization into **structured pointer evidence compilation**. Instead of asking a compact controller model to rewrite retrieved interaction logs into summary prose, SPECTRA pairs a deterministic offline **Three-Layer State-Transition Store** with a budget-conditioned **4B Pointer Navigator** that outputs ranked trajectory pointers for **online zero-prose verbatim compilation** under a **completeness-constrained premise gate**.

---

## Highlights & Three-Benchmark Results

Evaluated under an identical local open-weight serving stack (`Qwen3.5-4B` pointer navigator, `Qwen3-Embedding-8B` retriever, frozen `Qwen3.5-9B` reader/task agent) against **15 open-weight retrieval, abstractive, graph, OS, and summary-controller baselines** (`No-Memory`, `RAG_raw`, `RAG_notes`, `RAG_self`, `LightMem`, `ReasoningBank`, `MemoryOS`, `Mem0`, `WorkMem`, `AWM`, `A-MEM`, `HippoRAG 2`, `MemoRAG`, `AgentRunbook-R`, `Runbook-R_self`):

| Benchmark | Scale & Tasks | `SPECTRA_Fast` ($0$-Ctrl) | `SPECTRA_Balanced` ($4$B) | `SPECTRA_Thorough` ($4$B) | Best Open-Weight Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`LongMemEval-V2` (`Small`)** | $451$ queries, $100$-traj ($25$M tok) | `51.88%` (`0.26s`) | `60.98%` (`20.34s`) | **`66.74%`** (`22.01s`, **`#1 LAFS = 59.15, +3.39`**) | `AgentRunbook-R` ($9$B): `58.60%` (`26.90s`) |
| **`LongMemEval-V2` (`Medium`)** | $451$ queries, $500$-traj ($115$M tok) | `46.78%` (`0.41s`) | **`59.42%`** (`12.42s`, **`LAFS = 55.12, +4.05`**) | `58.09%` (`7.81s`) | `AgentRunbook-R` ($9$B): `57.00%` (`25.80s`) |
| **`MemoryAgentBench`** | $299$ queries, $44$ multi-turn haystacks | `64.95%` (`0.01s`) | `67.64%` (`7.57s`) | **`68.63%`** (`6.76s`, `60.0% CR`, `86.4% TTL`) | `RAG_raw`: `56.58%` / `HippoRAG 2`: `53.58%` |
| **`MemoryArena`** | $596$ live interdependent episodes | `16.95%` (`0.01s`) | `20.47%` (`4.43s`) | **`22.65%`** (`4.41s`, `28.7% Shop`, `28.4% Phys`) | `RAG_raw`: `20.64%` / `Runbook-R`: `18.12%` |

Under single-A100 vLLM CUDA-Graph serving parity (`workers=1`), `4B` SPECTRA runs **$5.2\times$ faster** (`5.74s` vs. `29.89s`) and **$+13.53$ pts more accurate** (`63.86%` vs. `50.33%`) than official `9B` `AgentRunbook-R`, while offline trajectory ingestion is **$32.2\%$ faster** (`138.9s` vs. `204.8s`/trajectory).

---

## Key Features

- **Three-Layer State-Transition Trajectory Store (`spectra/store.py`, `spectra/dom_parser.py`)**
  - **L0 Session Manifests**: Task goals, domains, visited surfaces, and terminal outcomes (`success` / `failure`).
  - **L1 Header-Bound Structural Units & UI Control Inventories**: Accessibility-tree tables, fieldsets, and lists kept bound to their column headers alongside observed UI control inventories $\mathcal{I}(s)$.
  - **L2 Symbolic State Diffs & Source-Linked Static Notes**: Deterministic step-level transition deltas $\Delta_{m,t}$ paired with trajectory-level workflow and troubleshooting notes.
- **Budget-Conditioned Multi-Step Pointer Navigation (`spectra/navigator.py`)**
  - Supports three runtime operating points from a single deployment: `fast` ($K=0$, zero-controller hybrid seed compilation), `balanced` ($K \le 2$), and `thorough` ($K \le 3$).
- **Online Zero-Prose Compilation & Completeness-Constrained Premise Gate (`spectra/compiler.py`)**
  - Packs intact verbatim L1/L2 units without query-time controller prose, activates exception-aware dual-budget expansion (`28K` $\rightarrow$ `48K`) on troubleshooting queries, and verifies container completeness before flagging flawed user premises.
- **Leakage-Free Post-Training & Extended Query Synthesis (`scripts/synthesize_queries.py`, `scripts/verify_rollouts.py`, `scripts/train_navigator.py`)**
  - Automated 5-bucket diagnostic query & counterfactual premise synthesis with lexical anti-leakage checks, Dual Quality Gate rollout filtering, Action-Preserving 16K Observation Trimming, Turn-Balanced LoRA SFT ($\lambda_{\text{exp}} = 1.35$), and Prefix-Aligned Step-DPO.

---

## Repository Structure

```text
SPECTRA/
├── spectra/
│   ├── dom_parser.py        # Accessibility-tree parser, header-bound L1 units, UI inventory & L2 diffs
│   ├── store.py             # Three-Layer State-Transition Store & hybrid dense+BM25 search (r=0 / r=1)
│   ├── navigator.py         # Budget-conditioned multi-step pointer navigator (4 read-only tools)
│   ├── compiler.py          # Zero-prose pointer compiler & completeness-constrained premise gate
│   ├── lme_adapter.py       # LongMemEval-V2 Memory interface (SpectraMemory)
│   ├── mab_adapter.py       # MemoryAgentBench multi-turn incremental adapter (SpectraMABMemory)
│   ├── arena_adapter.py     # MemoryArena multi-session execution adapter (SpectraArenaMemory)
│   ├── clients.py           # OpenAI-compatible embedding & chat completion clients
│   └── cli.py               # Command-line query interface
├── leaderboard/
│   └── spectra_memory.py    # Self-contained single-file LongMemEval-V2 leaderboard module
├── scripts/
│   ├── synthesize_queries.py    # Extended training diagnostic query & counterfactual premise synthesis
│   ├── verify_rollouts.py       # Dual Quality Gate (Gate A deterministic rules + Gate B reader verification)
│   ├── train_navigator.py       # Intact-16K Turn-Balanced LoRA SFT + Prefix-Aligned Step-DPO trainer
│   └── build_singlefile_lme.py  # Generates leaderboard/spectra_memory.py from spectra/*
├── examples/
│   ├── sample_trajectories.jsonl
│   └── quickstart_demo.py   # Offline zero-server runnable demo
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

## Multi-Benchmark Usage (`LongMemEval-V2`, `MemoryAgentBench`, `MemoryArena`)

### 1. Serve Local vLLM / OpenAI-Compatible Models

```bash
# Dense retriever (port 8001)
vllm serve Qwen/Qwen3-Embedding-8B --task embed --port 8001

# 4B Pointer Navigator (port 8002)
vllm serve /path/to/spectra-qwen3.5-4b --port 8002 --max-model-len 32768

# Frozen Reader / Task Agent (port 8003)
vllm serve Qwen/Qwen3.5-9B --port 8003 --max-model-len 65536
```

### 2. `LongMemEval-V2` (`Small` & `Medium`)

```python
import json
from spectra import SpectraMemory

# tier="small" defaults to window_radius=0, budget_chars=28000 (48000 dual-budget in thorough)
# tier="medium" defaults to window_radius=1, budget_chars=88000
memory = SpectraMemory({
    "domain": "web",
    "tier": "small",
    "operating_point": "thorough",   # "fast" | "balanced" | "thorough"
    "embedding_url": "http://127.0.0.1:8001/v1",
    "embedding_model": "Qwen/Qwen3-Embedding-8B",
    "navigator_url": "http://127.0.0.1:8002/v1",
    "navigator_model": "Qwen/Qwen3.5-4B",
})

with open("examples/sample_trajectories.jsonl", encoding="utf-8") as f:
    for line in f:
        memory.insert(json.loads(line))

compiled_context = memory.query(
    "On the Orders grid, what changed after removing the Sarah Miller filter?"
)
```

### 3. `MemoryAgentBench` & `MemoryArena`

```python
from spectra import SpectraMABMemory, SpectraArenaMemory

# MemoryAgentBench incremental multi-turn chunks
mab_mem = SpectraMABMemory({"operating_point": "thorough", "budget_chars": 24000})
mab_mem.insert_chunks(["Project AlphaOwner: Alice", "Project AlphaOwner: Bob (reassigned)"])
evidence_text = mab_mem.query("Who currently owns Project Alpha?")

# MemoryArena interdependent multi-session execution
arena_mem = SpectraArenaMemory({"arena_task": "shopping", "operating_point": "thorough"})
arena_mem.record_session("session_1", "Buy desk lamp under $40", [{"action": "click[B09XYZ]", "observation": "Purchased Matte Black Lamp ($32)"}])
prior_constraints = arena_mem.retrieve_for_session("Buy a matching desk organizer keeping total bundle under $65")
```

---

## Offline Query Synthesis & Navigator Post-Training

```bash
# 1. Extended Training Diagnostic Query & Counterfactual Premise Synthesis (Section 2.5)
python scripts/synthesize_queries.py \
  --trajectories /path/to/disjoint_train_trajectories.jsonl \
  --output outputs/synthetic_diagnostic_queries.jsonl \
  --num-queries 200

# 2. Filter Multi-Teacher Rollouts via the Dual Quality Gate (Gate A + Gate B)
python scripts/verify_rollouts.py \
  --trajectories /path/to/disjoint_train_trajectories.jsonl \
  --rollouts-in /path/to/raw_teacher_rollouts.jsonl \
  --verified-out outputs/verified_sft_rollouts.jsonl

# 3. Train Stage 3 Turn-Balanced 16K LoRA SFT & Stage 4 Prefix-Aligned Step-DPO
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

## Citation

```bibtex
@article{huang2026spectra,
  title   = {{SPECTRA}: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory},
  author  = {Huang, Zhengjun and Tian, Zhoujin and Chen, Junle and Li, Yongqi and Tian, Yao and Zhang, Hao and Pang, Yue and Guo, Qintian and Gu, Zhaoquan and Zhou, Xiaofang},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the [Apache-2.0 License](LICENSE).
