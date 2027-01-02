# SPECTRA: Structured Pinpoint Evidence Compilation over Trajectories for Long-Horizon Agentic Memory

Official implementation of **SPECTRA**, a long-horizon trajectory memory framework combining offline three-layer state-transition indexing with budget-conditioned pinpoint navigation and zero-prose verbatim compilation.

## Setup

Requires Python `>= 3.10`. From the repository root:

```bash
pip install -r requirements.txt
pip install -e .
```

For lightweight inference or the offline demo without model training dependencies, only `numpy` is required:

```bash
pip install numpy && pip install -e .
```

## Quickstart

Run the self-contained offline demo over the sample trajectories in `examples/sample_trajectories.jsonl` (no GPU or server required):

```bash
python examples/quickstart_demo.py
```

Or query trajectories directly via the CLI in lexical `fast` mode:

```bash
python -m spectra.cli \
  --trajectories examples/sample_trajectories.jsonl \
  --question "On the Orders grid, what filter was removed and how did the record count change?" \
  --mode fast \
  --lexical-only
```

## Local Serving & Evaluation

### 1. Start OpenAI-Compatible Local Endpoints (vLLM)

```bash
# Dense retriever (port 8001)
vllm serve Qwen/Qwen3-Embedding-8B --task embed --port 8001

# Trajectory navigator (port 8002)
vllm serve /path/to/spectra-qwen3.5-4b --port 8002 --max-model-len 32768

# Frozen reader / task agent (port 8003)
vllm serve Qwen/Qwen3.5-9B --port 8003 --max-model-len 65536
```

### 2. `LongMemEval-V2`

```python
import json
from spectra import SpectraMemory

memory = SpectraMemory({
    "domain": "web",
    "tier": "small",                # "small" | "medium"
    "operating_point": "thorough",  # "fast" | "balanced" | "thorough"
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

A self-contained single-file module compatible with the official `LongMemEval-V2` harness is also provided at `leaderboard/spectra_memory.py` (regenerated via `python scripts/build_singlefile_lme.py`).

### 3. `MemoryAgentBench` & `MemoryArena`

```python
from spectra import SpectraMABMemory, SpectraArenaMemory

# MemoryAgentBench incremental streaming chunks
mab_mem = SpectraMABMemory({"operating_point": "thorough", "budget_chars": 24000})
mab_mem.insert_chunks(["Project Alpha Owner: Alice", "Project Alpha Owner: Bob (reassigned)"])
evidence_text = mab_mem.query("Who currently owns Project Alpha?")

# MemoryArena interdependent multi-session execution
arena_mem = SpectraArenaMemory({"arena_task": "shopping", "operating_point": "thorough"})
arena_mem.record_session(
    "session_1",
    "Buy desk lamp under $40",
    [{"action": "click[B09XYZ]", "observation": "Purchased Matte Black Lamp ($32)"}],
)
prior_constraints = arena_mem.retrieve_for_session(
    "Buy a matching desk organizer keeping total bundle under $65"
)
```

## Post-Training

```bash
# 1. Synthesize diagnostic multi-hop and counterfactual queries on disjoint sessions
python scripts/synthesize_queries.py \
  --trajectories /path/to/disjoint_train_trajectories.jsonl \
  --output outputs/synthetic_diagnostic_queries.jsonl \
  --num-queries 200

# 2. Filter multi-teacher rollouts with Dual-Gate verification (Gate A + Gate B)
python scripts/verify_rollouts.py \
  --trajectories /path/to/disjoint_train_trajectories.jsonl \
  --rollouts-in /path/to/raw_teacher_rollouts.jsonl \
  --verified-out outputs/verified_sft_rollouts.jsonl

# 3. Run Turn-Balanced LoRA SFT and Prefix-Aligned Step-DPO
python scripts/train_navigator.py \
  --base-model Qwen/Qwen3.5-4B \
  --sft-jsonl outputs/verified_sft_rollouts.jsonl \
  --dpo-jsonl /path/to/prefix_aligned_step_dpo.jsonl \
  --output-dir checkpoints/spectra-navigator \
  --explore-turn-weight 1.35 \
  --sft-epochs 2 \
  --dpo-epochs 1 \
  --dpo-beta 0.10 \
  --dpo-nll-alpha 0.15 \
  --max-seq-len 16384 \
  --merge-weights
```

## License

Released under the [Apache-2.0 License](LICENSE).
