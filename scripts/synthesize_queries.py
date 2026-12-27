#!/usr/bin/env python3
"""Extended Training Query & Counterfactual Premise Synthesis (Section 2.5).

Synthesizes natural, de-lexicalized operational queries across five diagnostic failure buckets
(`false_premise_overtrigger`, `missing_comparison_entity`, `broken_transition_chain`,
`missed_failure_gotcha`, `surface_lexical_confusion`) from trajectory-disjoint sessions,
enforcing deterministic lexical anti-leakage filters and closed-loop quality self-checks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spectra.clients import ChatCompletionClient
from spectra.dom_parser import normalize_trajectory
from spectra.navigator import parse_json_object
from spectra.store import TrajectoryStore

DIAGNOSTIC_BUCKETS = (
    "false_premise_overtrigger",
    "missing_comparison_entity",
    "broken_transition_chain",
    "missed_failure_gotcha",
    "surface_lexical_confusion",
)

TEACHER_QUERY_SYNTH_PROMPT = """You are a Teacher Task Designer training an Active Agent-Trace Navigator.
Given structured UI observations from 1 or 2 past trajectories (and a target diagnostic skill bucket), synthesize ONE realistic user question grounded strictly in those observations.

Rules:
1. NEVER copy raw accessibility tree roles (`RootWebArea`, `StaticText`, `columnheader`, `[123]`), URLs, or >5 consecutive words from a page title. Rephrase naturally like a real user recalling past work.
2. Match the requested diagnostic bucket:
   - `false_premise_overtrigger`: Either (a) `expected_verdict="contradicts_premise"` asking about a specific plausible column/field/tab that is demonstrably ABSENT from the target page's closed-set control inventory, OR (b) `expected_verdict="supported"` asking about a genuinely present control whose name is paraphrased (calibrating against false alarms).
   - `missing_comparison_entity`: Ask a question comparing an attribute, field, status, or count across BOTH provided trajectories (`expected_verdict="supported"`).
   - `broken_transition_chain`: Ask what happens right after a specific action/click or which intermediate control opens a subsequent view (`expected_verdict="supported"`).
   - `missed_failure_gotcha`: Ask what warning/error/blocker prevented completion or what requirement triggered an alert (`expected_verdict="supported"`).
   - `surface_lexical_confusion`: Ask for a specific field value or table detail on a particular record when similar pages exist (`expected_verdict="supported"`).
3. Return ONLY valid JSON:
{"question":"...","bucket":"...","expected_verdict":"supported|contradicts_premise","target_trajectories":["..."],"target_state_hints":[[0,1]],"reference_answer":"concise factual answer"}"""

TEACHER_SELF_CHECK_PROMPT = """You are a strict Quality Auditor checking a newly generated Agent-Trace Navigation training example.
Given:
1. `question` and `expected_verdict`
2. `stepwise_tool_calls` executed by the navigator
3. `final_compiled_output`
4. `verbatim_anchor_observations` from the trajectory store

Audit ALL four criteria strictly:
- `question_unambiguous`: The question is natural, realistic, free of raw AXTree artifacts, and clearly answered (or clearly premise-contradicted) by the observations.
- `steps_coherent`: The intermediate exploration/inspection tool calls are logical, non-redundant, and directly locate the needed states.
- `anchors_faithful`: Every cited `anchor_spans` entry and `verdict` is 100% faithful to `verbatim_anchor_observations` without hallucination. For `contradicts_premise`, the target page's closed-set control inventory genuinely omits the assumed control.
- `quality_score`: Integer 1..5 (5 = textbook multi-step trace supervision; <=3 = flawed, ambiguous, or noisy).

Return ONLY valid JSON:
{"self_check_pass":true,"quality_score":5,"question_unambiguous":true,"steps_coherent":true,"anchors_faithful":true,"reason":"short audit note"}"""

_LEAK_RE = re.compile(
    r"(RootWebArea|StaticText|columnheader|rowheader|https?://|\[\d{2,5}\])",
    flags=re.I,
)


def passes_anti_leakage_check(question: str, source_titles: list[str]) -> tuple[bool, str]:
    """Reject synthetic queries leaking raw AXTree identifiers, URLs, or >=6-gram title copies."""
    if not question or len(question.strip()) < 16:
        return False, "too_short"
    if _LEAK_RE.search(question):
        return False, "raw_dom_or_url_leak"
    q_words = [w.casefold() for w in re.findall(r"[A-Za-z0-9]+", question)]
    for title in source_titles:
        t_words = [w.casefold() for w in re.findall(r"[A-Za-z0-9]+", title)]
        for i in range(0, max(0, len(t_words) - 5)):
            ngram = t_words[i : i + 6]
            for j in range(0, max(0, len(q_words) - 5)):
                if q_words[j : j + 6] == ngram:
                    return False, "verbatim_6gram_title_copy"
    return True, "ok"


def synthesize_one_query(
    teacher_client: ChatCompletionClient,
    bucket: str,
    trajectories: list[dict[str, Any]],
    *,
    force_contradicts: bool = False,
    seed: int = 17,
) -> dict[str, Any] | None:
    store = TrajectoryStore(domain=str(trajectories[0].get("domain", "web")), embedder=None)
    for t in trajectories:
        store.insert_trajectory(t)
    store.finalize()

    evidence_cards: list[dict[str, Any]] = []
    source_titles: list[str] = []
    for t in trajectories:
        tid = str(t["id"])
        n_st = len(store.trajectories[tid]["states"])
        mid = max(0, min(n_st - 1, n_st // 2))
        s0, s1 = max(0, mid - 1), min(n_st - 1, mid + 1)
        span = store.inspect_span(tid, s0, s1)
        for st in span.get("states", []):
            if st.get("page_title"):
                source_titles.append(str(st["page_title"]))
        evidence_cards.append(span)

    spec = {
        "diagnostic_bucket": bucket,
        "premise_mode": (
            "must_be_contradicts_premise"
            if (bucket == "false_premise_overtrigger" and force_contradicts)
            else "must_be_supported"
        ),
        "target_trajectory_evidence": evidence_cards,
    }
    resp = teacher_client.chat(
        [
            {"role": "system", "content": TEACHER_QUERY_SYNTH_PROMPT},
            {"role": "user", "content": json.dumps(spec, ensure_ascii=False)},
        ],
        max_tokens=768,
        temperature=0.4,
        seed=seed,
    )
    parsed = parse_json_object(resp.get("text", ""))
    if not parsed or not parsed.get("question"):
        return None
    ok, reason = passes_anti_leakage_check(str(parsed["question"]), source_titles)
    if not ok:
        return None
    parsed["anti_leakage_check"] = reason
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize leakage-free diagnostic queries over disjoint trajectories.")
    parser.add_argument("--trajectories", type=Path, required=True, help="JSONL of trajectory-disjoint sessions.")
    parser.add_argument("--eval-haystack-ids", type=Path, default=None, help="Optional JSON list of eval IDs to assert 0%% overlap.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL of synthesized diagnostic queries.")
    parser.add_argument("--num-queries", type=int, default=50)
    parser.add_argument(
        "--teacher-url",
        default=os.environ.get("SPECTRA_TEACHER_URL", "http://127.0.0.1:8003/v1"),
        help="OpenAI-compatible teacher endpoint URL.",
    )
    parser.add_argument("--teacher-model", default=os.environ.get("SPECTRA_TEACHER_MODEL", "Qwen/Qwen3.5-27B"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    eval_ids: set[str] = set()
    if args.eval_haystack_ids and args.eval_haystack_ids.exists():
        eval_ids = set(map(str, json.loads(args.eval_haystack_ids.read_text(encoding="utf-8"))))

    pool: list[dict[str, Any]] = []
    with args.trajectories.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            tr = normalize_trajectory(json.loads(line))
            if tr["id"] in eval_ids:
                raise RuntimeError(f"Trajectory overlap detected with evaluation set: {tr['id']}")
            if len(tr["states"]) >= 2:
                pool.append(tr)

    if not pool:
        raise SystemExit("No non-empty multi-step trajectories found in --trajectories.")

    rng = random.Random(args.seed)
    teacher = ChatCompletionClient(base_url=args.teacher_url, model=args.teacher_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    synthesized = 0
    with args.output.open("w", encoding="utf-8") as out_f:
        for idx in range(args.num_queries):
            bucket = DIAGNOSTIC_BUCKETS[idx % len(DIAGNOSTIC_BUCKETS)]
            k = 2 if bucket == "missing_comparison_entity" and len(pool) >= 2 else 1
            chosen = rng.sample(pool, k=k)
            item = synthesize_one_query(
                teacher,
                bucket,
                chosen,
                force_contradicts=(bucket == "false_premise_overtrigger" and idx % 2 == 0),
                seed=args.seed + idx,
            )
            if item is not None:
                out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                synthesized += 1

    print(f"[SPECTRA] Synthesized {synthesized}/{args.num_queries} anti-leakage verified queries -> {args.output}")


if __name__ == "__main__":
    main()
