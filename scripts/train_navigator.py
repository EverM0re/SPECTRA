#!/usr/bin/env python3
"""Post-training script for SPECTRA's 4B Pointer Navigator:
1. Action-Preserving 16K Observation Trimming (middle-trims oversized tool outputs while preserving 100% of assistant actions).
2. Turn-Balanced Token-Sliced LoRA SFT (normalizes per-turn NLL by turn length with explore weight 1.35).
3. Prefix-Aligned Step-DPO (shared-prefix Turn-0 routing and Final-Compile preference optimization).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time
from typing import Any

import torch
import torch.nn.functional as F

DEFAULT_LORA_REGEX = (
    r"^.*layers\.\d+\."
    r"(mlp\.(gate_proj|up_proj|down_proj)|"
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.out_proj)$"
)


def read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def infer_turn_kind(content: str) -> str:
    try:
        act = str(json.loads(content).get("action") or "").strip().lower()
        if act in {"explore", "compile"}:
            return act
    except Exception:
        pass
    return "explore" if '"explore"' in content[:120] else "compile"


def apply_template(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def build_turn_balanced_sft_item(
    tokenizer: Any,
    record: dict[str, Any],
    max_seq_len: int = 16384,
) -> dict[str, Any] | None:
    """Middle-trim oversized user tool payloads to fit `max_seq_len` while preserving all assistant turns."""
    msgs = [dict(m) for m in record["messages"]]
    full_ids = tokenizer(apply_template(tokenizer, msgs, False), add_special_tokens=False)["input_ids"]

    for _ in range(6):
        if len(full_ids) <= max_seq_len:
            break
        min_keep = 2200
        trimmable = [
            (i, len(m.get("content", "")) - min_keep)
            for i, m in enumerate(msgs)
            if m.get("role") == "user" and len(m.get("content", "")) > min_keep + 400
        ]
        if not trimmable:
            break
        total_surplus = sum(s for _, s in trimmable)
        excess_tokens = len(full_ids) - max_seq_len + 320
        target_trim = min(total_surplus, max(2000, int(excess_tokens * 4.2)))
        changed = False
        for i, surplus in trimmable:
            trim_i = int(round(target_trim * (surplus / float(total_surplus))))
            if trim_i < 200:
                continue
            txt = msgs[i]["content"]
            new_len = max(min_keep, len(txt) - trim_i)
            keep_h = max(1100, int(new_len * 0.55))
            keep_t = max(1100, new_len - keep_h)
            if keep_h + keep_t < len(txt) - 64:
                msgs[i]["content"] = txt[:keep_h] + "\n...[observation middle trimmed]...\n" + txt[-keep_t:]
                changed = True
        if not changed:
            break
        full_ids = tokenizer(apply_template(tokenizer, msgs, False), add_special_tokens=False)["input_ids"]

    if len(full_ids) > max_seq_len:
        return None

    labels = [-100] * len(full_ids)
    turn_spans: list[tuple[int, int, str]] = []
    for idx, msg in enumerate(msgs):
        if msg.get("role") != "assistant":
            continue
        p_ids = tokenizer(apply_template(tokenizer, msgs[:idx], True), add_special_tokens=False)["input_ids"]
        u_ids = tokenizer(apply_template(tokenizer, msgs[: idx + 1], False), add_special_tokens=False)["input_ids"]
        start, end = len(p_ids), min(len(full_ids), len(u_ids))
        if end - start >= 4:
            for pos in range(start, end):
                labels[pos] = full_ids[pos]
            turn_spans.append((start, end, infer_turn_kind(msg.get("content", ""))))

    if not turn_spans:
        return None
    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "turn_spans": turn_spans,
        "sample_weight": float(record.get("sample_weight", 1.0)),
    }


def build_step_dpo_item(
    tokenizer: Any,
    record: dict[str, Any],
    max_seq_len: int = 16384,
) -> dict[str, Any] | None:
    """Build a shared-prefix `(h, a+, a-)` preference item with intact action completions."""
    prompt_messages = [dict(m) for m in record["prompt_messages"]]
    chosen_text = str(record["chosen"])
    rejected_text = str(record["rejected"])

    for _ in range(6):
        p_ids = tokenizer(apply_template(tokenizer, prompt_messages, True), add_special_tokens=False)["input_ids"]
        if len(p_ids) <= max_seq_len - 1200:
            break
        min_keep = 2000
        trimmable = [
            (i, len(m.get("content", "")) - min_keep)
            for i, m in enumerate(prompt_messages)
            if m.get("role") == "user" and len(m.get("content", "")) > min_keep + 400
        ]
        if not trimmable:
            break
        total_surplus = sum(s for _, s in trimmable)
        excess = len(p_ids) - (max_seq_len - 1400)
        target_trim = min(total_surplus, max(2000, int(excess * 4.2)))
        changed = False
        for i, surplus in trimmable:
            trim_i = int(round(target_trim * (surplus / float(total_surplus))))
            if trim_i < 200:
                continue
            txt = prompt_messages[i]["content"]
            new_len = max(min_keep, len(txt) - trim_i)
            keep_h = max(1000, int(new_len * 0.55))
            keep_t = max(1000, new_len - keep_h)
            if keep_h + keep_t < len(txt) - 64:
                prompt_messages[i]["content"] = txt[:keep_h] + "\n...[observation middle trimmed]...\n" + txt[-keep_t:]
                changed = True
        if not changed:
            break

    p_ids = tokenizer(apply_template(tokenizer, prompt_messages, True), add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(
        apply_template(tokenizer, prompt_messages + [{"role": "assistant", "content": chosen_text}], False),
        add_special_tokens=False,
    )["input_ids"][:max_seq_len]
    r_ids = tokenizer(
        apply_template(tokenizer, prompt_messages + [{"role": "assistant", "content": rejected_text}], False),
        add_special_tokens=False,
    )["input_ids"][:max_seq_len]

    p_len = len(p_ids)
    if len(c_ids) <= p_len + 4 or len(r_ids) <= p_len + 4 or c_ids == r_ids:
        return None
    return {
        "chosen_ids": torch.tensor(c_ids, dtype=torch.long),
        "chosen_labels": torch.tensor([-100] * p_len + c_ids[p_len:], dtype=torch.long),
        "rejected_ids": torch.tensor(r_ids, dtype=torch.long),
        "rejected_labels": torch.tensor([-100] * p_len + r_ids[p_len:], dtype=torch.long),
        "branch_type": str(record.get("dpo_type", "compile")),
        "sample_weight": float(record.get("sample_weight", 1.0)),
    }


def forward_selected_logits(model: Any, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    try:
        return model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0]
    except TypeError:
        return model(input_ids=ids, use_cache=False).logits[0, positions, :]


def turn_balanced_sft_loss(
    model: Any,
    item: dict[str, Any],
    device: torch.device,
    *,
    explore_weight: float = 1.35,
    compile_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    ids = item["input_ids"].unsqueeze(0).to(device)
    shift_labels = item["labels"].to(device)[1:]

    segments: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    for start, end, kind in item["turn_spans"]:
        s_idx, e_idx = max(0, start - 1), min(shift_labels.numel(), end - 1)
        if e_idx <= s_idx:
            continue
        t_targets = shift_labels[s_idx:e_idx]
        valid = torch.nonzero(t_targets != -100, as_tuple=False).squeeze(-1)
        if valid.numel() > 0:
            segments.append((s_idx + valid, t_targets[valid], kind))

    cat_pos = torch.cat([seg[0] for seg in segments], dim=0)
    cat_logits = forward_selected_logits(model, ids, cat_pos)

    weighted_sum = None
    weight_total = 0.0
    offset = 0
    for seg_pos, seg_targets, kind in segments:
        n_tok = seg_pos.numel()
        t_logits = cat_logits[offset : offset + n_tok].float()
        offset += n_tok
        t_nll = F.cross_entropy(t_logits, seg_targets, reduction="mean")
        w = explore_weight if kind == "explore" else compile_weight
        weighted_sum = (w * t_nll) if weighted_sum is None else (weighted_sum + w * t_nll)
        weight_total += w

    loss = (weighted_sum / weight_total) * item["sample_weight"]
    return loss, {"total_nll": float((weighted_sum / weight_total).detach().cpu())}


def sequence_logprob(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = input_ids.unsqueeze(0).to(device)
    shift_labels = labels[1:].to(device)
    pos = torch.nonzero(shift_labels != -100, as_tuple=False).squeeze(-1)
    sel_logits = forward_selected_logits(model, ids, pos).float()
    sum_nll = F.cross_entropy(sel_logits, shift_labels[pos], reduction="sum")
    return -sum_nll, sum_nll / float(pos.numel())


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.10) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def save_checkpoint(peft_model: Any, tokenizer: Any, base_model_dir: Path, output_dir: Path, merge: bool) -> None:
    from safetensors.torch import load_file, save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    if not merge or not (base_model_dir / "model.safetensors.index.json").exists():
        peft_model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        return

    merged_sd = peft_model.merge_and_unload().state_dict()
    for item in base_model_dir.iterdir():
        if item.is_file() and not item.name.startswith(".") and not item.name.endswith(".safetensors"):
            shutil.copy2(item, output_dir / item.name)
    idx_data = json.loads((base_model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard_name in sorted(set(idx_data["weight_map"].values())):
        tensors = load_file(str(base_model_dir / shard_name), device="cpu")
        for key in list(tensors.keys()):
            if key in merged_sd and "layers." in key:
                tensors[key] = merged_sd[key].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        save_file(tensors, str(output_dir / shard_name), metadata={"format": "pt"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SPECTRA Pointer Navigator (Turn-Balanced SFT + Step-DPO)")
    parser.add_argument("--base-model", type=str, required=True, help="HuggingFace model ID or local checkpoint path")
    parser.add_argument("--sft-jsonl", type=Path, default=None, help="Verified multi-turn SFT JSONL")
    parser.add_argument("--dpo-jsonl", type=Path, default=None, help="Prefix-aligned Step-DPO JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save adapter or merged weights")
    parser.add_argument("--merge-weights", action="store_true", help="Export merged safetensors shards for vLLM")
    parser.add_argument("--explore-turn-weight", type=float, default=1.35)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--sft-lr", type=float, default=1.0e-4)
    parser.add_argument("--dpo-epochs", type=int, default=1)
    parser.add_argument("--dpo-lr", type=float, default=5.0e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.10)
    parser.add_argument("--dpo-nll-alpha", type=float, default=0.15)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    sft_items = [
        x
        for r in read_jsonl(args.sft_jsonl)
        if args.sft_epochs > 0 and (x := build_turn_balanced_sft_item(tokenizer, r, args.max_seq_len)) is not None
    ]
    dpo_items = [
        x
        for r in read_jsonl(args.dpo_jsonl)
        if args.dpo_epochs > 0 and (x := build_step_dpo_item(tokenizer, r, args.max_seq_len)) is not None
    ]
    if not sft_items and not dpo_items:
        raise RuntimeError("No valid training items found in --sft-jsonl or --dpo-jsonl.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    if device.type == "cuda":
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=DEFAULT_LORA_REGEX,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    if sft_items:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.sft_lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(sft_items) * args.sft_epochs / args.grad_accum))
        warmup = max(2, int(round(0.10 * total_steps)))
        step_idx, micro = 0, 0
        opt.zero_grad()
        for epoch in range(args.sft_epochs):
            order = list(range(len(sft_items)))
            random.Random(args.seed + epoch).shuffle(order)
            ep_losses: list[float] = []
            for i, idx in enumerate(order, 1):
                loss, diag = turn_balanced_sft_loss(
                    model, sft_items[idx], device, explore_weight=args.explore_turn_weight
                )
                (loss / args.grad_accum).backward()
                ep_losses.append(diag["total_nll"])
                micro += 1
                if micro % args.grad_accum == 0 or i == len(order):
                    lr_now = cosine_lr(step_idx, total_steps, args.sft_lr, warmup)
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
                    step_idx += 1
            print(f"[Stage 3 SFT] Epoch {epoch + 1}/{args.sft_epochs} mean_nll={sum(ep_losses)/len(ep_losses):.4f}")

    if dpo_items:
        model.eval()
        ref_logps: list[tuple[float, float]] = []
        with torch.no_grad():
            for item in dpo_items:
                c_lp, _ = sequence_logprob(model, item["chosen_ids"], item["chosen_labels"], device)
                r_lp, _ = sequence_logprob(model, item["rejected_ids"], item["rejected_labels"], device)
                ref_logps.append((float(c_lp.cpu()), float(r_lp.cpu())))
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.dpo_lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(dpo_items) * args.dpo_epochs / args.grad_accum))
        warmup = max(1, int(round(0.10 * total_steps)))
        step_idx, micro = 0, 0
        opt.zero_grad()
        for epoch in range(args.dpo_epochs):
            order = list(range(len(dpo_items)))
            random.Random(args.seed + 200 + epoch).shuffle(order)
            wins = 0
            for i, idx in enumerate(order, 1):
                item = dpo_items[idx]
                ref_c, ref_r = ref_logps[idx]
                w = item["sample_weight"]
                with torch.no_grad():
                    r_lp_det, _ = sequence_logprob(model, item["rejected_ids"], item["rejected_labels"], device)
                    pi_r_val = float(r_lp_det.detach().cpu())
                pi_c, c_nll = sequence_logprob(model, item["chosen_ids"], item["chosen_labels"], device)
                margin = args.dpo_beta * ((float(pi_c.detach().cpu()) - ref_c) - (pi_r_val - ref_r))
                wins += int(margin > 0)
                sig_neg = float(torch.sigmoid(torch.tensor(-margin)).item())
                (w * (-sig_neg * args.dpo_beta * pi_c + args.dpo_nll_alpha * c_nll) / args.grad_accum).backward()
                pi_r, _ = sequence_logprob(model, item["rejected_ids"], item["rejected_labels"], device)
                (w * (sig_neg * args.dpo_beta * pi_r) / args.grad_accum).backward()
                micro += 1
                if micro % args.grad_accum == 0 or i == len(order):
                    lr_now = cosine_lr(step_idx, total_steps, args.dpo_lr, warmup)
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
                    step_idx += 1
            print(f"[Stage 4 Step-DPO] Epoch {epoch + 1}/{args.dpo_epochs} pref_acc={wins/len(order):.3f}")

    model.eval()
    save_checkpoint(model, tokenizer, Path(args.base_model), args.output_dir, args.merge_weights)
    print(f"[Done] Saved trained navigator to {args.output_dir} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
