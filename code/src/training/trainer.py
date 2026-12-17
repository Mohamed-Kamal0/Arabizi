"""Shared DDP + AMP training engine with exact resume, auxiliary CTC, EMA, curriculum,
2-stage Gold fine-tuning, Top-K checkpoint averaging, validation decoding tuning, and standardized exports.
"""
from __future__ import annotations

import copy
import csv
import datetime as dt
import json
import math
import os
import re
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.augmentation import FrancoAugmenter
from ..data.dataset import (
    TransliterationDataset,
    build_token_bucket_batches,
    collate_transliteration,
    load_eval_panel,
    load_training_rows,
    verify_cleaned_dataset,
)
from ..data.phonetic import tokenize_for_alignment
from ..data.probes import ALL_PROBES, CORE_PHONETIC_PROBES, ENGLISH_LOANWORD_PROBES
from ..data.statistical_phonetics import StatisticalPhoneticModel
from ..data.tokenizer import (
    BOS_ID,
    CharacterTokenizer,
    EOS_ID,
    PAD_ID,
    SubwordBPETokenizer,
)
from ..evaluation.error_analysis import export_predictions_csv, export_confusion_csv, run_error_analysis
from ..evaluation.metrics import EVALUATION_PROTOCOL, compute_corpus_metrics, evaluation_identity
from ..inference.decoder import translate_documents
from ..models.factory import build_model, count_parameters
from ..utils.hardware import DistContext, cleanup_distributed, detect_hardware, gpu_memory_mb, setup_distributed
from ..utils.io import atomic_write_json, deep_merge
from ..utils.seed import capture_rng_state, restore_rng_state, seed_everything
from .checkpoint import (
    TopKCheckpointManager,
    atomic_torch_save,
    average_state_dicts,
    load_portable_model,
    save_portable_model,
    save_training_checkpoint,
    verify_checkpoint_compatibility,
)


def apply_execution_mode(config: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Merge named execution mode preset (smoke/fast/pilot/recommended/max_perf) into base config."""
    cfg = copy.deepcopy(config)
    modes = cfg.get("modes", {})
    if mode in modes and modes[mode]:
        cfg = deep_merge(cfg, modes[mode])
    cfg["execution_mode"] = mode
    return cfg


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_type: str,
    total_steps: int,
    warmup_ratio: float = 0.06,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if scheduler_type == "inv_sqrt":
            return math.sqrt(float(warmup) / float(max(step, warmup)))
        # Default: cosine decay to min_lr_ratio
        progress = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _compute_aux_ctc_loss(
    ctc_logits: torch.Tensor,  # [B, S, V]
    src_ids: torch.Tensor,     # [B, S]
    tgt_ids: torch.Tensor,     # [B, T] (with BOS and EOS)
) -> torch.Tensor:
    """Compute auxiliary encoder CTC loss (blank=PAD_ID=0) strictly over valid target chars."""
    src_lens = src_ids.ne(PAD_ID).sum(dim=1)
    chars = tgt_ids[:, 1:]
    tgt_lens = (chars.ne(EOS_ID) & chars.ne(PAD_ID)).sum(dim=1)
    log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
    return F.ctc_loss(log_probs, chars.contiguous(), src_lens, tgt_lens,
                      blank=PAD_ID, reduction="none", zero_infinity=True)


def _write_history_csv(path: Path, history: Sequence[Dict[str, Any]]) -> None:
    if not history:
        return
    keys = [
        "stage", "epoch", "global_step", "train_loss", "val_loss",
        "val_cer", "val_wer", "val_exact_match", "lr", "epoch_seconds", "peak_gpu_mb",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            writer.writerow(row)


@torch.inference_mode()
def _compute_val_loss(
    model: nn.Module,
    tokenizer: CharacterTokenizer,
    val_panel: Sequence[Dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> float:
    """Compute teacher-forced validation token cross-entropy on bounded panel chunks."""
    model.eval()
    pairs: List[Dict[str, Any]] = []
    for r in val_panel:
        s_lines = [ln.strip() for ln in (r["Franco"] or "").splitlines() if ln.strip()]
        t_lines = [ln.strip() for ln in (r["Egyptian"] or "").splitlines() if ln.strip()]
        if len(s_lines) == len(t_lines) and s_lines:
            for s_ln, t_ln in zip(s_lines[:8], t_lines[:8]):
                if len(s_ln) <= 320 and len(t_ln) <= 350:
                    pairs.append({"source": s_ln, "target": t_ln, "weight": 1.0, "quality_score": 1.0})
        else:
            s_one = " ".join(s_lines)[:320]
            t_one = " ".join(t_lines)[:350]
            if s_one and t_one:
                pairs.append({"source": s_one, "target": t_one, "weight": 1.0, "quality_score": 1.0})
    if not pairs:
        return 0.0
    ds = TransliterationDataset(pairs, tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_transliteration)
    tot_loss = 0.0
    tot_tok = 0
    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        src_bnds = batch["src_boundaries"].to(device)
        src_grps = batch["src_word_groups"].to(device)
        tgt_ids = batch["tgt_ids"].to(device)
        tgt_in = tgt_ids[:, :-1]
        tgt_out = tgt_ids[:, 1:]
        with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
            logits = model(src_ids, tgt_in, src_bnds, src_grps)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        tot_loss += float(loss.item())
        tot_tok += int(tgt_out.ne(PAD_ID).sum().item())
    return tot_loss / max(tot_tok, 1)


def _evaluate_model_on_panel(
    model: nn.Module,
    tokenizer: CharacterTokenizer,
    panel: Sequence[Dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    phonetic_rerank_weight: float = 0.0,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
    with_edit_rates: bool = True,
    strategy: str = "autoregressive",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
    t0 = time.monotonic()
    sources = [r["Franco"] for r in panel]
    preds = translate_documents(
        model,
        tokenizer,
        sources,
        device,
        strategy=strategy,
        batch_size=batch_size,
        beam_size=beam_size,
        length_penalty=length_penalty,
        phonetic_rerank_weight=phonetic_rerank_weight,
        phonetic_model=phonetic_model,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    elapsed = time.monotonic() - t0
    records = [
        {
            "ID": r.get("ID", str(i)),
            "mode": r.get("mode", "unknown"),
            "source": r["Franco"],
            "reference": r["Egyptian"],
            "prediction": p,
        }
        for i, (r, p) in enumerate(zip(panel, preds))
    ]
    metrics = compute_corpus_metrics([r["reference"] for r in records], [r["prediction"] for r in records], with_edit_rates=with_edit_rates)
    return metrics, records, elapsed


def _effective_eval_batch_size(base_bs: int, beam_size: int) -> int:
    """Scale decoding batch size inversely with beam width to keep GPU utilization high without OOM churn."""
    return max(8, int(base_bs) // max(1, int(beam_size)))


def _evaluate_model_distributed(
    model: nn.Module,
    tokenizer: CharacterTokenizer,
    panel: Sequence[Dict[str, Any]],
    ctx: DistContext,
    out_dir: Path,
    *,
    batch_size: int = 32,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    phonetic_rerank_weight: float = 0.0,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
    with_edit_rates: bool = True,
    strategy: str = "autoregressive",
    chunk_docs: int = 4096,
) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]], float]:
    """Evaluate a panel across all DDP ranks using length-balanced macro-chunked sharding."""
    if ctx.world_size <= 1:
        return _evaluate_model_on_panel(
            model,
            tokenizer,
            panel,
            ctx.device,
            batch_size=batch_size,
            beam_size=beam_size,
            length_penalty=length_penalty,
            phonetic_rerank_weight=phonetic_rerank_weight,
            phonetic_model=phonetic_model,
            with_edit_rates=with_edit_rates,
            strategy=strategy,
            use_amp=ctx.use_amp,
            amp_dtype=ctx.amp_dtype,
        )

    t0 = time.monotonic()
    order = sorted(range(len(panel)), key=lambda i: len(panel[i]["Franco"] or ""), reverse=True)
    local_preds: Dict[int, str] = {}
    step_docs = max(ctx.world_size, int(chunk_docs))

    for start in range(0, len(order), step_docs):
        window = order[start : start + step_docs]
        my_indices = window[ctx.rank :: ctx.world_size]
        if my_indices:
            my_sources = [panel[i]["Franco"] for i in my_indices]
            my_out = translate_documents(
                model,
                tokenizer,
                my_sources,
                ctx.device,
                strategy=strategy,
                batch_size=batch_size,
                beam_size=beam_size,
                length_penalty=length_penalty,
                phonetic_rerank_weight=phonetic_rerank_weight,
                phonetic_model=phonetic_model,
                use_amp=ctx.use_amp,
                amp_dtype=ctx.amp_dtype,
            )
            for idx, pred in zip(my_indices, my_out):
                local_preds[idx] = pred
        # Keep NCCL ranks synchronized per macro-chunk so long evaluations never trip watchdog timeouts.
        dist.barrier()

    shard_path = out_dir / f".eval_shard_r{ctx.rank}.json"
    atomic_write_json(shard_path, {str(k): v for k, v in local_preds.items()}, indent=None)
    dist.barrier()

    metrics_out: Optional[Dict[str, Any]] = None
    records_out: Optional[List[Dict[str, Any]]] = None
    elapsed = time.monotonic() - t0
    if ctx.is_main:
        all_preds: List[str] = [""] * len(panel)
        seen = 0
        for r in range(ctx.world_size):
            sp = out_dir / f".eval_shard_r{r}.json"
            data = json.loads(sp.read_text(encoding="utf-8"))
            for k_str, pred in data.items():
                all_preds[int(k_str)] = pred
                seen += 1
            sp.unlink(missing_ok=True)
        if seen != len(panel):
            raise RuntimeError(f"Distributed evaluation prediction count mismatch: got {seen}, expected {len(panel)}")
        records_out = [
            {
                "ID": r.get("ID", str(i)),
                "mode": r.get("mode", "unknown"),
                "source": r["Franco"],
                "reference": r["Egyptian"],
                "prediction": p,
            }
            for i, (r, p) in enumerate(zip(panel, all_preds))
        ]
        metrics_out = compute_corpus_metrics(
            [r["reference"] for r in records_out],
            [r["prediction"] for r in records_out],
            with_edit_rates=with_edit_rates,
        )
    dist.barrier()
    return metrics_out, records_out, elapsed


def _broadcast_object(obj: Any, ctx: DistContext) -> Any:
    if ctx.world_size <= 1:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _gather_rng_states(ctx: DistContext, loss_sum: float, token_sum: float) -> List[Dict[str, Any]]:
    local_state = capture_rng_state(ctx.device)
    local_state.update(loss_sum=loss_sum, token_sum=token_sum)
    if ctx.world_size <= 1:
        return [local_state]
    gathered: List[Optional[Dict[str, Any]]] = [None] * ctx.world_size
    dist.all_gather_object(gathered, local_state)
    return [g for g in gathered if g is not None]


def _run_training_stage(
    *,
    stage_name: str,
    model: nn.Module,
    ddp_model: nn.Module,
    tokenizer: CharacterTokenizer,
    train_rows: List[Dict[str, Any]],
    val_panel: List[Dict[str, Any]],
    augmenter: Optional[FrancoAugmenter],
    ctx: DistContext,
    tcfg: Dict[str, Any],
    mcfg: Dict[str, Any],
    out_dir: Path,
    dataset_fp: str,
    split_fp: str,
    experiment_id: str,
    train_word_freq: Dict[str, int],
    epochs: int,
    lr: float,
    resume_state: Optional[Dict[str, Any]],
    top_k_mgr: TopKCheckpointManager,
    history: List[Dict[str, Any]],
    best_val_cer: float,
    label_smoothing_override: Optional[float] = None,
    final_eval_reserve_sec: float = 7800.0,
    planned_stage2_epochs: int = 0,
    first_epoch_scale: float = 1.0,
) -> Tuple[float, int]:
    """Execute one training stage (Stage 1 broad or Stage 2 Gold fine-tuning) with mid-epoch checkpoint/resume."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    max_batch = int(tcfg.get("max_batch_size", 64))
    max_tokens = int(tcfg.get("max_tokens", 12288))
    grad_accum = max(1, int(tcfg.get("grad_accum", 2)))
    seed = int(tcfg.get("seed", 42))
    curriculum = bool(tcfg.get("curriculum", False)) and stage_name == "stage1"
    ctc_weight = float(mcfg.get("ctc_weight", 0.0))
    label_smoothing = float(tcfg.get("label_smoothing", 0.05) if label_smoothing_override is None else label_smoothing_override)
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    patience = int(tcfg.get("patience", 5))
    ema_decay = float(tcfg.get("ema_decay", 0.0))
    ckpt_every = int(tcfg.get("checkpoint_every_steps", 500))
    num_workers = 0 if os.name == "nt" else int(tcfg.get("num_workers", 0))

    # Estimate total optimizer updates across epochs
    est_batches_per_ep = len(
        build_token_bucket_batches(
            train_rows, max_batch_size=max_batch, max_tokens=max_tokens, seed=seed, epoch=0, world_size=ctx.world_size
        )
    ) // max(1, ctx.world_size)
    planned_updates = max(1, math.ceil(est_batches_per_ep / grad_accum) * epochs)
    scheduler = _build_scheduler(
        optimizer,
        scheduler_type=str(tcfg.get("scheduler", "cosine")),
        total_steps=planned_updates,
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.06)),
        min_lr_ratio=float(tcfg.get("min_lr_ratio", 0.05)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(ctx.use_amp and ctx.amp_dtype == torch.float16))
    ema_state: Dict[str, torch.Tensor] = (
        {k: p.detach().clone() for k, p in model.named_parameters()} if ema_decay > 0.0 else {}
    )

    start_epoch = 0
    batch_cursor = 0
    global_step = 0
    stale_epochs = 0

    if resume_state is not None and resume_state.get("stage") == stage_name:
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        if resume_state.get("scaler_state_dict"):
            scaler.load_state_dict(resume_state["scaler_state_dict"])
        start_epoch = int(resume_state.get("epoch", 0))
        batch_cursor = int(resume_state.get("batch_cursor", 0))
        global_step = int(resume_state.get("global_step", 0))
        stale_epochs = int(resume_state.get("stale_epochs", 0))
        if ema_decay > 0.0 and resume_state.get("ema_state_dict"):
            ema_state = {k: v.to(ctx.device) for k, v in resume_state["ema_state_dict"].items()}
        rng_list = resume_state.get("rng_states", [])
        if ctx.rank < len(rng_list):
            restore_rng_state(rng_list[ctx.rank], ctx.device)
        if ctx.is_main:
            print(f"[{stage_name}] Resumed at epoch={start_epoch + 1}, cursor={batch_cursor}, step={global_step}, best_cer={best_val_cer:.5f}", flush=True)

    if resume_state and batch_cursor and len(resume_state.get("rng_states", [])) != ctx.world_size:
        raise ValueError("Mid-epoch resume requires the same number of ranks.")
    latest_ckpt = out_dir / "latest_checkpoint.pt"
    best_model_path = out_dir / "best_model.pt"

    def _save_latest(ep_idx: int, cur_idx: int) -> None:
        rngs = _gather_rng_states(ctx, *epoch_totals.tolist())
        if ctx.is_main:
            save_training_checkpoint(
                latest_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=ep_idx,
                batch_cursor=cur_idx,
                global_step=global_step,
                best_val_cer=best_val_cer,
                stale_epochs=stale_epochs,
                history=history,
                rng_states=rngs,
                tokenizer=tokenizer,
                model_config=mcfg,
                training_config=tcfg,
                dataset_fingerprint=dataset_fp,
                split_fingerprint=split_fp,
                experiment_id=experiment_id,
                ema_state=ema_state if ema_state else None,
                stage=stage_name,
            )

    best_epoch_seen = 0
    for ep in range(start_epoch, epochs):
        deadline = os.environ.get("FRANCO_SESSION_DEADLINE")
        if deadline:
            stop = False
            if ctx.is_main and history:
                last_sec = max(float(history[-1]["epoch_seconds"]), 60.0)
                scale = first_epoch_scale if (ep == start_epoch and history[-1].get("stage") != stage_name) else 1.0
                estimate = max(last_sec * scale, 60.0)
                stage2_reserve = (
                    0.70 * estimate * min(planned_stage2_epochs, 2)
                    if (stage_name == "stage1" and planned_stage2_epochs > 0)
                    else 0.0
                )
                stop = time.monotonic() + 1.20 * estimate + final_eval_reserve_sec + stage2_reserve >= float(deadline)
            if _broadcast_object(stop, ctx):
                if ctx.is_main:
                    msg = (
                        "Reserving session time for Stage 2 Gold fine-tuning and final validation."
                        if (stage_name == "stage1" and planned_stage2_epochs > 0)
                        else "Reserving session time for final validation."
                    )
                    print(f"[{stage_name}] {msg}", flush=True)
                break
        if stale_epochs >= patience:
            if ctx.is_main:
                print(f"[{stage_name}] Early stopping triggered at epoch {ep} (patience={patience}).", flush=True)
            break

        ep_t0 = time.monotonic()
        ddp_model.train()
        curr_min_score = 0.0
        if curriculum:
            if ep == 0:
                curr_min_score = 0.85
            elif ep == 1:
                curr_min_score = 0.76

        all_batches = build_token_bucket_batches(
            train_rows,
            max_batch_size=max_batch,
            max_tokens=max_tokens,
            seed=seed,
            epoch=ep,
            world_size=ctx.world_size,
            curriculum_min_score=curr_min_score,
        )
        rank_batches = all_batches[ctx.rank :: ctx.world_size]
        ds = TransliterationDataset(
            train_rows,
            tokenizer,
            augmenter=augmenter,
            seed=seed,
            epoch=ep,
        )
        loader = DataLoader(
            ds,
            batch_sampler=rank_batches[batch_cursor:],
            collate_fn=collate_transliteration,
            num_workers=num_workers,
            pin_memory=(ctx.device.type == "cuda"),
            generator=torch.Generator().manual_seed(seed + ep),
        )

        optimizer.zero_grad(set_to_none=True)
        accum_denom = torch.zeros((), device=ctx.device, dtype=torch.float32)
        prior = resume_state["rng_states"][ctx.rank] if batch_cursor and resume_state else {}
        epoch_totals = torch.tensor(
            [prior.get("loss_sum", 0.0), prior.get("token_sum", 0.0)],
            dtype=torch.float64, device=ctx.device,
        )

        pbar = tqdm(
            enumerate(loader, start=batch_cursor + 1),
            total=len(rank_batches) - batch_cursor,
            desc=f"{stage_name} ep {ep + 1}/{epochs}",
            disable=not ctx.is_main,
            mininterval=10,
        )
        for cur, batch in pbar:
            src_ids = batch["src_ids"].to(ctx.device, non_blocking=True)
            src_bnds = batch["src_boundaries"].to(ctx.device, non_blocking=True)
            src_grps = batch["src_word_groups"].to(ctx.device, non_blocking=True)
            tgt_ids = batch["tgt_ids"].to(ctx.device, non_blocking=True)
            weights = batch["weights"].to(ctx.device, non_blocking=True)

            tgt_in = tgt_ids[:, :-1]
            tgt_out = tgt_ids[:, 1:]

            do_step = (cur % grad_accum == 0) or (cur == len(rank_batches))
            sync_ctx = ddp_model.no_sync() if (ctx.world_size > 1 and not do_step) else nullcontext()

            with sync_ctx:
                with torch.amp.autocast(
                    ctx.device.type, enabled=(ctx.use_amp and ctx.device.type == "cuda"), dtype=ctx.amp_dtype
                ):
                    if ctc_weight > 0.0 and getattr(model, "ctc_head", None) is not None:
                        logits, ctc_logits = ddp_model(src_ids, tgt_in, src_bnds, src_grps, return_ctc=True)
                    else:
                        logits = ddp_model(src_ids, tgt_in, src_bnds, src_grps, return_ctc=False)
                        ctc_logits = None

                    per_tok = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_out.reshape(-1),
                        ignore_index=PAD_ID,
                        reduction="none",
                        label_smoothing=label_smoothing,
                    ).view_as(tgt_out)

                    valid_mask = tgt_out.ne(PAD_ID).float() * weights[:, None]
                    weighted_sum = (per_tok * weights[:, None]).sum()
                    batch_tok_w = valid_mask.sum()

                    # Scale down by nominal token budget to avoid FP16 overflow before global reduction
                    scaled_ce = weighted_sum / float(max_tokens)
                    total_loss = scaled_ce
                    if ctc_logits is not None:
                        ctc_losses = _compute_aux_ctc_loss(ctc_logits, src_ids, tgt_ids)
                        total_loss = total_loss + ctc_weight * (ctc_losses * weights).sum() / max_tokens
                scaler.scale(total_loss).backward()

            accum_denom += batch_tok_w.detach()
            epoch_totals += torch.stack((weighted_sum.detach(), batch_tok_w.detach()))

            if not do_step:
                continue

            if ctx.world_size > 1:
                dist.all_reduce(accum_denom)

            scaler.unscale_(optimizer)
            norm_factor = (float(ctx.world_size) * float(max_tokens)) / accum_denom.clamp_min(1.0)
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            torch._foreach_mul_(grads, norm_factor)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(optimizer)
            scaler.update()
            step_ok = (not scaler.is_enabled()) or (scaler.get_scale() >= prev_scale)
            if step_ok:
                scheduler.step()
                global_step += 1
                if ema_state:
                    effective_decay = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        for k, p in model.named_parameters():
                            ema_state[k].lerp_(p.detach(), 1.0 - effective_decay)

            optimizer.zero_grad(set_to_none=True)
            accum_denom.zero_()

            if step_ok and ckpt_every > 0 and global_step > 0 and (global_step % ckpt_every == 0):
                _save_latest(ep, cur)

        # Synchronize epoch train loss across ranks
        if ctx.world_size > 1:
            dist.all_reduce(epoch_totals)
        ep_loss_sum, ep_tok_sum = epoch_totals.tolist()
        train_loss = ep_loss_sum / max(ep_tok_sum, 1.0)

        orig_params = {}
        try:
            for k, p in model.named_parameters():
                if k in ema_state:
                    orig_params[k] = p.data
                    p.data = ema_state[k]
            print(f"Rank {ctx.rank}: validating {len(val_panel[ctx.rank::ctx.world_size]):,} documents", flush=True)
            eval_beam = int(tcfg.get("eval_beam_size", 1))
            metrics, _, _ = _evaluate_model_on_panel(
                model, tokenizer, val_panel[ctx.rank::ctx.world_size], ctx.device,
                with_edit_rates=False,
                strategy=tcfg.get("checkpoint_decoder", "autoregressive"),
                batch_size=_effective_eval_batch_size(int(tcfg.get("eval_batch_size", 32)), eval_beam),
                beam_size=eval_beam,
                length_penalty=float(tcfg.get("length_penalty", 0.6)),
                use_amp=ctx.use_amp, amp_dtype=ctx.amp_dtype,
            )
            fields = ("char_edits", "ref_chars", "word_edits", "ref_words", "exact_matches", "rows")
            counts = torch.tensor([metrics[k] for k in fields], dtype=torch.long, device=ctx.device)
            if ctx.world_size > 1:
                dist.all_reduce(counts)
            ce, nc, we, nw, exact, n = counts.tolist()
            val_metrics = dict(zip(fields, counts.tolist()))
            val_metrics.update(CER=ce / max(1, nc), WER=we / max(1, nw), exact_match=exact / max(1, n))
            if ctx.is_main:
                print("Computing validation loss and saving selected checkpoint...", flush=True)
                val_loss = _compute_val_loss(
                    model, tokenizer, val_panel, ctx.device, batch_size=int(tcfg.get("eval_batch_size", 32)),
                    use_amp=ctx.use_amp, amp_dtype=ctx.amp_dtype,
                )
                val_cer = float(val_metrics["CER"])
                eval_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                top_k_mgr.record(val_cer, len(history) + 1, eval_sd)

                if val_cer < best_val_cer:
                    best_val_cer = val_cer
                    best_epoch_seen = len(history) + 1
                    stale_epochs = 0
                    save_portable_model(
                        best_model_path,
                        model_state_dict=eval_sd,
                        tokenizer=tokenizer,
                        model_config=mcfg,
                        dataset_fingerprint=dataset_fp,
                        split_fingerprint=split_fp,
                        experiment_id=experiment_id,
                        val_metrics=val_metrics,
                        decoding_config={"strategy": tcfg.get("checkpoint_decoder", "autoregressive"),
                                         "beam_size": int(tcfg.get("eval_beam_size", 1)),
                                         "length_penalty": float(tcfg.get("length_penalty", 0.6))},
                        epoch=best_epoch_seen,
                        train_word_freq=train_word_freq,
                    )
                else:
                    stale_epochs += 1
        finally:
            for k, p in model.named_parameters():
                if k in orig_params:
                    p.data = orig_params[k]

        if ctx.is_main:
            ep_sec = round(time.monotonic() - ep_t0, 2)
            row_log = {
                "stage": stage_name,
                "epoch": len(history) + 1,
                "global_step": global_step,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_cer": round(val_cer, 6),
                "val_wer": round(float(val_metrics["WER"]), 6),
                "val_exact_match": round(float(val_metrics["exact_match"]), 6),
                "lr": round(float(scheduler.get_last_lr()[0]), 8),
                "epoch_seconds": ep_sec,
                "peak_gpu_mb": gpu_memory_mb(ctx.device),
            }
            history.append(row_log)
            _write_history_csv(out_dir / "training_history.csv", history)
            print(
                f"[{stage_name}] Epoch {ep + 1}/{epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_CER={val_cer:.2%} | val_WER={val_metrics['WER']:.2%} | "
                f"best_CER={best_val_cer:.2%} | {ep_sec:.1f}s",
                flush=True,
            )

        best_val_cer, stale_epochs = _broadcast_object((best_val_cer, stale_epochs), ctx)
        batch_cursor = 0
        _save_latest(ep + 1, 0)

    return best_val_cer, best_epoch_seen


def run_experiment(
    *,
    data_dir: Path | str,
    out_dir: Path | str,
    config: Dict[str, Any],
    mode: str = "recommended",
    resume: bool = False,
    force_cpu: bool = False,
    eval_test: bool = False,
    init_from_checkpoint: Optional[Path | str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
    finalize_only: bool = False,
) -> Dict[str, Any]:
    """Full end-to-end training, checkpoint averaging, decoding tuning, evaluation, and standardized export."""
    t_total = time.monotonic()
    saved_spec = Path(out_dir) / "run_spec.json"
    if resume and saved_spec.is_file():
        spec = json.loads(saved_spec.read_text(encoding="utf-8"))
        mode = spec["mode"]
    cfg = apply_execution_mode(config, mode)
    if cli_overrides:
        cfg = deep_merge(cfg, cli_overrides)
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    experiment_id = str(cfg.get("experiment_id", mcfg.get("arch", "experiment")))

    if mode in ("finetune", "short_finetune") and not (resume or init_from_checkpoint):
        raise ValueError(f"Mode {mode!r} requires an existing best_model.pt (--init-from or --resume).")
    ctx = setup_distributed(force_cpu=force_cpu, amp=True)
    tcfg["data_config"] = dict(dcfg)
    tcfg["world_size"] = ctx.world_size
    seed = int(tcfg.get("seed", 42))
    seed_everything(seed + ctx.rank)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Verify pre-cleaned dataset fingerprint (NEVER reruns data cleaning!)
        verified = verify_cleaned_dataset(data_dir)
        dataset_fp = verified["fingerprint"]["dataset_fingerprint"]
        split_fp = verified["fingerprint"]["split_fingerprint"]

        if ctx.is_main:
            print(f"=== Experiment: {experiment_id} (mode={mode}) ===", flush=True)
            print(f"Device: {ctx.device} | world_size={ctx.world_size} | AMP={ctx.use_amp} ({ctx.amp_dtype})", flush=True)
            print(f"Dataset fingerprint: {dataset_fp[:16]} | Split: {split_fp}", flush=True)

        # 2. Load cleaned training rows & frozen verbatim validation panel
        train_rows = load_training_rows(
            data_dir,
            variant=str(dcfg.get("variant", "gold_silver")),
            max_rows=dcfg.get("max_rows"),
            seed=seed,
            use_confidence_weights=bool(dcfg.get("use_confidence_weights", False)),
        )
        val_panel = load_eval_panel(data_dir, split="val", max_rows=tcfg.get("eval_max_rows"))
        if not val_panel or not any(r["Egyptian"] for r in val_panel):
            raise ValueError("Validation requires labeled documents")

        full_val_panel = val_panel
        selection_docs = tcfg.get("selection_docs")
        if selection_docs:
            indices = random.Random(seed).sample(range(len(val_panel)), min(selection_docs, len(val_panel)))
            val_panel = [val_panel[i] for i in sorted(indices)]

        # Word frequencies from training set ONLY (using same alignment tokenizer as error_analysis.py)
        train_word_freq: Dict[str, int] = {}
        if ctx.is_main:
            wc: Counter = Counter()
            for r in train_rows:
                wc.update(tokenize_for_alignment(r["source"], "")[0])
            train_word_freq = dict(wc)

        # 3. Check resume checkpoint or fit tokenizer strictly on training rows
        latest_ckpt_path = out / "latest_checkpoint.pt"
        resume_state: Optional[Dict[str, Any]] = None
        init_payload: Optional[Dict[str, Any]] = None
        if resume and not latest_ckpt_path.is_file():
            raise FileNotFoundError(f"Resume needs the saved run folder containing {latest_ckpt_path.name}")
        if not resume and any((out / name).exists() for name in ("best_model.pt", "latest_checkpoint.pt", "top_k_checkpoints")):
            raise FileExistsError(f"Choose a fresh experiment folder or resume {out}")
        if resume and latest_ckpt_path.is_file():
            resume_state = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
            verify_checkpoint_compatibility(
                resume_state,
                dataset_fingerprint=dataset_fp,
                split_fingerprint=split_fp,
                model_config=mcfg,
            )
            previous = resume_state.get("training_config", {})
            if resume_state.get("experiment_id") != experiment_id or resume_state.get("model_config") != mcfg:
                raise ValueError("Resume experiment or model configuration mismatch")
            for key in set(tcfg) | set(previous):
                if key not in {"epochs", "checkpoint_every_steps", "patience", "num_workers", "eval_batch_size"} and previous.get(key) != tcfg.get(key):
                    raise ValueError(f"Resume training configuration mismatch: {key}")
            if resume_state["epoch"] and not (out / "best_model.pt").is_file():
                raise FileNotFoundError("Resume needs best_model.pt from the same saved run.")
            tokenizer = CharacterTokenizer.from_dict(resume_state["tokenizer"])
            if resume_state.get("model_config"):
                mcfg = dict(resume_state["model_config"])
                cfg["model"] = mcfg
        elif init_from_checkpoint is not None:
            init_path = Path(init_from_checkpoint)
            if not init_path.is_file():
                raise FileNotFoundError(f"Requested --init-from checkpoint does not exist: {init_path}")
            init_payload = torch.load(init_path, map_location="cpu", weights_only=False)
            parent_dfp = verified["split_manifest"].get("parent_dataset_fingerprint")
            if parent_dfp and init_payload.get("dataset_fingerprint") == parent_dfp:
                verify_checkpoint_compatibility(
                    init_payload,
                    dataset_fingerprint=parent_dfp,
                    split_fingerprint="",
                    model_config=mcfg,
                )
                if ctx.is_main:
                    print(
                        f"Initialized weights from parent cleaned dataset checkpoint ({parent_dfp[:16]}) "
                        f"for evaluation policy '{verified['split_manifest'].get('evaluation_reference_policy')}'.",
                        flush=True,
                    )
            else:
                verify_checkpoint_compatibility(
                    init_payload,
                    dataset_fingerprint=dataset_fp,
                    split_fingerprint=split_fp,
                    model_config=mcfg,
                )
            tokenizer = CharacterTokenizer.from_dict(init_payload["tokenizer"])
            mcfg = dict(init_payload["model_config"])
            cfg["model"] = mcfg
        else:
            if dcfg.get("tokenizer", "char") == "bpe":
                tokenizer = SubwordBPETokenizer.fit_bpe(
                    [r["source"] for r in train_rows],
                    [r["target"] for r in train_rows],
                    num_merges=int(dcfg.get("bpe_merges", 512)),
                    lowercase_source=bool(dcfg.get("lowercase_source", False)),
                )
            else:
                tokenizer = CharacterTokenizer.fit(
                    (r["source"] for r in train_rows),
                    (r["target"] for r in train_rows),
                    min_freq=int(dcfg.get("min_char_freq", 2)),
                    lowercase_source=bool(dcfg.get("lowercase_source", False)),
                )

        if ctx.is_main:
            tokenizer.save(out / "tokenizer.json")

        if ctx.is_main:
            atomic_write_json(saved_spec, {"mode": mode, "config": cfg})
        # 4. Build model + optional data-driven training augmenter
        model = build_model(mcfg, tokenizer).to(ctx.device)
        if resume_state is not None:
            model.load_state_dict(resume_state["model_state_dict"])
        elif init_payload is not None:
            model.load_state_dict(init_payload["model_state_dict"])

        param_counts = count_parameters(model)
        if ctx.is_main:
            print(
                f"Model: {mcfg['arch']} | Params: {param_counts['trainable_params']:,} | "
                f"Train rows: {len(train_rows):,} | Val docs: {len(val_panel):,} | "
                f"Vocab (src/tgt): {tokenizer.src_vocab_size}/{tokenizer.tgt_vocab_size}",
                flush=True,
            )

        ddp_model: nn.Module = (
            DistributedDataParallel(
                model,
                device_ids=[ctx.device.index] if ctx.device.type == "cuda" else None,
                find_unused_parameters=False,
            )
            if ctx.world_size > 1
            else model
        )

        augmenter: Optional[FrancoAugmenter] = None
        if bool(dcfg.get("augment", False)):
            aug_params = dcfg.get("augment_params", {})
            priors = StatisticalPhoneticModel.load(Path(data_dir) / "phonetic_stats.json").word_prior
            augmenter = FrancoAugmenter.from_word_priors(priors, **aug_params)
            if ctx.is_main:
                print(f"Augmenter loaded frozen training priors: {len(augmenter.variant_map):,} Franco variant groups.", flush=True)

        history: List[Dict[str, Any]] = list(resume_state["history"]) if resume_state else []
        best_val_cer = float(resume_state["best_val_cer"]) if resume_state else float("inf")
        top_k_mgr = TopKCheckpointManager(out / "top_k_checkpoints", k=int(tcfg.get("keep_top_k", 3)))
        eval_bs = int(tcfg.get("eval_batch_size", 32))
        eval_beam = int(tcfg.get("eval_beam_size", 1))
        gold_ft_epochs = 0 if finalize_only else int(tcfg.get("gold_finetune_epochs", 0))
        final_eval_reserve_sec = float(
            tcfg.get("final_eval_reserve_seconds", 8400.0 if (selection_docs and len(full_val_panel) > 2000) else 1800.0)
        )

        # Evaluate initial --init-from checkpoint baseline so fine-tuning strictly guards against regression
        # and can include the starting weights in Top-K SWA soups (WiSE-FT).
        if init_payload is not None and resume_state is None and not finalize_only:
            init_metrics, _, init_sec = _evaluate_model_distributed(
                model,
                tokenizer,
                val_panel,
                ctx,
                out,
                with_edit_rates=False,
                strategy=tcfg.get("checkpoint_decoder", "autoregressive"),
                batch_size=_effective_eval_batch_size(eval_bs, eval_beam),
                beam_size=eval_beam,
                length_penalty=float(tcfg.get("length_penalty", 0.6)),
            )
            if ctx.is_main and init_metrics is not None:
                best_val_cer = float(init_metrics["CER"])
                init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                top_k_mgr.record(best_val_cer, 0, init_sd)
                save_portable_model(
                    out / "best_model.pt",
                    model_state_dict=init_sd,
                    tokenizer=tokenizer,
                    model_config=mcfg,
                    dataset_fingerprint=dataset_fp,
                    split_fingerprint=split_fp,
                    experiment_id=experiment_id,
                    val_metrics=init_metrics,
                    decoding_config={
                        "strategy": tcfg.get("checkpoint_decoder", "autoregressive"),
                        "beam_size": eval_beam,
                        "length_penalty": float(tcfg.get("length_penalty", 0.6)),
                    },
                    epoch=0,
                    train_word_freq=train_word_freq,
                )
                print(
                    f"[init] Baseline checkpoint | val_CER={best_val_cer:.2%} | "
                    f"val_WER={init_metrics['WER']:.2%} | {init_sec:.1f}s",
                    flush=True,
                )
            best_val_cer = float(_broadcast_object(best_val_cer, ctx))

        # 5. Stage 1 Training
        skip_stage1 = finalize_only or (resume_state is not None and resume_state.get("stage") == "stage2_gold")
        if not skip_stage1:
            best_val_cer, _ = _run_training_stage(
                stage_name="stage1",
                model=model,
                ddp_model=ddp_model,
                tokenizer=tokenizer,
                train_rows=train_rows,
                val_panel=val_panel,
                augmenter=augmenter,
                ctx=ctx,
                tcfg=tcfg,
                mcfg=mcfg,
                out_dir=out,
                dataset_fp=dataset_fp,
                split_fp=split_fp,
                experiment_id=experiment_id,
                train_word_freq=train_word_freq,
                epochs=int(tcfg.get("epochs", 12)),
                lr=float(tcfg.get("lr", 5e-4)),
                resume_state=resume_state,
                top_k_mgr=top_k_mgr,
                history=history,
                best_val_cer=best_val_cer,
                final_eval_reserve_sec=final_eval_reserve_sec,
                planned_stage2_epochs=gold_ft_epochs,
            )

        # 6. Optional Stage 2: High-Quality Gold-Tier Fine-Tuning
        gold_file = Path(data_dir) / "train_gold.parquet"
        if gold_ft_epochs > 0 and gold_file.is_file():
            if ctx.world_size > 1:
                dist.barrier()
            # Reload best Stage 1 checkpoint before Gold fine-tuning
            if (out / "best_model.pt").is_file() and (resume_state is None or resume_state.get("stage") != "stage2_gold"):
                best_payload = torch.load(out / "best_model.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(best_payload["model_state_dict"])
            gold_max_rows = tcfg.get("gold_finetune_max_rows", dcfg.get("max_rows"))
            gold_rows = load_training_rows(
                data_dir, variant="gold", max_rows=gold_max_rows, seed=seed, use_confidence_weights=False
            )
            gold_ls = tcfg.get("gold_finetune_label_smoothing")
            if ctx.is_main:
                print(f"=== Stage 2 Gold Fine-Tuning ({len(gold_rows):,} Gold rows, {gold_ft_epochs} epochs) ===", flush=True)
            best_val_cer, _ = _run_training_stage(
                stage_name="stage2_gold",
                model=model,
                ddp_model=ddp_model,
                tokenizer=tokenizer,
                train_rows=gold_rows,
                val_panel=val_panel,
                augmenter=None,  # Clean Gold orthography sharpening without synthetic perturbation
                ctx=ctx,
                tcfg=tcfg,
                mcfg=mcfg,
                out_dir=out,
                dataset_fp=dataset_fp,
                split_fp=split_fp,
                experiment_id=experiment_id,
                train_word_freq=train_word_freq,
                epochs=gold_ft_epochs,
                lr=float(tcfg.get("gold_finetune_lr", 8e-5)),
                resume_state=resume_state if (resume_state and resume_state.get("stage") == "stage2_gold") else None,
                top_k_mgr=top_k_mgr,
                history=history,
                best_val_cer=best_val_cer,
                label_smoothing_override=float(gold_ls) if gold_ls is not None else None,
                final_eval_reserve_sec=final_eval_reserve_sec,
                first_epoch_scale=min(1.0, len(gold_rows) / max(len(train_rows), 1)),
            )

        if ctx.world_size > 1:
            dist.barrier()

        # 7. Distributed Final Evaluation (SWA, Decoding Tuning, Full Validation & Optional Test across all GPUs)
        best_path = out / "best_model.pt"
        if not best_path.is_file():
            raise RuntimeError("No validation-selected checkpoint exists. Inspect epochs and validation metrics.")

        best_model, tok_loaded, best_payload = load_portable_model(best_path, ctx.device)
        used_swa = False

        # Load training-only statistical phonetic model for alignment-aware N-best decoding
        phon_stats_path = Path(data_dir) / "phonetic_stats.json"
        stat_phon_model = StatisticalPhoneticModel.load(phon_stats_path)

        # Optional Top-K checkpoint averaging (SWA soup) verified strictly on validation across all GPUs
        swa_soups: List[List[Path]] = []
        if ctx.is_main and bool(tcfg.get("checkpoint_averaging", False)):
            paths = top_k_mgr.checkpoint_paths()
            if len(paths) >= 2:
                swa_soups.append(paths)
                if len(paths) >= 4:
                    swa_soups.append(paths[:3])
        n_soups = int(_broadcast_object(len(swa_soups), ctx))
        swa_tmp_path = out / ".swa_candidate.pt"
        for soup_idx in range(n_soups):
            if ctx.is_main:
                soup_paths = swa_soups[soup_idx]
                avg_sd = average_state_dicts(soup_paths)
                if ctx.world_size > 1:
                    atomic_torch_save({"model_state_dict": avg_sd}, swa_tmp_path)
            if ctx.world_size > 1:
                dist.barrier()
            swa_model = build_model(mcfg, tok_loaded).to(ctx.device)
            if ctx.is_main:
                swa_model.load_state_dict(avg_sd)
            else:
                swa_sd = torch.load(swa_tmp_path, map_location="cpu", weights_only=False)["model_state_dict"]
                swa_model.load_state_dict(swa_sd)
            swa_metrics, _, _ = _evaluate_model_distributed(
                swa_model,
                tok_loaded,
                val_panel,
                ctx,
                out,
                strategy=tcfg.get("checkpoint_decoder", "autoregressive"),
                batch_size=_effective_eval_batch_size(eval_bs, eval_beam),
                beam_size=eval_beam,
                length_penalty=float(tcfg.get("length_penalty", 0.6)),
                with_edit_rates=False,
            )
            if ctx.is_main and swa_metrics is not None:
                print(
                    f"[SWA] Averaged {len(swa_soups[soup_idx])} checkpoints: "
                    f"val CER={swa_metrics['CER']:.4%} vs single best={best_val_cer:.4%}",
                    flush=True,
                )
                if swa_metrics["CER"] < best_val_cer:
                    best_val_cer = float(swa_metrics["CER"])
                    best_model = swa_model
                    used_swa = True
                    save_portable_model(
                        best_path,
                        model_state_dict=avg_sd,
                        tokenizer=tok_loaded,
                        model_config=mcfg,
                        dataset_fingerprint=dataset_fp,
                        split_fingerprint=split_fp,
                        experiment_id=experiment_id,
                        val_metrics=swa_metrics,
                        epoch=best_payload.get("epoch", len(history)),
                        train_word_freq=train_word_freq,
                    )
            del swa_model
            if ctx.world_size > 1:
                dist.barrier()
        if ctx.is_main:
            swa_tmp_path.unlink(missing_ok=True)
        if ctx.world_size > 1:
            dist.barrier()
            if _broadcast_object(used_swa, ctx) and not ctx.is_main:
                best_model, _, _ = load_portable_model(best_path, ctx.device)

        # Validation-only decoding optimization (greedy vs beam vs phonetic reranking) across all GPUs
        decoding_trials: List[Dict[str, Any]] = []
        final_beam = int(tcfg.get("final_beam_size", 4))
        best_dec: Dict[str, Any] = {
            "beam_size": final_beam,
            "length_penalty": float(tcfg.get("length_penalty", 0.6)),
            "phonetic_rerank_weight": float(tcfg.get("phonetic_rerank_weight", 0.0)),
        }
        if bool(tcfg.get("tune_decoding_on_val", False)):
            if final_beam <= 3:
                candidates = [
                    {"beam_size": 1, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 2, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 3, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 3, "length_penalty": 0.8, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 3, "length_penalty": 0.6, "phonetic_rerank_weight": 0.10},
                    {"beam_size": 3, "length_penalty": 0.6, "phonetic_rerank_weight": 0.20},
                ]
            else:
                candidates = [
                    {"beam_size": 1, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 3, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 5, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 5, "length_penalty": 0.8, "phonetic_rerank_weight": 0.0},
                    {"beam_size": 5, "length_penalty": 0.6, "phonetic_rerank_weight": 0.10},
                    {"beam_size": 5, "length_penalty": 0.6, "phonetic_rerank_weight": 0.20},
                    {"beam_size": 5, "length_penalty": 0.6, "phonetic_rerank_weight": 0.35},
                ]
        else:
            # Compare greedy vs configured final_beam_size on validation
            candidates = [{"beam_size": 1, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0}]
            if best_dec["beam_size"] > 1:
                candidates.append(best_dec)
        if tcfg.get("compare_ctc_decoding", False) and getattr(best_model, "ctc_head", None) is not None:
            candidates.append({"strategy": "ctc_greedy", "beam_size": 1, "length_penalty": 0.0, "phonetic_rerank_weight": 0.0})

        best_dec_cer = float("inf")
        val_metrics: Optional[Dict[str, Any]] = None
        val_records: Optional[List[Dict[str, Any]]] = None
        val_eval_sec = 0.0
        for cand in candidates:
            m_c, candidate_records, sec_c = _evaluate_model_distributed(
                best_model,
                tok_loaded,
                val_panel,
                ctx,
                out,
                batch_size=_effective_eval_batch_size(eval_bs, cand["beam_size"]),
                strategy=cand.get("strategy", "autoregressive"),
                beam_size=cand["beam_size"],
                length_penalty=cand["length_penalty"],
                phonetic_rerank_weight=cand["phonetic_rerank_weight"],
                phonetic_model=stat_phon_model,
                with_edit_rates=False,
            )
            if ctx.is_main and m_c is not None:
                decoding_trials.append({**cand, "val_cer": m_c["CER"], "val_wer": m_c["WER"], "seconds": round(sec_c, 2)})
                print(
                    f"[decode] {cand} -> val_CER={m_c['CER']:.4%} | val_WER={m_c['WER']:.4%} | {sec_c:.1f}s",
                    flush=True,
                )
                if m_c["CER"] < best_dec_cer:
                    best_dec_cer = m_c["CER"]
                    best_dec = dict(cand)
                    val_metrics, val_records, val_eval_sec = m_c, candidate_records, sec_c
            del candidate_records

        if ctx.is_main and selection_docs and decoding_trials:
            deadline = os.environ.get("FRANCO_SESSION_DEADLINE")
            if deadline:
                remaining = float(deadline) - time.monotonic()
                scale_factor = (len(full_val_panel) / max(len(val_panel), 1)) * 1.15
                post_reserve = 1500.0 if len(full_val_panel) > 2000 else 120.0
                fitting = [
                    tr for tr in decoding_trials
                    if tr["seconds"] * scale_factor + post_reserve <= remaining
                ]
                chosen_trial = min(
                    (tr for tr in decoding_trials if all(tr.get(k) == v for k, v in best_dec.items())),
                    key=lambda tr: tr["val_cer"],
                )
                if chosen_trial not in fitting:
                    fallback = min(fitting, key=lambda tr: tr["val_cer"]) if fitting else min(decoding_trials, key=lambda tr: tr["seconds"])
                    print(
                        f"[decode] Time-budget guard: full validation with {best_dec} estimated "
                        f"{chosen_trial['seconds'] * scale_factor / 60:.1f}m (> {(remaining - post_reserve) / 60:.1f}m left). "
                        f"Switching full validation to { {k: fallback[k] for k in ('beam_size', 'length_penalty', 'phonetic_rerank_weight') if k in fallback} } "
                        f"(selection CER={fallback['val_cer']:.4%}, est {fallback['seconds'] * scale_factor / 60:.1f}m).",
                        flush=True,
                    )
                    best_dec = {
                        k: fallback[k]
                        for k in ("strategy", "beam_size", "length_penalty", "phonetic_rerank_weight")
                        if k in fallback
                    }

            assert val_metrics is not None
            # Persist the selected weights and decoder before the full-panel pass.
            save_portable_model(
                best_path, model_state_dict=best_model.state_dict(), tokenizer=tok_loaded,
                model_config=mcfg, dataset_fingerprint=dataset_fp, split_fingerprint=split_fp,
                experiment_id=experiment_id, val_metrics=val_metrics,
                epoch=best_payload["epoch"], decoding_config=best_dec, train_word_freq=train_word_freq,
            )
            atomic_write_json(out / "selection_metrics.json", {
                "scope": "fixed validation sample", "seed": seed, "validation": val_metrics,
                "decoding_trials": decoding_trials, "decoder": best_dec,
            })

        best_dec = _broadcast_object(best_dec, ctx)

        if selection_docs:
            if ctx.is_main:
                print(
                    f"=== Distributed Full Validation ({len(full_val_panel):,} docs across {ctx.world_size} GPU(s), decoder={best_dec}) ===",
                    flush=True,
                )
            val_metrics, val_records, val_eval_sec = _evaluate_model_distributed(
                best_model,
                tok_loaded,
                full_val_panel,
                ctx,
                out,
                batch_size=_effective_eval_batch_size(eval_bs, best_dec["beam_size"]),
                strategy=best_dec.get("strategy", "autoregressive"),
                beam_size=best_dec["beam_size"],
                length_penalty=best_dec["length_penalty"],
                phonetic_rerank_weight=best_dec["phonetic_rerank_weight"],
                phonetic_model=stat_phon_model,
                with_edit_rates=False,
            )
            if ctx.is_main and val_metrics is not None:
                val_panel = full_val_panel
                atomic_write_json(out / "full_validation.json", {"validation": val_metrics})
                print(
                    f"[full_val] Full validation ({len(full_val_panel):,} docs) | "
                    f"CER={val_metrics['CER']:.4%} | WER={val_metrics['WER']:.4%} | {val_eval_sec:.1f}s",
                    flush=True,
                )

        # Optional held-out test evaluation (distributed across all GPUs before DDP teardown)
        test_metrics = None
        test_records = None
        if eval_test and (Path(data_dir) / "test.parquet").is_file() and verified["split_manifest"].get("test_has_labels", False):
            test_panel = load_eval_panel(data_dir, split="test")
            test_metrics, test_records, _ = _evaluate_model_distributed(
                best_model,
                tok_loaded,
                test_panel,
                ctx,
                out,
                batch_size=_effective_eval_batch_size(eval_bs, best_dec["beam_size"]),
                beam_size=best_dec["beam_size"],
                length_penalty=best_dec["length_penalty"],
                strategy=best_dec.get("strategy", "autoregressive"),
                phonetic_rerank_weight=best_dec["phonetic_rerank_weight"],
                phonetic_model=stat_phon_model,
                with_edit_rates=True,
            )

        # Synchronize and cleanly tear down NCCL across ALL ranks BEFORE Rank 0 CPU exports/analysis
        # so non-main ranks exit with code 0 and never trip ProcessGroupNCCL watchdog timeouts.
        if ctx.world_size > 1:
            dist.barrier()
        cleanup_distributed()

        summary_out: Dict[str, Any] = {}
        if not ctx.is_main:
            return summary_out

        assert val_records is not None
        error_report = run_error_analysis(val_records, train_word_freq=train_word_freq)
        val_metrics = error_report["overall"]
        if selection_docs:
            atomic_write_json(out / "full_validation.json", {"validation": val_metrics})

        # Evaluate held-out phonetic & English loanword diagnostic probes (tiny panel, <1s)
        probe_panel = [{"ID": f"p{i}", "Franco": s, "Egyptian": t, "mode": m} for i, (s, t, m) in enumerate(CORE_PHONETIC_PROBES)]
        en_probe_panel = [{"ID": f"e{i}", "Franco": s, "Egyptian": t, "mode": m} for i, (s, t, m) in enumerate(ENGLISH_LOANWORD_PROBES)]
        probe_metrics, probe_recs, _ = _evaluate_model_on_panel(
            best_model, tok_loaded, probe_panel, ctx.device, batch_size=16,
            beam_size=best_dec["beam_size"], length_penalty=best_dec["length_penalty"],
            strategy=best_dec.get("strategy", "autoregressive"), phonetic_rerank_weight=best_dec["phonetic_rerank_weight"],
            phonetic_model=stat_phon_model,
        )
        en_probe_metrics, en_probe_recs, _ = _evaluate_model_on_panel(
            best_model, tok_loaded, en_probe_panel, ctx.device, batch_size=16,
            beam_size=best_dec["beam_size"], length_penalty=best_dec["length_penalty"],
            strategy=best_dec.get("strategy", "autoregressive"), phonetic_rerank_weight=best_dec["phonetic_rerank_weight"],
            phonetic_model=stat_phon_model,
        )

        if test_records is not None:
            export_predictions_csv(out / "test_predictions.csv", test_records)

        # Update portable checkpoint with tuned decoding config, final val metrics & statistical phonetic table
        save_portable_model(
            best_path,
            model_state_dict=best_model.state_dict(),
            tokenizer=tok_loaded,
            model_config=mcfg,
            dataset_fingerprint=dataset_fp,
            split_fingerprint=split_fp,
            experiment_id=experiment_id,
            val_metrics=val_metrics,
            epoch=best_payload.get("epoch", len(history)),
            decoding_config=best_dec,
            train_word_freq=train_word_freq,
            phonetic_stats=stat_phon_model.to_dict(),
        )

        total_train_sec = round(time.monotonic() - t_total, 2)
        peak_mem = max([h.get("peak_gpu_mb", 0.0) for h in history] + [gpu_memory_mb(ctx.device)])
        docs_per_sec = len(val_panel) / max(val_eval_sec, 1e-6)
        chars_per_sec = val_metrics["ref_chars"] / max(val_eval_sec, 1e-6)

        metrics_payload = {
            "experiment_id": experiment_id,
            "model_name": cfg.get("model_name", mcfg["arch"]),
            "arch": mcfg["arch"],
            "arch_version": cfg.get("arch_version", "2.0"),
            "execution_mode": mode,
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "data_variant": dcfg.get("variant", "gold_silver"),
            "augmentation_enabled": bool(dcfg.get("augment", False)),
            "checkpoint_averaging_used": used_swa,
            "decoding_config": best_dec,
            "decoding_trials": decoding_trials,
            "validation": val_metrics,
            **evaluation_identity(val_panel, verified["split_manifest"]["val_documents"]),
            "validation_slices": error_report["slices"],
            "validation_word_slices": error_report["word_slices"],
            "core_probes": {"metrics": probe_metrics, "examples": probe_recs},
            "english_loanword_probes": {"metrics": en_probe_metrics, "examples": en_probe_recs},
            "test": test_metrics,
            "parameters": param_counts,
            "training_rows": len(train_rows),
            "epochs_completed": len(history),
            "training_time_seconds": total_train_sec,
            "val_inference_seconds": round(val_eval_sec, 3),
            "inference_docs_per_second": round(docs_per_sec, 2),
            "inference_chars_per_second": round(chars_per_sec, 1),
            "peak_gpu_memory_mb": round(peak_mem, 2),
        }

        exp_metadata = {
            "experiment_id": experiment_id,
            "model_name": cfg.get("model_name", mcfg["arch"]),
            "arch": mcfg["arch"],
            "arch_version": cfg.get("arch_version", "2.0"),
            "execution_mode": mode,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "seed": seed,
            "hardware": detect_hardware(),
            "world_size": ctx.world_size,
            "amp_used": ctx.use_amp,
            "amp_dtype": str(ctx.amp_dtype),
            "evaluation_protocol": EVALUATION_PROTOCOL,
            "hyperparameters": {"data": dcfg, "model": mcfg, "training": tcfg},
        }

        atomic_write_json(out / "metrics.json", metrics_payload)
        atomic_write_json(out / "error_analysis.json", error_report)
        atomic_write_json(out / "model_config.json", mcfg)
        atomic_write_json(out / "experiment_metadata.json", exp_metadata)
        export_predictions_csv(out / "predictions.csv", val_records)
        export_confusion_csv(out / "confusions.csv", error_report["top_confusions"])

        # Generate standardized plots if matplotlib is installed
        try:
            from ..reporting.charts import plot_training_artifacts
            plot_training_artifacts(history, out)
        except Exception as exc:
            print(f"[warn] Skipping training curve plots: {exc}", flush=True)

        print(
            f"=== FINISHED {experiment_id} | Val CER: {val_metrics['CER']:.2%} | "
            f"Val WER: {val_metrics['WER']:.2%} | Exact: {val_metrics['exact_match']:.2%} | "
            f"Time: {total_train_sec:.1f}s ===",
            flush=True,
        )
        summary_out = metrics_payload
        return summary_out
    finally:
        cleanup_distributed()
