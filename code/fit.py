"""Independent, time-bounded continuations from the same Stage 2 checkpoint."""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from prepare import DTYPE
from src.inference.decoder import amp_is_safe
from src.training.checkpoint import atomic_torch_save, load_portable_model


def checkpoint(payload, weights, name, path, **stats):
    info = {k: payload[k] for k in ("checkpoint_format", "model_config", "tokenizer",
                                   "dataset_fingerprint", "split_fingerprint") if k in payload}
    info.update(model_state_dict={k: v.detach().cpu() for k, v in weights.items()},
                experiment_id=name, epoch=0, val_metrics=stats,
                decoding_config=dict(beam_size=3, max_chunk_chars=240, length_penalty=0.6,
                                     arabic_only_output=True, copy_arabic_lines_default=False))
    atomic_torch_save(info, path)


def batches(data, indices, tokens, rng=None):
    # Sorting after a permutation and shuffling whole batches maintains length efficiency.
    indices = indices[np.argsort(data["n"][indices], kind="stable")]
    ends = np.searchsorted(data["n"][indices], np.arange(32, 257, 32), side="right")
    jobs = []
    start = 0
    for length, end in enumerate(ends, 1):
        step = max(1, min(224, tokens // (32*length)))
        for i in range(start, end, step):
            jobs.append(indices[i:min(i+step, end)])
        start = end
    if rng is not None:
        rng.shuffle(jobs)
    yield from jobs


def tensors(data, ids, device):
    rows = data[ids]
    size = (int(rows["n"].max())+7)//8*8
    xy = np.stack([rows["src"][:, :size], rows["tgt"][:, :size]]).astype(np.int32)
    x, y = torch.from_numpy(xy).to(device, dtype=torch.long)
    return x, y


@torch.no_grad()
def evaluate_loss(model, data, val_batches, device, amp):
    model.eval()
    total = torch.zeros(2, device=device, dtype=torch.float64)
    for ids in val_batches:
        x, y = tensors(data, ids, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x, y[:, :-1])
        target = y[:, 1:].reshape(-1)
        total[0] += F.cross_entropy(logits.flatten(0, 1).float(), target, ignore_index=0, reduction="sum")
        total[1] += target.ne(0).sum()
    return float((total[0] / total[1]).item())


def train(base, work, out, kind, until, max_steps=None, tokens=None, val_size=None, initial=False):
    torch.set_num_threads(1)
    seed = (2026 if kind == "matched" else 3777) if initial else (23026 if kind == "matched" else 23777) + 31 * int(out.name.rsplit("_",1)[-1])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = amp_is_safe(device)
    gb = torch.cuda.get_device_properties(0).total_memory/2**30 if device.type == "cuda" else 0
    budget = tokens or (11264 if amp and gb >= 13 else 5120 if amp else 1152)
    data = np.memmap(work/"train.bin", dtype=DTYPE, mode="r")
    val = np.memmap(work/"validation.bin", dtype=DTYPE, mode="r")
    val_ids = np.random.default_rng(409).permutation(len(val))[:val_size or 1100]
    val_batches = list(batches(val, val_ids, budget*2))
    model, tok, payload = load_portable_model(base, device)
    assert tok.kind == "char" and not model.use_word_pooling and not model.use_phonetic_features
    avg = copy.deepcopy(model).requires_grad_(False).eval()
    for param in model.ctc_head.parameters() if model.ctc_head is not None else []:
        param.requires_grad_(False)
    # The tied embedding/projection appears only once in parameters().
    live, smooth = list(model.parameters()), list(avg.parameters())
    opt = torch.optim.AdamW([p for p in live if p.requires_grad], lr=1e-5, betas=(0.9, 0.98),
                            weight_decay=0.008, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    start = time.time()
    duration = max(1, until-start)
    step, updates, best, step_best, loss_sum = 0, 0, float("inf"), 0, 0.0
    history = []
    # Measure validation cost, then schedule checks by wall time.
    original = evaluate_loss(model, val, val_batches, device, amp)
    cost = max(1.0, time.time()-start)
    if not math.isfinite(original) and amp:
        amp = False
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        budget //= 2
        val_batches = list(batches(val, val_ids, budget))
        original = evaluate_loss(model, val, val_batches, device, amp)
    if not math.isfinite(original):
        raise ValueError("Base model produced invalid logits")
    print(kind, "initial validation NLL", round(original, 6), "tokens/batch", budget, "fp16", amp, flush=True)
    cut = until - max(6, cost*1.6)
    every = max(4*cost, (cut-start)/7 if initial else min(210, (cut-start)/6))
    next_check = start + every
    native = data["matched"].astype(bool)
    priority = data["priority"].astype(np.float64)
    if kind == "matched":
        order = np.flatnonzero(native)
        peak, smoothing = (7e-6 if initial else 1.6e-6), 0.015
    else:
        # Weighted sampling without replacement. A second draw emphasises rare shared terms.
        order = np.arange(len(data))
        priority *= np.where(native, 1.25, 1.0)
        peak, smoothing = (1.05e-5 if initial else 2.2e-6), 0.01
    model.train()

    def check():
        nonlocal best, step_best
        nll = evaluate_loss(avg, val, val_batches, device, amp)
        row = dict(step=step, updates=updates, nll=nll, seconds=round(time.time()-start, 2),
                   parent=Path(base).name, parent_step=(payload.get("val_metrics") or {}).get("step"), seed=seed)
        history.append(row)
        print(kind, row, flush=True)
        if math.isfinite(nll) and nll < best:
            best, step_best = nll, step
            checkpoint(payload, avg.state_dict(), ("stage2_" if initial else "continued10_")+kind, out/(kind+".pt"),
                       **row, base_nll=original)
        (out/(kind+".json")).write_text(json.dumps(dict(initial=original, history=history,
                                                        best_step=step_best), indent=2))

    epoch = 0
    def done():
        return time.time() >= cut or (max_steps and step >= max_steps)
    while not done():
        epoch += 1
        if kind == "matched":
            chosen = rng.permutation(order)
        else:
            # Weighted reservoir keys avoid repeatedly selecting the same sentence within a pass.
            size = max(1, int(0.48*len(order)))
            keys = rng.exponential(size=len(order))/priority**1.7
            chosen = rng.permutation(np.argpartition(keys, size-1)[:size])
        retry = False
        for ids in batches(data, chosen, budget, rng):
            if done():
                break
            progress = min(1, (time.time()-start) / max(1, cut-start))
            lr = peak * min(1, (step+1)/(150 if initial else 75)) * (0.15 + 0.85*math.cos(math.pi/2*progress)**2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            try:
                x, y = tensors(data, ids, device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x, y[:, :-1])
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), y[:, 1:].reshape(-1),
                                           ignore_index=0, label_smoothing=smoothing)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(live, 1.0)
                if not amp and not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite gradients")
                scaler.step(opt)
                scaler.update()
            except torch.cuda.OutOfMemoryError:
                if budget <= 1024:
                    raise
                retry = True
                budget //= 2
                opt.zero_grad(set_to_none=True)
                print(kind, "reduced token budget", budget, flush=True)
                break
            step += 1
            if torch.isfinite(norm):
                updates += 1
                with torch.no_grad():
                    torch._foreach_lerp_(smooth, live, max(0.006, 1/(updates+1)))
                loss_sum += float(loss.detach())
            elif step >= 30 and updates == 0:
                raise FloatingPointError("No finite AMP updates")
            if step % 150 == 0:
                print(f"{kind} step {step}, epoch {epoch}, loss {loss_sum/max(updates,1):.5f}, "
                      f"lr {lr:.2g}, {max(0, cut-time.time()):.0f}s left", flush=True)
            if time.time() >= next_check and not done() and updates:
                check()
                next_check = time.time()+every
        if retry:
            torch.cuda.empty_cache()
    if updates and (not history or step != history[-1]["step"]):
        check()
    if not step_best:
        raise RuntimeError("No valid fine-tuned checkpoint")
    return step_best
