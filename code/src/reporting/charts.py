"""Cleaning and training diagnostics for Notebooks 00, 05 and 09."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#7C3AED", "#0284C7", "#475569"]


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_training_artifacts(history: Sequence[Dict[str, Any]], out_dir: Path | str) -> Dict[str, str]:
    """Generate standardized training_curves.png, cer_curves.png, and wer_curves.png."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not history:
        return {}
    epochs = [h["epoch"] for h in history]
    train_loss = [h.get("train_loss", 0.0) for h in history]
    val_loss = [h.get("val_loss", 0.0) for h in history]
    val_cer = [100.0 * h.get("val_cer", 0.0) for h in history]
    val_wer = [100.0 * h.get("val_wer", 0.0) for h in history]
    val_em = [100.0 * h.get("val_exact_match", 0.0) for h in history]

    saved: Dict[str, str] = {}

    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(epochs, train_loss, marker="o", lw=2, color=PALETTE[0], label="Train Loss")
    if any(v > 0 for v in val_loss):
        ax.plot(epochs, val_loss, marker="s", lw=2, color=PALETTE[2], label="Validation Loss")
    _style_ax(ax, "Training & Validation Cross-Entropy Loss", "Epoch", "Token Loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_loss = out / "training_curves.png"
    fig.savefig(p_loss)
    plt.close(fig)
    saved["training_curves"] = str(p_loss)

    # 2. CER curve
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(epochs, val_cer, marker="o", lw=2.2, color=PALETTE[1], label="Validation CER (%)")
    ax.axhline(6.0, color="#DC2626", linestyle="--", lw=1.4, label="Primary Target (6.0%)")
    ax.axhline(4.0, color="#059669", linestyle=":", lw=1.4, label="Stretch Target (4.0%)")
    best_idx = int(np.argmin(val_cer))
    ax.scatter([epochs[best_idx]], [val_cer[best_idx]], color="#DC2626", zorder=5, s=55)
    ax.annotate(f"Best: {val_cer[best_idx]:.2f}%", (epochs[best_idx], val_cer[best_idx]), textcoords="offset points", xytext=(8, 8), fontsize=9, fontweight="bold")
    _style_ax(ax, "Validation Character Error Rate (CER) Progression", "Epoch", "CER (%) ↓")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_cer = out / "cer_curves.png"
    fig.savefig(p_cer)
    plt.close(fig)
    saved["cer_curves"] = str(p_cer)

    # 3. WER & Exact Match curve
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(epochs, val_wer, marker="o", lw=2, color=PALETTE[3], label="Validation WER (%) ↓")
    ax.plot(epochs, val_em, marker="^", lw=2, color=PALETTE[4], label="Exact Match (%) ↑")
    _style_ax(ax, "Validation WER & Exact Match Progression", "Epoch", "Percentage (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_wer = out / "wer_curves.png"
    fig.savefig(p_wer)
    plt.close(fig)
    saved["wer_curves"] = str(p_wer)
    return saved


def plot_cleaning_charts(cleaning_report: Dict[str, Any], out_dir: Path | str) -> Dict[str, str]:
    """Generate data cleaning tier distribution, quality score histogram, and rejection reason charts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    # Tier breakdown + Score histogram
    tiers = cleaning_report.get("tier_counts", {})
    deciles = cleaning_report.get("score_deciles", {})
    if tiers or deciles:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
        if tiers:
            names = ["gold", "silver", "bronze", "rejected"]
            vals = [tiers.get(k, 0) for k in names]
            colors = ["#D97706", "#0284C7", "#7C3AED", "#DC2626"]
            bars = axes[0].bar([n.title() for n in names], vals, color=colors, width=0.58)
            for b, v in zip(bars, vals):
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:,}", ha="center", va="bottom", fontsize=8.5)
            _style_ax(axes[0], "Dataset Quality Tiers", "Tier", "Segments")
        if deciles:
            labels = list(deciles.keys())
            vals = [deciles[k] for k in labels]
            axes[1].bar(range(len(labels)), vals, color=PALETTE[0], alpha=0.85)
            axes[1].set_xticks(range(len(labels)))
            axes[1].set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
            _style_ax(axes[1], "Composite Phonetic Quality Score Distribution", "Score Decile", "Segments")
        fig.tight_layout()
        p = out / "cleaning_tiers_and_scores.png"
        fig.savefig(p)
        plt.close(fig)
        saved["cleaning_tiers_and_scores"] = str(p)

    # Rejection reasons horizontal bar chart
    rej = cleaning_report.get("rejection_reasons", {})
    if rej:
        top_rej = sorted(rej.items(), key=lambda kv: kv[1], reverse=True)[:12]
        labels = [k.replace("_", " ").title() for k, _ in top_rej][::-1]
        vals = [v for _, v in top_rej][::-1]
        fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
        bars = ax.barh(labels, vals, color="#DC2626", alpha=0.85)
        for b, v in zip(bars, vals):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:,}", va="center", fontsize=8.5)
        _style_ax(ax, "Top Data Cleaning Rejection Reasons", "Rejected Segments", "")
        fig.tight_layout()
        p = out / "cleaning_rejections.png"
        fig.savefig(p)
        plt.close(fig)
        saved["cleaning_rejections"] = str(p)

    return saved


