from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/models_artifacts"))
PLOTS_DIR = ARTIFACTS_DIR / "plots"


def _annotate_bars(ax: plt.Axes, bars: object, fmt: str = "{:.4f}") -> None:
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(0.015, abs(h) * 0.02),
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#18181b",
        )


def _save_loss_plot(losses: list[float], title: str, out_path: Path) -> None:
    epochs = list(range(1, len(losses) + 1))
    y_min, y_max = min(losses), max(losses)
    span = max(y_max - y_min, 0.1)

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=300)
    ax.plot(epochs, losses, marker="o", markersize=7, linewidth=2.2, color="#18181b")

    for ep, val in zip(epochs, losses):
        ax.annotate(
            f"{val:.4f}",
            xy=(ep, val),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#18181b",
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=16)
    ax.set_xlabel("Эпоха", fontsize=10)
    ax.set_ylabel("Mean Loss", fontsize=10)
    ax.set_xticks(epochs)
    ax.set_xlim(min(epochs) - 0.25, max(epochs) + 0.25)
    ax.set_ylim(y_min - span * 0.15, y_max + span * 0.25)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def export_embedder_plots(report: dict) -> list[Path]:
    saved: list[Path] = []
    b = report["metrics_before"]
    a = report["metrics_after"]

    labels = ["Silhouette Score", "Triplet Accuracy", "Cosine Margin"]
    before_vals = [b["val_silhouette"], b["val_triplet_accuracy"], b["val_cosine_margin"]]
    after_vals = [a["val_silhouette"], a["val_triplet_accuracy"], a["val_cosine_margin"]]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    bars1 = ax.bar(x - width / 2, before_vals, width, label="Базовая rubert-tiny2", color="#94a3b8")
    bars2 = ax.bar(x + width / 2, after_vals, width, label="Дообученная rubert-tiny2", color="#16a34a")
    _annotate_bars(ax, bars1)
    _annotate_bars(ax, bars2)

    ax.set_title(
        f"Валидационные метрики эмбеддера rubert-tiny2 ({report['total_phrases']} фраз, {report['epochs']} эпохи)",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, max(max(before_vals), max(after_vals), 1.0) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()

    out_metrics = PLOTS_DIR / "plot_embedder_metrics.png"
    fig.savefig(out_metrics, dpi=300, facecolor="white")
    plt.close(fig)
    saved.append(out_metrics)

    losses = report.get("epoch_losses") or []
    if losses:
        out_loss = PLOTS_DIR / "plot_embedder_loss.png"
        _save_loss_plot(losses, "Динамика функции потерь (Loss) при дообучении rubert-tiny2", out_loss)
        saved.append(out_loss)

    return saved


def export_generator_plots(report: dict) -> list[Path]:
    saved: list[Path] = []
    b = report["metrics_before"]
    a = report["metrics_after"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=300, gridspec_kw={"width_ratios": [1, 1.4]})

    ppl_x = np.arange(2)
    ppl_vals = [b["val_perplexity"], a["val_perplexity"]]
    bars_ppl = ax1.bar(ppl_x, ppl_vals, width=0.5, color=["#94a3b8", "#16a34a"])
    _annotate_bars(ax1, bars_ppl, fmt="{:.2f}")
    ax1.set_title("Perplexity на валидации (ниже - лучше)", fontsize=10, fontweight="bold")
    ax1.set_xticks(ppl_x)
    ax1.set_xticklabels(["Базовая\nRuGPT-3", "Дообученная\nRuGPT-3"], fontsize=9.5)
    ax1.set_ylim(0, max(ppl_vals) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    labels = ["Cosine Relevance", "Попадание в лимиты 56/81"]
    before_vals = [b["val_mean_cosine"], b["val_limit_compliance"]]
    after_vals = [a["val_mean_cosine"], a["val_limit_compliance"]]
    x = np.arange(len(labels))
    width = 0.34

    bars1 = ax2.bar(x - width / 2, before_vals, width, label="Базовая RuGPT-3", color="#94a3b8")
    bars2 = ax2.bar(x + width / 2, after_vals, width, label="Дообученная RuGPT-3", color="#16a34a")
    _annotate_bars(ax2, bars1)
    _annotate_bars(ax2, bars2)
    ax2.set_title("Качество генерации объявлений (выше - лучше)", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, 1.08)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, facecolor="white")

    fig.suptitle(
        f"Сравнение RuGPT-3 до и после дообучения ({report['total_ads']} объявлений, {report['epochs']} эпохи)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()

    out_metrics = PLOTS_DIR / "plot_generator_metrics.png"
    fig.savefig(out_metrics, dpi=300, facecolor="white")
    plt.close(fig)
    saved.append(out_metrics)

    losses = report.get("epoch_losses") or []
    if losses:
        out_loss = PLOTS_DIR / "plot_generator_loss.png"
        _save_loss_plot(losses, "Динамика функции потерь (Loss) при дообучении RuGPT-3", out_loss)
        saved.append(out_loss)

    return saved


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    tr_path = ARTIFACTS_DIR / "training_report.json"
    if tr_path.is_file():
        generated.extend(export_embedder_plots(json.loads(tr_path.read_text(encoding="utf-8"))))

    gen_path = ARTIFACTS_DIR / "generator_report.json"
    if gen_path.is_file():
        generated.extend(export_generator_plots(json.loads(gen_path.read_text(encoding="utf-8"))))

    for p in generated:
        print(f"SAVED: {p}")


if __name__ == "__main__":
    main()