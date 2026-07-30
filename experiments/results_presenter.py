"""
Results Presenter for SWORD Experiments.

Provides:
  - Formatted console tables (ASCII + Unicode box-drawing)
  - Matplotlib bar charts and optimization curves
  - CSV export
  - Per-task metric-aware formatting
"""
from __future__ import annotations

import csv
import os
from typing import Any, Dict, List

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ─── metric metadata ──────────────────────────────────────────────────────────

_METRIC_META = {
    "agent_society": {
        "primary":      "MAE",
        "secondary":    ["mae_amazon", "mae_goodreads", "mae_yelp"],
        "lower_better": True,
        "range":        (0.0, 2.5),
        "format":       ".4f",
    },
    "mask_adoption": {
        "primary":      "RMSE",
        "secondary":    [],
        "lower_better": True,
        "range":        (0.0, 0.4),
        "format":       ".4f",
    },
}

# The four methods actually produced by SWORDExperimentRunner.run_task_experiments()
METHODS = ["SWORD", "SWORD-Staged", "Prompt-Only", "Topology-Only"]
METHOD_COLORS = {
    "SWORD":         "#2ecc71",
    "SWORD-Staged":  "#f39c12",
    "Prompt-Only":   "#3498db",
    "Topology-Only": "#e74c3c",
}


def _fmt(v: Any, fmt: str = ".4f") -> str:
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return str(v)


def _bar(value: float, max_val: float = 1.0, width: int = 20,
         lower_better: bool = False) -> str:
    frac = min(1.0, max(0.0, float(value) / max(max_val, 1e-9)))
    if lower_better:
        frac = 1.0 - frac
    filled = int(frac * width)
    return "[" + "█" * filled + "░" * (width - filled) + "]"


# ─── console tables ───────────────────────────────────────────────────────────

def print_comparison_table(results: List[Dict], task_name: str) -> None:
    """Print a formatted comparison table for one task."""
    meta    = _METRIC_META.get(task_name, {"primary": "Score", "lower_better": False,
                                            "range": (0, 1), "format": ".4f"})
    primary = meta["primary"]
    fmt     = meta["format"]
    lb      = meta["lower_better"]
    rng     = meta["range"]

    by_method = {r["method"]: r for r in results}

    # Find best method
    scores = [(r["method"], r.get("test_primary_metric", 99.0)) for r in results]
    if lb:
        best_method = min(scores, key=lambda x: x[1])[0] if scores else ""
    else:
        best_method = max(scores, key=lambda x: x[1])[0] if scores else ""

    print(f"\n╔{'═'*78}╗")
    print(f"║  TASK: {task_name.upper():<70}║")
    print(f"║  Primary metric: {primary}   {'Lower=Better' if lb else 'Higher=Better':<55}║")
    print(f"╠{'═'*78}╣")
    print(f"║  {'Method':<22} {'Train':>10} {'Test':>10}  {'Visual':^22} {'Best':^6}║")
    print(f"╠{'═'*78}╣")

    for method in METHODS:
        if method not in by_method:
            continue
        r      = by_method[method]
        train  = _fmt(r.get("train_score", 0), fmt)
        test   = _fmt(r.get("test_primary_metric", 0), fmt)
        vis    = _bar(r.get("test_primary_metric", 0), max_val=rng[1], lower_better=lb)
        is_best= "★" if method == best_method else " "
        print(f"║  {method:<22} {train:>10} {test:>10}  {vis:<22} {is_best:^6}║")

    print(f"╠{'═'*78}╣")

    # Secondary metrics
    if meta.get("secondary"):
        print(f"║  Secondary metrics:{'':>59}║")
        for method in METHODS:
            if method not in by_method:
                continue
            r = by_method[method]
            sec = r.get("secondary_metrics", {})
            if sec:
                sec_str = "  ".join(f"{k}={_fmt(v, fmt)}" for k, v in sec.items())
                print(f"║    {method:<20} {sec_str:<52}║")

    print(f"╚{'═'*78}╝")


# ─── matplotlib plots ─────────────────────────────────────────────────────────

def plot_results(results: List[Dict], task_name: str, output_dir: str) -> None:
    """Generate and save bar chart + optimization curves for one task."""
    if not HAS_MPL:
        print("[ResultsPresenter] matplotlib not installed. Skipping plots.")
        return
    meta = _METRIC_META.get(task_name, {"primary": "Score", "lower_better": False,
                                         "range": (0, 1), "format": ".4f"})
    by_method: Dict[str, List[Dict]] = {}
    for r in results:
        by_method.setdefault(r["method"], []).append(r)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"SWORD Results — {task_name.replace('_', ' ').title()}",
                 fontsize=14, fontweight="bold")

    # ── Left: Optimization curves with mean ± std shading ─────────────────────
    ax1 = axes[0]
    for method in METHODS:
        reps = by_method.get(method, [])
        if not reps:
            continue
        all_iters, all_scores = [], []
        for rep in reps:
            hist = rep.get("history", [])
            if not hist:
                continue
            iters  = [h.get("iteration", i) for i, h in enumerate(hist)]
            scores = [h.get("best_score", h.get("score", 0)) for h in hist]
            all_iters = iters
            all_scores.append(scores)
        if not all_scores:
            continue
        min_len = min(len(s) for s in all_scores)
        mat     = np.array([s[:min_len] for s in all_scores])
        iters   = all_iters[:min_len]
        mean    = mat.mean(axis=0)
        std     = mat.std(axis=0)
        color   = METHOD_COLORS.get(method, "#333")
        ax1.plot(iters, mean, marker="o", label=method,
                 linewidth=2, color=color, markersize=4)
        ax1.fill_between(iters, mean - std, mean + std, alpha=0.18, color=color)

    ax1.set_xlabel("Iteration", fontsize=11)
    ax1.set_ylabel("Proxy Score (normalised)", fontsize=11)
    ax1.set_title("Optimization Curves  (mean ± std)", fontsize=12)
    ax1.legend(fontsize=9)

    # ── Right: Final test performance with error bars ──────────────────────────
    ax2 = axes[1]
    labels, means, stds, bar_colors = [], [], [], []
    for method in METHODS:
        reps = by_method.get(method, [])
        if not reps:
            continue
        vals = [float(r.get("test_primary_metric", 0) or 0) for r in reps]
        labels.append(method)
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
        bar_colors.append(METHOD_COLORS.get(method, "#333"))

    x    = np.arange(len(labels))
    bars = ax2.bar(x, means, color=bar_colors, edgecolor="black",
                   linewidth=1.2, width=0.6)
    ax2.errorbar(x, means, yerr=stds, fmt="none",
                 ecolor="black", elinewidth=1.5, capsize=5, capthick=1.5)
    for bar, val, std in zip(bars, means, stds):
        lbl = _fmt(val, meta["format"])
        if std > 0:
            lbl += f"\n±{_fmt(std, meta['format'])}"
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(stds or [0]) * 0.1 + 0.005,
                 lbl, ha="center", va="bottom", fontweight="bold", fontsize=9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel(f"{meta['primary']} ({'↓ Better' if meta['lower_better'] else '↑ Better'})",
                   fontsize=11)
    n = len(by_method.get("SWORD", []))
    ax2.set_title(f"Final Test {meta['primary']}  (mean ± std, n={n})", fontsize=12)
    ax2.grid(True, alpha=0.3, axis="y")
    rng = meta["range"]
    ax2.set_ylim(rng[0], rng[1] * 1.15)

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{task_name}_results.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] Saved: {out}")


def plot_all_tasks_summary(all_results: Dict[str, List[Dict]], output_dir: str) -> None:
    """Multi-task summary bar chart."""
    if not HAS_MPL:
        return

    tasks   = list(all_results.keys())
    n_tasks = len(tasks)
    if n_tasks == 0:
        return
    x       = np.arange(n_tasks)
    width   = 0.2

    fig, ax = plt.subplots(figsize=(4 + 3 * n_tasks, 5))
    for i, method in enumerate(METHODS):
        vals = []
        for task in tasks:
            task_results = all_results.get(task, [])
            found = next((r for r in task_results if r["method"] == method), None)
            vals.append(float(found.get("test_primary_metric", 0) or 0) if found else 0.0)
        ax.bar(x + i * width - width * 1.5, vals, width,
               label=method, color=METHOD_COLORS.get(method, "#999"),
               edgecolor="black", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", "\n") for t in tasks], fontsize=11)
    ax.set_ylabel("Primary Metric (task-specific)", fontsize=11)
    ax.set_title("SWORD — All Tasks Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "all_tasks_summary.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] Saved: {out}")


# ─── CSV export ───────────────────────────────────────────────────────────────

def export_csv(all_results: Dict[str, List[Dict]], output_path: str) -> None:
    """Export all results to CSV."""
    rows = []
    for task, results in all_results.items():
        for r in results:
            sec = r.get("secondary_metrics", {})
            row = {
                "task":               task,
                "method":             r.get("method", ""),
                "train_score":        r.get("train_score", ""),
                "test_primary_metric":r.get("test_primary_metric", ""),
                "primary_metric_name":r.get("primary_metric_name", ""),
            }
            row.update({f"sec_{k}": v for k, v in sec.items()})
            rows.append(row)

    if not rows:
        return

    fieldnames = sorted(set(k for r in rows for k in r.keys()),
                        key=lambda k: (k not in ("task", "method"), k))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  [CSV] Saved: {output_path}")
