"""The three README figures, drawn only from reports/*.json (so every plotted number is traceable)."""

from __future__ import annotations

from typing import Any

from intent_router import config

# Validated categorical slots 1-2 (CVD all-pairs dE 24.7) + chart chrome tokens.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.titlesize": 12,
            "axes.titlelocation": "left",
        }
    )


def model_ladder(plt) -> None:
    ladder = config.read_json(config.REPORTS_DIR / "model_ladder.json")["rows"]
    rows = sorted(ladder, key=lambda r: r["test_macro_f1"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    y = range(len(rows))
    vals = [100 * r["test_macro_f1"] for r in rows]
    ax.barh(list(y), vals, height=0.5, color=BLUE)
    for i, (v, r) in enumerate(zip(vals, rows, strict=True)):
        scope = "" if r["test_scope"] == "full test set" else " *"
        ax.text(v + 0.8, i, f"{v:.1f}{scope}", va="center", color=INK, fontsize=9)
    ax.set_yticks(list(y), [r["label"] for r in rows], color=INK2)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Test macro-F1 (%)  ·  3,080 held-out messages, 77 intents")
    ax.grid(axis="y", visible=False)
    ax.set_title("Model ladder on Banking77")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_ladder.png")
    plt.close(fig)


def learning_curve(plt) -> None:
    lc = config.read_json(config.REPORTS_DIR / "learning_curve.json")["rows"]
    ladder = {r["run_name"]: r for r in config.read_json(config.REPORTS_DIR / "model_ladder.json")["rows"]}
    methods = list(dict.fromkeys(r["method"] for r in lc))
    enc = next(m for m in methods if m != "tfidf_logreg")
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    series = ((enc, BLUE, ladder[enc]["label"], 7), ("tfidf_logreg", ORANGE, "TF-IDF + LogReg", -15))
    for m, color, label, dy in series:  # dy: label above the upper line, below the lower one
        pts = sorted((r["n_train"], 100 * r["test_macro_f1"]) for r in lc if r["method"] == m)
        xs, ys = zip(*pts, strict=True)
        ax.plot(xs, ys, color=color, lw=2, solid_capstyle="round", label=label, zorder=3)
        ax.scatter(xs, ys, s=45, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
        for x, y, ha in ((xs[0], ys[0], "left"), (xs[-1], ys[-1], "right")):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, dy), ha=ha, color=INK2)
    zs = ladder.get("qwen2.5-1.5b-instruct_zeroshot")
    if zs:
        v = 100 * zs["test_macro_f1"]
        ax.axhline(v, color=MUTED, lw=1)
        x0 = min(r["n_train"] for r in lc)
        ax.text(x0, v + 1.2, f"Qwen2.5-1.5B zero-shot (0 labels): {v:.1f}", color=INK2)
    ax.set_xscale("log")
    xt = sorted({r["n_train"] for r in lc})
    ax.set_xticks(xt, [f"{x:,}" for x in xt])
    ax.minorticks_off()
    ax.set_xlabel("Labelled training messages (stratified 10 / 25 / 50 / 100% of train, log scale)")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.set_title("Low-data learning curve")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "learning_curve.png")
    plt.close(fig)


def latency_vs_accuracy(plt) -> None:
    bench = config.read_json(config.REPORTS_DIR / "onnx_benchmark.json")
    ladder = {r["run_name"]: r for r in config.read_json(config.REPORTS_DIR / "model_ladder.json")["rows"]}
    names = {"pytorch_fp32": "PyTorch fp32", "onnx_fp32": "ONNX fp32", "onnx_int8": "ONNX INT8"}
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    for m, color in zip(bench["models"], (BLUE, ORANGE), strict=False):
        v = m["variants"]
        xs = [v[k]["latency_ms_p50"] for k in names]
        ys = [100 * v[k]["test_accuracy"] for k in names]
        ax.plot(xs, ys, color=color, lw=1, alpha=0.5, zorder=2)
        ax.scatter(
            xs,
            ys,
            s=55,
            color=color,
            edgecolor=SURFACE,
            linewidth=2,
            zorder=4,
            label=ladder[m["run_name"]]["label"],
        )
        for k, x, y in zip(names, xs, ys, strict=True):
            ax.annotate(
                f"{names[k]}\n{v[k]['size_mb']:.0f} MB",
                (x, y),
                textcoords="offset points",
                xytext=(7, 4),
                fontsize=8,
                color=INK2,
            )
    ax.set_xscale("log")
    ax.set_xlabel(
        f"p50 latency per message, batch 1, ms (log)  ·  {bench['hardware']['cpu']}, "
        f"{bench['hardware']['intra_op_threads']} threads"
    )
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("CPU latency vs accuracy (label: format, model size)")
    ax.legend(frameon=False, loc="lower right")
    ax.margins(x=0.25, y=0.25)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "latency_vs_accuracy.png")
    plt.close(fig)


def run() -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model_ladder(plt)
    learning_curve(plt)
    latency_vs_accuracy(plt)
    files = sorted(p.name for p in config.FIGURES_DIR.glob("*.png"))
    print(f"[figures] wrote {files}")
    return {"figures": files}
