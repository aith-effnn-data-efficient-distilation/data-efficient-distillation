"""Plot the team SST-2 selection summary with separate 6-layer and full-model panels.

Full-ModernBERT means are computed from results/report/pairs.csv, whose paired
accuracy deltas are already in percentage points. Only stored epochs are shown;
Forgetting has epoch 5 only. All line panels show means without error bars. New
6-layer finalists are computed from the extracted per-seed JSONs; repeated
controls are checked for equality and counted once per seed, not as new seeds.
"""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from methods.selection_followup import ids_hash


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SST = RESULTS / "sst-series"
DESTINATION = ROOT / "docs/team-selection-epochs.svg"

# Stored paired observations; epoch/seed coverage is checked before averaging.
FULL_MODERNBERT = [
    ("Forgetting Score (2 пары, только эпоха 5)", "forgetting", "#2563a6", "None",
     (5,), (42, 43)),
    ("SemDeDup (5 seed)", "semdedup", "#a44917", "--", (1, 3, 5), tuple(range(42, 47))),
    ("GradMatch-static б/в (5 seed)", "gradmatch-unweighted", "#0f766e", "-",
     (1, 3, 5), tuple(range(42, 47))),
]


def full_modernbert_points(path=None):
    """Read paired deltas in pp, rejecting missing, extra or duplicate seeds."""
    path = RESULTS / "report/pairs.csv" if path is None else path
    methods = {spec[1] for spec in FULL_MODERNBERT}
    values = {method: {} for method in methods}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if (row["series"], row["effect"], row["control"]) != (
                    "main-full", "selection", "random") or row["method"] not in methods:
                continue
            method = row["method"]
            key = (int(row["epoch"]), int(row["seed"]))
            if key in values[method]:
                raise ValueError(f"Duplicate paired observation: {method} {key}")
            delta = float(row["delta_acc"])
            if not math.isfinite(delta):
                raise ValueError(f"Non-finite paired delta: {method} {key}")
            values[method][key] = delta
    points = []
    for label, method, color, style, epochs, seeds in FULL_MODERNBERT:
        expected = {(epoch, seed) for epoch in epochs for seed in seeds}
        actual = set(values[method])
        if actual != expected:
            raise ValueError(f"Unexpected paired coverage for {method}: "
                             f"missing={sorted(expected - actual)}, "
                             f"extra={sorted(actual - expected)}")
        means = tuple(mean(values[method][epoch, seed] for seed in seeds) for epoch in epochs)
        points.append((label, color, style, means, epochs))
    return points


def load_arms():
    arms, repeats = {}, []
    for series in sorted(SST.iterdir()):
        if not series.is_dir() or series.name == "inputs":
            continue
        for path in sorted((series / "full").glob("*.json")):
            if not path.name[0].isdigit():
                continue
            arm = json.loads(path.read_text(encoding="utf-8"))
            key = (arm["seed"], arm["method"])
            if key in arms:
                previous = arms[key]
                same = (
                    ids_hash(arm["selected_ids"]) == ids_hash(previous["selected_ids"])
                    and arm["init_sha256"] == previous["init_sha256"]
                    and arm["validation_ids"] == previous["validation_ids"]
                    and arm["checkpoints"]["1"]["predictions"]
                    == previous["checkpoints"]["1"]["predictions"]
                    and arm["checkpoints"]["3"]["predictions"]
                    == previous["checkpoints"]["3"]["predictions"]
                )
                if not same:
                    raise ValueError(f"Repeated arm differs: {key}")
                repeats.append((key, series.name))
                continue
            arms[key] = arm
    return arms, repeats


def old_six_layer_points():
    specs = [
        ("Facility Location", "facility-location", "facility", (42, 43, 44), "#2563a6", "-"),
        ("DQ", "dataset-quantization", "dq", (42, 43, 44), "#a44917", "--"),
        ("TF-IDF", "selection-followup", "tfidf-stratified", (42, 43, 44), "#0f766e", "-"),
        ("K-Center (2 seed)", "selection-followup", "kcenter-saved", (42, 43), "#7c3d9b", ":"),
        ("Facility + proxy", "facility-proxy", "facility-proxy", (42, 43, 44), "#a52958", "--"),
        ("Moderate", "moderate-d2", "moderate", (42, 43, 44), "#b7791f", "-."),
        ("D²", "moderate-d2", "d2", (42, 43, 44), "#4b5563", ":"),
    ]
    out = []
    for label, folder, method, seeds, color, style in specs:
        values = []
        for epoch in ("1", "3"):
            deltas = []
            for seed in seeds:
                arm = json.loads(
                    (RESULTS / folder / "full" / f"{seed}-{method}.json").read_text(encoding="utf-8"))
                random = json.loads(
                    (RESULTS / folder / "full" / f"{seed}-random.json").read_text(encoding="utf-8"))
                deltas.append(100 * (arm["checkpoints"][epoch]["accuracy"]
                                     - random["checkpoints"][epoch]["accuracy"]))
            values.append(mean(deltas))
        out.append((label, color, style, tuple(values)))
    return out


def new_finalists(arms):
    cohorts = [
        ("42–44 (пилот)", tuple(range(42, 45))),
        ("45–49 (подтверждение)", tuple(range(45, 50))),
        ("42–49 (все 8 seed)", tuple(range(42, 50))),
    ]
    methods = [
        ("Sentence-Level", "sentence", "#2563eb", ""),
        ("CCS", "ccs", "#d97706", ""),
        ("Random + KD", "random-kd", "#7c3aed", "///"),
        ("Sentence-Level + KD", "sentence-kd", "#07845f", "///"),
    ]
    rows = []
    for label, method, color, hatch in methods:
        entries = []
        for cohort_label, seeds in cohorts:
            values = [100 * (arms[seed, method]["checkpoints"]["3"]["accuracy"]
                             - arms[seed, "random"]["checkpoints"]["3"]["accuracy"])
                      for seed in seeds]
            entries.append((cohort_label, mean(values), stdev(values),
                            sum(v > 0 for v in values), len(values)))
        rows.append((label, color, hatch, entries))
    return cohorts, rows


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    arms, repeats = load_arms()
    old_6 = old_six_layer_points()
    cohorts, finalists = new_finalists(arms)
    full_points = full_modernbert_points()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "team-selection-epochs",
    })
    fig = plt.figure(figsize=(14.4, 9.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.08, 1.0))
    ax_old = fig.add_subplot(gs[0, 0])
    ax_new = fig.add_subplot(gs[1, 0])
    ax_full = fig.add_subplot(gs[:, 1])

    def draw_epoch_line(ax, label, color, style, values, epochs, marker="o"):
        ax.plot(epochs, values, color=color, linestyle=style, linewidth=1.9,
                marker=marker, markersize=4.6, markerfacecolor="white",
                markeredgewidth=1.7, label=label)

    # Panel A: old 6-layer selectors, paired delta by epochs 1 and 3.
    for label, color, style, values in old_6:
        draw_epoch_line(ax_old, label, color, style, values, (1, 3))
    ax_old.axhline(0, color="#94a3b8", linewidth=1.0, linestyle="--")
    ax_old.set_title("Шестислойный Student: ранее опубликованные серии", loc="left",
                     fontsize=12.5, fontweight="bold")
    ax_old.set_xticks([1, 3], ["1 эпоха", "3 эпохи"])
    ax_old.set_ylabel("Δ Accuracy к парному Random, п.п.")
    ax_old.set_ylim(-4.0, 4.25)
    ax_old.grid(axis="y", alpha=0.18)
    ax_old.legend(loc="upper right", frameon=False, fontsize=8.6, ncol=2,
                  handlelength=1.8, columnspacing=1.0)
    ax_old.text(0.01, 0.02, "Точки показывают средние по seed 42–44. Для K-Center доступны seed 42–43.",
                transform=ax_old.transAxes, fontsize=8.4, color="#475569")

    # Panel B: new finalists, epoch 3, pilot / confirmation / pooled by unique seed.
    x = np.arange(len(finalists))
    width = 0.24
    cohort_colors = ["#cbd5e1", "#93c5fd", "#334155"]
    for ci, (cohort_label, _) in enumerate(cohorts):
        vals = [row[3][ci][1] for row in finalists]
        errs = [row[3][ci][2] for row in finalists]
        bars = ax_new.bar(x + (ci - 1) * width, vals, width, yerr=errs, capsize=3,
                          color=cohort_colors[ci], edgecolor="#1e293b",
                          linewidth=0.7, label=cohort_label, zorder=3)
        for row, bar, entry in zip(finalists, bars, [r[3][ci] for r in finalists]):
            hatches = {"///": "///"}.get(row[2], "")
            if hatches:
                bar.set_hatch(hatches)
            _, value, _, wins, total = entry
            y = value + (0.16 if value >= 0 else -0.42)
            ax_new.text(bar.get_x() + bar.get_width() / 2, y,
                        f"{value:+.2f}\n{wins}/{total}", ha="center", va="center",
                        fontsize=7.4, color="#172334", zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    ax_new.axhline(0, color="#64748b", linewidth=1.0)
    ax_new.set_xticks(x, [row[0] for row in finalists])
    ax_new.set_ylabel("Δ Accuracy после 3 эпох, п.п.")
    low, high = ax_new.dataLim.intervaly
    ax_new.set_ylim(low - .1 * (high - low), high + .2 * (high - low))
    ax_new.set_title("Финалисты на шестислойном Student",
                     loc="left", fontsize=12.5, fontweight="bold")
    ax_new.grid(axis="y", alpha=0.18)
    ax_new.legend(loc="upper left", frameon=False, fontsize=8.6, ncol=3,
                  title="Среднее ± SD по группам seed", title_fontsize=8.5)
    ax_new.text(0.0, 0.025,
                "Штриховка обозначает обучение с KD. Подписи показывают прирост в п.п. и число побед.",
                transform=ax_new.transAxes, fontsize=8.4, color="#475569")

    # Panel C: means from stored paired deltas; Forgetting has epoch 5 only.
    for label, color, style, values, epochs in full_points:
        draw_epoch_line(ax_full, label, color, style, values, epochs)
    ax_full.axhline(0, color="#94a3b8", linewidth=1.0, linestyle="--")
    ax_full.set_title("Полная ModernBERT-base: парные результаты", loc="left",
                      fontsize=12.5, fontweight="bold")
    ax_full.set_xticks([1, 3, 5], ["1 эпоха", "3 эпохи", "5 эпох"])
    ax_full.set_ylabel("Δ Accuracy к парному Random, п.п.")
    ax_full.set_ylim(-3.8, 1.0)
    ax_full.grid(axis="y", alpha=0.18)
    ax_full.legend(loc="lower left", bbox_to_anchor=(0, 0.13), frameon=False, fontsize=9.0)
    ax_full.text(0.02, 0.02,
                 "Средние по сохранённым парам с Random, п.п.\n"
                 "Для Forgetting доступна только эпоха 5 на seed 42–43.\n"
                 "Для SemDeDup и GradMatch доступны эпохи 1, 3 и 5 на seed 42–46.\n"
                 "GradMatch с весами и LESS-lite — в таблице отчёта.",
                 transform=ax_full.transAxes, fontsize=8.4, color="#475569")

    fig.suptitle("SST-2: парная разница accuracy с Random по эпохам и финалистам",
                 fontsize=15.5, fontweight="bold")
    fig.savefig(DESTINATION, metadata={
        "Date": None,
        "Title": "SST-2: парная разница accuracy с Random; 6-layer Student и ModernBERT-base",
    })
    lines = [line.rstrip() for line in DESTINATION.read_text(encoding="utf-8").splitlines()]
    DESTINATION.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {DESTINATION.relative_to(ROOT)}")
    print(f"Unique arms: {len(arms)}; repeated controls checked: {len(repeats)}")


if __name__ == "__main__":
    main()
