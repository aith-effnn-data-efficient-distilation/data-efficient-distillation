"""Rebuild the final SST-2 per-seed CSV and 8-seed figures from extracted arm JSONs."""

import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/sst-series"
DOCS = ROOT / "docs"

SERIES = [
    ("results_1_sentenced", "1-sentenced"),
    ("results_2_hybrids", "2-hybrids"),
    ("results_3_signals", "3-signals"),
    ("results_4", "4-confirm"),
    ("results_5_sentence-kd", "5-sentence-kd"),
    ("results_6_sentence_kd", "6-sentence-kd-confirm"),
]


def load_rows():
    rows = {}
    for archive, folder in SERIES:
        rr = {}
        for path in sorted((RESULTS / folder / "full").glob("*.json")):
            if not path.name[0].isdigit():
                continue
            arm = json.loads(path.read_text(encoding="utf-8"))
            rr[arm["seed"], arm["method"]] = arm
        rows[archive] = rr
    if sum(map(len, rows.values())) != 95:
        raise ValueError("Expected 95 full arm files")
    return rows


def write_csv(rows):
    fields = ["archive", "seed", "method", "epoch", "accuracy_pct", "macro_f1_pct",
              "delta_vs_random_pp", "T_s", "selection_s", "nonpad_tokens", "full_sentences",
              "init_sha256"]
    with (RESULTS / "sst-series-per-seed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for archive, rr in rows.items():
            for (s, m), d in sorted(rr.items()):
                for e, c in sorted(d["checkpoints"].items()):
                    w.writerow([
                        archive, s, m, e, c["accuracy"] * 100, c["macro_f1"] * 100,
                        (c["accuracy"] - rr[s, "random"]["checkpoints"][e]["accuracy"]) * 100,
                        c["T_s"], d["selection_s"], d["nonpad_tokens"], d["full_sentences"],
                        d["init_sha256"],
                    ])


def build_figures(rows):
    fac = rows["results_5_sentence-kd"] | rows["results_6_sentence_kd"]
    sel = rows["results_2_hybrids"] | rows["results_4"]
    all8 = sel | fac
    seeds = list(range(42, 50))
    methods = ["random", "ccs", "sentence", "random-kd", "sentence-kd"]
    names = ["Random", "CCS", "Sentence-Level", "Random + KD", "Sentence-Level + KD"]
    colors = ["#64748b", "#d97706", "#2563eb", "#7c3aed", "#07845f"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})

    def vals(m, e, key="accuracy", rr=all8):
        return np.array([rr[s, m]["checkpoints"][str(e)][key] for s in seeds])

    def delta(m, e):
        return 100 * (vals(m, e) - vals("random", e))

    def save(fig, name):
        for ext in ["png", "svg"]:
            fig.savefig(DOCS / f"{name}.{ext}", dpi=200, bbox_inches="tight",
                        facecolor="white", metadata={"Date": None})
        svg = DOCS / f"{name}.svg"
        lines = [line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()]
        svg.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axhline(0, color="#94a3b8", lw=1)
    ax.axvspan(44.5, 49.5, color="#f1f5f9", zorder=0)
    for m, n, c in zip(methods[1:], names[1:], colors[1:]):
        ax.plot(seeds, delta(m, 3), "-o", label=n, color=c,
                lw=2.3 if m == "sentence-kd" else 1.5)
    ax.set(title="Устойчивость отбора и дистилляции",
           xlabel="Seed (42–44: пилот; 45–49: подтверждение)",
           ylabel="Δ Accuracy к Random, п.п.", xticks=seeds)
    ax.legend(loc="lower left", ncol=2)
    ax.grid(axis="y", alpha=.2)
    save(fig, "sst2-confirmation")

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y = np.arange(len(methods))
    means = [delta(m, 3).mean() for m in methods]
    sd = [delta(m, 3).std(ddof=1) for m in methods]
    ax.barh(y, means, xerr=sd, color=colors, alpha=.88, capsize=4)
    ax.axvline(0, color="#64748b", lw=1)
    ax.set_yticks(y, names)
    ax.set_xlim(-2.2, 6.6)
    for i, m in enumerate(methods):
        ax.text(5.15, i,
                f"{means[i]:+.2f} п.п.  |  {sum(delta(m, 3) > 0)}/8" if m != "random" else "baseline",
                va="center", fontsize=10)
    ax.set(title="SST-2: финальное сравнение на 8 seed",
           xlabel="Парная Δ Accuracy после 3 эпох, mean ± SD, п.п.")
    ax.grid(axis="x", alpha=.18)
    fig.text(.15, .01,
             "6 734 train ID • шестислойный Student • 872 validation • KD — режим обучения, не селектор",
             fontsize=9, color="#475569")
    save(fig, "sst2-final-ranking")

    fig, ax = plt.subplots(figsize=(10, 6))
    for m, n, c in zip(methods, names, colors):
        if m == "ccs":
            continue
        times = [vals(m, e, "T_s", fac).mean() for e in [1, 3]]
        a = [100 * vals(m, e, rr=fac).mean() for e in [1, 3]]
        ax.plot(times, a, "-o", label=n, color=c, lw=2)
        for t, v, e in zip(times, a, [1, 3]):
            ax.annotate(f"{e} эп.", (t, v), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.set(title="Качество относительно времени — 8 seed",
           xlabel="Измеренное T_s, с (с готовыми логитами)", ylabel="Accuracy, %")
    ax.grid(alpha=.2)
    ax.legend(loc="lower right")
    fig.text(.13, .01,
             "Исторические 1 059,74 с подготовки Teacher и стоимость mapping не включены.",
             fontsize=9, color="#475569")
    save(fig, "sst2-quality-time")

    previous = [("TF-IDF", -1.49, 3), ("K-Center", -1.43, 2), ("Facility Location", -.38, 3),
                ("Dataset Quantization", -1.11, 3), ("D²", -1.83, 3), ("Moderate", -3.17, 3)]
    pilot = {}
    for k in ["results_1_sentenced", "results_2_hybrids", "results_3_signals",
              "results_5_sentence-kd"]:
        pilot.update(rows[k])
    for m, label in [("longest", "Longest"), ("matched", "Length-Matched Random"),
                     ("sentence-random", "Sentence + Random"),
                     ("sentence-ccs", "Sentence + CCS"), ("ccs25", "CCS 25%"),
                     ("ccs50", "CCS 50%"), ("ccs75", "CCS 75%")]:
        if all((s, m) in pilot for s in range(42, 45)):
            previous.append((
                label,
                st.mean(100 * (pilot[s, m]["checkpoints"]["3"]["accuracy"]
                               - pilot[s, "random"]["checkpoints"]["3"]["accuracy"])
                        for s in range(42, 45)),
                3,
            ))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.7),
                               gridspec_kw={"width_ratios": [1.35, 1]})
    old = sorted(previous, key=lambda r: r[1])
    for i, (n, v, k) in enumerate(old):
        a.barh(i, v, color="#94a3b8")
        a.text(v + .06, i, f"{v:+.2f}", ha="left", va="center", fontsize=9)
    a.set_yticks(range(len(old)), [f"{n} (n={k})" for n, v, k in old])
    a.set(title="Предыдущие сравнения (2–3 seed)", xlabel="Δ Accuracy, п.п.", xlim=(-3.6, .6))
    a.axvline(0, color="#64748b")
    for i, (m, n, c) in enumerate(zip(methods, names, colors)):
        v = delta(m, 3)
        b.barh(i, v.mean(), xerr=v.std(ddof=1), capsize=3, color=c)
        b.text(5.0, i, f"{v.mean():+.2f}", va="center", fontsize=10)
    b.set_yticks(range(len(names)), names)
    b.set(title="Финалисты (8 seed, mean ± SD)", xlabel="Δ Accuracy, п.п.", xlim=(-2, 6.1))
    b.axvline(0, color="#64748b")
    fig.suptitle("SST-2 • структурный отбор и Knowledge Distillation", fontsize=16,
                 fontweight="bold")
    fig.text(.09, .01,
             "Описательное сравнение разных серий. Сильные отрицательные Disagreement/RHO — "
             "на отдельном графике пилота.", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .035, 1, .95))
    save(fig, "sst2-selection-overview")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m, n, c in zip(methods, names, colors):
        if m == "ccs":
            continue
        ax.plot([1, 3], [100 * vals(m, e, rr=fac).mean() for e in [1, 3]], "-o",
                label=n, color=c, lw=2.5)
    ax.set(title="Факторный эксперимент 2×2 — 8 seed", xticks=[1, 3], xlabel="Эпоха",
           ylabel="Accuracy, %")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "sst2-factorial-epochs")

    # Complete 15-method pilot ranking, including the three negative diagnostic outliers.
    pilot_arms = {}
    for archive in ["results_1_sentenced", "results_2_hybrids", "results_3_signals",
                    "results_5_sentence-kd"]:
        for key, arm in rows[archive].items():
            pilot_arms.setdefault(key, arm)
    pilot_specs = [
        ("sentence-kd", "Sentence-Level + KD"), ("random-kd", "Random + KD"),
        ("sentence", "Sentence-Level"), ("ccs", "CCS"), ("random", "Random"),
        ("sentence-ccs", "Sentence + CCS"), ("matched", "Length-Matched Random"),
        ("ccs50", "CCS 50%"), ("sentence-random", "Sentence + Random"),
        ("ccs25", "CCS 25%"), ("ccs75", "CCS 75%"), ("longest", "Longest"),
        ("disagreement", "Disagreement"), ("disagreement-kd", "Disagreement + KD"),
        ("rho", "Static RHO"),
    ]
    pilot_stats = {}
    for method, label in pilot_specs:
        deltas = [
            100 * (pilot_arms[s, method]["checkpoints"]["3"]["accuracy"]
                   - pilot_arms[s, "random"]["checkpoints"]["3"]["accuracy"])
            for s in (42, 43, 44)
        ]
        pilot_stats[method] = (label, float(np.mean(deltas)), float(np.std(deltas, ddof=1)))
    main_methods = [m for m, _ in pilot_specs[:12]]
    bad_methods = [m for m, _ in pilot_specs[12:]]
    pilot_colors = {"sentence-kd": "#07845f", "random-kd": "#7c3aed", "sentence": "#2563eb",
                    "ccs": "#d97706", "random": "#64748b"}
    fig, (main_ax, bad_ax) = plt.subplots(
        1, 2, figsize=(12.8, 7.0), gridspec_kw={"width_ratios": [3.1, 1.15]})
    for ax, methods, title in [
        (main_ax, main_methods, "Основные варианты"),
        (bad_ax, bad_methods, "Диагностические провалы"),
    ]:
        ys = np.arange(len(methods))
        values = [pilot_stats[m][1] for m in methods]
        errors = [pilot_stats[m][2] for m in methods]
        bar_colors = [pilot_colors.get(m, "#94a3b8") for m in methods]
        ax.barh(ys, values, xerr=errors, capsize=3, color=bar_colors, alpha=.88)
        ax.axvline(0, color="#64748b", lw=1)
        ax.set_yticks(ys, [pilot_stats[m][0] for m in methods])
        ax.invert_yaxis()
        lower = min(0, min(value - error for value, error in zip(values, errors)))
        upper = max(0, max(value + error for value, error in zip(values, errors)))
        # Reserve room beyond the SD endpoints for labels, including the narrow panel.
        padding = max((upper - lower) * .35, .35)
        ax.set_xlim(lower - padding, upper + padding)
        ax.set_xlabel("Δ Accuracy, п.п. (mean ± SD)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=.18)
        for y, m in zip(ys, methods):
            _, value, error = pilot_stats[m]
            direction = 1 if value >= 0 else -1
            ax.annotate(f"{value:+.2f}", (value + direction * error, y),
                        xytext=(direction * 5, 0), textcoords="offset points",
                        va="center", ha="left" if value >= 0 else "right", fontsize=9)
    fig.suptitle("SST-2 · 10% train · результаты пилота после 3 эпох", fontsize=15,
                 fontweight="bold")
    fig.text(.08, .015, "Seed 42–44; KD — режим обучения, не селектор; отдельные шкалы",
             fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .04, 1, .94))
    save(fig, "sst2-pilot-ranking")


def main():
    rows = load_rows()
    write_csv(rows)
    build_figures(rows)
    print("CSV and final figures generated")


if __name__ == "__main__":
    main()
