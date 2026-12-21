"""Plot saved SST-2 validation accuracy against end-to-end selection and training time."""

import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def series(folder, method, seeds):
    runs = [
        json.loads((RESULTS / folder / "full" / f"{seed}-{method}.json").read_text(encoding="utf-8"))
        for seed in seeds
    ]
    points = []
    for epoch in ("1", "3"):
        time = mean(run["checkpoints"][epoch]["T_s"] + run.get("historical_selection_s", 0) for run in runs)
        accuracy = mean(run["checkpoints"][epoch]["accuracy"] for run in runs)
        points.append((time, 100 * accuracy))
    return zip(*points)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    fig, ax = plt.subplots(figsize=(10.3, 5.5), layout="constrained")

    def draw(x, y, label, color, style="-"):
        ax.plot(x, y, color=color, linestyle=style, linewidth=1.6, label=label)
        ax.scatter(x[0], y[0], s=34, facecolors="white", edgecolors=color, zorder=3)
        ax.scatter(x[1], y[1], s=35, color=color, zorder=3)

    seeds = (42, 43, 44)
    for label, folder, method, paired_seeds, color in [
        ("Random 10%", "distillation-random", "random", seeds, "#1c538e"),
        ("Random с квотами", "selection-followup", "random-by-label", seeds, "#8c3c64"),
        ("TF-IDF", "selection-followup", "tfidf-stratified", seeds, "#14846f"),
        ("Facility Location", "facility-location", "facility", seeds, "#865725"),
        ("DQ", "dataset-quantization", "dq", seeds, "#6433ae"),
        ("K-Center (2 seed)", "selection-followup", "kcenter-saved", (42, 43), "#607184"),
        ("Полный train (1 seed)", "selection-followup", "full-train", (42,), "#343638"),
    ]:
        x, y = series(folder, method, paired_seeds)
        draw(x, y, label, color)

    teacher = json.loads((RESULTS / "distillation-random/full/teacher.json").read_text(encoding="utf-8"))
    overhead = (teacher["train_and_prep_s"] + teacher["logits_s"]) / len(seeds)
    x, y = series("distillation-random", "kd", seeds)
    draw(x, y, "KD с готовыми логитами", "#b94328")
    draw([t + overhead for t in x], y, "KD с ⅓ стоимости teacher", "#b94328", "--")
    ax.set(xscale="log", xlim=(20, 1000), ylim=(75.5, 91),
           xlabel="Отбор и обучение, с (логарифмическая шкала)", ylabel="Accuracy на validation SST-2, %",
           title="Качество и сквозное время на SST-2")
    ax.set_xticks([25, 50, 100, 200, 400, 800], labels=[25, 50, 100, 200, 400, 800])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.19, which="major")
    ax.text(0.02, 0.97, "○  1 эпоха     ●  3 эпохи", transform=ax.transAxes, va="top", fontsize=10)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9.5)
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(ROOT / "docs" / "selection-quality-time.svg", metadata={
        "Date": None, "Title": "Accuracy и время на SST-2 после одной и трёх эпох",
    })


if __name__ == "__main__":
    main()
