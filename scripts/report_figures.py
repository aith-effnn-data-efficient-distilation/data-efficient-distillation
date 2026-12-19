"""Create figures and the detailed Markdown appendix from the frozen report CSVs."""
import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path("docs/report")
INK, SUB, GRID = "#132E43", "#486277", "#DDE6EB"
TEAL, BLUE, CLAY, GREY = "#007967", "#2662AE", "#BC452D", "#60758D"
LABELS = dict(margin="Уверенность Teacher", forgotten="Хотя бы одно забывание",
              internal="Расстояние внутри выборки", never="Ни разу не выучены",
              mismatch="Несогласие с меткой", coverage="Расстояние до выборки",
              vocabulary="Разные слова на 10 000", duplicates="Точные дубли",
              p95="Расстояние до выборки, p95", positive="Доля позитивных",
              length="Средняя длина", full="Полные предложения")
NAMES = {"random": "Random", "sentence": "Sentence-Level", "sentence-kd": "Sentence-Level + KD",
         "random-kd": "Random + KD", "scdp": "SCDP", "scdp-zero": "SCDP-zero", "ccs": "CCS",
         "matched": "Length-Matched", "kcenter-saved": "K-Center", "facility": "Facility Location",
         "rho": "Static RHO", "disagreement": "Disagreement", "tfidf-stratified": "TF-IDF",
         "longest": "Longest", "d2": "D²", "dq": "Dataset Quantization"}


def load(file):
    with (Path("results/report") / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def fmt(v, n=2, sign=True):
    return format(float(v), ("+" if sign else "") + f".{n}f").replace(".", ",").replace("-", "−")


def canvas(width, height, title, subtitle):
    fig = plt.figure(figsize=(width, height))
    fig.text(.035, 1-.4/height, title, fontsize=18, weight="bold", color=INK)
    fig.text(.035, 1-.7/height, subtitle, fontsize=11, color=SUB)
    return fig


def save(fig, file):
    fig.savefig(OUT / (file + ".png"), dpi=150, facecolor="white")
    plt.close(fig)


def factorial():
    data = [r for r in load("factorial") if r["epoch"] == "3"]
    comparisons = {"selection": "Отбор без KD", "kd_random": "KD на Random",
                   "kd_sentence": "KD на Sentence-Level", "selection_kd": "Отбор при KD",
                   "combined": "Вместе к Random"}
    grid = np.array([[float(r["acc_" + k]) for r in data] for k in comparisons])
    fig = canvas(11.8, 4.7, "Что добавили отбор и дистилляция",
                 "Изменение accuracy в п.п. после трёх эпох   /   Каждый столбец — один seed")
    ax = fig.add_axes([.22, .12, .65, .57])
    cmap = LinearSegmentedColormap.from_list("paired", ["#B73B23", "#FFFCF8", "#027463"])
    ax.imshow(grid, cmap=cmap, vmin=-5, vmax=5, aspect="auto")
    ax.set_xticks(range(len(data)), [r["seed"] for r in data])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(grid)), list(comparisons.values()))
    ax.tick_params(length=0, pad=10)
    ax.axvline(2.5, color=INK, lw=1.3)
    ax.text(8.12, -.87, "Среднее", ha="center", color=SUB)
    for i, values in enumerate(grid):
        for j, v in enumerate(values):
            ax.text(j, i, fmt(v), ha="center", va="center", color="white" if abs(v)>3.25 else INK)
        ax.text(8.12, i, fmt(values.mean()), ha="center", va="center", weight="bold", color=TEAL)
    save(fig, "effects")


def time_plot():
    rows = [r for r in load("runs") if r["series"]=="student" and r["repeat"]=="0"]
    fig = canvas(11.8, 5.4, "Сколько времени стоит прирост accuracy",
                 "Средние по восьми seed на T4   /   Логиты Teacher готовы   /   Линия соединяет эпохи 1 и 3")
    ax = fig.add_axes([.09, .15, .63, .64])
    ax.set(xlabel="Время отбора, подготовки и обучения Student, с", ylabel="Accuracy, %", xlim=(22, 101), ylim=(79, 85.6))
    ax.grid(color=GRID)
    for method, color, offset in zip(["random", "sentence", "random-kd", "sentence-kd"],
                                     [GREY, BLUE, "#9052A6", TEAL], [0, -.22, .25, 0]):
        groups = [[r for r in rows if r["method"] == method and r["epoch"] == e] for e in ("1", "3")]
        x, y = [[st.mean(float(r[k]) for r in g) for g in groups] for k in ("T_s", "acc")]
        ax.plot(x, y, color=color, lw=2.4, marker="o", ms=8)
        ax.text(x[0]+1, y[0]+.21, fmt(y[0], sign=False), color=color, fontsize=10)
        ax.text(102, y[1]+offset, fmt(y[1], sign=False)+"  "+NAMES[method], color=color, va="center", weight="bold")
    save(fig, "time")


def relationships():
    series = {r["feature"]: r for r in load("correlations") if r["panel"] == "pilot"}
    trimmed = {r["feature"]: r for r in load("correlations") if r["panel"] == "without-signals"}
    fig = canvas(11.8, 6.6, "Какие свойства связаны с изменением accuracy",
                 "Корреляция Спирмена по вариантам отбора   /   Разницы с Random на seed 42–44, эпоха 3")
    ax = fig.add_axes([.30, .08, .65, .69])
    ax.set_xlim(-.82, .82)
    ax.set_ylim(len(LABELS)-.4, -.6)
    ax.set_yticks(range(len(LABELS)), list(LABELS.values()))
    ax.axvline(0, color=SUB, lw=1)
    ax.grid(axis="x", color=GRID)
    for i, (data, color, name) in enumerate([(series, TEAL, "Все 22 варианта"),
                                             (trimmed, BLUE, "Без Static RHO и Disagreement")]):
        values = [float(data[k]["delta_acc"]) for k in LABELS]
        y = np.arange(len(values)) + .16*(2*i-1)
        ax.barh(y, values, height=.26, color=color, label=name)
        for j, v in enumerate(values):
            ax.text(v + np.sign(v)*.02, y[j], fmt(v), va="center",
                    ha="left" if v>0 else "right", color=color, fontsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.005), frameon=False, ncol=2)
    save(fig, "correlations")
    points = [r for r in load("points") if r["panel"] == "pilot"]
    fig = canvas(13, 12, "Связь с качеством по каждому признаку",
                 "Ранги парных изменений к Random   /   Вертикаль — Δ accuracy, горизонталь — Δ признака. Выше и правее — больший ранг.")
    from scipy.stats import rankdata
    axes = fig.subplots(4, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, bottom=.07, right=.96, top=.88, wspace=.20, hspace=.43)
    for ax, k in zip(axes.flat, LABELS):
        x, y = [rankdata([float(r[field]) for r in points]) for field in (k, "delta_acc")]
        for j, r in enumerate(points):
            color = {"sentence": TEAL, "ccs": BLUE, "rho": CLAY, "disagreement": CLAY}.get(r["method"], "#97A9B8")
            ax.scatter(x[j], y[j], color=color, s=38, zorder=3)
        ax.set(xticks=[1, 6, 11, 16, 22], yticks=[1, 6, 11, 16, 22])
        ax.grid(color=GRID)
        ax.set_title(LABELS[k]+"    ρ "+fmt(series[k]["delta_acc"]), loc="left", fontsize=11)
    for i, (c, text) in enumerate([(TEAL,"Sentence-Level"),(BLUE,"CCS"),(CLAY,"Static RHO и Disagreement"),(GREY,"Остальные")]):
        fig.text([.07,.30,.42,.77][i], .912, "●  "+text, color=c)
    save(fig, "ranks")

def appendix():
    runs = [r for r in load("runs") if r["repeat"] != "1"]
    features = {r["subset"]: r for r in load("subsets")}
    out = ["# Подробные результаты",
           "", "[Основной отчёт](../research-report.md) · [Исходные числа](../../results/report/) · [Пересчёт](reproduce.md)",
           "", "## Шесть слоёв, обучение по меткам",
           "", "Таблицы этого приложения охватывают исходный срез. Для Length-Matched здесь показаны три пары пилота. [Расширенное сравнение на восьми seed](../research-report.md#достаточно-ли-выбирать-длинные-тексты) учитывает дополнительные запуски. Значения Δ даны в процентных пунктах к Random на тех же seed. SD — выборочное стандартное отклонение парных разниц accuracy после третьей эпохи. В скобках после числа seed указано число уникальных наборов ID.",
           "", "| Метод | Seed (наборы) | Δ Acc, эпоха 1 | Δ Acc, эпоха 3 | SD | Δ F1, эпоха 3 | В / Н / П |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    data = [r for r in load("summary") if r["series"]=="student" and r["effect"]=="selection"]
    first = {r["method"]:r for r in data if r["epoch"]=="1"}
    for r in sorted((r for r in data if r["epoch"]=="3"), key=lambda r: -float(r["delta_acc"])):
        m = r["method"]
        out.append(f'| {NAMES.get(m,m)} | {r["n"]} ({r["unique"]}) | {fmt(first[m]["delta_acc"])} | '
                   f'{fmt(r["delta_acc"])} | {fmt(r["sd"],sign=False)} | {fmt(r["delta_f1"])} | '
                   f'{r["wins"]} / {r["ties"]} / {r["losses"]} |')
    out += ["", "В / Н / П — победы, ничьи и поражения по accuracy. K-Center использует продолжение на сохранённых ID. Ранний запуск на одну эпоху хранится отдельно. [Протоколы из main](main-series.md).",
            "", "## Характеристики выборок",
            "", "Средние по seed. Расстояния вычислены в едином пространстве MiniLM. До выборки — среднее по всему train, внутри — до другого ID. Полные предложения, несогласия с Teacher и забывания приведены в процентах. Строки KD и взвешенный GradMatch используют те же ID. Полные данные по всем признакам лежат в [subsets.csv](../../results/report/subsets.csv)."]
    for series, epoch, title in [("student","3","Student"), ("main-full","5","Полная ModernBERT"),
                                  ("main-el2n-1ep","1","EL2N и контроли")]:
        out += ["", "### "+title, "", "| Метод | n | Полные | Длина | Несогласия | Забывания | До выборки ↓ | p95 ↓ | Внутри ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        groups = {}
        for r in runs:
            if (r["series"]==series and r["epoch"]==epoch and r["subset"] in features
                    and not r["method"].endswith("-kd") and r["method"]!="gradmatch-weighted"):
                groups.setdefault(r["method"], []).append(features[r["subset"]])
        for m in sorted(groups, key=lambda name: (name!="random", name)):
            g = groups[m]
            cells = [NAMES.get(m,m), str(len(g))]
            for key, factor, digits in [("full",100,1), ("length",1,1), ("mismatch",100,2), ("forgotten",100,2),
                                        ("coverage",1,4), ("p95",1,4), ("internal",1,4)]:
                cells.append(fmt(factor*st.mean(float(v[key]) for v in g), digits, False))
            out.append("| "+" | ".join(cells)+" |")
    out += ["", "## Ранги всех признаков", "", "Каждая точка представляет один вариант на трёх общих seed. При равенстве используется средний ранг. Координаты до ранжирования — в [points.csv](../../results/report/points.csv).",
            "", "![Диаграммы рангов](ranks.png)", "", "## Проверка на тех же четырёх вариантах", "",
            "Корреляция Спирмена с изменением accuracy. Первые два столбца охватывают все 22 варианта. Последние два — Sentence-Level, CCS, SCDP и SCDP-zero. Четыре наблюдения дают крайне грубые оценки.",
            "", "| Признак | 22, Acc | 22, F1 | 4, Acc 42–44 | 4, Acc 45–49 |", "|---|---:|---:|---:|---:|"]
    stats = {(r["panel"],r["feature"]):r for r in load("correlations")}
    for k,label in LABELS.items():
        cells = [fmt(stats[p,k][metric]) if stats[p,k][metric] else "—" for p,metric in
                 [("pilot","delta_acc"), ("pilot","delta_f1"), ("four-early","delta_acc"), ("four-late","delta_acc")]]
        out.append("| "+label+" | "+" | ".join(cells)+" |")
    (OUT / "tables.md").write_text("\n".join(out)+"\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":INK,
                         "axes.labelcolor":SUB, "xtick.color":SUB, "ytick.color":INK,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                         "axes.spines.bottom":False, "xtick.major.size":0, "ytick.major.size":0,
                         "axes.axisbelow":True})
    factorial()
    time_plot()
    relationships()
    appendix()
