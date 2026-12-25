# Как пересчитать отчёт без обучения

[Основной отчёт](../research-report.md) · [Приложение с таблицами](tables.md) · [Реестр](../../results/report/runs.csv)

## Исходные материалы

Использованы две версии репозитория. Текущая ветка содержит [командную серию и SCDP](https://github.com/aith-effnn-data-efficient-distilation/data-efficient-distillation/tree/93d2cc24c39c125c9e92d4cf9e164785c841b0fa). Для полной ModernBERT и EL2N нужен [срез main](https://github.com/aith-effnn-data-efficient-distilation/data-efficient-distillation/tree/b0d7c5a8aad84370b1d76bce8c741915af48e99f). Извлечение через git archive не переключает ветку. Для проверки списка файлов и их содержимого нужны оба объекта Git. В неполном клоне или после squash получите их до запуска через `git fetch origin 93d2cc24c39c125c9e92d4cf9e164785c841b0fa b0d7c5a8aad84370b1d76bce8c741915af48e99f`. Понадобится доступ к репозиторию команды.

Локальный пересчёт выполнен на Python 3.14.5, macOS arm64, PyTorch MPS. Прямые зависимости указаны в [env/report.txt](../../env/report.txt). Команды для чистого рабочего каталога запускаются из корня репозитория. Установка и первый запуск используют сеть для чтения публичных моделей и данных. Интерпретатор Kaggle и CUDA для повторного анализа не требуются. Большие файлы остаются за пределами Git.

```bash
set -eu
W=$(mktemp -d)
python3.14 -m venv "$W/venv"
PY="$W/venv/bin/python"
"$PY" -m pip install -r env/report.txt
mkdir -p "$W/main" "$W/data"
git archive b0d7c5a8aad84370b1d76bce8c741915af48e99f results | tar -x -C "$W/main"
base=https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2
for split in train validation; do
  curl -fLsS "$base/$split-00000-of-00001.parquet" -o "$W/data/$split.parquet"
done
"$PY" -m scripts.audit_sst_series
DEVICE=cpu
"$PY" -m scripts.report_encode --data "$W/data" --device "$DEVICE" --out "$W/train.npy"
"$PY" -m scripts.report_analysis --data "$W/data" --main "$W/main" --matrix "$W/train.npy" --device "$DEVICE"
"$PY" -m scripts.report_figures
"$PY" -m scripts.analyze_followup --data "$W/data" --matrix "$W/train.npy" --device "$DEVICE"
"$PY" -m unittest discover -s tests -p 'test*report.py'
```

На Apple Silicon можно указать `DEVICE=mps`, на машине с CUDA — `DEVICE=cuda`. Для локального кэша модели укажите `--model-dir` при кодировании. Содержимое должно совпадать с закреплённой ревизией. Для пересчёта только таблиц и рисунков из готовых CSV достаточно команды `python -m scripts.report_figures`. Скрипты перезаписывают производные файлы отчёта. Для второй проверки расчётов можно передать `--out "$W/check"` в `report_analysis`.

## Что проверяется

1. Контрольные суммы обоих parquet из [конфигурации SCDP](../../configs/scdp.json), порядок строк, [кэш признаков и логитов](../../results/sst-series/inputs/provenance.json), совпадение меток. ID — индекс в закреплённом split. Семантический анализ использует только train. Набор полных предложений берём из сохранённого кэша команды. [Сопоставление с SetFit](../sst-series.md) заново не строится.
2. Для основной ветки сверяем конфигурацию, шаги, размер и уникальность выборки, модель при инициализации, метки и порядок validation. Accuracy и macro-F1 восстанавливаем из предсказаний с абсолютным допуском 10⁻¹⁰ в долях. Для SCDP дополнительно выполняются штатные проверки архивов. Для EL2N доступны матрицы ошибок. [Особенности main](main-series.md).
3. Состав запусков проверяется в каталогах `full/`, закреплённых исходным срезом. Пропуск или добавление запуска в этих каталогах останавливает пересчёт. Новые серии в собственных каталогах на него не влияют. Ключ повтора в общей серии — вариант, seed и эпоха. У повторов сверяем хеш начальных весов, упорядоченные ID и предсказания. Для показателей факторного сравнения приоритет имеют реальные времена серий 5 и 6. Два исторических запуска K-Center на одну эпоху и продолжения на сохранённых ID имеют разные названия. В основной таблице K-Center используется только продолжение. Скрининговые и технические прогоны исключены.
4. [Энкодер](../../scripts/report_encode.py) усредняет выходы последнего слоя с маской внимания, включая специальные токены, затем применяет L2-нормализацию. Лимит модели 256 токенов. Это отдельная токенизация от длины входа Student, которая включает специальные токены, ограничена 128 и исключает padding. Файлы весов, train и массива проверяются по SHA-256. В [паспорте расчёта](../../results/report/encoder.json) указан конкретный локальный запуск. У другого устройства допустимы численные отличия float32, другой хеш массива и время. Для сверки геометрии используйте допуск порядка 10⁻⁵, отдельно проверяйте почти равные ранги.
5. [Общие признаки](../../scripts/report_features.py) считаются один раз на отсортированное множество ID. Расстояние равно 1 минус косинусное сходство. Для покрытия используется весь train, для разнообразия исключается собственный ID. Расчёт идёт блоками по 2 048 запросов, без квадратной матрицы всего train. На контрольном примере есть два одинаковых вектора, противоположный вектор и строки вне подмножества.
6. Признак `duplicates` равен доле избыточных точных текстовых повторов. Лексическое разнообразие — ожидаемое число разных английских слов в 10 000 позициях без возвращения. Берём последовательности латинских букв в нижнем регистре с возможным внутренним апострофом. Для каждого слова частоты c из N позиций складываем вероятности появления 1 − C(N−c, 10000) / C(N, 10000). Выбор случайного поднабора токенов не нужен.
7. Для коэффициентов Спирмена средние дельты округляются до 12 знаков, чтобы погрешность арифметики не разделяла равные результаты. Совпадения получают средний ранг. В дополнительной проверке из рангов расстояний и прироста accuracy вычитаются линейные прогнозы по рангам длины и дублей со свободным членом. Корреляция остатков описательная. Пять проверок без семейств перечислены в `FAMILIES` [скрипта расчёта](../../scripts/report_analysis.py). Варианты исключаются по очереди, исходный анализ сохраняется.

## Чтение файлов

| Файл | Единица наблюдения и поля |
|---|---|
| [runs.csv](../../results/report/runs.csv) | Одна сохранённая оценка. Для источника нужны `revision` и `source`. `seconds` — обучение, `T_s` — время по протоколу серии, где оно записано. `repeat=1` исключается из пар. Хеши `subset` и `ordered` рассчитаны по little-endian int32 после сортировки ID и в исходном порядке соответственно |
| [subsets.csv](../../results/report/subsets.csv) | Одно множество из 6 734 ID. Доли хранятся в диапазоне 0–1. Контроль 100% в геометрию не входит |
| [pairs.csv](../../results/report/pairs.csv) | Вариант минус контроль внутри seed и эпохи. Accuracy и F1 в процентах, их дельты в п.п., `overlap` в ID. Последние столбцы — разницы признаков. Пустые поля означают отсутствие измерения |
| [summary.csv](../../results/report/summary.csv) | Режим, контроль, эпоха, число пар и разных выборок, средние, выборочное SD дельты accuracy и исходы пар. Для одной пары SD отсутствует |
| [factorial.csv](../../results/report/factorial.csv) | Эффекты по seed и эпохе. Взаимодействие равно (Sentence + KD − Sentence) − (Random + KD − Random) |
| [points.csv](../../results/report/points.csv) | Средние изменения признаков и качества по вариантам внутри сравнимой группы. `pilot` содержит 22 варианта, `four-early` и `four-late` — одну и ту же четвёрку |
| [correlations.csv](../../results/report/correlations.csv) | Коэффициенты ρ для accuracy и F1, размер группы и дополнительная проверка расстояний с учётом длины и дублей |

Скрипт не восстанавливает отсутствующие обучения. В частности, для Forgetting в проверенной серии доступны индивидуальные метрики только пятой эпохи, для EL2N нет полного массива исходных оценок всех строк. Видимые в старых документах другие цифры сравнивайте по версии Teacher, числу seed и эпохе.


## Дополнительные эксперименты

В [отдельном каталоге](../../results/followup/) сохранены запуски после исходного среза. В каждой серии есть `run.json`, `env.json`, результаты полных запусков в `full/` и паспорт Teacher. Технические проверки на малой выборке видны в журнале выполнения `run.json` и в анализ не входят. Логи установки не нужны.

| Серия | Исходный ноутбук Kaggle | Что обучено заново |
|---|---|---|
| [pilot](../../results/followup/pilot/) | [matched-ccs-kd](../../notebooks/kaggle-matched-ccs-kd.ipynb) | Length-Matched и CCS с прежними OOF-логитами, seed 42–44 |
| [matched](../../results/followup/matched/) | [matched-confirm](../../notebooks/kaggle-matched-confirm.ipynb) | Length-Matched по меткам и с теми же OOF-логитами, seed 45–49 |
| [grouped](../../results/followup/grouped/) | [grouped-oof](../../notebooks/kaggle-grouped-oof.ipynb) | Два Teacher и Random + KD, Sentence-Level + KD на новых логитах, seed 42–44 |

Для повторного обучения импортируйте нужный автономный ноутбук в приватную сессию Kaggle, включите интернет и T4, выполните все ячейки. У пилота сохранён исходный ноутбук с кодом запуска и ID. Для двух продолжений можно заново собрать входы из репозитория.

```bash
"$PY" -m scripts.build_kd_followup configs/matched-kd.json "$W/matched.ipynb"
"$PY" -m scripts.build_kd_followup configs/grouped-kd.json "$W/grouped.ipynb"
cmp "$W/matched.ipynb" notebooks/kaggle-matched-confirm.ipynb
cmp "$W/grouped.ipynb" notebooks/kaggle-grouped-oof.ipynb
```

[Анализ](../../scripts/analyze_followup.py) проверяет настройки, происхождение контрольных запусков, упорядоченные ID, контрольные суммы разбиения и логитов, инициализацию, метки и шаги. Он восстанавливает оценки из предсказаний и вычисляет recall каждого класса как долю правильных ответов среди всех примеров этого класса. Для изолированного пересчёта передайте `--out "$W/followup"`.

- [scores.csv](../../results/followup/scores.csv) содержит 44 новые оценки и 76 ранее опубликованных контрольных оценок. Колонка `source` определяет первичный JSON. Метрики даны в процентах, время в секундах.
- [contrasts.csv](../../results/followup/contrasts.csv) содержит парные разницы в п.п. и выборочное SD для accuracy. Группы `pilot` и `confirm` охватывают 42–44 и 45–49. Строки `all` строятся только при наличии восьми пар. Число поражений равно `n − wins − ties`.
- [subsets.csv](../../results/followup/subsets.csv) использует те же признаки и хеши ID, что и основной анализ. В том числе `margin` и `mismatch` всегда относятся к исходному Teacher, чтобы при замене логитов характеристики одной и той же выборки оставались сопоставимыми.
- [folds.csv](../../results/followup/folds.csv) показывает размеры половин, пересечения групп и число правильных OOF-ответов Teacher на всём train, среди строк из пересечённых исходным разбиением групп и среди 6 801 предложения. Состав этих трёх множеств для обоих Teacher одинаков. Исходное разбиение воспроизводится по seed 2026 из [кода серии](../../methods/sst_series.py). Для нового разбиения [folds.npy](../../results/followup/grouped/full/folds.npy) хранит объединение упорядоченных индексов обеих половин, граница указана в [паспорте](../../results/followup/grouped/full/teacher-provenance.json). В [teacher.npy](../../results/followup/grouped/full/teacher.npy) строки отсортированы по ID обучающего примера.

## Проверка на test

В [results/test-eval](../../results/test-eval/) сохранены 32 повторных обучения Random и Sentence-Level с KD и без неё, seed 42–49. Для эпох 1 и 3 есть предсказания на validation и test. Seed разделены на четыре процесса, у каждого свой `run-*.json`. Процессы делили одну Tesla T4, поэтому время в этих файлах нельзя сравнивать с сериями Kaggle.

| Файл | Содержание |
|---|---|
| [test.json](../../results/test-eval/test.json) | 1 819 строк GLUE test с метками SetFit |
| [scores.csv](../../results/test-eval/scores.csv) | Метрики каждого запуска на обеих выборках |
| [contrasts.csv](../../results/test-eval/contrasts.csv) | Парные разницы. `low` и `high` — границы более широкого из двух 95% интервалов |

[Анализ](../../scripts/analyze_test_eval.py) сверяет ID, начальные веса и все предсказания на validation с опубликованной серией, затем пересчитывает таблицы. Обучение не требуется.

```bash
"$PY" -m scripts.analyze_test_eval --out "$W/test-eval"
```

Для пересборки меток используются [GLUE](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) и [SetFit](https://huggingface.co/datasets/SetFit/sst2/tree/00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0) тех же ревизий, что и в основной работе. `$W/data` уже содержит train и validation.

```bash
curl -fLsS "$base/test-00000-of-00001.parquet" -o "$W/data/test.parquet"
for split in dev test; do
  curl -fLsS "https://huggingface.co/datasets/SetFit/sst2/resolve/00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0/$split.jsonl" -o "$W/data/setfit-$split.jsonl"
done
"$PY" -m scripts.build_sst_test --data "$W/data" --out "$W/test.json"
cmp "$W/test.json" results/test-eval/test.json
```

Для повторного обучения подготовьте каталог и скопируйте его на машину с Linux x86_64, Python 3.13 и одной T4. Код берётся из [ноутбука факторной серии](../../notebooks/kaggle-6-sentence-kd-confirm.ipynb), к нему добавлена только [оценка на test](../../methods/test_eval.py).

```bash
"$PY" -m scripts.prepare_test_eval "$W/run"
```

На машине с T4 выполните `bash run/run_test_eval.sh` и верните каталог `run/out` в `$W/run/out`. Скрипт объединяет две команды исходного запуска, установку и обучение. Используйте новый каталог вывода для каждой части серии. При [проверке на фрагментах](#проверка-на-фрагментах) его запускали на двух T4, по два процесса на каждой. Затем соберите результаты и проверьте их тем же анализом.

```bash
R="$W/repeat"
mkdir -p "$R/full"
cp "$W/run/test.json" results/test-eval/env.json "$R/"
for i in 0 1 2 3; do
  cp "$W/run/out/$i/full/"4*.json "$R/full/"
  cp "$W/run/out/$i/run.json" "$R/run-$i.json"
done
"$PY" -m scripts.analyze_test_eval --root "$R" --out "$R"
```

Анализ остановится, если хотя бы одно предсказание на validation отличается от опубликованного. На другой видеокарте или с другими версиями библиотек такое расхождение возможно.

## Проверка на фрагментах

В [results/fragment-eval](../../results/fragment-eval/) хранятся [фрагменты с метками](../../results/fragment-eval/fragments.json) и [correct.npz](../../results/fragment-eval/correct.npz), где для каждого seed, режима, эпохи и фрагмента записано, верен ли ответ. Полные файлы запусков занимают 44 МБ и в репозиторий не вошли. Перед сжатием их сверили с опубликованной серией тем же кодом, что и проверку на test.

Пересчёт таблиц без обучения:

```bash
"$PY" -m scripts.analyze_fragments
```

Пересборка фрагментов из [деревьев SST](https://huggingface.co/datasets/stanfordnlp/sst/tree/8a7d55ee01d70b8ae53e0b3c66a83b2a6198c2a7/ptb):

```bash
for split in train test; do
  curl -fLsS "https://huggingface.co/datasets/stanfordnlp/sst/resolve/8a7d55ee01d70b8ae53e0b3c66a83b2a6198c2a7/ptb/$split/0000.parquet" -o "$W/data/ptb-$split.parquet"
done
"$PY" -m scripts.build_sst_fragments --data "$W/data" --out "$W/fragments.json"
cmp "$W/fragments.json" results/fragment-eval/fragments.json
```

Скрипт проверяет два условия по отдельности. В деревьях должны найтись не менее 99% уникальных нормализованных текстов GLUE train. Для найденных текстов требуется не менее 99,9% однозначных совпадений меток. На закреплённых данных найдены 66 698 из 66 978 текстов, совпали 66 690 меток. Если у одного текста несколько разных меток, он не засчитывается как совпадение.

Для повторного обучения подготовьте каталог с фрагментами вместо test.

```bash
"$PY" -m scripts.prepare_test_eval "$W/fragments-run" --test results/fragment-eval/fragments.json
```

На машине с T4 выполните `bash fragments-run/run_test_eval.sh` и верните `fragments-run/out` в `$W/fragments-run/out`. Номера пар seed можно разделить между машинами, например `run_test_eval.sh 0 1` и `run_test_eval.sh 2 3`. Каждая машина возвращает свой каталог `out/<i>` целиком, включая `checksums.sha256`. При распределённом запуске объедините эти каталоги по номерам, без замены уже существующих частей.

Скрипт запуска фиксирует SHA-256 входного `test.json` перед обучением и сверяет его после завершения каждой части. Затем записывает этот хеш вместе с хешами отчёта и файлов предсказаний. Анализ сверяет их с подготовленным входом и полученными результатами. Эталонные фрагменты проверяются отдельно. Собирать контрольные суммы задним числом из эталона нельзя.

Соберите результаты в новом каталоге.

```bash
R="$W/fragment-runs"
mkdir "$R" "$W/fragment-eval"
mkdir "$R/full"
cp "$W/fragments-run/test.json" "$R/test.json"
cp results/fragment-eval/env.json "$R/"
cp results/fragment-eval/fragments.json "$W/fragment-eval/"
for i in 0 1 2 3; do
  cp "$W/fragments-run/out/$i/full/"4*.json "$R/full/"
  cp "$W/fragments-run/out/$i/run.json" "$R/run-$i.json"
  cp "$W/fragments-run/out/$i/checksums.sha256" "$R/run-$i.sha256"
done
"$PY" -m scripts.analyze_fragments --runs "$R" --root "$W/fragment-eval"
```

`env.json` здесь нужен для сверки хеша файла зависимостей. Для нового запуска опишите в нём свою машину. Проверка контрольных сумм обязательна при сборке нового `correct.npz` через `--runs`. Для пересчёта из опубликованного архива она не требуется. В исходной серии эти хеши ещё не записывали.

### Проверка пробела в конце текста

В [trailing-space.csv](../../results/fragment-eval/trailing-space.csv) сохранены значения с Apple M3 Pro. Исходная команда и полные предсказания этой проверки в архив не вошли. Ниже — способ повторить эксперимент по описанному протоколу. Он не подтверждает побитовое совпадение исторического запуска.

Из корня репозитория используйте окружение `$PY` из начала инструкции. Для обучения на Mac нужен PyTorch с поддержкой MPS. Каждый запуск подготовки требует нового каталога.

```bash
# Подготовка входов и просмотр шести команд без загрузки модели и обучения.
"$PY" -m scripts.check_trailing_space "$W/space-preview" --device mps --dry-run

# Перед обучением проверяем доступность метрик и MPS.
"$PY" -c 'from sklearn.metrics import accuracy_score, f1_score; import torch; assert torch.backends.mps.is_available()'

# Повтор эксперимента с обучением и сборкой 24 строк CSV.
"$PY" -m scripts.check_trailing_space "$W/space" --device mps --seeds 42 43 44

# Только пересчёт CSV из готовых результатов.
"$PY" -m scripts.check_trailing_space "$W/space" --collect
```

[Скрипт](../../scripts/check_trailing_space.py) берёт код и настройки из того же ноутбука, что и проверка на test. Для каждой пары из seed и метода (`random-kd`, `sentence-kd`) он вызывает `test_eval.py` в режиме одного обучения через `run_arm`. Студент проходит три эпохи, оценка сохраняется только после третьей. Обычный запуск всей серии через `run_study` требует первой эпохи в `report_epochs`, поэтому конфигурация `[3]` для него не подходит.

В одном `prepared/test.json` записаны четыре блока с уникальными ID. Фрагменты и целые предложения оцениваются в исходном виде и с одним дополнительным пробелом в конце. В `$W/space/full` остаются ответы каждой модели, в `$W/space/trailing-space.csv` — точность по блокам. Для таблицы в [отчёте](../fragments.md) внутри каждого блока вычитайте accuracy Random + KD из accuracy Sentence-Level + KD на том же seed и усредняйте разницы до округления.
