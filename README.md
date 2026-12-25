# Data-efficient distillation

Исследуем, как выбор 10% обучающих примеров GLUE SST-2 влияет на accuracy и F1 небольшой модели ModernBERT. Каждый метод сравниваем с обычным случайным отбором того же числа примеров.

- **[Итоговое исследование отбора 10% SST-2 и дистилляции](docs/research-report.md)** · [Таблицы](docs/report/tables.md) · [Воспроизведение](docs/report/reproduce.md)
  - [Контроль длины и класса](docs/research-report.md#достаточно-ли-выбирать-длинные-тексты) · [Разбиение Teacher](docs/research-report.md#проверка-разбиения-teacher) · [Новые результаты по seed](results/followup/scores.csv) · [Проверка на test](docs/research-report.md#проверка-на-test) · [Проверка на фрагментах](docs/fragments.md)
- **Защита проекта** · [Презентация в PDF](docs/defense.pdf) · [PPTX с заметками](docs/defense.pptx) · [Сценарий на четверых](docs/defense.md)
- [Отчёт по факторной серии SST-2](docs/sst-series-results.md)
- [SCDP на 10% SST-2 с исходными метками и OOF-дистилляцией](docs/scdp.md) · [Отдельный интервал для нулевых векторов](docs/scdp-zero.md)
- [Запуск общего окружения в Kaggle](docs/kaggle.md)
- [Кандидаты, распределение задач и причины отложить альтернативы](docs/data-selection.md)
- [Постановка проекта](DESCRIPTION.md)
