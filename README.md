# Data-efficient distillation

Исследуем, как выбор 10% обучающих примеров GLUE SST-2 влияет на accuracy и F1 небольшой модели ModernBERT. Каждый метод сравниваем с обычным случайным отбором того же числа примеров.

- [Итоговый отчёт по серии SST-2](docs/sst-series-results.md)
- [SCDP на 10% SST-2 с исходными метками и OOF-дистилляцией](docs/scdp.md) · [Отдельный интервал для нулевых векторов](docs/scdp-zero.md)
- [Запуск общего окружения в Kaggle](docs/kaggle.md)
- [Кандидаты, распределение задач и причины отложить альтернативы](docs/data-selection.md)
- [Постановка проекта](DESCRIPTION.md)
