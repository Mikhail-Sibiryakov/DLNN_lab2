# CNN и остаточные нейронные сети

Лабораторная работа по классификации Fashion-MNIST. Сравниваются MLP и CNN, влияние BatchNorm, аугментации и тождественных shortcut-связей.

[Отчёт](report.pdf) · [Итоговая таблица](results/summary.md)

## Установка

Проект проверен на Linux с Python 3.12.3, PyTorch 2.12.0 и torchvision 0.27.0. Все версии зависимостей зафиксированы в [requirements.txt](requirements.txt).

Из корня проекта, при доступных системных `pip` и `venv`:

```bash
python3 -m venv --system-site-packages --without-pip .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
```

Доступ к системным пакетам позволяет использовать уже установленные библиотеки без повторного копирования. Вычисления выполняются на CPU в float32, с одним потоком PyTorch; GPU не нужен.

## Запуск

Из корня проекта в активированном окружении:

```bash
python main.py
```

При первом запуске автоматически загружается официальный [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) в `data/`. Выполняются проверки данных, моделей и блоков, сохраняются примеры аугментации, затем запускаются шесть экспериментов по восемь эпох. После выбора модели сохраняются только её итоговые веса и выполняется одна оценка на официальном test. Результаты и графики перезаписываются.

Проверки и примеры изображений без обучения:

```bash
python main.py --checks-only
```

Повторное построение трёх кривых и итоговой таблицы по `results/metrics.csv` и `results/final_metrics.csv`:

```bash
python main.py --plots-only
```

Загрузка сохранённой модели и оценка test на CPU без обучения:

```bash
python evaluate.py
```

Этот отдельный режим повторно вычисляет и перезаписывает `results/test_metrics.json`. Для проверки предоставленных результатов переобучение не требуется. Путь к данным во всех режимах, использующих dataset, можно задать через `--data-dir`; `evaluate.py --help` также показывает параметры путей к checkpoint и описанию выбора.

## Конфигурации и протокол

| Код | Модель | BatchNorm | Аугментация train | Shortcut |
| --- | --- | --- | --- | --- |
| A | MLP | Нет | Нет | Нет |
| B | BasicCNN | Нет | Нет | Нет |
| C | BasicCNN | Да | Нет | Нет |
| D | BasicCNN | Да | Да | Нет |
| E | DeepCNN | Да | Да | Нет |
| F | DeepCNN | Да | Да | Да |

MLP имеет слои 784 → 128 → 64 → 10. BasicCNN содержит два свёрточных слоя и классификатор 1568 → 64 → 10. DeepCNN содержит тот же stem, шесть блоков по две свёртки, global average pooling и классификатор 32 → 10. В E выход блока равен `ReLU(branch)`, в F — `ReLU(branch + input)`. Готовые модели и автоматические тренеры не используются.

Один `numpy.random.default_rng(11)` последовательно перемешивает отсортированные официальные индексы классов 0–9: по 500 примеров каждого класса в train и следующие 100 в validation. Получаются фиксированные выборки 5000/1000; остальные 54 000 обучающих примеров не используются. Test — официальные 10 000 изображений.

`ToTensor` даёт значения [0, 1] без стандартизации. Только train в D/E/F получает `RandomHorizontalFlip(p=0.5)` и затем `RandomAffine(degrees=0, translate=(0.07, 0.07))` перед `ToTensor`.

Все запуски: seed 29, стандартная инициализация PyTorch, Adam с learning rate 0.001, CrossEntropyLoss по десяти логитам, batch size 64, восемь полных эпох. Train перемешивается отдельным генератором с seed 29; глобальные seed перед циклом обучения сбрасываются. Последние неполные батчи сохраняются, loss взвешивается по количеству объектов. Train loss измеряется во время оптимизации, validation — после эпохи в eval/no_grad.

В `randomness_audit.json` проверяются равенство начальных общих Conv/Linear в B/C/D, полных состояний C/D и E/F, одинаковый порядок примеров всех запусков и совпадение фактических аугментированных входов E/F на каждой эпохе. E/F имеют одинаковое число параметров.

Checkpoint каждого запуска выбирается по максимальной validation accuracy, затем минимальному validation loss, затем более ранней эпохе. Из этих шести checkpoint выбирается конфигурация по тем же метрикам с последней ничьёй по коду A–F. Полный `state_dict` включает буферы BatchNorm; на диск записывается только выбранная модель. Test не участвует в выборе.

В полученных результатах выбрана **C (BasicCNN с BatchNorm, без аугментации), эпоха 6**: validation accuracy 0.857; test loss **0.421093**, test accuracy **0.8564**. Полная таблица лучших эпох — в [results/summary.md](results/summary.md).

## Структура репозитория

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── report.pdf                       # итоговый отчёт
├── main.py                          # полный запуск и дополнительные режимы
├── data.py                          # загрузка, split, transforms, DataLoader
├── model.py                         # MLP, BasicCNN, DeepCNN, ResidualBlock
├── checks.py                        # обязательные проверки архитектур и форм
├── training.py                      # обучение, метрики, копирование состояния
├── experiments.py                   # шесть запусков, аудит и выбор модели
├── artifacts.py                     # сохранение CSV и JSON
├── visualization.py                 # примеры, три кривые, итоговая таблица
├── evaluate.py                      # загрузка и оценка checkpoint на CPU
├── models/
│   └── final_model.pt                # полный state_dict выбранной модели
├── results/
│   ├── environment.json              # версии, устройство, точность, протокол
│   ├── split_indices.json            # официальные индексы train/validation
│   ├── data_diagnostics.json         # размеры, баланс и проверки split
│   ├── architecture_checks.json      # logits, backward, блоки, инициализация
│   ├── shapes.csv                    # расчётные и наблюдаемые формы
│   ├── metrics.csv                   # 48 строк: 6 конфигураций × 8 эпох
│   ├── final_metrics.csv             # параметры и лучшие validation-метрики
│   ├── randomness_audit.json         # начальные состояния и входы всех эпох
│   ├── selection.json                # выбранная конфигурация и эпоха
│   ├── test_metrics.json             # итоговый test
│   └── summary.md                    # таблица для просмотра
└── figures/
    ├── augmentation_examples.png
    ├── train_loss.png
    ├── val_loss.png
    └── val_accuracy.png
```

Dataset загружается программой и не входит в репозиторий.
