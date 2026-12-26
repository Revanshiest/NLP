# Учебное объяснение кода лабораторной работы №1 (PyTorch MLP + Word2Vec)

> Материал подготовлен по исходному коду всех ячеек ноутбуков `lab1/01_pytorch_mlp.ipynb` и `lab1/02_word2vec.ipynb`, их сохранённым выводам и файлам в `lab1/embeddings`. Все числа взяты из выводов ноутбуков.

## 0. Цель работы и карта материалов

**Общая цель лабораторной:** освоить PyTorch на двух задачах — (1) построить и обучить полносвязные нейронные сети (MLP) для регрессии (вариант R5) и многоклассовой классификации (вариант K8), (2) самостоятельно реализовать Word2Vec (CBoW и SkipGram) с negative sampling, получить эмбеддинги слов и документов, понизить размерность через PCA и подготовить файлы для TensorFlow Embedding Projector.

| Ноутбук | Ячеек | Что внутри | Ключевые артефакты |
|---|---|---|---|
| `01_pytorch_mlp.ipynb` | 32 (0–31) | Разделы 0–3: импорт и настройка; регрессия R5 (анализ, предобработка, `Dataset`/`DataLoader`, `RegressionMLP`, обучение, метрики); классификация K8 (анализ, веса классов, `Dataset`/`DataLoader`, `DiabetesMLP`, обучение, метрики, сравнение схем взвешивания); выводы | Только выводы в ноутбуке (графики, таблицы метрик); файлов на диск не сохраняет |
| `02_word2vec.ipynb` | 37 (0–36) | Разделы 0–9: импорт; загрузка `Petitions.csv`; предобработка и словарь; пары CBoW/SkipGram; модели и обучение с negative sampling; соседи слов и векторы документов; PCA; сохранение TSV; визуализация и Projector; выводы | `lab1/embeddings/*.tsv` (12 файлов), `lab1/figures/*.png`, `lab1/figures/projector_*.jpeg` |

Структура `lab1/`:
- `01_pytorch_mlp.ipynb`, `02_word2vec.ipynb` — ноутбуки;
- `embeddings/` — `words_{cbow,skipgram}_{full,pca50,pca3}.tsv`, `words_{cbow,skipgram}_pca3_with_words.tsv`, `words_metadata.tsv`, `docs_{cbow,skipgram}_pca3.tsv`, `docs_metadata.tsv`;
- `figures/` — `words_pca2d_cbow_skipgram.png`, `words_pca3d_cbow_skipgram.png`, `docs_pca2d_cbow_skipgram.png`, `projector_skipgram_pca3.jpeg`, `projector_skipgram_word_musor.jpeg`, `projector_cbow_word_musor.jpeg`.

Данные лежат вне `lab1`: `ROOT = Path.cwd().parent if Path.cwd().name == "lab1" else Path.cwd()`, `DATA_DIR = ROOT / "data"` (файлы `R5clean.csv`, `K8clean.csv`, `Petitions.csv`), `EMB_DIR = ROOT / "lab1" / "embeddings"`, `FIG_DIR = ROOT / "lab1" / "figures"`. То есть ноутбуки рассчитаны на запуск из папки `lab1` (тогда `ROOT` — родительский каталог проекта) или из корня проекта.

---

# Часть I. `01_pytorch_mlp.ipynb` — полносвязные сети в PyTorch

## 1. Идея и математика

### 1.1. Постановка двух задач (варианты R5 и K8)

- **R5 (регрессия).** Датасет качества вина: 5 320 объектов, 12 числовых признаков (11 физико-химических показателей после логарифмирования в прошлом семестре + бинарный флаг `red`), цель `quality` — ординальная оценка 3–9. В решении она трактуется как **непрерывная** величина: сеть выдаёт одно вещественное число, ошибка — MSE. Ограничения «целое и от 3 до 9» в код не заложены.
- **K8 (классификация).** Данные опроса BRFSS: 253 680 объектов, 16 числовых признаков, цель `Diabetes` — 3 класса: 0 «нет диабета» (213 703, 84,24 %), 1 «преддиабет» (4 631, 1,83 %), 2 «диабет» (35 346, 13,93 %). Сильный дисбаланс классов.

### 1.2. Архитектура MLP и обратное распространение

Обе сети — последовательность полносвязных слоёв `Linear` с нелинейностью ReLU и Dropout между ними:

- регрессия: `12 → 128 → 64 → 32 → 1`, Dropout 0.1, 12 033 параметра;
- классификация: `16 → 128 → 64 → 32 → 3`, Dropout 0.2, 12 611 параметров.

Слой `nn.Linear(in, out)` считает `z = x W^T + b`, где `W` — матрица `(out, in)`, `b` — вектор `(out,)`. Для входа `(B, in)` выход имеет форму `(B, out)`. Число параметров: `in·out + out`.

- **ReLU** `f(x) = max(0, x)` вносит нелинейность. Без неё композиция линейных слоёв схлопывается в одно линейное преобразование и не может моделировать нелинейности.
- **Прямой проход** (forward) последовательно применяет слои: `x → Linear → ReLU → Dropout → … → Linear`.
- **Обратное распространение** (`loss.backward()`): PyTorch строит вычислительный граф из операций над тензорами с `requires_grad=True`, автоматически вычисляет градиенты функции потерь по каждому параметру `p.grad` по правилу цепочки (для `Linear`: `∂L/∂W = (∂L/∂z)^T x`, `∂L/∂b = Σ ∂L/∂z`, `∂L/∂x = (∂L/∂z) W`) и накапливает их в `.grad`.
- **Шаг оптимизатора** (`optimizer.step()`) обновляет веса по градиентам. Adam хранит экспоненциальные скользящие средние градиента (`m`) и его квадрата (`v`) и делает шаг с адаптивным масштабом для каждого параметра; `lr` — скорость обучения, `weight_decay` добавляет L2-штраф к градиенту.
- **Обнуление градиентов** (`optimizer.zero_grad()`) нужно потому, что PyTorch по умолчанию **накапливает** градиенты в `.grad` при каждом `backward()`. В коде аргумент не указан; в PyTorch 2.x (в ноутбуке 2.5.1) значение по умолчанию `set_to_none=True` — градиенты не обнуляются нулями, а заменяются на `None` (экономия памяти и времени, нет лишних записей). Без обнуления шаг оптимизатора использовал бы сумму градиентов всех предыдущих батчей.

### 1.3. Регрессия: MSE и метрики

Для батча из `B` объектов:
`MSE = (1/B) · Σ_i (y_i − ŷ_i)²`, где `ŷ_i` — единственный выход сети. Выходной слой линейный, без активации: цель непрерывная и не ограничена.

Метрики на тесте:
- `MSE = mean_squared_error(y, ŷ)`;
- `RMSE = √MSE` — в единицах целевой переменной (баллы качества);
- `MAE = mean_absolute_error(y, ŷ) = (1/N) Σ |y_i − ŷ_i|`;
- `R² = 1 − SSE / SST = 1 − Σ(y_i − ŷ_i)² / Σ(y_i − ȳ)²` — доля дисперсии цели, объяснённая моделью; у предсказания константой, равной среднему, `R² ≈ 0`.

**Baseline** — предсказание среднего `y_reg_train.mean()` для всех объектов теста. Он нужен, чтобы показать, что сеть действительно извлекает сигнал из признаков, а не просто угадывает среднее.

### 1.4. Классификация: логиты, softmax, CrossEntropyLoss

Сеть возвращает **логиты** `z ∈ R^{B×3}` — ненормированные оценки классов. Вероятности получаются softmax:
`softmax(z)_i = e^{z_i} / Σ_{j=1..3} e^{z_j}`.
Softmax инвариантна к сдвигу всех логитов на константу и не меняет argmax.

Для обучения используется `nn.CrossEntropyLoss`, которая **внутренне** применяет `LogSoftmax` и затем `NLLLoss`:
`L = −log softmax(z)_y = −z_y + log Σ_j e^{z_j}`.
На практике `log Σ e^{z_j}` считается устойчиво через трюк log-sum-exp: вычитают `m = max_j z_j`, чтобы не было переполнения `exp`. Поэтому:
- выходной слой сети **не содержит** `Softmax`: иначе softmax применилась бы дважды (softmax от вероятностей → снова вероятности, но градиенты хуже и обучение страдает);
- `F.softmax(logits, dim=1)` вызывается отдельно в `predict_proba`, когда нужны именно вероятности для интерпретации;
- для выбора класса достаточно `argmax` по логитам — он совпадает с `argmax` по вероятностям, поэтому при валидации в цикле обучения используется `logits.argmax(dim=1)` без softmax.

С весами классов (`weight=class_weights`) потеря каждого объекта домножается на вес его истинного класса `w_{y_i}`; при `reduction='mean'` (по умолчанию) потери усредняются с учётом этих весов. Вес больше 1 усиливает вклад редкого класса в градиент.

Метрики классификации: accuracy; precision, recall, F1 по классам; **macro-F1** = среднее F1 по классам (все классы равноправны, поэтому чувствителен к редкому классу 1); **weighted-F1** = среднее F1 с весами-долями классов (близок к accuracy при дисбалансе). Baseline — всегда предсказывать класс 0.

### 1.5. Регуляризация и контроль переобучения

- **Dropout(p)**: на обучении случайно обнуляет долю `p` активаций и масштабирует оставшиеся на `1/(1−p)` (inverted dropout); на инференсе выключен. В регрессии `p=0.1`, в классификации `p=0.2`.
- **Weight decay** (`weight_decay=1e-4` в Adam): L2-штраф на веса, ограничивает их рост.
- **Train / validation / test = 70 / 15 / 15 %**: train — обновление весов, validation — контроль переобучения и выбор лучшей эпохи, test — только итоговая оценка.
- **Early stopping**: если `val_loss` не улучшается более чем на `1e-5` `patience` эпох подряд, обучение прекращается; сохраняется и восстанавливается `state_dict` лучшей эпохи.
- **`model.train()` / `model.eval()`**: переключают режим модулей (в первую очередь Dropout); `torch.no_grad()` отключает построение графа и хранение градиентов на валидации/тесте.
- **Стандартизация**: `StandardScaler` обучается (`fit_transform`) только на train и применяется (`transform`) к val/test — иначе статистики val/test утекли бы в обучение.

## 2. Подробный разбор кода по ячейкам

### Ячейки 0–2. Импорты и окружение

- Импортируются `copy`, `random`, `sys`, `time`, `warnings`, `pathlib.Path`, `matplotlib`, `numpy`, `pandas`, `seaborn`, `torch`, `torch.nn as nn`, `torch.nn.functional as F`, `DataLoader`, `Dataset`, метрики и сплиттер sklearn, `StandardScaler`, `compute_class_weight`.
- `warnings.filterwarnings("ignore")`, `plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})`, `pd.set_option("display.float_format", lambda v: f"{v:.4f}")` — косметика вывода.
- `RANDOM_STATE = 42`.
- `set_seed(seed: int = RANDOM_STATE) -> None`: `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)` (CPU и все GPU), при наличии CUDA — `torch.cuda.manual_seed_all(seed)`. Возвращает `None`. Не включает детерминированные алгоритмы CUDA, поэтому 100 % побитовая воспроизводимость на GPU не гарантируется.
- `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`; в выводе ноутбука — `cuda`, RTX 3060, PyTorch 2.5.1+cu124, Python 3.10.9.
- `ROOT`, `DATA_DIR` — см. раздел 0.

### Ячейки 3–5. R5: загрузка и первичный анализ

- `pd.read_csv(DATA_DIR / "R5clean.csv")` → `(5320, 14)`: служебный столбец `Unnamed: 0` (индекс), 12 признаков, `quality`.
- Проверки: пропусков `0`, полных дубликатов строк `0`.
- `quality_counts = r5["quality"].value_counts().sort_index()`: 3→30, 4→206, 5→1752, 6→2323, 7→856, 8→148, 9→5 (выраженный дисбаланс оценок, основная масса 5–6).
- Строится столбчатая диаграмма распределения `quality`.
- Вывод: все признаки числовые, `Unnamed: 0` — служебный, его удаляем.

### Ячейка 6. R5: предобработка и сплит

- `r5.drop(columns=["Unnamed: 0"])`; `feature_names_reg = [c for c in r5.columns if c != "quality"]` → список из 12 имён; `X_reg` — `float32`-массив `(5320, 12)`, `y_reg` — `float32`-массив `(5320,)`.
- `train_test_split(X_reg, y_reg, test_size=0.30, random_state=42)`: аргументы — массивы, доля временной части `0.30`, фиксация случайности. Получаем 70 % train и 30 % temp: `(3724, 12)` и `(1596, 12)`.
- Второй `train_test_split(X_reg_temp, y_reg_temp, test_size=0.5, random_state=42)` делит temp пополам → val `(798, 12)`, test `(798, 12)`. Итого 3724 / 798 / 798 ≈ 70/15/15 %. Стратификация для регрессии не применяется.
- `StandardScaler`: `scaler_reg.fit_transform(X_reg_train)` считает среднее и σ по train и стандартизует train; `scaler_reg.transform(...)` применяет те же параметры к val/test; `.astype(np.float32)` — тип, ожидаемый `nn.Linear` (float32).

### Ячейка 7. `WineQualityDataset` и `DataLoader`

```python
class WineQualityDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)          # (N, 12)
        self.targets  = torch.tensor(targets,  dtype=torch.float32).view(-1, 1)  # (N, 1)
    def __len__(self) -> int: return len(self.features)                      # N
    def __getitem__(self, idx: int): return self.features[idx], self.targets[idx]
```

- `features` `(N, 12)` → тензор `float32`; `targets` `(N,)` → тензор `float32` формы `(N, 1)`. **Зачем `view(-1, 1)`:** сеть выдаёт `(B, 1)`, и `MSELoss` требует совпадения форм; если цель оставить `(B,)`, PyTorch применит broadcasting `(B, 1)` и `(B,)` → `(B, B)` и посчитает бессмысленные попарные разности.
- `__len__` возвращает число объектов (нужно `DataLoader` для числа батчей и `len(dataset)`); `__getitem__` возвращает один пример: тензор признаков `(12,)` и цель `(1,)`; `DataLoader` сам собирает их в батч.
- `BATCH_SIZE_REG = 64`; созданы три датасета и три `DataLoader`:
  - train: `batch_size=64, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available()`;
  - val/test: `batch_size=512, shuffle=False, num_workers=0, pin_memory=...`.
- Смысл аргументов: `shuffle=True` только на train — случайный порядок на каждой эпохе мешает запоминать порядок и улучшает SGD; на val/test порядок не нужен (предсказания и метрики не зависят от порядка, зато воспроизводимы). Больший батч на val/test (512) ускоряет проход, т.к. градиенты там не считаются. `num_workers=0` — загрузка в основном процессе (данные уже в памяти, накладные расходы не нужны). `pin_memory=True` при CUDA — тензоры копируются в page-locked память, что ускоряет передачу на GPU (`non_blocking=True` в цикле). `drop_last` не указан → по умолчанию `False`, последний неполный батч сохраняется (у train 3724 = 64·58 + 12, поэтому 59 батчей; у val 798 = 512 + 286).
- Вывод: train 3724, val 798, test 798; 59 батчей в train; пример батча: `X (64, 12) float32`, `y (64, 1) float32`. `next(iter(train_loader_reg))` создаёт отдельный итератор (не сдвигает состояние будущих эпох).

### Ячейка 9. `RegressionMLP`

```python
class RegressionMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dims=(128, 64, 32), dropout: float = 0.1) -> None:
        super().__init__()
        layers = []; prev = in_features
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.layers = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
```

- `in_features` — число входных признаков (12, передаётся `len(feature_names_reg)`).
- `hidden_dims` (по умолчанию `(128, 64, 32)`) — кортеж размерностей скрытых слоёв; цикл строит `Linear(prev, h) → ReLU → Dropout(dropout)` и обновляет `prev = h`. Убывание 128→64→32 — сжатие признакового пространства и экономия параметров.
- `dropout` (по умолчанию `0.1`) — вероятность обнуления нейрона в `nn.Dropout`; передаётся во все скрытые слои.
- Выходной слой `nn.Linear(32, 1)` — один выход, без активации.
- `forward(x)` принимает `(B, 12)` и возвращает `(B, 1)`.
- `reg_model = RegressionMLP(in_features=12).to(device)`; `.to(device)` переносит все параметры на устройство. В `nn.Sequential` слои лежат под именами `0…9`. Число обучаемых параметров: `12·128+128 = 1664`, `128·64+64 = 8256`, `64·32+32 = 2080`, `32·1+1 = 33`; сумма 12 033 — совпадает с выводом.

### Ячейка 11. `train_regression_model`

```python
train_regression_model(model, train_loader, val_loader,
                       epochs=150, lr=1e-3, weight_decay=1e-4, patience=20)
```

| Аргумент | Смысл | Значение в вызове |
|---|---|---|
| `model` | обучаемая `nn.Module` | `reg_model` |
| `train_loader` | `DataLoader` обучающей выборки | `train_loader_reg` (batch 64, shuffle) |
| `val_loader` | `DataLoader` валидации | `val_loader_reg` (batch 512, без shuffle) |
| `epochs` | максимум эпох, по умолчанию 150 | 150 |
| `lr` | learning rate Adam, по умолчанию `1e-3` | `1e-3` |
| `weight_decay` | L2-регуляризация Adam, по умолчанию `1e-4` | `1e-4` |
| `patience` | сколько эпох без улучшения `val_mse` ждать до остановки, по умолчанию 20 | 20 |

Логика:
1. `criterion = nn.MSELoss()`; `optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)`.
2. `history = {"train_mse": [], "val_mse": []}`, `best_val = inf`, `best_state = None`, `bad_epochs = 0`.
3. Для каждой эпохи `model.train()`; для каждого батча: перенос `xb, yb` на `device` с `non_blocking=True`; `optimizer.zero_grad()`; `loss = criterion(model(xb), yb)`; `loss.backward()`; `optimizer.step()`; `running += loss.item() * xb.size(0)` (`.item()` — Python-число без графа; умножение на размер батча нужно, чтобы усреднить по объектам, а не по батчам, — иначе последний неполный батч получил бы тот же вес, что и полный). `train_mse = running / len(train_loader.dataset)`.
4. Валидация: `model.eval()`, `with torch.no_grad():` тот же проход без `backward`/`step`; `val_mse` аналогично.
5. История дополняется; если `val_mse < best_val - 1e-5`: обновить `best_val`, сохранить `best_state = copy.deepcopy(model.state_dict())`, сбросить `bad_epochs = 0`; иначе `bad_epochs += 1`. `copy.deepcopy` обязателен: `state_dict()` содержит ссылки на текущие тензоры весов, и без копии последующие шаги оптимизатора изменили бы «снимок».
6. Логирование на эпохах 1, 10, 20, …; при `bad_epochs >= patience` — `break`.
7. После цикла — `model.load_state_dict(best_state)` (возврат весов лучшей эпохи), запись `history["best_epoch"] = int(np.argmin(history["val_mse"]) + 1)`, `return history`.

Фактический ход обучения: эпоха 1 — train MSE 14.6563, val 2.0370; эпоха 10 — 0.9429 / 0.5464; эпоха 80 — 0.6276 / 0.4884; **ранняя остановка на эпохе 86, лучший val MSE 0.4841, лучшая эпоха 66**, время 23.0 с. Логика согласована: после лучшей эпохи 66 прошло ровно 20 эпох без улучшения (67…86).

### Ячейка 12. `plot_loss_curves`

```python
plot_loss_curves(history, train_key, val_key, title, ylabel, log_scale=False)
```
- `history` — словарь с массивами потерь и, возможно, ключом `"best_epoch"`;
- `train_key`, `val_key` — имена ключей (`"train_mse"`, `"val_mse"`); `title`, `ylabel` — подписи; `log_scale=False` — включать ли логарифмическую ось Y (`ax.set_yscale("log")`, в вызове не используется).
- Строит линии train/validation по эпохам 1…N, при наличии `best_epoch` — вертикальную пунктирную линию лучшей эпохи; возвращает `None`, выводит график.

### Ячейка 14. Оценка регрессии

- `predict_regression(model, loader) -> np.ndarray`: `model.eval()`, `with torch.no_grad():`, для каждого батча `model(xb.to(device)).cpu().numpy().ravel()` — `.ravel()` превращает `(B, 1)` в `(B,)`; список склеивается `np.concatenate` → вектор `(798,)`. Метки батча игнорируются (`for xb, _ in loader`).
- `y_true_reg = y_reg_test`; `y_baseline_reg = np.full_like(y_true_reg, y_reg_train.mean())` — константа, равная среднему по train (не по test — честный baseline).
- `regression_metrics(y_true, y_pred)` возвращает словарь `{"MSE", "RMSE", "MAE", "R2"}`.
- Таблица и два графика: диаграмма рассеяния «истинное качество vs предсказанное» с линией идеального предсказания `y = x` и гистограмма остатков `y_true − y_pred` с нулевой линией. По остаткам видно, что часть разброса не объяснена, а предсказания не округляются к целым баллам.

**Результаты на тесте (R5):**

| Метрика | MLP | Baseline (среднее по train) |
|---|---|---|
| MSE | **0.4427** | 0.7394 |
| RMSE | **0.6654** | 0.8599 |
| MAE | **0.5264** | 0.6926 |
| R² | **0.4000** | −0.0020 |

Интерпретация: модель объясняет ~40 % дисперсии субъективных оценок и снижает MSE на ~40 % относительно константы; типичная ошибка — около 0.53–0.67 балла по шкале 3–9. Отрицательный R² baseline объясняется тем, что среднее train чуть отличается от среднего test (предсказание константой даёт R² около нуля, а не ровно ноль).

### Ячейки 15–17. K8: загрузка и анализ

- `k8 = pd.read_csv(DATA_DIR / "K8clean.csv")` → `(253680, 18)`: `Unnamed: 0`, `Diabetes`, 16 признаков (`HighBP`, `HighChol`, `CholCheck`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `GenHlth`, `PhysHlth`, `DiffWalk`, `Sex`, `Age`, `Income`, `BMICat`). Пропусков нет.
- В коде `k8.duplicated().sum()` даёт `0`, потому что в таблице ещё есть уникальный `Unnamed: 0`. В markdown-выводах (ячейка 17) отмечено, что после удаления идентификатора обнаруживается 98 081 строка с совпадающими признаками; это не ошибки (анонимные анкеты с одинаковыми ответами), дубликаты **не удаляются**.
- Таблица классов: 213 703 (84.24 %), 4 631 (1.83 %), 35 346 (13.93 %) — сильный дисбаланс.

### Ячейка 18. K8: сплит, стандартизация, веса классов

- Удаляется `Unnamed: 0`; `feature_names_cls` — 16 имён; `X_cls` `(253680, 16) float32`; `y_cls = k8["Diabetes"].astype(int).to_numpy()` — целочисленные метки 0/1/2 (позже в датасете станут `torch.long`).
- Сплит 70/15/15 с `stratify=y_cls` и `stratify=y_cls_temp`: доли классов сохраняются в каждой части (для классов с 1.8 % это критично). Итог: train `(177576, 16)`, val `(38052, 16)`, test `(38052, 16)`.
- `StandardScaler` обучается только на train; val/test — `transform`.
- `balanced_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_cls_train), y=y_cls_train)` — формула `w_c = N / (C · N_c)` (обратно пропорционально частоте). Для train получено `[0.396, 18.258, 2.392]`.
- `class_weights = torch.tensor(np.sqrt(balanced_weights), dtype=torch.float32, device=device)` → `[0.629, 4.273, 1.547]` — **смягчённые** веса: корень из balanced. Идея: полные веса (класс 1 получает вес 18.26) заставляют модель предсказывать редкий класс почти всем, что сильно бьёт по accuracy и даёт много ложных срабатываний; корень — компромисс. Это проверяется в разделе 2.6.

### Ячейка 19. `DiabetesDataset` и `DataLoader`

- `DiabetesDataset.__init__(self, features, targets)`: признаки — `torch.float32` `(N, 16)`, метки — `torch.long` `(N,)` (целочисленный тип обязателен для индексации классов в `CrossEntropyLoss`). `__len__` → `N`; `__getitem__(idx)` → `(x (16,), y скаляр-тензор long)`.
- `BATCH_SIZE_CLS = 1024`: данных много (177 576 объектов), признаков мало (16), поэтому большой батч выгоден по скорости на GPU. Три `DataLoader`: train — `batch_size=1024, shuffle=True, num_workers=0, pin_memory=cuda.is_available()`; val/test — `batch_size=4096, shuffle=False, num_workers=0, pin_memory=...`.
- Вывод: train 177 576, val 38 052, test 38 052; 174 батча в train (`ceil(177576/1024)`, последний батч из 424 объектов); пример батча: `X (1024, 16) float32`, `y (1024,) int64`.

### Ячейка 21. `DiabetesMLP`

```python
class DiabetesMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int = 3,
                 hidden_dims=(128, 64, 32), dropout: float = 0.2) -> None: ...
    def forward(self, x): return self.classifier(self.features(x))      # логиты (B, 3)
    def predict_proba(self, x): return F.softmax(self.forward(x), dim=1) # вероятности (B, 3)
```

- `in_features` — 16; `num_classes=3` — число выходов классификатора; `hidden_dims=(128, 64, 32)`; `dropout=0.2`.
- `self.features = nn.Sequential(*layers)` — три блока `Linear → ReLU → Dropout`; `self.classifier = nn.Linear(32, num_classes)` — отдельный выходной слой (в отличие от регрессии, где всё в одном `Sequential`).
- `forward(x)` принимает `(B, 16)` и возвращает **логиты** `(B, 3)` — без softmax, как требует `CrossEntropyLoss`. Комментарий в коде это фиксирует.
- `predict_proba(x)` явно применяет `F.softmax(..., dim=1)` по оси классов — для вероятностей и матрицы ошибок; `dim=1` важен, иначе softmax нормировал бы по объектам батча.
- Параметры: `16·128+128 = 2176`, `8256`, `2080`, `32·3+3 = 99`; всего 12 611 — совпадает с выводом.

### Ячейка 23. `train_classifier`

```python
train_classifier(model, train_loader, val_loader, class_weights,
                 epochs=80, lr=1e-3, weight_decay=1e-4, patience=10)
```

| Аргумент | Смысл | Значение в основном вызове |
|---|---|---|
| `model` | классификатор `DiabetesMLP` | `cls_model` |
| `train_loader`, `val_loader` | загрузчики train/val | `train_loader_cls`, `val_loader_cls` |
| `class_weights` | тензор весов классов (или `None`) для `CrossEntropyLoss(weight=...)` | `class_weights` = sqrt(balanced) на `device` |
| `epochs` | максимум эпох (по умолчанию 80) | 80 |
| `lr` | шаг Adam (по умолчанию `1e-3`) | `1e-3` |
| `weight_decay` | L2 (по умолчанию `1e-4`) | `1e-4` |
| `patience` | терпение early stopping по `val_loss` (по умолчанию 10) | 10 |

Отличия от регрессионного цикла:
- `criterion = nn.CrossEntropyLoss(weight=class_weights)`: на вход подаются **логиты** `model(xb)` и целочисленные метки `yb`; softmax внутри не нужна.
- `history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}`.
- На валидации дополнительно копятся `yb.cpu()` и `logits.argmax(dim=1).cpu()`; после прохода `torch.cat(...).numpy()`, затем `f1_score(val_true, val_pred, average="macro", zero_division=0)` — `zero_division=0` задаёт F1=0 для классов, которые никто не предсказал (иначе были бы предупреждения/NaN).
- Early stopping — **по `val_loss`**, а не по macro-F1: `val_loss < best_val - 1e-5`; лучший `state_dict` сохраняется через `deepcopy`, после цикла загружается. F1 только логируется и рисуется на графике.
- Логирование на эпохах 1, 5, 10, …; в конце `history["best_epoch"] = argmin(val_loss) + 1`, `return history`.

Фактический ход обучения (основная модель): эпоха 1 — train loss 0.7595, val 0.7054, val macro-F1 0.4492; эпоха 5 — 0.7080 / 0.7018 / 0.4495; эпоха 10 — 0.7035 / 0.7011 / 0.4511; эпоха 15 — 0.7021 / 0.7006 / 0.4500; **ранняя остановка на эпохе 19, лучший val loss 0.7002, лучшая эпоха 9**, время 51.9 с. После эпохи 9 прошло 10 эпох без улучшения (10…19).

### Ячейка 24. Графики обучения классификатора

Два подграфика: (1) train/val `CrossEntropyLoss` по эпохам с вертикалью лучшей эпохи; (2) `val_macro_f1` по эпохам. Видно, что кривые быстро выходят на плато, а macro-F1 колеблется около 0.45.

### Ячейки 26–27. Оценка классификатора на тесте

- `cls_model.eval()`, `with torch.no_grad():` для каждого батча `cls_model.predict_proba(xb.to(device)).cpu().numpy()` → матрица `(38052, 3)`; `y_pred_cls = y_proba_cls.argmax(axis=1)`; `y_true_cls = y_cls_test`.
- Печатаются accuracy, macro precision/recall/F1 (`zero_division=0`), weighted F1, `classification_report` с именами классов и support; таблица сравнения с baseline, который всегда предсказывает класс 0 (`np.zeros_like`).
- Матрица ошибок: `confusion_matrix(y_true, y_pred)` (абсолютные числа) и `confusion_matrix(..., normalize="true")` (нормировка по строкам = по истинным классам, т.е. доли recall); обе рисуются `sns.heatmap`.

**Результаты на тесте (K8, основная модель sqrt(balanced)):**

| Метрика | Значение |
|---|---|
| Accuracy | 0.8185 |
| Macro precision | 0.4389 |
| Macro recall | 0.4674 |
| Macro F1 | **0.4512** |
| Weighted F1 | **0.8180** |

| Класс | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 — нет диабета | 0.9043 | 0.8863 | 0.8952 | 32 055 |
| 1 — преддиабет | 0.0000 | 0.0000 | 0.0000 | 695 |
| 2 — диабет | 0.4123 | 0.5160 | 0.4584 | 5 302 |
| macro avg | 0.4389 | 0.4674 | 0.4512 | 38 052 |
| weighted avg | 0.8192 | 0.8185 | 0.8180 | 38 052 |

Сравнение с baseline (класс 0): Accuracy 0.8424, Macro F1 0.3048, Weighted F1 0.7703. То есть по accuracy MLP даже немного уступает «всегда 0» (0.8185 < 0.8424), но существенно лучше по macro-F1 (0.4512 vs 0.3048) и weighted-F1 (0.8180 vs 0.7703): модель распознаёт часть класса 2 и не игнорирует его полностью. Класс 1 при этом не предсказывается ни разу — редкий и слабо отделимый по опросным признакам.

### Ячейки 29–30. Сравнение схем взвешивания классов

- `evaluate_classifier(model, loader)`: `model.eval()`, `no_grad`, для каждого батча `model.predict_proba(xb.to(device)).argmax(dim=1).cpu().numpy()`, истинные метки — `yb.numpy()` (батч остаётся на CPU); возвращает словарь `Accuracy`, `Macro F1`, `Weighted F1`, `Precision класса 1`, `Recall класса 1`. Для класса 1 используется `precision_score(..., labels=[1], average="macro", zero_division=0)` и аналогичный `recall_score` — при одном указанном label «macro» равно метрике именно этого класса.
- `weight_schemes`: `"Без весов": None`; `"sqrt(balanced) — основная": class_weights.detach().cpu()`; `"balanced": torch.tensor(balanced_weights, dtype=torch.float32)`.
- Для схемы `sqrt` берётся уже обученная `cls_model` (без переобучения). Для двух других создаётся новая `DiabetesMLP` после `set_seed()`, веса переносятся на `device` (`None` остаётся `None` → `CrossEntropyLoss(weight=None)`), и вызывается `train_classifier(..., epochs=40, patience=8)`.

**Итоговая таблица (тест):**

| Схема весов | Accuracy | Macro F1 | Weighted F1 | Precision кл. 1 | Recall кл. 1 |
|---|---|---|---|---|---|
| Без весов | 0.8488 | 0.4005 | 0.8119 | 0.0000 | 0.0000 |
| sqrt(balanced) — основная | 0.8185 | **0.4512** | **0.8180** | 0.0000 | 0.0000 |
| balanced | 0.6019 | 0.4120 | 0.6868 | 0.0234 | 0.2719 |

Обучение без весов: ранняя остановка на эпохе 30 (лучший val loss 0.3944); обучение с balanced: остановка на эпохе 12 (лучший val loss 0.9498). **Вывод:** полные balanced-веса заставляют предсказывать класс 1 (recall 0.2719), но precision 0.0234 (≈ из 100 предсказаний «преддиабет» верны 2), accuracy падает до 0.60, weighted-F1 до 0.69. Смягчённые sqrt-веса дают лучший баланс: accuracy 0.82, weighted-F1 0.82, macro-F1 0.45. Класс 1 не предсказывается при sqrt-весах — это свойство данных (преддиабет плохо отделим по признакам BRFSS), а не ошибка реализации.

### Ячейка 31. Выводы ноутбука 1

Кратко: данные обработаны, для каждого датасета свой `Dataset` и `DataLoader`; регрессия — MSE 0.4427, RMSE 0.6654, MAE 0.5264, R² 0.4000 против baseline 0.7394 / 0.8599 / 0.6926 / −0.0020; классификация — Accuracy 0.8185, Macro-F1 0.4512, Weighted-F1 0.8180 против baseline 0.8424 / 0.3048 / 0.7703; сравнение весов показывает компромисс между recall редкого класса и точностью/accuracy.

---

# Часть II. `02_word2vec.ipynb` — собственная реализация Word2Vec (CBoW и SkipGram) на PyTorch

## 1. Идея и математика

### 1.1. Корпус, предобработка, словарь

Корпус — `data/Petitions.csv` (59 889 обращений жильцов, 15 категорий, пропусков и полных дубликатов нет; медиана длины 7 слов, среднее 13.62, максимум 328). Для обучения берётся случайная подвыборка **25 000** документов (`sample(n=25000, random_state=42).reset_index(drop=True)`), в ней самая частая категория «Благоустройство» занимает 58.4 %. Каждый документ обрабатывается отдельно (без склейки документов).

Предобработка `preprocess_text`:
1. `text.lower().replace("ё", "е")`;
2. токенизация `TOKEN_RE = re.compile(r"[а-я]+")` — только кириллица; латиница, цифры, пунктуация и координаты отбрасываются (ё уже заменена на е);
3. отбрасываются токены длины < 2 и стоп-слова (список NLTK-стоп-слов в русской транслитерации + дополнительные слова из формулировок просьб: «просьба», «прошу», «пожалуйста», «убедительно» и др.);
4. лемматизация `pymorphy3`: `morph.parse(word)[0].normal_form` (первый, самый вероятный разбор) с кэшем `@functools.lru_cache(maxsize=None)` — функция `lemmatize(word: str) -> str`;
5. повторная проверка длины леммы и стоп-слов уже по лемме.

Результат: 25 000 непустых документов, 232 300 токенов, 11 355 уникальных лемм, средняя длина после обработки 9.3 токена.

Словарь: `MIN_COUNT = 3`; `vocab_words` — леммы с частотой ≥ 3 в порядке убывания частоты (`token_counter.most_common()`); `word2idx = {word: i + 1}`; `id2word = ["<PAD>"] + vocab_words`; `VOCAB_SIZE = len(vocab_words) = 5254`. Индекс 0 зарезервирован под `<PAD>`. `encoded_docs` — документы, в которых OOV-слова (частота < 3) отброшены и заменены на индексы; в словаре 224 755 токенов (96.8 % от всех 232 300). Топ-15: мусор (3861), парадный (3592), дом (3496), этаж (3319), убрать (2286), подъезд (2048), надпись (1992), уборка (1952), дверь (1852), газон (1537), снег (1536), фасад (1500), стена (1441), площадка (1327), состояние (1274).

### 1.2. CBoW и SkipGram

- **CBoW (Continuous Bag of Words).** Для каждого вхождения слова (центрального) берётся окно радиуса `WINDOW_SIZE = 2`: до 2 слов слева и до 2 справа. Контекст дополняется `<PAD>` до фиксированной длины `2·W = 4`: недостающие слева добавляются слева, недостающие справа — справа. Модель усредняет входные векторы непустых контекстных слов и по этому вектору предсказывает центральное слово:
  `h = (1/|C|) Σ_{c∈C} e_c`, где `C` — позиции контекста с индексом ≠ 0; `|C|` — число реальных контекстных слов (от 1 до 4).
- **SkipGram.** Для каждого центрального слова модель предсказывает **каждое** слово из его контекста по отдельности. Обучающий пример — пара `(центральное слово, контекстное слово)`; на одно вхождение приходится до 4 пар (в среднем 3.375).

Обе модели имеют **две матрицы эмбеддингов** `E_in, E_out ∈ R^{(V+1)×D}`, `D = EMBEDDING_DIM = 100`, `V = 5254` (строки 0…V, строка 0 — `<PAD>`):
- `in_embeddings` — входные векторы: для CBoW это векторы контекстных слов (`e_c`), для SkipGram — вектор центрального слова (`v = E_in[center]`);
- `out_embeddings` — «выходные» векторы, с которыми считается скалярное произведение: для CBoW `u = E_out[target]`, для SkipGram `u = E_out[context]`.
Две матрицы нужны, потому что слово выступает в двух ролях (вход и предсказываемый выход); это аналог `syn0`/`syn1neg` оригинального word2vec. После обучения как вектор слова берутся строки `in_embeddings[1:]` (без `<PAD>`).

### 1.3. Negative sampling и функция потерь

Полный softmax по 5 254 словам дорог, поэтому используется negative sampling. Для каждого положительного примера с контекстным представлением `v` (усреднённый контекст в CBoW, вектор центра в SkipGram) и положительным выходным вектором `u_pos`:
- положительный скор `s_pos = u_pos^T v`;
- `K = NEGATIVE_SAMPLES = 5` отрицательных слов `u_neg_k`, выбранных случайно, скор `s_neg_k = u_neg_k^T v`.

Функция потерь (как в ячейке 10 и в `_negative_sampling_loss`):
`L = −log σ(s_pos) − Σ_{k=1..K} log σ(−s_neg_k)`,
где `σ(x) = 1/(1+e^{−x})`. В коде по батчу: `−F.logsigmoid(pos_score).mean() − F.logsigmoid(−neg_score).sum(dim=1).mean()` — сначала сумма по `K` отрицательным для каждого примера, затем среднее по батчу `B`. Логика: максимизируем вероятность «положительное слово — в контексте» (`σ(s_pos) → 1`) и минимизируем вероятность для случайных слов (`σ(−s_neg) → 1`, т.е. `s_neg → −∞`). `F.logsigmoid(x) = log σ(x)` считается устойчиво (через softplus), без переполнения. Заметьте: положительный член один, отрицательных `K`, поэтому при нулевых скорах потеря равна `(1+K)·ln 2 = 6·ln 2 ≈ 4.16`; стартовые значения ~2.5–2.9 отражают начальное обучение и то, что часть отрицательных слов уже получает отрицательные скоры.

Распределение отрицательных слов: `p_w ∝ count(w)^{0.75}` для слов словаря (индексы 1…V), `p_0 = 0` для `<PAD>`; `p_w = count_w^0.75 / Σ_j count_j^0.75`. Степень 0.75 сглаживает распределение: частые слова сэмплируются реже своей долей, редкие — чаще (стандартный приём word2vec). `<PAD>` исключён, потому что это не слово и его вектор нулевой.

Инициализация: равномерно `U(−0.5/D, 0.5/D) = U(−0.005, 0.005)` для строк 1…V обеих матриц, строка 0 обнулена; у `in_embeddings` дополнительно `padding_idx=0`. Оптимизатор — Adam(`lr=0.005`), без weight decay и без early stopping, фиксированное число эпох (CBoW 40, SkipGram 15).

### 1.4. Векторы документов, PCA и файлы для Projector

- **Документ** представляется как mean pooling входных векторов слов: `d = normalize((1/|doc|) Σ_{w∈doc} E_in[w])`, где `normalize` — деление на L2-норму. В словаре документа только слова из словаря (OOV уже отброшены). Получаются матрицы `(25000, 100)`, L2-нормированные, поэтому косинусная близость = скалярное произведение.
- **Поиск соседей слов:** косинусная близость через нормированные строки матрицы `(5254, 100)`; сама строка запроса исключается.
- **PCA:** линейное ортогональное преобразование, сохраняющее максимальную дисперсию. sklearn `PCA` центрирует данные (вычитает среднее по столбцам), но не стандартизует; находит ортонормированные направления максимальной дисперсии (собственные векторы ковариационной матрицы `X_c^T X_c/(n−1)`); `fit_transform` проецирует `(N, 100) → (N, k)`. `explained_variance_ratio_[i]` — доля общей дисперсии, приходящаяся на i-ю компоненту; сумма по k компонентам — доля сохранённой дисперсии. Обучается отдельно для слов CBoW, слов SkipGram, документов CBoW, документов SkipGram; для слов — отдельные объекты PCA на 50 и на 3 компоненты.
- **TSV:** векторы для Projector — только числа, табуляция, без заголовка (`np.savetxt`), строки в порядке слов; метаданные — TSV с заголовком, первая колонка — слово/идентификатор, число строк совпадает с числом строк векторов. `*_with_words.tsv` — человекочитаемый вариант с заголовком `word PC1 PC2 PC3`.
- **TensorFlow Embedding Projector** (https://projector.tensorflow.org/): веб-инструмент визуализации эмбеддингов; загружаются два файла — Vectors (числовая матрица) и Metadata (подписи строк); Projector строит 3D-проекцию (PCA/t-SNE/UMAP), ищет ближайших соседей, раскрашивает по колонкам метаданных. В ноутбуке загружались `words_skipgram_pca3.tsv`/`words_cbow_pca3.tsv` + `words_metadata.tsv` и `docs_*_pca3.tsv` + `docs_metadata.tsv`; скриншоты — в `lab1/figures/projector_*.jpeg`.

## 2. Подробный разбор кода по ячейкам

### Ячейки 0–2. Импорты и окружение

Импортируются `functools`, `random`, `re`, `time`, `warnings`, `Counter`, `Path`, `matplotlib`, `numpy`, `pandas`, `pymorphy3`, `torch`, `nn`, `F`, `DataLoader`, `Dataset`, `PCA`. `set_seed(seed=RANDOM_STATE)` устроен так же, как в части 1. `device` — CUDA при наличии (в выводе RTX 3060), `ROOT`/`DATA_DIR` — см. раздел 0.

### Ячейка 4. Анализ `Petitions.csv`

- `petitions.shape = (59889, 3)`: `id`, `public_petition_text`, `reason_category`. Пропуски 0 по всем столбцам, полных дубликатов 0.
- 15 категорий; лидеры: «Благоустройство» 34 769, «Содержание МКД» 14 461, затем 2 170 и менее — сильный дисбаланс.
- `text_len_words = petitions["public_petition_text"].str.split().str.len()`: count 59 889, mean 13.62, std 20.19, min 1, 25 % 4, 50 % 7, 75 % 15, max 328.
- Графики: гистограмма длин с `clip(upper=100)` и горизонтальная столбчатая диаграмма категорий.
- Вывод: тексты короткие (медиана ~7 слов), дубликаты не удаляем (реальные повторные обращения), берём подвыборку 25 000.

### Ячейка 6. Подвыборка

`N_DOCS = 25000`; `docs_df = petitions.sample(n=N_DOCS, random_state=RANDOM_STATE).reset_index(drop=True)` — случайные 25 000 строк, индекс сброшен в 0…24 999 (дальше на него опираются `encoded_docs`, `docs_metadata` и `show_similar_docs`). Доля самой частой категории — 58.4 %.

### Ячейка 8. Предобработка

- `TOKEN_RE = re.compile(r"[а-я]+")`; `STOPWORDS_RU` — строка русских стоп-слов NLTK, разбитая `.split()` в `set`; `EXTRA_STOPWORDS` — 30 дополнительных лемм/слов формулировок просьб (просьба, прошу, просим, пожалуйста, убедительно, большой, который, данный и т.д.); `STOPWORDS = STOPWORDS_RU | EXTRA_STOPWORDS`.
- `morph = pymorphy3.MorphAnalyzer()` — анализатор создаётся один раз (дорогой по времени).
- `lemmatize(word: str) -> str` — `@functools.lru_cache(maxsize=None)` (кэш без ограничения размера; повторные слова не разбираются заново), возвращает `morph.parse(word)[0].normal_form`.
- `preprocess_text(text: str) -> list` — аргумент `text` приводится к нижнему регистру, `ё → е`; для каждого совпадения `TOKEN_RE.findall(text)`: пропуск при `len(word) < 2` или слове в `STOPWORDS` (до лемматизации); `lemma = lemmatize(word)`; пропуск при `len(lemma) < 2` или лемме в `STOPWORDS`; иначе `tokens.append(lemma)`. Возвращает список строк-лемм.
- `tokenized_docs = [preprocess_text(str(text)) for text in docs_df["public_petition_text"]]` — время 3.8 с. `all_tokens` — плоский список всех токенов; `token_counter = Counter(all_tokens)`. Вывод: 25 000 документов, все непустые; 232 300 токенов; 11 355 уникальных лемм; средняя длина 9.3 токена. Таблица примеров показывает, как «Просьба» и пунктуация исчезают, а слова лемматизируются («препятствующие» → «препятствовать», «разбросан» → «разбросать»).

### Ячейки 9, 11. Словарь и обучающие пары

- `MIN_COUNT = 3`; `vocab_words = [word for word, count in token_counter.most_common() if count >= MIN_COUNT]` — частотный порядок; `word2idx = {word: i + 1 ...}`; `id2word = ["<PAD>"] + vocab_words`; `VOCAB_SIZE = 5254`; `encoded_docs = [[word2idx[w] for w in doc if w in word2idx] for doc in tokenized_docs]`; `in_vocab_tokens = 224755` (96.8 %).
- Константы: `WINDOW_SIZE = 2`, `NEGATIVE_SAMPLES = 5`, `EMBEDDING_DIM = 100`, `BATCH_SIZE_W2V = 2048`.
- **CBoW-пары** (списки `cbow_contexts`, `cbow_targets`): для каждого `doc` из `encoded_docs` с `len(doc) >= 2`, для каждой позиции `i, target`: `left = doc[max(0, i - W):i]`, `right = doc[i + 1 : i + W + 1]`, `context = [0]*(W - len(left)) + left + right + [0]*(W - len(right))` — ровно 4 позиции; `target` — центральное слово. Документы из одного токена пропускаются (их 9 307 токенов не дают пар: 232 300 − 222 993 = 9 307). Итог: `cbow_contexts (222993, 4) int64`, `cbow_targets (222993,) int64`. Пример: `['<PAD>', '<PAD>', 'убирать', 'месяц'] → лестница`.
- **SkipGram-пары** (`sg_centers`, `sg_contexts`): для каждого `doc` длины `n >= 2`, для каждого `i, center`, для `j` в `range(max(0, i - W), min(n, i + W + 1))`, если `j != i`: добавить `(center, doc[j])`. Позиция центра не включается в контекст. Итог: `(752616,)` и `(752616,)` `int64`. Пример: `мусор → различный`. В среднем 3.375 контекстных слова на токен (края окна короче).

### Ячейка 12. `Dataset` и `DataLoader` для Word2Vec

- `CBoWDataset(contexts, targets)`: `self.contexts = torch.from_numpy(contexts)` `(222993, 4) int64`, `self.targets = torch.from_numpy(targets)` `(222993,) int64`; `__len__` → `len(self.targets)`; `__getitem__(idx)` → `(context (4,), target ())`. `torch.from_numpy` не копирует память (массивы дальше не изменяются).
- `SkipGramDataset(centers, contexts)`: `self.centers`, `self.contexts` — тензоры `(752616,) int64`; `__len__` → `len(self.centers)`; `__getitem__(idx)` → `(center (), context ())`.
- `cbow_loader = DataLoader(CBoWDataset(...), batch_size=2048, shuffle=True)`; `sg_loader = DataLoader(SkipGramDataset(...), batch_size=2048, shuffle=True)`. Остальные аргументы по умолчанию (`num_workers=0`, `pin_memory=False`, `drop_last=False`). 222 993 / 2048 → 109 батчей (последний 1809); 752 616 / 2048 → 368 батчей (последний 1000). Пример батча: `(2048, 4) int64`, `(2048,) int64`. `shuffle=True` нужен для стохастичности SGD; батч 2048 выбран для загрузки GPU.

### Ячейка 13. Распределение для negative sampling

- `counts = np.zeros(VOCAB_SIZE + 1, dtype=np.float64)`; цикл `for word, idx in word2idx.items(): counts[idx] = token_counter[word]` — частоты в порядке индексов (0 → 0, 1…V → частоты слов).
- `neg_probs_np = np.zeros(VOCAB_SIZE + 1, dtype=np.float32)`; `neg_probs_np[1:] = counts[1:] ** 0.75`; `neg_probs_np /= neg_probs_np.sum()`; `neg_probs = torch.from_numpy(neg_probs_np).to(device)`. Сумма 1.0, `P(<PAD>) = 0.0`.
- `torch.multinomial(neg_probs, 10, replacement=True)` — демонстрация: 10 сэмплов с возвращением. Аргументы: тензор вероятностей, число сэмплов, `replacement=True` (выборка с возвращением, дубликаты допустимы).

### Ячейка 15. Классы `Word2VecEmbeddings`, `CBoW`, `SkipGram`

```python
class Word2VecEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.in_embeddings = nn.Embedding(vocab_size + 1, embedding_dim, padding_idx=0)
        self.out_embeddings = nn.Embedding(vocab_size + 1, embedding_dim)
        bound = 0.5 / embedding_dim
        with torch.no_grad():
            nn.init.uniform_(self.in_embeddings.weight[1:], -bound, bound)
            self.in_embeddings.weight[0].zero_()
            nn.init.uniform_(self.out_embeddings.weight[1:], -bound, bound)
            self.out_embeddings.weight[0].zero_()
```

- `vocab_size` — число настоящих слов без `<PAD>` (5254); `embedding_dim` — размерность `D` (100). Матрицы создаются на `vocab_size + 1 = 5255` строк, чтобы индексы `word2idx` (1…V) и `<PAD>=0` были валидны без сдвигов.
- `nn.Embedding(num_embeddings, embedding_dim)` — таблица поиска: вход `int64`-индексы формы `(...,)`, выход — `float32`-векторы `(..., D)`. `padding_idx=0` говорит слою, что строка 0 — служебная: её вектор остаётся нулевым и не получает градиент при обучении (для `out_embeddings` `padding_idx` не задан, но строка 0 всё равно обнулена вручную и никогда не приходит как индекс, т.к. negatives исключают 0, а targets/centers/contexts — настоящие слова).
- Инициализация: `bound = 0.5 / D`; `with torch.no_grad():` — инициализация не должна попадать в граф; `nn.init.uniform_(тензор, a, b)` заполняет `U(a, b)`; `weight[1:]` — все строки, кроме `<PAD>`; `weight[0].zero_()` — явный ноль для `<PAD>`. `nn.init.uniform_` возвращает заполненный тензор, но здесь результат не используется — заполнение идёт на месте.

```python
@staticmethod
def _negative_sampling_loss(pos_score: torch.Tensor, neg_score: torch.Tensor) -> torch.Tensor:
    # pos_score: (B,), neg_score: (B, K)
    return -F.logsigmoid(pos_score).mean() - F.logsigmoid(-neg_score).sum(dim=1).mean()
```
- Аргументы: `pos_score` формы `(B,)` — скалярные произведения «контекстное представление · положительный выходной вектор»; `neg_score` формы `(B, K)` — то же для `K` отрицательных слов. Возвращает скаляр (0-мерный тензор) — среднюю потерю батча. `.mean()` по `pos_score` — среднее по объектам; `(-neg_score).sum(dim=1)` — сумма по отрицательным для каждого объекта, внешний `.mean()` — среднее по объектам.

```python
class CBoW(Word2VecEmbeddings):
    def forward(self, context_ids, target_ids, negative_ids):
        ctx = self.in_embeddings(context_ids)                            # (B, 2W, D)
        mask = (context_ids != 0).unsqueeze(-1).float()                  # (B, 2W, 1)
        h = (ctx * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)     # (B, D)
        pos_score = (self.out_embeddings(target_ids) * h).sum(dim=1)     # (B,)
        neg_score = torch.bmm(self.out_embeddings(negative_ids), h.unsqueeze(2)).squeeze(2)  # (B, K)
        return self._negative_sampling_loss(pos_score, neg_score)
```

- `context_ids (B, 4) int64`, `target_ids (B,) int64`, `negative_ids (B, 5) int64` → возвращает скаляр потери.
- `ctx` — эмбеддинги всех 4 позиций контекста `(B, 4, 100)`. `mask` — 1 для реальных слов и 0 для `<PAD>`, форма `(B, 4, 1)`; `.float()` приводит bool к float для умножения. `(ctx * mask).sum(dim=1)` суммирует векторы только реальных слов; деление на `mask.sum(dim=1)` (число реальных контекстных слов в каждом примере) даёт **истинное среднее по непустым словам**, а не по 4 слотам — иначе на краях документа вектор был бы занижен из-за нулей `<PAD>`. `.clamp(min=1.0)` защищает от деления на ноль (на практике при документах длины ≥ 2 контекст всегда непуст).
- `pos_score`: `out_embeddings(target_ids)` `(B, 100)` поэлементно умножается на `h` `(B, 100)`, сумма по `dim=1` → `(B,)`.
- `neg_score`: `out_embeddings(negative_ids)` `(B, 5, 100)`; `torch.bmm(A, B)` — батчевое матричное умножение `(B, 5, 100) × (B, 100, 1) → (B, 5, 1)`, `.squeeze(2)` → `(B, 5)`. Для каждой строки батча считаются скалярные произведения всех 5 отрицательных векторов с тем же `h`.

```python
class SkipGram(Word2VecEmbeddings):
    def forward(self, center_ids, context_ids, negative_ids):
        v = self.in_embeddings(center_ids)                               # (B, D)
        u_pos = self.out_embeddings(context_ids)                         # (B, D)
        pos_score = (v * u_pos).sum(dim=1)                               # (B,)
        neg_score = torch.bmm(self.out_embeddings(negative_ids), v.unsqueeze(2)).squeeze(2)  # (B, K)
        return self._negative_sampling_loss(pos_score, neg_score)
```

- `center_ids (B,)`, `context_ids (B,)`, `negative_ids (B, 5)` → скаляр потери. `v` — входной вектор центрального слова `(B, 100)`; `u_pos` — выходной вектор контекстного слова `(B, 100)`; `pos_score = Σ_d v_d · u_pos_d` → `(B,)`; отрицательные скоры — `bmm(out_embeddings(negative_ids) (B,5,100), v.unsqueeze(2) (B,100,1))` → `(B, 5)`.

### Ячейка 16. `train_word2vec`

```python
train_word2vec(model, loader, mode, neg_probs_tensor, epochs, lr=0.005, neg_k=NEGATIVE_SAMPLES)
```

| Аргумент | Смысл |
|---|---|
| `model` | экземпляр `CBoW` или `SkipGram` (уже `.to(device)`) |
| `loader` | `cbow_loader` или `sg_loader` |
| `mode` | строка `"cbow"` или `"skipgram"` — определяет, как интерпретировать `batch[0]`, `batch[1]`; иначе `ValueError` |
| `neg_probs_tensor` | тензор вероятностей распределения negative sampling на `device` (`neg_probs`) |
| `epochs` | число эпох (обязательный аргумент, по умолчанию нет) |
| `lr` | шаг Adam, по умолчанию `0.005` |
| `neg_k` | число отрицательных на пример, по умолчанию `NEGATIVE_SAMPLES = 5` |

Логика:
- `optimizer = torch.optim.Adam(model.parameters(), lr=lr)` (weight decay нет), `history = []`.
- Для каждой эпохи: `model.train()`; `total_loss = 0.0`, `n_batches = 0`, `t0 = time.time()`.
- Для каждого батча: в режиме `"cbow"` — `contexts = batch[0].to(device, non_blocking=True)`, `targets = batch[1].to(device, non_blocking=True)`, `negatives = torch.multinomial(neg_probs_tensor, targets.size(0) * neg_k, replacement=True).view(-1, neg_k)` (для каждого примера батча `neg_k` отрицательных слов, форма `(B, neg_k)`), `optimizer.zero_grad()`, `loss = model(contexts, targets, negatives)`. В режиме `"skipgram"` аналогично `centers`, `contexts`, число сэмплов `centers.size(0) * neg_k`, `loss = model(centers, contexts, negatives)`. Отрицательные примеры сэмплируются заново на каждом батче каждой эпохи прямо на `device`.
- `loss.backward()`, `optimizer.step()`, `total_loss += loss.item()`, `n_batches += 1`. После эпохи `avg_loss = total_loss / n_batches` (среднее батчевых средних; последний неполный батч весит столько же, сколь полный — небольшое отличие от точного среднего по примерам), `history.append(avg_loss)`, печать эпохи и времени.
- Возвращает `history` — список средних потерь по эпохам (значения сохраняются для графика).

### Ячейки 18, 20, 21. Обучение и график потерь

- CBoW: `set_seed()`, `cbow_model = CBoW(VOCAB_SIZE, EMBEDDING_DIM).to(device)`, `cbow_history = train_word2vec(cbow_model, cbow_loader, "cbow", neg_probs, epochs=40, lr=0.005)`. Loss: эпоха 1 — **2.9137**, эпоха 10 — 0.9566, эпоха 20 — 0.6721, эпоха 30 — 0.5663, эпоха 40 — **0.5136**; время **117.3 с** (~2.4–3.3 с/эпоха).
- SkipGram: `set_seed()`, `sg_model = SkipGram(VOCAB_SIZE, EMBEDDING_DIM).to(device)`, `sg_history = train_word2vec(sg_model, sg_loader, "skipgram", neg_probs, epochs=15, lr=0.005)`. Loss: эпоха 1 — **2.4724**, эпоха 5 — 1.6277, эпоха 10 — 1.4774, эпоха 15 — **1.4293**; время **153.4 с** (~10.1–10.3 с/эпоха). Эпох меньше, потому что пар в ~3.4 раза больше (368 батчей против 109).
- Ячейка 21: график `cbow_history` (маркеры `o`) и `sg_history` (маркеры `s`) от номера эпохи; потери двух моделей не сравниваются напрямую как метрика качества.

### Ячейка 23. Извлечение эмбеддингов и соседи слов

- `cbow_vectors = cbow_model.in_embeddings.weight[1:].detach().cpu().numpy()`, аналогично `sg_vectors`. `weight` — тензор `(5255, 100)` с `requires_grad=True`; срез `[1:]` отбрасывает `<PAD>`, форма `(5254, 100)`; `.detach()` отрывает от графа (иначе `.numpy()` на тензоре с `requires_grad` вызовет ошибку), `.cpu()` переносит на CPU, `.numpy()` даёт `np.ndarray`. Выходные матрицы `out_embeddings.weight` имеют форму `(5255, 100)` — печатается для контроля.
- `row_normalize(matrix) -> np.ndarray`: `norms = np.linalg.norm(matrix, axis=1, keepdims=True)` — L2-нормы строк `(N, 1)`; `return matrix / np.maximum(norms, 1e-12)` — деление с защитой от нулевой нормы. Возвращает матрицу той же формы с единичными (или нулевыми) строками.
- `nearest_neighbors(query: str, vectors: np.ndarray, topn: int = 6)`:
  - `query_lemma = lemmatize(query.lower())` (замена `ё→е` здесь не делается, в отличие от `preprocess_text`; стоп-слова не проверяются — важно только, чтобы лемма была в словаре);
  - если `query_lemma not in word2idx` → возвращается строка `"— нет в словаре —"`;
  - `q_idx = word2idx[query_lemma] - 1` — сдвиг на 1, потому что в `vectors` нет строки `<PAD>` (строка 0 соответствует слову `vocab_words[0]` = «мусор»);
  - `normed = row_normalize(vectors)` (пересчитывается при каждом вызове), `sims = normed @ normed[q_idx]` — косинусные близости ко всем словам, `sims[q_idx] = -np.inf` — исключение самого слова, `top_idx = np.argsort(-sims)[:topn]` — `topn` наибольших;
  - возвращает строку `"слово (0.61), ..."` (индексы `top_idx` соответствуют `vocab_words[i]`, т.к. `vectors[i]` — вектор `vocab_words[i]`).
- Запросы: `["мусор", "уборка", "снег", "подъезд", "дверь", "фасад", "вода", "лифт", "ремонт", "кровля", "газон", "освещение"]`. Таблица с результатами (в сохранённом выводе часть ячеек обрезана шириной столбца, ниже — видимые значения; многоточие означает обрезку вывода):

| Запрос | CBoW (видны) | SkipGram (видны) |
|---|---|---|
| мусор | торжковский (0.55), прошлогодний (0.51), фикал… | бытовой (0.57), крупногабаритный (0.55), высып… |
| уборка | нираз (0.61), подметание (0.57), неубирать… | влажный (0.62), график (0.61), графика (0.59) |
| снег | снеговой (0.56), снежный (0.56), автохлам… | сугроб (0.61), наледь (0.60), снеговой (0.57) |
| подъезд | парадный (0.70), подьезда (0.44), лк (0.43) | парадный (0.57), парадное (0.48), греческий… |
| дверь | окно (0.47), кабельканал (0.46), жевательный… | входной (0.68), тамбурный (0.58), закрываться… |
| фасад | фасадный (0.51), жалюзи (0.50), фрагментарный… | можайский (0.58), здание (0.53), лицевой (0.51) |
| вода | сливной (0.47), трое (0.45), разводка (0.45) | горячий (0.70), холодный (0.59), дождевой (0.5…) |
| лифт | нецензурный (0.43), кресло (0.42), мужчина… | пассажирский (0.70), грузовой (0.63), кабина… |
| ремонт | ремонтный (0.48), прочистка (0.47), покраска… | капитальный (0.58), косметический (0.57), теку… |
| кровля | крыша (0.54), подведение (0.41), серьёзный… | крыша (0.60), водосточный (0.52), окрытие (0.4…) |
| газон | выкорчевать (0.48), бум (0.47), куст (0.45) | сметать (0.49), поребрик (0.49), повалить (0.4…) |
| освещение | направо (0.61), тсдда (0.56), свет (0.55) | лампочка (0.56), фонарь (0.55), освящение (0.5…) |

В выводах ноутбука (ячейка 36) перечислены полные осмысленные ряды SkipGram: «снег» → сугроб, наледь, снеговой; «дверь» → входной, тамбурный; «вода» → горячий, холодный, дождевой; «лифт» → пассажирский, грузовой, кабина; «ремонт» → капитальный, косметический, текущий; «освещение» → лампочка, фонарь; «кровля» → крыша, водосточный. У CBoW тоже есть удачные соседи («подъезд» → парадный, «снег» → снежный/снеговой, «ремонт» → ремонтный, прочистка, покраска, «кровля» → крыша, «уборка» → подметание, «освещение» → свет), но в среднем больше шума («мусор» → торжковский, прошлогодний; «лифт» → нецензурный, кресло; «освещение» → направо, тсдда). В Projector-скриншотах для «мусор» у SkipGram подсвечиваются 12 ближайших слов: мусорный, мусоропровод, замусорить, мусоросборник, мусоровоз и т.п. (описание из markdown-ячейки 35).

### Ячейка 25. Векторы документов и похожие обращения

- `document_embeddings(encoded_docs, vectors: np.ndarray) -> np.ndarray`:
  - `doc_matrix = np.zeros((len(encoded_docs), vectors.shape[1]), dtype=np.float32)` — `(25000, 100)`;
  - для каждого `i, doc`: если `doc` непуст, `doc_matrix[i] = vectors[np.asarray(doc) - 1].mean(axis=0)` — среднее входных векторов слов документа (сдвиг `-1` из-за отсутствия `<PAD>` в `vectors`); для пустого документа строка остаётся нулевой;
  - `return row_normalize(doc_matrix).astype(np.float32)` — L2-нормировка каждой строки; нулевые векторы остаются нулевыми благодаря `maximum(norms, 1e-12)`.
  - Вызовы: `cbow_doc_vectors = document_embeddings(encoded_docs, cbow_vectors)`, `sg_doc_vectors = document_embeddings(encoded_docs, sg_vectors)` → обе `(25000, 100)`.
- `show_similar_docs(query_idx: int, doc_vectors: np.ndarray, topn: int = 3)`:
  - `sims = doc_vectors @ doc_vectors[query_idx]` — косинусные близости (векторы уже нормированы); `sims[query_idx] = -np.inf`; `top = np.argsort(-sims)[:topn]`;
  - печатает запрос (текст с нормализованными пробелами, первые 170 символов), его категорию, затем для каждого соседа: `sims[i]` с 3 знаками, `reason_category`, первые 150 символов текста. Возвращает `None` (вывод в stdout).
- `query_idx = next(i for i, t in enumerate(docs_df["public_petition_text"].astype(str)) if "мусор" in t.lower() and len(t) > 40)` — первый (по порядку подвыборки) документ, содержащий «мусор» и длиннее 40 символов.
- **Фактический вывод:** запрос «На газоне разбросан различный мусор. Просьба вывезти на утилизацию. Координаты 60.064334, 30.314389», категория «Благоустройство».
  - CBoW, top-3: **0.937** — «На газоне разбросан различный мусор. В том числе бывшие покрышки…» (Благоустройство); **0.866** — «Мусор и покрышки в кустах. Просьба вывезти на утилизацию…»; **0.853** — «На газоне рядом с дорогой кучи порубочных остатков и несколько бывших покрышек…».
  - SkipGram, top-3: **0.945** — та же первая пара; **0.894** — «Мусор и покрышки в кустах…»; **0.876** — «На газоне рядом с дорогой кучи порубочных остатков…».
  - Все найденные документы — категории «Благоустройство», тексты тематически и лексически близки (мусор, газон, покрышки, вывезти, утилизация).

### Ячейка 27. PCA

- `PCA_REDUCED_DIM = 50`, `PCA_VIS_DIM = 3`.
- `PCA(n_components=50, random_state=42)` — аргументы: число компонент и фиксация случайности (для solver'ов с рандомизацией; при полном SVD результат детерминирован). `fit_transform(cbow_vectors)` `(5254, 100) → (5254, 50)`, `.astype(np.float32)`. Аналогично `pca_sg50` → `sg_pca50 (5254, 50)`.
- `pca_cbow3 = PCA(n_components=3, random_state=42)` → `cbow_pca3 (5254, 3)`; `pca_sg3` → `sg_pca3 (5254, 3)`. Объекты для 50 и 3 компонент создаются заново (PCA на 3 компоненты — не «срез» уже обученного 50-компонентного объекта в коде, хотя математически при полном SVD первые 3 компоненты совпадают).
- `pca_cbow50.explained_variance_ratio_.sum() * 100` — суммарная доля объяснённой дисперсии, %:
  - CBoW: 100→50 — **69.34 %**, 100→3 — **8.28 %**;
  - SkipGram: 100→50 — **67.13 %**, 100→3 — **8.65 %**.
- Документы: `pca_docs_cbow = PCA(n_components=3, random_state=42)`, `fit_transform(cbow_doc_vectors)` `(25000, 100) → (25000, 3)`; аналогично `sg_docs_pca3`. Объяснено: CBoW **21.31 %**, SkipGram **24.84 %** (документы лежат в более «низкоразмерном» конусе из-за усреднения и общей тематики, поэтому первые 3 компоненты объясняют больше).
- Формы: `(5254, 50)`, `(5254, 3)`, `(25000, 3)` — совпадает с выводом. Важно: 3D-проекция слов сохраняет лишь ~8 % дисперсии, поэтому карта — очень грубое приближение; PCA — линейный метод, локальные соседства он не оптимизирует.

### Ячейка 29. Сохранение TSV

- `EMB_DIR = ROOT / "lab1" / "embeddings"`; `EMB_DIR.mkdir(parents=True, exist_ok=True)` — создаёт каталог (и родителей) при отсутствии, не падает, если уже есть.
- `save_tsv(path: Path, array: np.ndarray, fmt: str = "%.6f") -> None`: `np.savetxt(path, array, delimiter="\t", fmt=fmt)` — числа через табуляцию, 6 знаков после точки, **без заголовка** и без индексов; возвращает `None`.
- `save_labeled_tsv(path: Path, words, coords: np.ndarray, prefix: str = "PC") -> None`: `df = pd.DataFrame(coords, columns=[f"{prefix}{i + 1}" for i in range(coords.shape[1])])` — столбцы `PC1, PC2, PC3`; `df.insert(0, "word", list(words))` — слово первой колонкой; `df.to_csv(path, sep="\t", index=False, float_format="%.6f")` — TSV с заголовком, без индекса. Возвращает `None`.
- Записанные файлы и их фактические параметры:
  - `words_cbow_full.tsv`, `words_skipgram_full.tsv` — `5254` строк × `100` столбцов, без заголовка;
  - `words_cbow_pca50.tsv`, `words_skipgram_pca50.tsv` — `5254 × 50`, без заголовка;
  - `words_cbow_pca3.tsv`, `words_skipgram_pca3.tsv` — `5254 × 3`, без заголовка;
  - `words_cbow_pca3_with_words.tsv`, `words_skipgram_pca3_with_words.tsv` — `5254` строки данных + строка заголовка `word PC1 PC2 PC3` (всего 5255 строк);
  - `words_metadata.tsv` — вручную через `open(..., "w", encoding="utf-8", newline="\n")`: заголовок `word\tfrequency`, затем для каждого `word` из `vocab_words` строка `word\t token_counter[word]`; всего 5255 строк (заголовок + 5254 слова), порядок строк совпадает с порядком строк векторов;
  - `docs_cbow_pca3.tsv`, `docs_skipgram_pca3.tsv` — `25000 × 3`, без заголовка;
  - `docs_metadata.tsv` — заголовок `id\treason_category\ttext_short` + 25 000 строк. `docs_meta = docs_df[["id", "reason_category"]].copy()`; `text_short` — текст, в котором `\s+` заменены на один пробел, табуляции заменены на пробел, обрезано до 120 символов. Запись через `itertuples(index=False)` в UTF-8 с `newline="\n"`. Порядок строк = порядок `docs_df` = порядок `encoded_docs` = порядок строк `docs_*_pca3.tsv`.
  - В выводе ячейки перечислены размеры файлов (например, `docs_cbow_pca3.tsv` 722.0 КБ, `words_cbow_full.tsv` 4876.9 КБ, `words_metadata.tsv` 107.7 КБ, `docs_metadata.tsv` 3807.8 КБ). Фактические файлы в `lab1/embeddings` соответствуют коду: 5254 строки у `words_*` и 25000 у `docs_*`, у `*_with_words` и `*_metadata` — 5255/25001 строк с заголовком.

### Ячейки 31–33. Локальные визуализации

- **Ячейка 31 (2D-карта выбранных слов).** `selected_words` — 18 слов предметной области (`мусор, уборка, снег, газон, двор, подъезд, дверь, этаж, лестница, лифт, фасад, стена, надпись, граффити, вода, ремонт, кровля, освещение`), фильтруются по наличию в `word2idx`; `selected_idx = [word2idx[w] - 1 ...]`. Для CBoW и SkipGram: серым — все 5254 слова по первым двум координатам `pca3` (`s=10, alpha=0.10`), красным — выбранные (`s=45`, чёрная обводка, `zorder=3`), подписи через `ax.annotate(..., xytext=(3, 3), textcoords="offset points")`. Сохраняется `figures/words_pca2d_cbow_skipgram.png` (`dpi=150, bbox_inches="tight"`), затем `plt.show()`.
- **Ячейка 32 (3D-облако частых слов).** `TOP_WORDS_3D = 400`; `top_idx = np.arange(min(400, VOCAB_SIZE))` — первые 400 слов словаря, т.е. самые частые (словарь отсортирован по частоте); `colors = np.log1p(частоты этих слов)` — логарифмированная частота для раскраски. Два 3D-подграфика (`projection="3d"`), точки топ-400 по `pca3[:, 0..2]` с `cmap="viridis"`, подписи первых 12 слов (`for i in range(12)`). Сохраняется `figures/words_pca3d_cbow_skipgram.png`.
- **Ячейка 33 (проекция документов).** `top_categories = docs_df["reason_category"].value_counts().head(5).index.tolist()` — 5 самых частых категорий; для каждой категории маска `(docs_df["reason_category"] == cat).to_numpy()`, точки `coords[mask, 0]` и `coords[mask, 1]` (PC1–PC2) с `s=5, alpha=0.35`, подпись — первые 32 символа названия, легенда. Сохраняется `figures/docs_pca2d_cbow_skipgram.png`.

### Ячейки 34–35. TensorFlow Embedding Projector

Markdown-инструкция (не код): открыть https://projector.tensorflow.org/ → **Load**; для слов: Vectors — `lab1/embeddings/words_cbow_pca3.tsv` (или `words_skipgram_pca3.tsv`, можно также full/pca50 — Projector сам построит проекцию), Metadata — `words_metadata.tsv`; для документов: Vectors — `docs_cbow_pca3.tsv` или `docs_skipgram_pca3.tsv`, Metadata — `docs_metadata.tsv`, раскраска по колонке `reason_category`. Альтернатива — локальный TensorBoard Projector; `*_with_words.tsv` удобны для Python/Excel. В ячейке 35 приведены скриншоты из Projector: `projector_skipgram_pca3.jpeg` (облако 5254 слов SkipGram в PCA-3), `projector_skipgram_word_musor.jpeg` и `projector_cbow_word_musor.jpeg` (поиск ближайших к «мусор»; подсвечиваются 12 слов).

### Ячейка 36. Выводы ноутбука 2

Ключевые цифры: 25 000 документов, 232 300 токенов, 11 355 лемм, словарь 5254 слова (96.8 % токенов), окно 2, CBoW 222 993 примера, SkipGram 752 616 пар, `batch_size=2048`, `K=5`, распределение `count^0.75`, Adam `lr=0.005`; CBoW 40 эпох: loss 2.9137 → 0.5136 (117.3 с); SkipGram 15 эпох: 2.4724 → 1.4293 (153.4 с); матрицы 5254×100 и выходные 5255×100; SkipGram даёт более осмысленных соседей, CBoW сильнее зашумляет векторы усреднением контекста; документы 25 000×100, для примера «мусор» соседи 0.94–0.95; PCA слов 100→50: 69.34 % (CBoW) и 67.13 % (SkipGram), 100→3: 8.28 % и 8.65 %, документов 100→3: 21.31 % и 24.84 %; сохранено 12 TSV, построены графики, файлы готовы для Projector.

---

# Возможные вопросы преподавателя и ответы

1. **Почему размеры слоёв именно `128 → 64 → 32`, а не, скажем, один слой на 64?**
   Это выбор автора кода: постепенное сжатие представления (12/16 → 128 → 64 → 32 → 1/3). Один скрытый слой тоже был бы возможен; три слоя дают большую выразительность при небольшом числе параметров (12 033 / 12 611), а убывающие размерности уменьшают число параметров и действуют как мягкая регуляризация. Сеть небольшая, т.к. признаков мало (12 и 16) и данных для R5 немного (5 320 объектов).

2. **Зачем в регрессии `targets.view(-1, 1)`?**
   Выход сети имеет форму `(B, 1)`. Если цель оставить `(B,)`, `MSELoss` из-за broadcasting посчитает матрицу `(B, B)` попарных разностей между всеми предсказаниями и всеми целями — потеря и градиенты будут неверными. `view(-1, 1)` делает цель `(B, 1)`, формы совпадают.

3. **Зачем `Dataset` и `DataLoader`, если данные уже в numpy?**
   `Dataset` инкапсулирует доступ по индексу (`__getitem__`) и длину (`__len__`), приводя numpy к тензорам нужных типов (`float32` для признаков/цели регрессии, `long` для меток классов). `DataLoader` автоматически делает батчи, перемешивает train (`shuffle=True`), объединяет примеры в тензоры, поддерживает `num_workers` и `pin_memory`. Без этого пришлось бы вручную писать цикл по батчам и следить за типами.

4. **Что делают `shuffle`, `batch_size`, `drop_last`, `num_workers`, `pin_memory`?**
   `shuffle=True` — новая случайная перестановка на каждой эпохе (только train, чтобы SGD не зависел от порядка; val/test — `False` для воспроизводимости и не нужен). `batch_size` — число объектов в батче (train R5 64, train K8 1024, val/test 512 и 4096). `drop_last` не указан → `False`, последний неполный батч используется. `num_workers=0` — данные готовятся в основном процессе. `pin_memory=torch.cuda.is_available()` — page-locked память для ускорения асинхронной копии на GPU (`non_blocking=True`).

5. **Почему `StandardScaler` обучается только на train?**
   `fit_transform` на train вычисляет средние и дисперсии, `transform` на val/test применяет именно их. Если обучить scaler на всех данных, статистики теста повлияют на признаки обучения — это утечка информации (data leakage), оценка на тесте станет оптимистичной.

6. **Почему сплит делается в два шага `test_size=0.30`, затем `test_size=0.5`?**
   Первый шаг отделяет 70 % train от 30 % temp, второй делит temp пополам → по 15 % на validation и test. Итог 3724/798/798 для R5 и 177576/38052/38052 для K8. `random_state=42` фиксирует разбиение.

7. **Зачем `stratify` для K8 и почему его нет для R5?**
   В K8 класс 1 составляет 1.83 %; без стратификации в val/test могло случайно оказаться непропорционально мало объектов класса 1. `stratify=y` сохраняет доли классов. Для регрессии стратификация по непрерывной цели не применяется (в коде её нет), да и распределение `quality` не сбалансировано, но это не классы.

8. **Что такое MSE и почему на выходе регрессии нет активации?**
   MSE — среднее квадратов ошибок `(1/N)Σ(y−ŷ)²`, штрафует большие ошибки квадратично. Цель — непрерывное число в диапазоне ~3–9, поэтому выход должен быть любым вещественным числом; сигмоида/softmax ограничили бы диапазон и исказили бы задачу. Линейный выход `nn.Linear(32, 1)` — стандартный выбор для регрессии.

9. **Что такое логиты и почему выход классификатора без Softmax?**
   Логиты — сырые выходы последнего линейного слоя `z ∈ R^3`, ещё не нормированные в вероятности. `nn.CrossEntropyLoss` ожидает именно логиты: она сама применяет `LogSoftmax` и `NLLLoss`, причём численно устойчиво через log-sum-exp. Если поставить `nn.Softmax` в сеть, то `CrossEntropyLoss` применит `log_softmax` к уже нормированным вероятностям — softmax дважды, градиенты становятся плохими, обучение деградирует.

10. **Как связаны softmax, log_softmax, NLLLoss и CrossEntropyLoss?**
    `softmax(z)_i = e^{z_i}/Σ_j e^{z_j}`; `log_softmax(z)_i = z_i − log Σ_j e^{z_j}`; `NLLLoss` по `log_softmax` для истинного класса `y` = `−log_softmax(z)_y`. `CrossEntropyLoss` = `LogSoftmax + NLLLoss` в одной операции, с устойчивым вычислением `log Σ e^{z_j}`. В коде сеть даёт `z`, `criterion(logits, yb)` делает всё остальное; `F.softmax` вызывается только в `predict_proba` для вероятностей.

11. **Почему при валидации класс берётся как `logits.argmax(dim=1)`, а при оценке — по вероятностям?**
    Softmax монотонен и не меняет порядок логитов, поэтому `argmax(logits) = argmax(softmax(logits))`. В цикле обучения достаточно `argmax` по логитам (быстрее и без softmax); в `predict_proba` softmax нужен для интерпретируемых вероятностей, а `argmax` по ним даёт тот же класс.

12. **Что делает `optimizer.zero_grad()` и почему в коде не написано `set_to_none=True`?**
    Обнуляет накопленные градиенты перед новым батчем. В PyTorch градиенты по умолчанию суммируются в `.grad` при каждом `backward()`, и без обнуления шаг делался бы по сумме градиентов всех прошедших батчей. В ноутбуке используется PyTorch 2.5.1, где у `zero_grad` значение по умолчанию `set_to_none=True`: градиенты заменяются на `None` (а не заполняются нулями) — это экономит память и время; поведение корректно.

13. **Что происходит в `loss.backward()` и `optimizer.step()`?**
    `backward()` запускает обратное распространение по вычислительному графу: для каждого параметра с `requires_grad=True` вычисляется `∂L/∂p` и добавляется в `p.grad`. `step()` читает `p.grad` и обновляет параметры по правилу Adam (с учётом `lr` и `weight_decay`). После `step()` граф освобождается, а градиенты нужно обнулить перед следующим батчем.

14. **Зачем `model.train()` и `model.eval()`?**
    Это переключатели режима: `train()` включает Dropout (случайное обнуление нейронов), `eval()` выключает его и переводит слои вроде BatchNorm в режим использования накопленной статистики (BatchNorm в этих сетях нет). Если забыть `eval()` на валидации/тесте, предсказания будут случайными из-за dropout, а метрики заниженными. В конце каждой эпохи обучения снова вызывается `model.train()`.

15. **Зачем `torch.no_grad()` при валидации и тесте?**
    Отключает отслеживание графа: операции не записывают историю для `backward`, не занимают память под граф и работают быстрее. Градиенты на val/test не нужны, т.к. веса там не обновляются.

16. **Как устроен early stopping в коде?**
    В `train_regression_model`: если `val_mse < best_val - 1e-5`, обновляем `best_val`, сохраняем `copy.deepcopy(model.state_dict())`, сбрасываем `bad_epochs`; иначе `bad_epochs += 1`. При `bad_epochs >= patience` (20 для регрессии, 10 для классификации) — `break`. После цикла `model.load_state_dict(best_state)` возвращает лучшие веса, `best_epoch = argmin(val_loss) + 1`. Для регрессии лучшая эпоха 66, остановка на 86; для классификации лучшая эпоха 9, остановка на 19. `deepcopy` нужен, потому что `state_dict()` хранит ссылки на тензоры, которые продолжают меняться при обучении.

17. **Почему early stopping по `val_loss`, а не по macro-F1?**
    В коде так реализовано: критерий — `val_loss` (log-loss с весами), а macro-F1 только логируется и строится на графике. Это согласованный с функцией потерь критерий (гладкий, дифференцируемый); F1 — дискретная метрика, её использование для отбора эпох тоже возможно, но в данной работе не применялось. При этом лучшая эпоха выбирается по `val_loss`, и тест оценивается для восстановленных весов.

18. **Что такое Dropout и weight decay; почему значения 0.1/0.2 и 1e-4?**
    Dropout(p) — регуляризация: на обучении случайно зануляет долю `p` активаций (с масштабированием `1/(1-p)`), мешая сети полагаться на отдельные нейроны; на инференсе выключен. `weight_decay=1e-4` в Adam — L2-штраф на веса (`loss + λ/2·||W||²` через добавление `λW` к градиенту), ограничивает их рост. В коде для регрессии dropout 0.1, для классификации 0.2 (сильнее, т.к. сеть обучается на большом датасете с шумными опросными признаками). Значения заданы в коде как выбранные гиперпараметры; в ноутбуке нет перебора, подтверждающего их оптимальность.

19. **Как считаются macro-F1 и weighted-F1? Почему у основной модели они 0.4512 и 0.8180?**
    Для каждого класса считаются `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, `F1 = 2PR/(P+R)`. Macro-F1 — невзвешенное среднее F1 по трём классам: `(0.8952 + 0 + 0.4584)/3 = 0.4512`. Weighted-F1 — среднее с весами-долями классов (32055, 695, 5302 из 38052): доминирует класс 0 → 0.8180. При сильном дисбалансе macro-F1 показывает, что модель делает с редкими классами, а weighted-F1 близок к accuracy.

20. **Откуда взялись веса классов и почему используется корень из balanced?**
    `compute_class_weight("balanced")` даёт `w_c = N/(C·N_c)`: для train K8 это `[0.396, 18.258, 2.392]` (класс 1 встречается редко → вес 18.26). Полные веса слишком агрессивны: модель начинает массово предсказывать класс 1, accuracy падает до 0.6019, precision класса 1 всего 0.0234. `sqrt` даёт `[0.629, 4.273, 1.547]` — мягче; в итоге accuracy 0.8185, macro-F1 0.4512, weighted-F1 0.8180 — лучший компромисс из трёх схем (без весов: 0.8488 / 0.4005 / 0.8119; balanced: 0.6019 / 0.4120 / 0.6868).

21. **Почему accuracy MLP (0.8185) ниже baseline (0.8424), но говорят, что модель лучше?**
    Baseline «всегда класс 0» получает высокую accuracy просто потому, что класс 0 составляет 84.24 % теста, но его macro-F1 = 0.3048: классы 1 и 2 не распознаются вообще (recall 0). MLP жертвует частью accuracy, чтобы находить 51.6 % объектов класса 2 (F1 0.4584), при этом 11.4 % объектов класса 0 (1 − recall 0.8863) относит не к нулю; за счёт этого macro-F1 = 0.4512 и weighted-F1 = 0.8180 > 0.7703 у baseline. При дисбалансе accuracy — обманчивая метрика.

22. **Почему класс 1 не предсказывается при sqrt-весах и можно ли это исправить?**
    Класс 1 — 1.83 % выборки и слабо отделим по 16 опросным признакам. При sqrt-весах модель ни разу не выбирает его как argmax: вероятность класса 1 не становится наибольшей. При полных balanced-весах recall класса 1 поднимается до 0.2719, но ценой precision 0.0234 и падения accuracy до 0.6019. В рамках ноутбука это исследуется сравнением трёх схем; другие способы (подбор порога, больше данных, новые признаки) в коде не реализованы.

23. **Что такое R² и почему у baseline он равен −0.0020?**
    `R² = 1 − SSE/SST`, где `SSE = Σ(y−ŷ)²`, `SST = Σ(y−ȳ)²` (mean по тесту). Если предсказывать среднее теста, R²=0. Baseline предсказывает среднее train; оно чуть отличается от среднего теста, поэтому R² немного отрицателен (−0.0020). У MLP R²=0.4000: модель объясняет ~40 % дисперсии оценок. RMSE = √MSE: √0.4427 = 0.6654, у baseline √0.7394 = 0.8599.

24. **В K8 в коде выводится «полных дубликатов 0», а в выводах говорится о 98 081 совпадающей строке — противоречия нет?**
    Нет. `k8.duplicated()` вызывается до удаления `Unnamed: 0` — уникального идентификатора строки, поэтому полных дубликатов 0. После удаления идентификатора остаются строки с одинаковыми 16 признаками и меткой (98 081, по markdown-выводам) — это разные анонимные респонденты с одинаковыми ответами, их не удаляют, чтобы не искажать распределение.

25. **Чем CBoW отличается от SkipGram в этой реализации?**
    CBoW: вход — 4 позиции контекста с `<PAD>`, они усредняются в один вектор `h (B,100)`, выход — центральное слово; один пример на каждое вхождение, всего 222 993 примера. SkipGram: вход — одно центральное слово, выход — каждое контекстное слово по отдельности; один пример на пару `(центр, контекст)`, всего 752 616 примеров (в ~3.4 раза больше, поэтому 15 эпох вместо 40 и дольше эпоха). В обеих моделях одинаковый negative sampling и одна и та же функция потерь; различается только то, как получается вектор `v` (усреднение контекста vs вектор центра) и что считается положительным выходным вектором.

26. **Почему `WINDOW_SIZE=2`, `EMBEDDING_DIM=100`, `K=5`, `BATCH_SIZE_W2V=2048`, `lr=0.005`?**
    Это гиперпараметры, выбранные в коде: окно 2 с каждой стороны (до 4 контекстных слов) соответствует коротким документам (медиана 7 слов, средняя длина после обработки 9.3); 100 — классическая размерность Word2Vec для небольших корпусов (5 254 слова); `K=5` — стандартное число отрицательных примеров; батч 2048 эффективно использует GPU; `lr=0.005` — шаг Adam для эмбеддингов. Перебора гиперпараметров и валидационной выборки для Word2Vec в ноутбуке нет.

27. **Почему CBoW-примеров 222 993, SkipGram-пар 752 616, а токенов 232 300?**
    Токенов в словаре 224 755 (96.8 % от 232 300; 7 545 OOV-токенов отброшены). CBoW-примеров 222 993 = сумма длин документов длины ≥ 2 в закодированном виде; документы из одного токена (9 307 токенов) пропускаются, т.к. у единственного слова нет контекста. SkipGram-пар больше, потому что каждое слово порождает пару с каждым соседом по окну (в среднем 3.375 соседа на токен; 752 616 / 222 993 ≈ 3.375; у краёв документа соседей меньше).

28. **Зачем `<PAD>` с индексом 0, `padding_idx=0` и маска в CBoW?**
    Контекст CBoW должен иметь фиксированную длину 4 для батчинга; на краях документа не хватает слов, их место занимает `<PAD>=0`. `padding_idx=0` в `nn.Embedding` закрепляет нулевой вектор за `<PAD>` и не обновляет его. В `CBoW.forward` маска `(context_ids != 0)` обнуляет вклад `<PAD>`, а деление на `mask.sum(dim=1)` усредняет только по реальным словам контекста (1–4), а не по всем 4 позициям — иначе вектор на краях был бы искусственно занижен. `clamp(min=1.0)` — техническая защита от деления на ноль, если контекст вдруг пуст.

29. **Как работает negative sampling и почему вероятности `count^0.75`?**
    Для каждого положительного примера сэмплируется `K=5` случайных слов-«шумов» из словаря (кроме `<PAD>`, у которого вероятность 0) с вероятностью `p_w = count_w^0.75 / Σ count_j^0.75`, с возвращением (`replacement=True`), заново для каждого батча. Модель учится отличать положительную пару от отрицательных: скор положительной пары тянется вверх, отрицательных — вниз. Степень 0.75 сглаживает распределение по сравнению с частотным: частые слова реже становятся отрицательными, редкие — чаще. Без negative sampling пришлось бы считать softmax по всем 5254 словам на каждый пример — намного дороже. В коде положительное слово не исключается из отрицательных, и дубликаты среди 5 отрицательных возможны из-за `replacement=True` — это упрощение реализации.

30. **Почему в функции потерь `logsigmoid`, а не `log(sigmoid)`? Чему равна потеря при нулевых скорах?**
    `F.logsigmoid(x) = log σ(x) = −log(1+e^{−x})` вычисляется устойчиво через softplus и не даёт `log(0)` при больших отрицательных `x`. Формула `−logsigmoid(pos) − Σ_k logsigmoid(−neg_k)` — это `−log σ(s_pos) − Σ_k log σ(−s_neg_k)`. При всех скорах 0: `σ=0.5`, каждый член равен `ln 2`, итого `(1+5)·ln 2 ≈ 4.159`. Стартовые значения потерь CBoW 2.91 и SkipGram 2.47 меньше 4.16, потому что часть отрицательных скоров уже отрицательна (идут на снижение), а положительные растут; целевая потеря при идеальном разделении → 0.

31. **Зачем две матрицы эмбеддингов и почему в файлах 5254 строки, а в матрицах 5255?**
    `in_embeddings` — векторы слов во входной роли (контекст в CBoW, центр в SkipGram), `out_embeddings` — векторы в предсказываемой роли (цель в CBoW, контекст в SkipGram); скалярные произведения считаются между ними. Это как `syn0` и `syn1neg` в word2vec. Строк 5255, потому что индекс 0 — `<PAD>`; в качестве векторов слов берут `in_embeddings.weight[1:]` → 5254 строки, поэтому в TSV и метаданных 5254 слова. Выходные матрицы остаются (5255, 100), но в файлы не сохраняются.

32. **Почему при инициализации `U(−0.5/D, 0.5/D)` и что будет без неё?**
    Это стандартная инициализация word2vec: маленькие равномерные значения `±0.005` при `D=100` дают начальные скалярные произведения порядка долей единицы, чтобы сигмоиды не насыщались и градиенты были информативны. В `nn.Embedding` по умолчанию `N(0, 1)` — при `D=100` скалярные произведения имели бы масштаб ~10 и логиты сразу насыщали бы сигмоиду. Код перезаписывает веса вне графа (`with torch.no_grad()`) и обнуляет строку `<PAD>`.

33. **Почему CBoW обучали 40 эпох, SkipGram 15, и можно ли сравнивать их loss?**
    В SkipGram пар в ~3.4 раза больше (368 батчей против 109, эпоха ~10.3 с против ~2.9 с), поэтому автор ограничил его 15 эпохами, а CBoW — 40 при общем времени ~117 и ~153 с. Loss обеих моделей — средняя по батчам negative-sampling потеря на пример; она не является метрикой качества вроде accuracy и зависит от числа эпох, скорости обучения и распределения пар. Сравнивать 0.5136 и 1.4293 напрямую как «кто лучше» нельзя: это разные наборы примеров и разное число проходов. Качество оценивается качественно по соседям слов, документов и проекциям.

34. **Как получаются вектор документа и косинусная близость?**
    `document_embeddings`: для каждого документа берётся среднее `in_embeddings` его слов (только слов из словаря, OOV отброшены), затем строка делится на L2-норму (`row_normalize`). Получается матрица `(25000, 100)` для каждой модели. Косинусная близость нормированных векторов = скалярное произведение. Для пустого документа (если все слова OOV) вектор остаётся нулевым. Это bag-of-words представление: порядок слов и их важность (IDF) не учитываются.

35. **Как ищутся ближайшие соседи и почему `q_idx = word2idx[lemma] − 1`?**
    Запрос лемматизируется (`lemmatize(query.lower())`), проверяется наличие в словаре, индекс сдвигается на −1, потому что в матрице `vectors` нет строки `<PAD>`: строка 0 — самое частое слово `vocab_words[0]`. Матрица нормируется по строкам, `sims = normed @ normed[q_idx]` даёт косинусы, `sims[q_idx] = -inf` исключает само слово, `argsort(-sims)[:topn]` берёт `topn` максимумов. Нормировка пересчитывается при каждом вызове (можно было бы вычислить один раз — не оптимизировано, но 12 запросов к матрице 5254×100 считаются мгновенно). В `nearest_neighbors` нет замены `ё→е`, поэтому запрос с буквой «ё» мог бы не найтись в словаре, где все «ё» заменены на «е».

36. **Почему SkipGram даёт более осмысленных соседей, чем CBoW?**
    В CBoW контекст из 2–4 слов усредняется в один вектор, поэтому разные контексты одного слова смешиваются и вектор слова «размывается» (особенно у многозначных и редких слов на небольшом корпусе): отсюда «мусор» → торжковский, прошлогодний; «лифт» → нецензурный, кресло. SkipGram обучает каждую пару «центр → конкретный сосед» отдельно, сохраняя более точные связи между словами: «снег» → сугроб, наледь; «дверь» → входной, тамбурный; «вода» → горячий, холодный. При этом и у SkipGram есть шум: «освещение» → освящение, «уборка» → влажный, график — корпус коротких бытовых обращений с опечатками и шумом.

37. **Как работает PCA и что значит «объяснено 69.34 % дисперсии»?**
    PCA центрирует матрицу `X (5254, 100)`, находит ортонормированные направления максимальной дисперсии (собственные векторы ковариационной матрицы), сортирует их по убыванию собственных значений `λ_i` и проецирует данные на первые `k` направлений: `(5254, 100) → (5254, k)`. `explained_variance_ratio_[i] = λ_i / Σ λ_j`; сумма по 50 компонентам 69.34 % (CBoW) означает, что в 50-мерном пространстве сохранено 69.34 % общей дисперсии исходных 100-мерных векторов (остальные 30.66 % отброшены). Для 3 компонент сохраняется лишь 8.28 % (CBoW) и 8.65 % (SkipGram), поэтому 3D-карта — грубая визуализация, а не точное отображение метрики. Для документов 3 компоненты объясняют больше (21.31 % и 24.84 %), т.к. усреднённые векторы сильнее коррелированы.

38. **Почему PCA обучается отдельно для CBoW, SkipGram, слов и документов?**
    Пространства эмбеддингов CBoW и SkipGram — разные матрицы, их нельзя проецировать одной и той же матрицей компонент. Слова и документы — разные распределения (у документов векторы усреднены и нормированы, у слов — нет), поэтому для документов отдельные объекты PCA. PCA на 50 и на 3 компоненты для слов тоже обучаются отдельно (разные объекты), хотя первые 3 компоненты при полном SVD совпали бы. Важно: PCA центрирует данные, поэтому координаты — это проекции относительно среднего вектора, и косинус в PCA-пространстве не равен исходному косинусу.

39. **Что лежит в TSV-файлах и почему в `*_pca3.tsv` нет заголовка, а в `*_with_words.tsv` есть?**
    `words_*_full.tsv` — `5254×100` чисел; `*_pca50.tsv` — `5254×50`; `*_pca3.tsv` — `5254×3`; всё через `np.savetxt` с разделителем `\t`, `%.6f`, без заголовка — именно такой формат Vectors ожидает Projector. `*_with_words.tsv` — человекочитаемый TSV с заголовком `word PC1 PC2 PC3` (слово + три координаты), сделан через pandas `to_csv(sep="\t", index=False)`. `docs_*_pca3.tsv` — `25000×3` без заголовка; `docs_metadata.tsv` — с заголовком `id reason_category text_short`. `words_metadata.tsv` — `word frequency` с заголовком (5255 строк: заголовок + 5254 слова). В комментарии кода к `words_metadata.tsv` написано «(без заголовка)», но фактически код пишет строку `word\tfrequency` — ориентироваться нужно на код и фактический файл; Projector воспринимает первую строку метаданных как заголовок.

40. **Почему строки в файлах идут в порядке убывания частоты и почему это важно?**
    `vocab_words` строится из `token_counter.most_common()` с фильтром `count >= 3`, поэтому слова идут от самых частых к редким. В этом же порядке формируются `word2idx`, матрицы эмбеддингов, `vocab_words`, все `words_*tsv` и `words_metadata.tsv`. Для Projector критично, чтобы i-я строка векторов соответствовала i-й строке метаданных; здесь это выполняется, потому что оба файла пишутся в одном порядке `vocab_words`. Аналогично для документов: `docs_df` → `encoded_docs` → `docs_*_pca3.tsv` и `docs_metadata.tsv` — один и тот же порядок 0…24 999.

41. **Насколько можно доверять высоким близостям документов 0.94–0.95?**
    Это поиск ближайших соседей **внутри той же обучающей подвыборки из 25 000 документов**, а не на отложенной выборке. В корпусе есть повторяющиеся и почти одинаковые обращения, поэтому высокий косинус может отражать как семантическую близость, так и почти-дубликаты (тексты про мусор и покрышки на газоне). Это качественная демонстрация, а не строгая метрика retrieval; оценка на новых документах в ноутбуке не проводилась.

42. **Почему для Projector можно загружать и `*_full.tsv`, и `*_pca3.tsv`?**
    Projector принимает числовую матрицу любой размерности и сам умеет строить проекцию (PCA, t-SNE, UMAP) из 50- или 100-мерного пространства. Готовые `*_pca3.tsv` удобны, потому что 3D-координаты уже вычислены и совпадают с локальными графиками; полные и PCA-50 матрицы оставлены для повторного анализа и других проекций. В `docs_*_pca3.tsv` и `docs_metadata.tsv` число строк и порядок согласованы (25 000).

---

# Подводные камни и ограничения

1. **Воспроизводимость.** `set_seed(42)` фиксирует `random`, `numpy`, `torch` и CUDA, но не включает `torch.use_deterministic_algorithms(True)` / детерминированный cuDNN, а `shuffle` в `DataLoader` использует генератор PyTorch. На GPU результаты (особенно время и последние знаки) могут немного отличаться при повторном запуске; числа в объяснении — из сохранённого запуска.
2. **R5 — ординальная цель, решаемая как регрессия.** «Качество» — оценка 3–9, но модель предсказывает непрерывное число, может выдать значение вне диапазона или нецелое; это осознанное упрощение постановки. R² = 0.40 — скромный, но достоверно лучший результат, чем baseline.
3. **Дисбаланс K8 и метрики.** Accuracy сама по себе вводит в заблуждение (baseline 0.8424 > MLP 0.8185). Основная модель не предсказывает класс 1 (precision/recall/F1 = 0); полные balanced-веса поднимают recall класса 1 до 0.2719, но precision 0.0234 и accuracy 0.6019. В тексте ноутбука (ячейка 17) сказано: класс 1 слабо отделим по опросным признакам BRFSS.
4. **Неравные бюджеты в сравнении схем взвешивания.** Схема `sqrt(balanced)` переиспользует основную модель, обученную с `epochs=80, patience=10` (остановка на 19-й эпохе), а `Без весов` и `balanced` обучаются заново с `epochs=40, patience=8`. Плюс `val_loss` в этих запусках имеет разную шкалу (зависит от весов), поэтому сравнивать значения потерь между схемами (0.3944 без весов, 0.7002 у основной, 0.9498 у balanced) нельзя — только итоговые метрики. Проверка трёх моделей на тесте — это уже выбор на тесте, методологически лучше было бы решать по validation.
5. **Смешение обозначений в выводах.** В основной модели best val loss 0.7002 (эпоха 9); в сравнении balanced лучший val loss 0.9498, без весов — 0.3944. Это разные функции потерь (разные веса), не «ухудшение модели».
6. **Только одно разбиение и один seed.** Нет кросс-валидации и повторных запусков, поэтому метрики на 798 объектах R5 и 38 052 объектах K8 имеют статистическую погрешность; в особенности macro-F1 зависит от единичных предсказаний редкого класса.
7. **Дубликаты в K8.** В коде `duplicated().sum() = 0` из-за столбца `Unnamed: 0`; после его удаления совпадающие наборы признаков есть (98 081 по markdown), их намеренно не удаляют. Не путать эти два утверждения.
8. **Word2Vec без валидации и early stopping.** Обе модели обучаются фиксированное число эпох, гиперпараметры не перебираются; качество оценивается качественно (соседи, документы, PCA-картинки, Projector) на том же корпусе. Loss CBoW и SkipGram напрямую не сравнимы (разные наборы пар, разные эпохи, среднее батчевых средних, последние неполные батчи весят столько же, сколько полные).
9. **Окно и токенизация.** `WINDOW_SIZE=2` — фиксированное симметричное окно без динамического уменьшения и без весов по расстоянию (в оригинальном word2vec окно случайно уменьшается). Токенизатор `[а-я]+` после `ё→е` отбрасывает латиницу, цифры (включая координаты) и пунктуацию; токены длины < 2 удаляются. Лемматизация берёт первый разбор `morph.parse(word)[0]` без контекстного снятия омонимии; `lru_cache(maxsize=None)` неограниченно растёт (на ~11 тыс. лемм это не проблема).
10. **Словарь и OOV.** `MIN_COUNT=3` отбрасывает 6 101 редкую лемму (3.2 % токенов); в `encoded_docs` OOV удалены, поэтому суммарная длина документов меньше 232 300; документы из одного токена не дают ни одного примера (9 307 токенов), а после фильтрации OOV часть документов может стать пустой (в `document_embeddings` для них остаётся нулевой вектор, и его косинус с чем угодно равен 0).
11. **Negative sampling — упрощённая версия.** Отрицательные выбираются с возвращением, поэтому среди 5 могут быть дубликаты; положительное слово не исключается из отрицательных; `<PAD>` исключён (`p_0=0`). Сэмплирование идёт на GPU (`torch.multinomial`) для батча целиком; распределение `count^0.75` построено по всей обучающей подвыборке (без subsampling частых слов, как в оригинальном word2vec).
12. **CBoW и PAD.** Маска и деление на `mask.sum(dim=1)` обязательны: если делить на 4, векторы слов у краёв документа будут занижены. `clamp(min=1.0)` — защита от нулевого контекста. В SkipGram `<PAD>` не используется вовсе.
13. **Сравнение таблицы соседей.** В сохранённом выводе pandas обрезал длинные строки таблицы (`...`), поэтому в таблице видны только первые соседи; полные осмысленные ряды для SkipGram перечислены в markdown-выводах и на скриншотах Projector. При защите не стоит выдавать обрезанные строки за полный список.
14. **«Ё» в запросах.** В `nearest_neighbors` запрос обрабатывается `lemmatize(query.lower())` без `replace("ё", "е")`, тогда как словарь строился с заменой `ё→е`; запрос, содержащий «ё», может не найтись. В списке запросов ноутбука таких слов нет.
15. **Документы — bag-of-words.** Вектор документа — среднее эмбеддингов слов без IDF и без порядка; редкие/частые слова равноправны. Похожие документы ищутся среди тех же 25 000 обучающих документов, поэтому высокая близость (0.94–0.95) может объясняться почти-дубликатами обращений, а не только семантикой; оценка на отложенных документах не делалась.
16. **PCA.** PCA не стандартизует признаки перед анализом (только центрирует), поэтому компоненты определяются дисперсиями исходных измерений эмбеддингов. 3 компоненты сохраняют лишь 8.28 % / 8.65 % дисперсии слов — визуальные карты очень приблизительны; PCA линеен и не сохраняет локальные соседства (для этого лучше t-SNE/UMAP, но они в работе не используются). Косинус в PCA-пространстве не равен исходному. `random_state` в PCA задан, хотя при полном SVD результаты детерминированы и без него.
17. **Метаданные и формат.** В коде комментарий к `words_metadata.tsv` говорит «без заголовка», но файл содержит заголовок `word\tfrequency` (5255 строк), что и требуется Projector для многоколоночных метаданных. `docs_metadata.tsv` очищает текст от переводов строк/табуляций и обрезает до 120 символов, чтобы не ломать TSV. Все файлы пишутся в UTF-8 с `\n`; `*.tsv` с числами используют точку как десятичный разделитель и `%.6f`.
18. **Пути.** Ноутбуки зависят от структуры проекта: `DATA_DIR = ROOT/"data"`, `EMB_DIR = ROOT/"lab1"/"embeddings"`, `FIG_DIR = ROOT/"lab1"/"figures"`; при запуске не из `lab1` и не из корня проекта пути будут неверными.
19. **Adam и weight_decay.** В PyTorch `torch.optim.Adam(weight_decay=...)` добавляет L2-штраф к градиенту (coupled), это не decoupled AdamW; для малых `1e-4` разница невелика, но на защите стоит называть вещи своими именами.
20. **`torch.from_numpy` и память.** В `Dataset` для Word2Vec массивы оборачиваются без копирования; после создания датасетов исходные numpy-массивы не изменяются, поэтому это безопасно. В части 1, наоборот, используется `torch.tensor(...)` (копия) с явным приведением типов.

---

# Шпаргалка-конспект (повторить перед защитой)

1. **Данные:** R5 — 5 320 объектов, 12 признаков, цель `quality` (3–9) как непрерывная, сплит 70/15/15 → 3724/798/798; K8 — 253 680 объектов, 16 признаков, 3 класса (84.24 / 1.83 / 13.93 %), стратифицированный сплит → 177 576/38 052/38 052; `StandardScaler` обучается только на train.
2. **Dataset/DataLoader и типы:** `__len__`, `__getitem__`; `shuffle=True` только у train; train batch 64 (R5) и 1024 (K8), val/test 512 и 4096; `num_workers=0`; `pin_memory = cuda.is_available()`; `drop_last=False`; регрессия — `features float32 (N,12)`, `targets float32 (N,1)` (иначе broadcasting в MSE!); классификация — `features float32 (N,16)`, `targets long (N,)`.
3. **Архитектуры:** `RegressionMLP 12→128→64→32→1`, ReLU+Dropout(0.1), 12 033 параметра; `DiabetesMLP 16→128→64→32→3`, ReLU+Dropout(0.2), 12 611 параметров; выход регрессии линейный, выход классификатора — логиты.
4. **Регрессия:** `MSELoss`; Adam(`lr=1e-3`, `weight_decay=1e-4`); 150 эпох max, `patience=20`; ранняя остановка на 86-й, лучшая эпоха 66 (val MSE 0.4841); тест: **MSE 0.4427, RMSE 0.6654, MAE 0.5264, R² 0.4000** против baseline 0.7394 / 0.8599 / 0.6926 / −0.0020.
5. **Цикл обучения:** `model.train()` → `zero_grad()` → forward → loss → `backward()` → `step()`; на валидации `model.eval()` + `torch.no_grad()`; `running += loss.item() * batch_size`, деление на `len(dataset)`.
6. **Early stopping:** улучшение `val_loss < best_val − 1e-5`; `best_state = copy.deepcopy(model.state_dict())`; `patience` эпох без улучшения → `break`; `load_state_dict(best_state)`; `best_epoch = argmin(val_loss)+1`. В PyTorch 2.x `zero_grad()` по умолчанию `set_to_none=True`.
7. **Логиты и softmax:** `CrossEntropyLoss` = `LogSoftmax + NLLLoss`; на выходе сети softmax НЕТ; `F.softmax` — только в `predict_proba`; `argmax` по логитам = `argmax` по вероятностям; `dim=1` — по классам.
8. **Классификация:** `CrossEntropyLoss(weight=sqrt(balanced))`, веса `[0.629, 4.273, 1.547]` из balanced `[0.396, 18.258, 2.392]`; Adam(`lr=1e-3`, `wd=1e-4`); 80 эпох max, `patience=10`; остановка на 19-й, лучшая эпоха 9; тест: **Accuracy 0.8185, Macro-F1 0.4512, Weighted-F1 0.8180** (класс 1 не предсказывается; класс 2: P 0.4123, R 0.5160, F1 0.4584).
9. **Сравнение весов:** без весов 0.8488 / 0.4005 / 0.8119; sqrt(balanced) 0.8185 / 0.4512 / 0.8180; balanced 0.6019 / 0.4120 / 0.6868 (recall кл. 1 = 0.2719, precision 0.0234). Baseline «класс 0»: 0.8424 / 0.3048 / 0.7703 — accuracy выше, но macro-F1 гораздо хуже.
10. **Корпус Word2Vec:** `Petitions.csv` 59 889 док. → подвыборка 25 000; после `lower + ё→е + [а-я]+ + стоп-слова + pymorphy3` — 232 300 токенов, 11 355 лемм, 9.3 токена/док; словарь `MIN_COUNT=3` — **5254 слова** (96.8 % токенов), `<PAD>=0`.
11. **Пары:** `WINDOW_SIZE=2` (4 слота с PAD в CBoW); CBoW — **222 993** примера `(контекст 4, центр)`; SkipGram — **752 616** пар `(центр, контекст)`; `DataLoader` batch 2048, shuffle; 109 и 368 батчей.
12. **Модель Word2Vec:** `Word2VecEmbeddings`: `in_embeddings (5255,100, padding_idx=0)` и `out_embeddings (5255,100)`, инициализация `U(−0.005, 0.005)`, строка 0 нулевая; CBoW усредняет контекст с маской `!=0` и делит на число реальных слов (`clamp(min=1)`); SkipGram берёт вектор центра; потеря `−logsigmoid(pos) − Σ logsigmoid(−neg)`, `K=5`, отрицательные `p ∝ count^0.75`, `<PAD>` исключён; вектор слова = `in_embeddings.weight[1:]` → **5254×100**.
13. **Обучение и результаты Word2Vec:** Adam `lr=0.005`; CBoW 40 эпох: loss 2.9137→0.5136 (117.3 с); SkipGram 15 эпох: 2.4724→1.4293 (153.4 с); SkipGram-соседи осмысленнее (снег → сугроб, наледь; дверь → входной, тамбурный; вода → горячий, холодный; лифт → пассажирский, грузовой; ремонт → капитальный, косметический; освещение → лампочка, фонарь), CBoW шумнее (мусор → торжковский, прошлогодний; лифт → нецензурный, кресло).
14. **Документы и PCA:** документ = L2-нормированное среднее векторов слов → **25 000×100**; соседи запроса про мусор: CBoW 0.937/0.866/0.853, SkipGram 0.945/0.894/0.876 (все «Благоустройство»); PCA слов 100→50: 69.34 % (CBoW) / 67.13 % (SG), 100→3: 8.28 % / 8.65 %; документов 100→3: 21.31 % / 24.84 %.
15. **Файлы и Projector:** 12 TSV в `lab1/embeddings`: `words_{cbow,skipgram}_{full(5254×100),pca50(5254×50),pca3(5254×3)}.tsv` (без заголовка), `*_pca3_with_words.tsv` (с заголовком `word PC1 PC2 PC3`), `words_metadata.tsv` (`word\tfrequency`, 5255 строк с заголовком), `docs_{cbow,skipgram}_pca3.tsv` (25000×3), `docs_metadata.tsv` (`id\treason_category\ttext_short`, 25 001 строка); строки векторов и метаданных строго соответствуют друг другу; Projector: Vectors + Metadata → 3D, поиск соседей, раскраска по категории/частоте.
