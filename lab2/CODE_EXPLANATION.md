# Лабораторная работа №2. Классификация обращений жильцов: RNN, LSTM, GRU и CustomGRU

**Что это за документ.** Подробный учебный разбор ноутбука `02_rnn_text_classification.ipynb`: что делает каждая ячейка, какие тензоры и формы проходят через код, как устроены математика и обучение, какие фактические результаты получены в `results/metrics.json`, `results/histories.json`, `results/per_class_f1.csv` и `results/test_predictions.npz`. Все цифры ниже взяты из сохранённых выводов ноутбука и файлов результатов; там, где в коде нет явного обоснования выбора параметра, это отдельно оговорено.

**Цель работы (из ноутбука):** изучить рекуррентные слои PyTorch (`nn.RNN`, `nn.LSTM`, `nn.GRU`), решить задачу многоклассовой классификации обращений жильцов по 15 категориям схемой **many-to-one** и самостоятельно реализовать GRU-блок.

---

## 1. Краткая карта ноутбука

В ноутбуке 24 ячейки (8 markdown, 16 code). Нумерация ячеек ниже — с нуля, как в JSON ноутбука.

| Ячейки | Раздел | Что происходит |
|---|---|---|
| 0 | Титул | Цель, требования, описание данных и схемы many-to-one |
| 1–2 | 0. Импорт и настройка | Импорты, константы, `set_seed`, выбор `cuda`/`cpu`, создание `results/figures`, `results/models` |
| 3–5 | 1. Загрузка данных | `Petitions.csv` (59 889 × 3), подвыборка 25 000 (`random_state=42`), статистика длин и классов, `fig01_data_overview.png` |
| 6 | 2. Предобработка и векторизация | Регулярка, стоп-слова, `pymorphy3`-лемматизация с кэшем, загрузка SkipGram-эмбеддингов из ЛР1, словарь, кодирование в индексы, `MAX_LEN=64` |
| 7–8 | 3. Цель, split, DataLoader | `LabelEncoder`, стратифицированный train/val/test 70/15/15, веса классов `sqrt-balanced`, `PetitionDataset`, `collate_petitions`, `DataLoader`, проверка батча |
| 9–10 | 4. CustomGRU | Класс `CustomGRU`, проверка эквивалентности `nn.GRU` в `float64` |
| 11–12 | 5. Архитектуры | `RecurrentClassifier` для RNN/LSTM/GRU/CustomGRU, пробный прямой проход, число параметров |
| 13–14 | 6. Обучение | `evaluate`, `train_model`, обучение четырёх моделей, сохранение весов и `histories.json` |
| 15–16 | 6.1. Кривые потерь | `fig02_loss_curves.png` |
| 17–18 | 7. Оценка на тесте | Метрики всех моделей, `metrics.json`, `test_predictions.npz`, выбор лучшей по macro-F1 |
| 19 | 7 (отчёт) | `classification_report` лучшей модели, `per_class_f1.csv` |
| 20 | 7 (матрицы ошибок) | `fig03_confusion_matrices.png` (4 нормированные матрицы), `fig04_confusion_best_model.png` (абсолютная матрица лучшей) |
| 21–22 | 7.1. Сравнение | Столбчатый график accuracy/macro-F1/weighted-F1 (`fig05_model_comparison.png`), итоговые распечатки |
| 23 | 8–9. Интерпретация и выводы | Ответы на вопросы защиты и выводы (markdown) |

**Артефакты в `lab2/results/`:** `metrics.json` (метрики, `best_model`, `class_names`), `histories.json` (истории 4 моделей), `per_class_f1.csv`, `test_predictions.npz` (`y_true`, `pred_*`, `probs_*`), `models/{rnn,lstm,gru,customgru}_classifier.pt` (словарь с `state_dict`, `cell_type`, `history`), 5 графиков в `figures/`.

---

## 2. Идеи и математика

### 2.1 Почему RNN, LSTM и GRU для классификации текста

Текст — последовательность токенов переменной длины. Рекуррентный слой обрабатывает её по шагам слева направо, используя **одни и те же веса** на каждом шаге, и накапливает контекст в скрытом состоянии $h_t\in\mathbb{R}^H$:

- **RNN (в коде `nonlinearity="tanh"`):**
  $$h_t = \tanh(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh}),\qquad h_0 = 0.$$
  У неё один «вентиль» фактически нет, поэтому на длинных последовательностях градиенты затухают/взрываются, а состояние плохо удерживает раннюю информацию.
- **LSTM** добавляет отдельную ячейку памяти $c_t$ и три вентиля (вход, забывание, выход):
  $$\begin{aligned}
  i_t &= \sigma(W_{ii}x_t + b_{ii} + W_{hi}h_{t-1} + b_{hi}),\\
  f_t &= \sigma(W_{if}x_t + b_{if} + W_{hf}h_{t-1} + b_{hf}),\\
  g_t &= \tanh(W_{ig}x_t + b_{ig} + W_{hg}h_{t-1} + b_{hg}),\\
  o_t &= \sigma(W_{io}x_t + b_{io} + W_{ho}h_{t-1} + b_{ho}),\\
  c_t &= f_t \odot c_{t-1} + i_t \odot g_t,\\
  h_t &= o_t \odot \tanh(c_t).
  \end{aligned}$$
  В PyTorch порядок блоков весов — `(i, f, g, o)`, `weight_ih_l0` имеет форму `(4H, D)`, `weight_hh_l0` — `(4H, H)`, смещения — `(4H,)`; слой возвращает `outputs` и кортеж `(h_n, c_n)`.
- **GRU** упрощает LSTM: отдельной ячейки памяти нет, состояние одно — $h_t$, вентилей два плюс кандидат (обозначения и порядок как в `nn.GRU`):
  $$\begin{aligned}
  r_t &= \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr}),\\
  z_t &= \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz}),\\
  n_t &= \tanh(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn})),\\
  h_t &= (1-z_t)\odot n_t + z_t \odot h_{t-1}.
  \end{aligned}$$
  `weight_ih_l0` — `(3H, D)`, `weight_hh_l0` — `(3H, H)`, смещения — `(3H,)`; порядок вентилей в весах и чанках — `(r, z, n)`. Поэтому у GRU меньше параметров, чем у LSTM при том же $H$ (в коде 88 320 против 117 760 в рекуррентном слое), а по качеству на коротких текстах они сопоставимы.

Тексты в этой задаче короткие (медиана 5–7 лемм), поэтому разница между RNN, LSTM и GRU ожидаемо небольшая; тем не менее RNN в эксперименте заметно слабее (macro-F1 0.7693), а LSTM/GRU/CustomGRU почти совпадают (0.820–0.827).

### 2.2 Схема many-to-one и последнее реальное состояние

«Many-to-one» значит: на вход подаётся последовательность из $T$ токенов, а ответ — один вектор логитов на весь документ. В коде:

1. `x` имеет форму `(B, T)` — индексы токенов в батче после padding.
2. `emb = embedding(x)` → `(B, T, 100)`.
3. `outputs, h_n = rnn(emb)` → `outputs` формы `(B, T, H)` (состояние после каждого шага), `h_n` формы `(1, B, H)` (для LSTM — кортеж `(h_n, c_n)` каждой формы `(1, B, H)`).
4. **Берётся не `h_n`, а** `last_real = outputs[torch.arange(B), lengths - 1]` — состояние на позиции последнего **реального** токена каждого документа, форма `(B, H)`.
5. `logits = head(last_real)` → `(B, 15)`.

**Почему не `h_n` и почему padding не должен влиять.** Последовательности в батче дополнены нулями справа до максимальной длины батча $T$. Рекуррентный слой всё равно прогоняет все $T$ шагов, включая `<PAD>`. Даже если эмбеддинг `<PAD>` нулевой, на шаге с нулевым входом состояние меняется из-за ненулевых смещений: у RNN $h_t=\tanh(W_{hh}h_{t-1}+b_{ih}+b_{hh})$, у LSTM/GRU участвуют вентили и ячейка памяти. Поэтому `h_n` после $T$ шагов — это состояние уже после «прогона» по паддингам, и у документов разной длины оно смешано с разным числом пустых шагов. Взять `outputs[:, lengths-1]` — значит взять состояние ровно после последнего настоящего токена, до всех `<PAD>`.

Дополнительно:
- Поскольку рекуррентность причинная (шаг $t$ зависит только от шагов $\le t$), `outputs[b, lengths[b]-1]` не зависит от позиций правее `lengths[b]-1`; следовательно, значение и градиент для классификатора не проходят через паддинговые шаги. Паддинги всё ещё считаются (лишняя работа), но на ответ не влияют.
- `lengths` (длины реальных последовательностей в текущем батче) передаются именно для этой индексации. Все длины $\ge 1$, потому что пустые документы отфильтрованы `keep_mask = lengths > 0` ещё до split, поэтому `lengths - 1 >= 0` всегда.
- В `PetitionDataset` последовательности обрезаются до `MAX_LEN=64`, а `collate_petitions` заново считает `lengths` как `len(seq)` уже обрезанных тензоров — поэтому `lengths` согласованы с `x` и не превышают 64.
- Альтернатива — `pack_padded_sequence`/`pad_packed_sequence`: она не считает паддинги и сразу даёт «честный» `h_n`. В коде она не используется; выбран более простой приём с индексацией `outputs` по длинам, который одинаково работает для RNN, LSTM, GRU и `CustomGRU`. Побочный эффект — `h_n` в `RecurrentClassifier.forward` распаковывается только чтобы привести LSTM-кортеж к единому виду, но в классификатор не идёт.
- LSTM возвращает `(h_n, c_n)`; код делает `if isinstance(h_n, tuple): h_n = h_n[0]`, но классификация всё равно идёт по `outputs`, так что ячейка памяти `c_n` не нужна.

### 2.3 `nn.Embedding.from_pretrained` и `padding_idx`

В ячейке 6 из ЛР1 загружаются `lab1/embeddings/words_metadata.tsv` (5254 слова) и `words_skipgram_full.tsv` (матрица `5254 × 100`, `float32`). Строится словарь:
- `PAD_IDX = 0`, `word2idx = {word: i + 1}` — слова получают индексы 1…5254;
- `VOCAB_SIZE = 5254 + 1 = 5255`;
- `embedding_matrix = np.zeros((5255, 100), float32)`, затем `embedding_matrix[1:] = skipgram_vectors`; строка 0 — нулевой вектор `<PAD>`.

В `RecurrentClassifier`:
```python
emb_tensor = torch.tensor(embedding_matrix, dtype=torch.float32)
self.embedding = nn.Embedding.from_pretrained(emb_tensor, freeze=False, padding_idx=PAD_IDX)
```
- `from_pretrained` создаёт слой `Embedding(V, D)` с весами, скопированными из `emb_tensor` (матрица 5255 × 100).
- `freeze=False` означает `requires_grad=True`: эмбеддинги **дообучаются** вместе с классификатором (не заморожены).
- `padding_idx=0` делает две вещи: гарантирует, что строка 0 равна нулю, и маскирует её градиент — строка `<PAD>` не обновляется при обучении и остаётся нулевой. В `from_pretrained` при заданном `padding_idx` соответствующая строка принудительно зануляется.
- В `forward` вызов `self.embedding(x)` превращает `x` формы `(B, T)` (LongTensor) в `(B, T, 100)` (`float32`). После этого применяется `emb_dropout = nn.Dropout(0.2)` (в режиме обучения; нули на паддингах остаются нулями).

### 2.4 `CrossEntropyLoss(weight=...)`: логиты, а не вероятности

Модель возвращает **логиты** $z_i\in\mathbb{R}^{15}$. `nn.CrossEntropyLoss` внутри объединяет `LogSoftmax` и `NLLLoss`, то есть для объекта $i$ с истинным классом $y_i$:

$$\mathcal{L}_i = -w_{y_i}\log\frac{e^{z_{i,y_i}}}{\sum_{c=1}^{15}e^{z_{i,c}}},\qquad
\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N}\mathcal{L}_i
= \frac{1}{N}\sum_{i=1}^{N} w_{y_i}\left(-z_{i,y_i}+\log\sum_{c=1}^{15}e^{z_{i,c}}\right).$$

Внутри используется устойчивый `log-sum-exp` (вычитание максимума), поэтому передавать вероятности после `softmax` в `CrossEntropyLoss` нельзя — получилась бы двойная нормировка и численно плохие градиенты. `softmax` в ноутбуке применяется только отдельно (в ячейке 18) для получения вероятностей и проверки их суммы. Градиент по логитам: $\partial \mathcal{L}/\partial z_{i,c} = \frac{w_{y_i}}{N}(\operatorname{softmax}(z_i)_c - \mathbf{1}[c=y_i])$ — вес класса просто масштабирует вклад ошибки объекта.

Важно: `criterion` с весами используется и в обучении, и для `val_loss`, и для `test_loss` (в `metrics.json` поле `test_loss`). Это **взвешенная** кросс-энтропия, а не обычная; сравнивать её с невзвешенной потерей из других экспериментов некорректно, но между четырьмя моделями сравнение честное — веса и данные одинаковые.

### 2.5 Веса классов `sqrt-balanced`

В train классы сильно несбалансированы: «Благоустройство» — 10 208 из 17 491, «Подвалы» — 61. Веса считаются **только по train** (без утечки val/test):

```python
train_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float64)
class_weights_np = np.sqrt(len(y_train) / (NUM_CLASSES * train_counts))
class_weights_np = class_weights_np / class_weights_np.mean()
```

Формула:
$$w_c^{\text{raw}} = \sqrt{\frac{N}{C\cdot n_c}},\qquad
w_c = \frac{w_c^{\text{raw}}}{\frac{1}{C}\sum_{k=1}^{C} w_k^{\text{raw}}},\qquad
\frac{1}{C}\sum_{c=1}^{C} w_c = 1,$$
где $N=17491$, $C=15$, $n_c$ — число примеров класса $c$ в train. Для равномерного распределения все $w_c^{\text{raw}}=1$. Поскольку $w_c^{\text{raw}}\propto 1/\sqrt{n_c}$, это «смягчённая» обратная частота: для «Благоустройства» $w^{\text{raw}}\approx 0.338$, для «Подвалов» $\approx 4.372$; после нормировки (среднее $w^{\text{raw}}\approx 2.508$) получаем 0.135 и 1.743. Отношение весов $1.743/0.135\approx 12.9$, тогда как отношение частот $10208/61\approx 167.3$; то есть вес растёт как квадратный корень из дисбаланса, а не линейно. Это поднимает вклад редких классов в функцию потерь, но не превращает обучение в погоню только за ними.

Фактические веса из вывода ячейки 8:

| Класс | train | вес | Класс | train | вес |
|---|---:|---:|---|---:|---:|
| Благоустройство | 10208 | 0.135 | Подвалы | 61 | 1.743 |
| Содержание МКД | 4232 | 0.209 | Санитарное состояние | 127 | 1.208 |
| Нарушение правил пользования общим имуществом | 621 | 0.546 | Центральное отопление | 87 | 1.460 |
| Незаконная информационная и (или) рекламная конструкция | 531 | 0.591 | Водоснабжение | 241 | 0.877 |
| Фасад | 421 | 0.664 | Кровля | 241 | 0.877 |
| Повреждения или неисправность элементов уличной инфраструктуры | 323 | 0.758 | Водоотведение | 66 | 1.676 |
| Нарушение порядка пользования общим имуществом | 71 | 1.616 | Незаконная реализация товаров… | 67 | 1.663 |
| Состояние рекламных или информационных конструкций | 194 | 0.978 | | | |

Тензор весов: `torch.tensor(class_weights_np, dtype=torch.float32, device=device)` формы `(15,)`, передаётся в `nn.CrossEntropyLoss(weight=class_weights)`.

### 2.6 Регуляризация, оптимизатор и остановка

- **AdamW** (`lr=1e-3`, `weight_decay=1e-4`): адаптивный оптимизатор с раздельным (decoupled) weight decay — регуляризация не добавляется в градиент, а умножает веса на $(1-\eta\lambda)$ на каждом шаге. `weight_decay=1e-4` — слабая L2-подобная регуляризация.
- **Dropout**: `Dropout(0.2)` на эмбеддингах (каждый токен) и `Dropout(0.3)` в голове классификатора (между `Linear(128→64)` и `Linear(64→15)`), после `ReLU`. В `model.train()` маски случайны и масштабируются на $1/(1-p)$, в `model.eval()` dropout выключен. В самом рекуррентном слое dropout не задан (по умолчанию 0; при одном слое он всё равно не применялся бы).
- **Обрезка градиентов**: `nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` после `loss.backward()` и до `optimizer.step()`. Считается глобальная L2-норма всех градиентов; если она больше 1.0, все градиенты умножаются на $1/(\|\mathbf{g}\|_2+\varepsilon)$, иначе не меняются. Это защищает от взрывов градиентов в рекуррентности.
- **`optimizer.zero_grad(set_to_none=True)`** перед каждым батчем: PyTorch накапливает `.grad` при `backward()`, поэтому без обнуления градиенты разных батчей суммировались бы; `set_to_none=True` освобождает память и заменяет нули на `None`.
- **`ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)`**: если `val_loss` не улучшается с учётом внутреннего порога планировщика дольше `patience` (фактически на 3-й подряд эпохе без улучшения), learning rate умножается на 0.5. `scheduler.step(val_loss)` вызывается после оценки на val, поэтому в `history["lr"]` записывается уже новое значение для следующей эпохи.
- **Early stopping**: `patience=5`. Улучшение фиксируется условием `val_loss < best_val_loss - 1e-4` (абсолютный допуск `min_delta=1e-4`). При улучшении сохраняется `copy.deepcopy(model.state_dict())` и `best_epoch`; при 5 подряд эпохах без улучшения цикл прерывается. После цикла загружается лучшее состояние `model.load_state_dict(best_state)`. Значит, тест считает модель с минимальным `val_loss`, а не с последней эпохи и не с максимальным `val_macro_f1`.
- **`set_seed(RANDOM_STATE=42)`** вызывается в начале и перед каждой моделью в `train_model`: фиксируются `random`, `numpy`, `torch` (и CUDA). Это выравнивает стартовые условия и порядок перемешивания train. Однако детерминированные алгоритмы cuDNN явно не включаются, поэтому побитовая воспроизводимость на GPU не гарантируется.

### 2.7 Метрики и матрица ошибок

Для теста $N=3749$:
- **accuracy** $=\frac{1}{N}\sum_i \mathbf{1}[\hat y_i=y_i]$;
- **precision**$_c = TP_c/(TP_c+FP_c)$, **recall**$_c = TP_c/(TP_c+FN_c)$, **F1**$_c = 2P_cR_c/(P_c+R_c)$ (при нулевых знаменателях `zero_division=0`);
- **macro-F1** $=\frac{1}{15}\sum_c F1_c$ — все классы равноправны, поэтому чувствителен к редким;
- **weighted-F1** $=\sum_c \frac{n_c}{N}F1_c$ — взвешен по числу тестовых примеров класса, близок к accuracy при дисбалансе;
- **macro precision / macro recall** — средние по 15 классам;
- **confusion matrix** $CM_{ij}$ — число объектов истинного класса $i$, предсказанных как $j$. В ячейке 20 для рисунка она нормируется по строкам: $CM^{norm}_{ij}=CM_{ij}/\sum_j CM_{ij}$ (сумма по строке 1, диагональ = recall).

---

## 3. Подробный разбор кода

### 3.1 Ячейка 2: импорты, константы, `set_seed`, пути

**Импорты:** `copy`, `functools`, `json`, `random`, `re`, `time`, `warnings`, `Counter` (импортирован, но в коде не используется), `Path`, `matplotlib.pyplot`, `numpy`, `pandas`, `pymorphy3`, `torch`, `torch.nn`, `IPython.display.display`, метрики sklearn (`accuracy_score`, `classification_report`, `confusion_matrix`, `f1_score`, `precision_score`, `recall_score`), `train_test_split`, `LabelEncoder`, `DataLoader`, `Dataset`. `warnings.filterwarnings("ignore")`, `%matplotlib inline`, настройки сетки и вывода pandas.

**Константы (все — глобальные, используются как значения по умолчанию в классах/функциях):**

| Константа | Значение | Где используется |
|---|---:|---|
| `RANDOM_STATE` | 42 | `set_seed`, `sample`, `train_test_split` |
| `N_DOCS` | 25 000 | подвыборка `docs_df` |
| `MAX_LEN` | 64 | обрезка в `PetitionDataset`, статистика, примеры |
| `BATCH_SIZE` | 128 | `train_loader` |
| `EMBEDDING_DIM` | 100 | проверка `CustomGRU` vs `nn.GRU` |
| `HIDDEN_DIM` | 128 | размер скрытого состояния по умолчанию |
| `NUM_CLASSES` | 15 | затем переопределяется `len(class_names)` (тоже 15) |
| `EPOCHS` | 18 | максимум эпох в `train_model` |
| `PATIENCE` | 5 | early stopping |
| `LR` | 1e-3 | `AdamW` |
| `WEIGHT_DECAY` | 1e-4 | `AdamW` |
| `DROPOUT` | 0.3 | dropout в голове `RecurrentClassifier` |

**`set_seed(seed: int = RANDOM_STATE) -> None`.** Аргумент `seed` — зерно ГПСЧ (по умолчанию 42). Устанавливает `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)`; если доступна CUDA — `torch.cuda.manual_seed_all(seed)`. Ничего не возвращает. Вызывается в начале (создаёт детерминированную среду) и в `train_model` перед созданием каждой модели.

**Устройство и пути.** `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`; в выводе — `PyTorch: 2.5.1+cu124`, `устройство: cuda`, `GPU: NVIDIA GeForce RTX 3060`. `ROOT = Path.cwd().parent if Path.cwd().name == "lab2" else Path.cwd()` — если ноутбук запущен из `lab2`, корнем считается родительская папка проекта; иначе текущая директория. Далее `DATA_DIR = ROOT/"data"`, `OUT_DIR = ROOT/"lab2"/"results"`, `FIG_DIR`, `MODEL_DIR`; все три создаются через `mkdir(parents=True, exist_ok=True)`.

### 3.2 Ячейки 4–6: данные, предобработка, словарь, эмбеддинги

**Ячейка 4.**
- `petitions = pd.read_csv(DATA_DIR / "Petitions.csv")` — форма `(59889, 3)`, столбцы `id`, `public_petition_text`, `reason_category`; пропусков нет (по 0).
- `docs_df = petitions.sample(n=N_DOCS, random_state=RANDOM_STATE).reset_index(drop=True)` — случайная подвыборка 25 000 строк, индексы 0…24999.
- `category_counts = docs_df["reason_category"].value_counts()`; доли: максимум 58.4% («Благоустройство», 14 592), минимум 0.35% («Подвалы», 87). Полное распределение: Благоустройство 14592, Содержание МКД 6046, Нарушение правил пользования общим имуществом 888, Незаконная информационная и (или) рекламная конструкция 759, Фасад 602, Повреждения или неисправность элементов уличной инфраструктуры 462, Кровля 345, Водоснабжение 344, Состояние рекламных или информационных конструкций 278, Санитарное состояние 181, Центральное отопление 125, Нарушение порядка пользования общим имуществом 101, Незаконная реализация товаров… 96, Водоотведение 94, Подвалы 87.
- `raw_len = docs_df["public_petition_text"].str.split().str.len()` — длина в «словах» (через пробел): mean 13.64, std 20.49, min 1, 25% 3, 50% 7, 75% 15, max 328.
- График `fig01_data_overview.png`: слева гистограмма длин с `clip(upper=100)` (50 бинов), справа горизонтальная столбчатая диаграмма `category_counts.sort_values()`.

**Ячейка 6: предобработка.**
- `TOKEN_RE = re.compile(r"[а-я]+")` — только кириллические буквы; цифры, латиница, пунктуация отбрасываются.
- `STOPWORDS_RU` — множество русских стоп-слов, полученное из строки `.split()`; `EXTRA_STOPWORDS` — доменные и часто встречающиеся служебные слова жанра обращений (`просьба`, `прошу`, `просим`, `пожалуйста`, `убедительно`, `большой`, `свой`, `который`, `этот`, `весь`, `также`, `еще`, `уже`, `нет`, `если`, `чтобы`, `или`, `как`, `так`, `то`, `при`, `для`, `надо`, `нужно`, `можно`, `есть`, `быть`, `стать`, `данный`). Итог: `STOPWORDS = STOPWORDS_RU | EXTRA_STOPWORDS`.
- `morph = pymorphy3.MorphAnalyzer()` — один анализатор на весь ноутбук (создание дорогое).
- `@functools.lru_cache(maxsize=None) def lemmatize(word: str) -> str`: аргумент `word` — слово в нижнем регистре; возвращает `morph.parse(word)[0].normal_form` — первую (наиболее вероятную) нормальную форму. Кэш неограниченного размера (`maxsize=None`), поэтому повторные слова не лемматизируются заново; у функции «память» на все уникальные слова.
- `preprocess_text(text: str) -> list`: аргумент `text` — исходный текст обращения; возвращает список лемм-токенов. Шаги: `str(text).lower().replace("ё", "е")`; поиск `TOKEN_RE.findall`; пропуск слов короче 2 символов и слов из `STOPWORDS` до лемматизации; `lemma = lemmatize(word)`; пропуск лемм короче 2 символов и лемм из `STOPWORDS` (уже после лемматизации); иначе `tokens.append(lemma)`.

**Применение и статистика (вывод ячейки 6).**
- `tokenized_docs = [preprocess_text(text) for text in docs_df["public_petition_text"]]` — список из 25 000 списков лемм; время 3.5 с.
- Всего токенов после лемматизации — 232 300; уникальных лемм — 11 355 (это до фильтрации по словарю ЛР1).
- **Загрузка эмбеддингов:** `LAB1_EMB_DIR = ROOT / "lab1" / "embeddings"`; `meta = pd.read_csv(.../words_metadata.tsv, sep="\t")` (столбец `word`, 5254 строки); `skipgram_vectors = np.loadtxt(.../words_skipgram_full.tsv, delimiter="\t", dtype=np.float32)` — форма `(5254, 100)`; `assert len(meta) == len(skipgram_vectors)`. Это матрица SkipGram-эмбеддингов, обученная в ЛР1 на тех же 25 000 документов (без меток классов).
- `PAD_IDX = 0`; `word2idx = {word: i + 1 for i, word in enumerate(meta["word"].tolist())}`; `VOCAB_SIZE = len(word2idx) + 1 = 5255`; `embedding_matrix = np.zeros((5255, 100), np.float32)`; `embedding_matrix[1:] = skipgram_vectors`.
- `encoded_docs = [[word2idx[t] for t in doc if t in word2idx] for doc in tokenized_docs]` — OOV-леммы (не попавшие в 5254 слова ЛР1) пропускаются; документ может стать пустым.
- `lengths = np.array([min(len(d), MAX_LEN) for d in encoded_docs])` — длины после обрезки до 64; `keep_mask = lengths > 0`.
- Вывод: документов с хотя бы одним известным токеном — **24 988 из 25 000**; квантили длины после кодирования (до обрезки, ненулевые) 50/90/95/99% = `[5., 20., 31., 70.1]`; словарь 5255; «доля токенов, попавших в словарь» = 94.0% (в коде это `sum(lengths) / sum(map(len, tokenized_docs)) * 100`, то есть с учётом и OOV-фильтра, и обрезки до 64 — фактически доля сохранённых токенов, а не чисто покрытие словарём).
- Таблица `examples`: для первых 4 документов исходный текст (обрезка 180 символов) и токены, восстановленные через `meta["word"].iloc[idx - 1]` (так как `idx = позиция + 1`), первые `MAX_LEN`. Видно удаление стоп-слов и лемматизацию: «На газоне разбросан различный мусор. Просьба…» → «газон разбросать различный мусор вывезти утили…».

### 3.3 Ячейка 8: цель, split, веса, Dataset, collate, DataLoader

- `X_all = np.empty(len(encoded_docs), dtype=object); X_all[:] = encoded_docs; X_all = X_all[keep_mask]` — объектный массив списков (последовательности разной длины нельзя положить в обычный 2D-массив), после фильтра пустых `len(X_all)=24988`.
- `y_all_str = docs_df.loc[keep_mask, "reason_category"].to_numpy()` — строковые метки для оставшихся документов (булев массив `keep_mask` длины 25000 согласован с индексами `docs_df` после `reset_index`).
- `label_encoder = LabelEncoder(); y_all = label_encoder.fit_transform(y_all_str); class_names = label_encoder.classes_.tolist()` — метки 0…14 в алфавитном порядке русских названий; `NUM_CLASSES = len(class_names) = 15`.
- **Split:** первый `train_test_split(X_all, y_all, test_size=0.30, random_state=42, stratify=y_all)` даёт train 70% и temp 30%; второй `train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)` делит temp пополам. Итог: **train 17 491, val 3 748, test 3 749**; стратификация сохраняет доли классов во всех частях. Таблица `split_table` (train/val/test): Благоустройство 10208/2187/2188; Содержание МКД 4232/907/907; Нарушение правил… 621/133/133; Незаконная информационная… 531/114/114; Фасад 421/90/91; Повреждения… 323/69/70; Водоснабжение 241/51/52; Кровля 241/52/51; Состояние рекламных… 194/42/41; Санитарное состояние 127/27/27; Центральное отопление 87/19/19; Нарушение порядка… 71/15/15; Незаконная реализация… 67/15/14; Водоотведение 66/14/14; Подвалы 61/13/13.
- **Веса классов** считаются по `train_counts = np.bincount(y_train, minlength=NUM_CLASSES)` (см. формулу и таблицу в §2.5), нормируются к среднему 1 и переносятся на `device`.
- **`PetitionDataset(Dataset)`**:
  - `__init__(self, docs, labels, max_len=MAX_LEN)` — `docs`: массив/список последовательностей индексов; `labels`: массив меток; `max_len=64`: максимальная длина. Сохраняет `self.sequences = [torch.tensor(list(doc[:max_len]), dtype=torch.long) for doc in docs]` (список 1D LongTensor длины до 64) и `self.labels = torch.tensor(labels, dtype=torch.long)` (1D, длина N). Возвращает `None`.
  - `__len__(self) -> int` — число объектов (длина `self.labels`): train 17491, val 3748, test 3749.
  - `__getitem__(self, idx)` — возвращает пару `(последовательность индексов формы (L_i,), метка — скаляр-тензор)`.
- **`collate_petitions(batch)`** — функция сборки батча для `DataLoader`:
  - аргумент `batch`: список пар из `__getitem__` длины B;
  - `sequences, labels = zip(*batch)` — кортежи последовательностей и меток;
  - `lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)` → форма `(B,)`, реальные длины до паддинга;
  - `padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=PAD_IDX)` → `(B, T)`, где `T = max(len(seq))` **внутри этого батча** (динамический padding, а не глобальный 64); `batch_first=True` ставит ось батча первой;
  - возвращает `(padded, lengths, torch.tensor(labels, dtype=torch.long))`: `x` `(B,T)`, `lengths` `(B,)`, `y` `(B,)`.
- **DataLoader'ы:** `train_loader` — `batch_size=128`, `shuffle=True`; `val_loader` и `test_loader` — `batch_size=256`, `shuffle=False`; у всех `collate_fn=collate_petitions`, `pin_memory=True` (пиннинг памяти ускоряет копирование на GPU, в цикле используется `non_blocking=True`). Последний батч может быть меньше (у train 17491 = 136×128 + 83).
- **Проверка батча:** `xb, lens, yb = next(iter(train_loader))`; вывод: `x=(128, 59), lengths=(128,), y=(128,)`; первые длины `[1, 7, 16, 10, 3, 3, 2, 4]`, длина первого документа 1; в первом документе 58 позиций `<PAD>` из 59.

### 3.4 Ячейка 10: `CustomGRU` и проверка корректности

**`class CustomGRU(nn.Module)`** — собственный однослойный однонаправленный GRU-слой с `batch_first=True`-семантикой.

- **`__init__(self, input_size: int, hidden_size: int) -> None`**: `input_size` — размерность входа $D$ (в модели 100), `hidden_size` — размер скрытого состояния $H$ (128). Создаёт `nn.Parameter`:
  - `weight_ih_l0` формы `(3H, D)` = `(384, 100)`;
  - `weight_hh_l0` формы `(3H, H)` = `(384, 128)`;
  - `bias_ih_l0` и `bias_hh_l0` формы `(3H,)` = `(384,)`.
  Имена с суффиксом `_l0` намеренно совпадают с именами параметров `nn.GRU` (layer 0), чтобы веса можно было копировать напрямую. Вызывает `self.reset_parameters()`.
- **`reset_parameters(self) -> None`**: `stdv = 1.0 / np.sqrt(self.hidden_size)`; для каждого параметра `nn.init.uniform_(param, -stdv, stdv)` — равномерная инициализация $U(-1/\sqrt{H}, 1/\sqrt{H})$, как в `nn.GRU`/`nn.RNN`. Ничего не возвращает.
- **`forward(self, x: torch.Tensor, h_0: torch.Tensor | None = None)`**:
  - `x`: `(B, T, D)` (уже после эмбеддинга); `h_0`: опциональное начальное состояние. Возвращает кортеж `(outputs, h_n)`: `outputs` `(B, T, H)`, `h_n` `(1, B, H)`.
  - `batch_size, seq_len, _ = x.shape`.
  - Если `h_0 is None`: `h = x.new_zeros(batch_size, self.hidden_size)` — нулевое `(B, H)` на том же устройстве и в том же dtype; иначе `h = h_0.squeeze(0) if h_0.dim() == 3 else h_0` — принимает `(1, B, H)` и убирает ведущую ось (или `(B, H)` как есть).
  - `outputs = []`; цикл `for t in range(seq_len)`:
    - `x_t = x[:, t, :]` → `(B, D)`;
    - `gates_x = x_t @ self.weight_ih_l0.t() + self.bias_ih_l0` → `(B, 3H)`: проекции входа на все три вентиля;
    - `gates_h = h @ self.weight_hh_l0.t() + self.bias_hh_l0` → `(B, 3H)`: проекции предыдущего состояния;
    - `x_r, x_z, x_n = gates_x.chunk(3, dim=-1)` и `h_r, h_z, h_n = gates_h.chunk(3, dim=-1)` → по три тензора `(B, H)` в порядке `(r, z, n)`;
    - `r = torch.sigmoid(x_r + h_r)` — reset-вентиль, `(B, H)`;
    - `z = torch.sigmoid(x_z + h_z)` — update-вентиль, `(B, H)`;
    - `n = torch.tanh(x_n + r * h_n)` — кандидат `(B, H)`; reset применяется к проекции предыдущего состояния `h_n`, как в формуле `nn.GRU`;
    - `h = (1.0 - z) * n + z * h` — новое состояние `(B, H)`; `outputs.append(h)`.
  - `outputs = torch.stack(outputs, dim=1)` → `(B, T, H)`; возврат `outputs, h.unsqueeze(0)` → `h` последнего шага `(B, H)` превращается в `(1, B, H)`. Обратите внимание: в список добавляются новые тензоры, создаваемые арифметикой на каждом шаге, поэтому `stack` корректен, а `h.unsqueeze(0)` совпадает с `outputs[:, -1]`.

**Проверка эквивалентности `nn.GRU` (ячейка 10).**
```python
set_seed(7)
torch_gru = nn.GRU(input_size=EMBEDDING_DIM, hidden_size=HIDDEN_DIM, batch_first=True).double().to(device)
custom_gru = CustomGRU(input_size=EMBEDDING_DIM, hidden_size=HIDDEN_DIM).double().to(device)
with torch.no_grad():
    custom_gru.weight_ih_l0.copy_(torch_gru.weight_ih_l0)
    custom_gru.weight_hh_l0.copy_(torch_gru.weight_hh_l0)
    custom_gru.bias_ih_l0.copy_(torch_gru.bias_ih_l0)
    custom_gru.bias_hh_l0.copy_(torch_gru.bias_hh_l0)
    test_x = torch.randn(8, 15, EMBEDDING_DIM, device=device, dtype=torch.float64)
    out_torch, h_torch = torch_gru(test_x)
    out_custom, h_custom = custom_gru(test_x)
    max_diff = (out_torch - out_custom).abs().max().item()
    h_diff = (h_torch - h_custom).abs().max().item()
assert max_diff < 1e-10 and h_diff < 1e-10
```
- Оба слоя переводятся в `float64` (`.double()`) и на `device`; веса эталонного `nn.GRU` копируются в `CustomGRU` под `torch.no_grad()` (копирование — не обучающая операция).
- Вход `test_x` — случайный тензор `(8, 15, 100)` в `float64`; оба слоя возвращают `outputs` `(8, 15, 128)` и `h_n` `(1, 8, 128)`.
- Фактический вывод: `max |output diff| = 9.44e-16`, `max |h_n diff| = 3.33e-16` — на уровне машинной точности `float64`; `assert` проходит.
- **Зачем `float64`:** в `float32` машинная точность ~$10^{-7}$ (а на GPU с TF32 — ещё грубее), и порядок суммирования в матричных умножениях cuDNN и в Python-цикле различается; ошибки округления порядка $10^{-4}$ маскируют возможные логические расхождения. В `float64` порядок операций не маскируется округлением, поэтому расхождение $<10^{-10}$ подтверждает, что уравнения и порядок вентилей `(r, z, n)` совпадают. На GPU в `float32` возможны отличия ~`1e-4` из-за порядка суммирования и TF32 — это нормально (и это прямо печатается в ячейке).
- В markdown-ячейке 9 и в выводах упоминается порог `< 1e-5` для «практических» различий, но фактический `assert` в коде строже — `< 1e-10`, и реально получено ~`1e-16`.

### 3.5 Ячейка 12: `RecurrentClassifier` и пробный проход

**`class RecurrentClassifier(nn.Module)`**:

- **`__init__(self, cell_type: str, embedding_matrix: np.ndarray, hidden_dim: int = HIDDEN_DIM, num_classes: int = NUM_CLASSES, dropout: float = DROPOUT) -> None`**:
  - `cell_type` — строка из `{"RNN", "LSTM", "GRU", "CustomGRU"}`; проверяется `assert`.
  - `embedding_matrix` — numpy-матрица `(V, D)` = `(5255, 100)` с SkipGram-весами и нулевой строкой `<PAD>`.
  - `hidden_dim=128` — размер скрытого состояния рекуррентного слоя.
  - `num_classes=15` — число выходных классов.
  - `dropout=0.3` — вероятность dropout в голове классификатора (не путать с `emb_dropout=0.2`).
  - `emb_tensor = torch.tensor(embedding_matrix, dtype=torch.float32)`; `self.embedding = nn.Embedding.from_pretrained(emb_tensor, freeze=False, padding_idx=PAD_IDX)`; `self.emb_dropout = nn.Dropout(0.2)`; `emb_dim = 100`.
  - Ветвление по `cell_type`: `nn.RNN(100, 128, batch_first=True, nonlinearity="tanh")`; `nn.LSTM(100, 128, batch_first=True)`; `nn.GRU(100, 128, batch_first=True)`; иначе `CustomGRU(100, 128)`. Во всех встроенных слоях число слоёв 1, направление одно, `bias=True` по умолчанию.
  - `self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 15))`.
- **`forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor`**:
  - `x` `(B, T)` LongTensor, `lengths` `(B,)` LongTensor; возвращает логиты `(B, 15)`.
  - `emb = self.emb_dropout(self.embedding(x))` → `(B, T, 100)`.
  - `outputs, h_n = self.rnn(emb)` → `outputs` `(B, T, 128)`; `h_n` `(1, B, 128)` для RNN/GRU/CustomGRU или кортеж `(h_n, c_n)` для LSTM.
  - `if isinstance(h_n, tuple): h_n = h_n[0]` — унификация для LSTM (далее не используется).
  - `batch_idx = torch.arange(x.size(0), device=x.device)` → `(B,)`.
  - `last_real = outputs[batch_idx, lengths - 1]` → продвинутая индексация, результат `(B, 128)` — состояние на последнем реальном токене каждого документа.
  - `return self.head(last_real)` → `(B, 64)` после первого Linear/ReLU/Dropout, затем `(B, 15)` — логиты.

**Пробный проход (ячейка 12).** Под `torch.no_grad()` для каждого `cell` создаётся `probe = RecurrentClassifier(cell, embedding_matrix).to(device)`, на первый train-батч (`xb`, `lens`, `yb`) считается `logits_p = probe(xb_p, lens_p)`, печатаются форма и число параметров, затем `del probe, logits_p`:

| Модель | Форма логитов | Всего параметров | Из них: embedding / recurrent / head |
|---|---:|---:|---|
| RNN | `(128, 15)` | 564 171 | 525 500 / 29 440 / 9 231 |
| LSTM | `(128, 15)` | 652 491 | 525 500 / 117 760 / 9 231 |
| GRU | `(128, 15)` | 623 051 | 525 500 / 88 320 / 9 231 |
| CustomGRU | `(128, 15)` | 623 051 | 525 500 / 88 320 / 9 231 |

Расшифровка: embedding — $5255\cdot100=525\,500$; голова — $(128\cdot64+64)+(64\cdot15+15)=8\,256+975=9\,231$; рекуррентная часть — $H\cdot D + H\cdot H + 2H$ для RNN ($12\,800+16\,384+256=29\,440$), $4(HD+H^2+2H)=117\,760$ для LSTM и $3(HD+H^2+2H)=88\,320$ для GRU/CustomGRU. У `CustomGRU` и `nn.GRU` число параметров совпадает, потому что совпадают формулы и формы весов; отличаются только реализация и порядок вычислений. Замечание к markdown-ячейке 11: «одинаковое число параметров (кроме типа рекуррентного слоя)» означает, что embedding и голова идентичны у всех четырёх моделей, а рекуррентный слой различается.

### 3.6 Ячейки 14: `evaluate`, `train_model` и цикл обучения

**`evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module | None = None)`** → кортеж `(loss, accuracy, macro_f1, y_true, y_pred, logits)`:
- `model.eval()` — переводит Dropout в режим inference (детерминированно, без масок); `with torch.no_grad()` — граф не строится, память не тратится на градиенты.
- Для каждого батча `(xb, lens, yb)`: перенос на `device` с `non_blocking=True`; `logits = model(xb, lens)` `(B, 15)`.
- Если `criterion is not None`: `total_loss += criterion(logits, yb).item() * len(yb)`, `total_n += len(yb)` — сумма потерь по объектам (среднее батча × размер батча), а не среднее средних; затем `loss = total_loss / max(total_n, 1)`. Если `criterion=None`, `loss=0.0` (формально из-за `max(total_n,1)`).
- `preds = logits.argmax(dim=1)` (класс с максимальным логитом; то же, что argmax вероятностей, так как softmax монотонен); `ys`, `ps` накапливаются как numpy-массивы, `logits_all` — как CPU-тензоры.
- Возвращает: `loss` (float), `accuracy_score(y_true, y_pred)` (float), `f1_score(y_true, y_pred, average="macro", zero_division=0)`, `y_true`, `y_pred` (numpy `(N,)`), `torch.cat(logits_all)` — CPU-тензор `(N, 15)`. На val `N=3748`, на тесте `N=3749`.

**`train_model(cell_type: str, epochs: int = EPOCHS, patience: int = PATIENCE)`** → `(model, history)`:
- `cell_type` — тип рекуррентного слоя; `epochs=18` — максимум эпох; `patience=5` — терпение early stopping.
- `set_seed()`; `model = RecurrentClassifier(cell_type, embedding_matrix).to(device)`; `criterion = nn.CrossEntropyLoss(weight=class_weights)`; `optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)`; `scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)`.
- `history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": [], "lr": []}`; `best_val_loss=inf`, `best_epoch=0`, `best_state=None`, `bad_epochs=0`; `t0 = time.time()`.
- Цикл по эпохам `1..epochs`:
  - `model.train()`; `running_loss=0`, `seen=0`;
  - по `train_loader`: перенос батча на `device`; `optimizer.zero_grad(set_to_none=True)`; `logits = model(xb, lens)`; `loss = criterion(logits, yb)`; `loss.backward()`; `nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`; `optimizer.step()`; `running_loss += loss.item() * len(yb)`; `seen += len(yb)`;
  - `train_loss = running_loss / seen` — средняя взвешенная потеря по батчам (в режиме train, с dropout, веса меняются по ходу эпохи);
  - `val_loss, val_acc, val_f1, _, _, _ = evaluate(model, val_loader, criterion)`;
  - `scheduler.step(val_loss)`; `lr_now = optimizer.param_groups[0]["lr"]` — lr для следующей эпохи;
  - запись в `history` значений `epoch, train_loss, val_loss, val_acc, val_macro_f1, lr` (все приводятся к `float`);
  - `improved = val_loss < best_val_loss - 1e-4`; если да — обновляются `best_val_loss`, `best_epoch`, `bad_epochs=0`, `best_state = copy.deepcopy(model.state_dict())`; иначе `bad_epochs += 1`;
  - печать строки эпохи (со звёздочкой `*` при улучшении);
  - `if bad_epochs >= patience: break` (с печатью эпохи остановки и лучшей эпохи).
- После цикла: `elapsed = time.time() - t0`; `model.load_state_dict(best_state)` — восстановление лучших весов; `history["best_epoch"] = best_epoch`, `history["elapsed_sec"] = elapsed`; возврат `(model, history)`. Время считается до загрузки `best_state`.

Почему в `train_model` всё честно сравнено: одинаковые данные и порядок батчей (seed), одинаковые `embedding_matrix`, `class_weights`, архитектура «обвязки», оптимизатор, число эпох и критерий остановки; различается только рекуррентный слой.

**Цикл обучения (конец ячейки 14).** `models = {}`, `histories = {}`; для `cell_type` в `["RNN", "LSTM", "GRU", "CustomGRU"]` вызывается `train_model(cell_type)`, модель и история кладутся в словари, сохраняются `MODEL_DIR / f"{cell_type.lower()}_classifier.pt"` (словарь с `state_dict`, `cell_type`, `history`) и `OUT_DIR / "histories.json"` (перезаписывается после каждой модели, в итоге — все четыре истории), печатается время и лучшая эпоха, при наличии CUDA вызывается `torch.cuda.empty_cache()`.

### 3.7 Ячейки 16, 18–22: графики, тест, отчёт, матрицы ошибок, сравнение

**Ячейка 16 (`fig02_loss_curves.png`).** Сетка `2×2` (`figsize=(14, 9)`), для каждой модели: `epochs = np.array(h["epoch"])`, сплошная кривая `train_loss` с круглыми маркерами, пунктирная `val_loss` с квадратными маркерами (цвет модели из словаря `colors`), вертикальная пунктирная линия на `best_epoch` с подписью, заголовок, подписи осей «Эпоха» / «CrossEntropyLoss (weighted)», легенда; общий `suptitle` и сохранение.

**Ячейка 18 (оценка на тесте).**
- `criterion_eval = nn.CrossEntropyLoss(weight=class_weights)`.
- Для каждой модели из `models` (порядок RNN, LSTM, GRU, CustomGRU): `test_loss, test_acc, test_macro_f1, y_true, y_pred, logits = evaluate(model, test_loader, criterion_eval)`.
- `probs = torch.softmax(logits, dim=1).numpy()` — вероятности `(3749, 15)`; `assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)` — проверка, что строки суммируются в 1 (вывод: min=1.000000, max=1.000000 при печати с 6 знаками; в `.npz` сохранены уже `float32`, где суммы лежат в диапазоне примерно 0.99999964…1.0000004).
- `test_preds[cell_type] = y_pred`, `test_probs[cell_type] = probs`; в `all_metrics[cell_type]` записываются `accuracy`, `macro_precision` (`precision_score(..., average="macro", zero_division=0)`), `macro_recall`, `macro_f1`, `weighted_f1` (`f1_score(..., average="weighted", zero_division=0)`), `test_loss`, `best_epoch` (из истории), `elapsed_sec`, `n_params` (`sum(p.numel() for p in model.parameters())`).
- `metrics_table = pd.DataFrame(all_metrics).T` со столбцами в порядке `accuracy, macro_precision, macro_recall, macro_f1, weighted_f1, test_loss, best_epoch, elapsed_sec, n_params`; `best_model_name = metrics_table["macro_f1"].idxmax()` → `CustomGRU`.
- Сохранение: `metrics.json` = `{"metrics": all_metrics, "best_model": best_model_name, "class_names": class_names}`; `test_predictions.npz` = `y_true` и массивы `pred_{RNN,LSTM,GRU,CustomGRU}` `(3749,)` и `probs_{...}` `(3749, 15)` в `float32` (сжатие `np.savez_compressed`).

**Ячейка 19 (отчёт лучшей модели).**
- `y_true_best = y_true` (одинаков для всех моделей), `y_pred_best = test_preds[best_model_name]`; `classification_report(y_true_best, y_pred_best, target_names=class_names, digits=3, zero_division=0)` — таблица precision/recall/F1/support по классам и три строки средних (accuracy, macro avg, weighted avg).
- `per_class_f1 = pd.DataFrame({name: f1_score(y_true, pred, average=None, zero_division=0) for name, pred in test_preds.items()}, index=class_names)` — F1 по каждому классу для всех моделей; добавляется `support_test = np.bincount(y_true, minlength=15)`; таблица сортируется по `support_test` по убыванию; сохраняется `per_class_f1.csv` в `utf-8-sig` (BOM для Excel).

**Ячейка 20 (матрицы ошибок).**
- `short_names = [c if len(c) <= 25 else c[:23] + "…" for c in class_names]` — сокращение длинных названий для подписей осей.
- Для каждой модели в сетке `2×2` (`figsize=(24, 21)`): `cm = confusion_matrix(y_true, test_preds[cell_type], labels=np.arange(NUM_CLASSES))` — матрица `15×15`, строки — истинные классы, столбцы — предсказанные; `cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)` — нормировка по истинному классу (сумма строки 1); `imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)`; подписи `short_names` по осям (по X с поворотом 60°), заголовок, подписи «Предсказанный класс»/«Истинный класс», `ax.grid(False)`; в каждой клетке с `cm_norm[i,j] >= 0.01` печатается значение с 2 знаками (белым цветом при значении > 0.55, иначе чёрным). Общий `colorbar` для всех осей. Сохранение `fig03_confusion_matrices.png`.
- Отдельно `cm_best = confusion_matrix(y_true, test_preds[best_model_name], labels=np.arange(15))` — абсолютные числа для лучшей модели (`CustomGRU`), `imshow(cmap="Greens")`, в клетках с `cm_best[i,j] > 0` — число (белый текст, если значение > половины максимума); `figsize=(11, 9)`; сохранение `fig04_confusion_best_model.png`.

**Ячейка 22 (`fig05_model_comparison.png`).**
- `x = np.arange(4)`, `width = 0.26`; для каждой из трёх метрик (`accuracy` синий, `macro_f1` оранжевый, `weighted_f1` зелёный) рисуется столбчатая группа со сдвигом `(i - 1) * width`, над столбцом — значение с 3 знаками (поворот 90°); `ylim(0, 1.05)`, легенда в 3 колонки сверху, сохранение.
- Итоговые распечатки: лучшая по macro-F1 (`CustomGRU`: accuracy 0.9157, macro-F1 0.8270, weighted-F1 0.9158), самая быстрая в обучении (`GRU`, 11.6 с), разброс accuracy 0.9021…0.9162, разброс macro-F1 0.7693…0.8270.

---

## 4. Почему выбраны такие параметры

| Параметр | Значение | Обоснование по коду/комментариям/выводам |
|---|---:|---|
| `N_DOCS` | 25 000 | Та же случайная подвыборка (`random_state=42`), что в ЛР1, чтобы использовать готовые SkipGram-эмбеддинги ЛР1 на том же корпусе (явно сказано в ячейках 0 и 5) |
| `RANDOM_STATE` | 42 | Воспроизводимость sample/split/инициализации |
| `MAX_LEN` | 64 | Тексты короткие (медиана 7 «слов» в сыром тексте, 5 лемм после кодирования), но есть длинные до 328 слов; 99-й процентиль длины после кодирования 70.1, 95-й — 31; 64 — компромисс, покрывающий >95% документов и ограничивающий число шагов рекуррентности (в ячейке 5: «ограничим длину последовательности 64 токенами после лемматизации») |
| `EMBEDDING_DIM` | 100 | Размерность готовых SkipGram-эмбеддингов ЛР1 (`(5254, 100)`), не выбирается в ЛР2 |
| `HIDDEN_DIM` | 128 | Размер скрытого состояния всех RNN/LSTM/GRU/CustomGRU; отдельного обоснования в коде нет, стандартный компромисс «ёмкость/скорость» для 17.5 тыс. примеров |
| `NUM_CLASSES` | 15 | Фактическое число категорий в `reason_category` (подтверждено `LabelEncoder`) |
| `BATCH_SIZE` | 128 | Для train; val/test — 256 для более быстрой оценки. Явного обоснования нет; типичный размер для GPU RTX 3060 |
| `LR` | 1e-3 | Стартовый learning rate `AdamW`; уменьшается планировщиком |
| `WEIGHT_DECAY` | 1e-4 | Слабая регуляризация в `AdamW` |
| `DROPOUT` | 0.3 | Dropout в голове классификатора; дополнительно `Dropout(0.2)` на эмбеддингах (в `RecurrentClassifier`, не в константе) |
| `EPOCHS` | 18 | Максимум эпох; фактически все модели остановились раньше или на 18-й (RNN — на 18-й) |
| `PATIENCE` | 5 | Early stopping по `val_loss` с допуском `1e-4`; `ReduceLROnPlateau` имеет собственный `patience=2`, `factor=0.5` |
| `clip_grad_norm_` | `max_norm=1.0` | Стандартная защита от взрывов градиентов в RNN (в коде без отдельного комментария о выборе 1.0) |
| Голова | 128 → 64 → 15 | Небольшой MLP: `Linear(128,64) → ReLU → Dropout(0.3) → Linear(64,15)`; явного обоснования 64 нет, разумное сжатие перед классификатором |
| Веса классов | `sqrt-balanced`, среднее 1 | Смягчение дисбаланса: «смягчает дисбаланс, не делая редкие классы абсолютным приоритетом» (ячейка 7), считаются только по train |
| RNN nonlinearity | `tanh` | Значение по умолчанию и стандарт для `nn.RNN` |
| Оптимизатор | `AdamW` | Выбран в коде; `weight_decay=1e-4` |
| Валидация/тест | 15% / 15% | Стратифицированный split 70/15/15 (ячейка 7) |

---

## 5. Фактические результаты

### 5.1 Тестовые метрики (из `metrics.json`, `N_test=3749`)

| Модель | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 | Test loss (weighted CE) | Best epoch | Время, с | Параметров |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 0.9021 | 0.7492 | 0.8038 | 0.7693 | 0.9047 | 0.5231 | 13 | 19.56 | 564 171 |
| LSTM | 0.9162 | 0.8109 | 0.8451 | 0.8203 | 0.9164 | 0.4083 | 7 | 13.11 | 652 491 |
| GRU | 0.9154 | 0.8118 | 0.8491 | 0.8225 | 0.9159 | 0.4040 | 6 | 11.62 | 623 051 |
| CustomGRU | **0.9157** | **0.8208** | 0.8470 | **0.8270** | 0.9158 | 0.4056 | 6 | 152.37 | 623 051 |

Лучшая по macro-F1 (автоматически `idxmax`): **CustomGRU** (0.8270). Самая быстрая: **GRU** (11.62 с). Лучший test loss: **GRU** (0.4040). Лучший weighted-F1: **LSTM** (0.9164). Лучший accuracy: **LSTM** (0.9162). Лучший macro-recall: **GRU** (0.8491). Лучший macro-precision: **CustomGRU** (0.8208). Разброс accuracy между всеми моделями — 0.9021…0.9162 (1.41 п.п.), macro-F1 — 0.7693…0.8270 (5.77 п.п.), то есть RNN заметно отстаёт, а LSTM/GRU/CustomGRU образуют плотную группу с разницей ≤0.0067 по macro-F1.

### 5.2 Качество по классам (F1 на тесте, из `per_class_f1.csv` и отчёта)

| Класс | Support | RNN | LSTM | GRU | CustomGRU |
|---|---:|---:|---:|---:|---:|
| Благоустройство | 2188 | 0.943 | 0.948 | 0.948 | 0.948 |
| Содержание МКД | 907 | 0.894 | 0.903 | 0.900 | 0.901 |
| Нарушение правил пользования общим имуществом | 133 | 0.935 | 0.947 | 0.954 | 0.950 |
| Незаконная информационная и (или) рекламная конструкция | 114 | 0.844 | 0.851 | 0.868 | 0.861 |
| Фасад | 91 | 0.707 | 0.736 | 0.693 | 0.690 |
| Повреждения или неисправность элементов уличной инфраструктуры | 70 | 0.815 | 0.809 | 0.824 | 0.826 |
| Водоснабжение | 52 | 0.837 | 0.891 | 0.878 | 0.878 |
| Кровля | 51 | 0.739 | 0.803 | 0.780 | 0.776 |
| Состояние рекламных или информационных конструкций | 41 | 0.592 | 0.676 | 0.732 | 0.743 |
| Санитарное состояние | 27 | 0.691 | 0.814 | 0.764 | 0.786 |
| Центральное отопление | 19 | 0.542 | 0.723 | 0.680 | 0.638 |
| Нарушение порядка пользования общим имуществом | 15 | 0.579 | 0.688 | 0.759 | 0.759 |
| Водоотведение | 14 | 0.759 | 0.800 | 0.848 | 0.875 |
| Незаконная реализация товаров с торгового оборудования (прилавок, ящик, с земли) | 14 | 0.923 | 0.966 | 1.000 | 1.000 |
| Подвалы | 13 | 0.741 | 0.750 | 0.710 | 0.774 |

**Classification report лучшей модели (CustomGRU):**

| Класс | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Благоустройство | 0.951 | 0.945 | 0.948 | 2188 |
| Водоотведение | 0.778 | 1.000 | 0.875 | 14 |
| Водоснабжение | 0.935 | 0.827 | 0.878 | 52 |
| Кровля | 0.692 | 0.882 | 0.776 | 51 |
| Нарушение порядка пользования общим имуществом | 0.786 | 0.733 | 0.759 | 15 |
| Нарушение правил пользования общим имуществом | 0.976 | 0.925 | 0.950 | 133 |
| Незаконная информационная и (или) рекламная конструкция | 0.853 | 0.868 | 0.861 | 114 |
| Незаконная реализация товаров с торгового оборудования (прилавок, ящик, с земли) | 1.000 | 1.000 | 1.000 | 14 |
| Повреждения или неисправность элементов уличной инфраструктуры | 0.838 | 0.814 | 0.826 | 70 |
| Подвалы | 0.667 | 0.923 | 0.774 | 13 |
| Санитарное состояние | 0.759 | 0.815 | 0.786 | 27 |
| Содержание МКД | 0.891 | 0.911 | 0.901 | 907 |
| Состояние рекламных или информационных конструкций | 0.897 | 0.634 | 0.743 | 41 |
| Фасад | 0.753 | 0.637 | 0.690 | 91 |
| Центральное отопление | 0.536 | 0.789 | 0.638 | 19 |
| **accuracy** | | | **0.916** | 3749 |
| **macro avg** | 0.821 | 0.847 | 0.827 | 3749 |
| **weighted avg** | 0.918 | 0.916 | 0.916 | 3749 |

### 5.3 Матрица ошибок CustomGRU: какие классы путаются

Из `test_predictions.npz` для CustomGRU: всего 316 ошибок из 3749 (accuracy 3433/3749 = 0.9157). Самые частые пары «истинный → предсказанный»:

| Пара | Ошибок |
|---|---:|
| Благоустройство → Содержание МКД | 69 |
| Содержание МКД → Благоустройство | 50 |
| Фасад → Содержание МКД | 17 |
| Состояние рекламных или информационных конструкций → Благоустройство | 14 |
| Незаконная информационная и (или) рекламная конструкция → Благоустройство | 13 |
| Фасад → Благоустройство | 12 |
| Благоустройство → Фасад | 12 |
| Благоустройство → Незаконная информационная и (или) рекламная конструкция | 12 |
| Благоустройство → Кровля | 12 |
| Повреждения или неисправность элементов уличной инфраструктуры → Благоустройство | 11 |
| Благоустройство → Повреждения или неисправность элементов уличной инфраструктуры | 11 |
| Содержание МКД → Центральное отопление | 9 |
| Содержание МКД → Фасад | 6 |
| Содержание МКД → Санитарное состояние | 6 |
| Содержание МКД → Кровля | 5 |

Ключевые наблюдения:
- Основная масса ошибок — между двумя доминирующими классами «Благоустройство» и «Содержание МКД» (119 ошибок из 316), а также перетоки из более мелких «уличных» и «фасадных» классов в «Благоустройство» (14+13+12+11+…): лексика обращений об уборке, рекламе, фасаде, кровле пересекается с благоустройством.
- Низкое **recall** у «Фасада» (0.637: 17 ушло в «Содержание МКД», 12 — в «Благоустройство») и у «Состояния рекламных или информационных конструкций» (0.634: 14 из 41 ушло в «Благоустройство»).
- Низкое **precision** у «Центрального отопления» (0.536 при recall 0.789): класс часто предсказывается там, где истинно «Содержание МКД» (9 ошибок) и др., — модель путает отопление с более широкой категорией содержания МКД; при 19 тестовых примерах каждый лишний положительный ответ сильно бьёт по precision.
- Наоборот, у «Незаконной реализации товаров…» (14 примеров) и «Водоотведения» (14 примеров) recall 1.000, но это малые выборки: 14 из 14 и 14 из 14 могут быть как хорошим сигналом, так и везением; precision «Незаконной реализации…» = 1.000 (модель ни разу не ошиблась и не сделала ложных срабатываний), у «Водоотведения» precision 0.778 (были ложные срабатывания).
- У «Водоснабжения» высокая precision 0.935, но recall 0.827: 4 из 52 ошибок — путаница с «Водоотведением» (4 ошибки), 2 — с «Центральным отоплением».

### 5.4 История обучения (`histories.json`) и early stopping

| Модель | Эпох пройдено | Best epoch (val_loss) | Train loss на best | Val loss на best | Val acc на best | Val macro-F1 на best | Val loss последней эпохи | Val macro-F1 max (эпоха) | Снижение lr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RNN | 18 (early stop на 18-й) | 13 | 0.3180 | 0.5777 | 0.8986 | 0.7285 | 0.6078 (train 0.2445) | 0.7563 (18) | эпоха 8 → 5e-4, эпоха 16 → 2.5e-4 |
| LSTM | 12 | 7 | 0.3435 | 0.4289 | 0.9160 | 0.7896 | 0.4647 (train 0.1835) | 0.8094 (12) | эпоха 10 → 5e-4 |
| GRU | 11 | 6 | 0.3464 | 0.4209 | 0.9138 | 0.7928 | 0.4306 (train 0.1865) | 0.8073 (10) | эпоха 9 → 5e-4 |
| CustomGRU | 11 | 6 | 0.3464 | 0.4291 | 0.9130 | 0.7899 | 0.4328 (train 0.1872) | 0.7994 (11) | эпоха 9 → 5e-4 |

Что из этого следует:
- RNN учится медленнее: к 13-й эпохе val loss 0.5777 (у остальных ~0.42–0.43 уже к 6–7-й), и его ранняя остановка формально сработала ровно на последней, 18-й эпохе (5 «плохих» эпох после 13-й: 14–18). Его val loss 0.5777 существенно выше, чем у LSTM/GRU/CustomGRU ~0.42–0.43.
- LSTM, GRU и CustomGRU быстро выходят на плато к 6–7-й эпохе; дальше train loss падает до ~0.18–0.19 (dropout выключен на val, поэтому gap train/val — признак переобучения), а val loss растёт; early stopping с `patience=5` останавливает их на 11–12-й эпохе. Веса для теста берутся с лучшей эпохи по val loss (6–7-я), а не с последней.
- Планировщик сработал: у LSTM/GRU/CustomGRU lr один раз уменьшился с 1e-3 до 5e-4 (эпохи 9–10), у RNN — дважды (до 2.5e-4 к эпохе 16), но RNN всё равно не догнал остальных.
- `val_macro_f1` достигает максимума на более поздних эпохах, чем `val_loss` (например, CustomGRU 0.7994 на 11-й против 0.7899 на 6-й; GRU 0.8073 на 10-й; LSTM 0.8094 на 12-й; RNN 0.7563 на 18-й). Но загружается чекпойнт по `val_loss`, поэтому тестовые метрики относятся именно к нему; это важное расхождение критериев отбора (см. ограничения).

### 5.5 Интерпретация результатов

**Почему accuracy высокая (~0.90–0.92), а macro-F1 ниже (0.77–0.83)?** Классы сильно несбалансированы: «Благоустройство» — 58.4% корпуса, «Содержание МКД» — ещё ~24%, вместе >82%. Accuracy и weighted-F1 усредняют по объектам, поэтому хорошо классифицировать два крупных класса уже значит иметь высокие accuracy и weighted-F1. Macro-F1 усредняет F1 по 15 классам с равным весом, и вклад каждого из 13 редких классов (13–133 примера в тесте) столь же значим, как вклад «Благоустройства» с 2188 примерами. Простейший baseline «всегда Благоустройство» даёт accuracy = 2188/3749 = 0.584, но macro-F1 = 0.737/15 ≈ 0.049 (это и отмечено в ячейке 23). Наши модели поднимают macro-F1 до 0.77–0.83 за счёт того, что редкие классы всё же распознаются (F1 0.64–1.0), но до идеала далеко: на классах с support 13–41 один-два примера меняют F1 на несколько процентных пунктов, а лексика обращений объективно пересекается.

**Почему CustomGRU лучший по macro-F1, но медленный?**
- По качеству CustomGRU (0.8270) лишь на 0.0045 опережает GRU (0.8225) и на 0.0067 — LSTM (0.8203). Это очень маленькая разница на тесте из 3749 объектов, где редчайшие классы представлены 13–15 примерами; вероятнее всего, это вариация обучения/шум, а не принципиальное превосходство архитектуры. CustomGRU реализует ту же математику GRU, что и `nn.GRU` (это подтверждено тестом эквивалентности), поэтому ожидаемо, что их метрики почти совпадают: GRU даже лучше по test loss (0.4040 против 0.4056) и macro-recall (0.8491 против 0.8470), а CustomGRU — по macro-precision (0.8208 против 0.8118), что и вытянуло его macro-F1.
- По скорости CustomGRU в ~13.1 раза медленнее встроенного GRU (152.37 с против 11.62 с при одинаковом числе эпох 11): встроенный `nn.GRU` использует оптимизированное/CUDA-ядро cuDNN, а `CustomGRU` делает явный Python-цикл по временным шагам (`for t in range(seq_len)`), на каждом шаге — несколько отдельных операций (два матричных умножения, `chunk`, `sigmoid`, `tanh`, поэлементная арифметика). На GPU это порождает много мелких ядер и накладных расходов на запуск; скорость GPU используется плохо. При этом CustomGRU всё равно полезен как учебная проверка понимания GRU и как доказательство, что собственная реализация не хуже библиотечной по качеству.

**Что с RNN?** RNN с `tanh` без вентилей ожидаемо слабее: accuracy 0.9021 против 0.915–0.916, macro-F1 0.7693 против 0.820–0.827, test loss 0.5231 против 0.404–0.408. Он хуже на редких классах (например, «Центральное отопление» F1 0.542, «Нарушение порядка…» 0.579, «Состояние рекламных…» 0.592), что согласуется с ограниченной способностью простой RNN удерживать контекст и с худшей оптимизацией. При этом RNN — самая компактная по параметрам (564 171), но не самая быстрая в обучении (19.56 с, дольше LSTM/GRU), потому что ему потребовалось 18 эпох вместо 11–12.

---

## 6. Возможные вопросы преподавателя и ответы

**1. Что такое many-to-one и как это реализовано в коде?**
На вход — последовательность токенов `(B, T)`, на выход — один вектор логитов `(B, 15)` на документ. В `RecurrentClassifier.forward` после рекуррентного слоя берётся `last_real = outputs[torch.arange(B), lengths - 1]` — состояние на последнем реальном токене, затем `head(last_real)`.

**2. Зачем нужны длины `lengths`, если есть паддинг?**
Паддинг добавляет `<PAD>` справа до максимальной длины в батче. Чтобы взять состояние после последнего настоящего токена, нужна позиция `lengths - 1` для каждого объекта. Без длин нельзя было бы понять, где заканчивается реальный текст в строке `x`.

**3. Почему нельзя просто взять `h_n` рекуррентного слоя?**
Потому что слой прогоняется по всем $T$ шагам, включая `<PAD>`. Даже при нулевом эмбеддинге паддинга состояние меняется из-за смещений (и вентилей), поэтому `h_n` — состояние после «пустых» шагов. Оно зависело бы от длины самого длинного документа в батче. `outputs[:, lengths-1]` берёт состояние до паддингов.

**4. Влияет ли padding на ответ модели?**
Нет: `last_real` выбирается на позиции `lengths-1`, а причинная рекуррентность не зависит от будущих (паддинговых) шагов; градиенты через паддинговые шаги в классификатор не идут. Паддинги всё равно вычисляются (лишняя работа), но на выход не влияют.

**5. Что было бы, если бы `padding_idx` не был задан или строка `<PAD>` была ненулевой?**
Тогда `<PAD>` имел бы обучаемый ненулевой вектор, и паддинговые шаги сильнее меняли бы состояние; но `outputs[lengths-1]` при правильной индексации всё равно не зависел бы от них. Ошибка была бы, если бы брали `h_n` или неправильно считали длины. `padding_idx=0` гарантирует, что паддинг — нулевой и не обучается.

**6. Зачем динамический padding в `collate_fn`, а не глобальный до 64?**
Динамический padding выравнивает батч по максимальной длине **в этом батче** (в примере `T=59` при `MAX_LEN=64`), а не по глобальным 64. Это экономит вычисления на коротких батчах. `collate_petitions` получает список объектов от `Dataset` и возвращает `padded`, `lengths`, `labels`.

**7. Почему `X_all` — объектный numpy-массив, а не обычный 2D?**
Последовательности имеют разную длину; объектный массив позволяет хранить список списков индексов. В `PetitionDataset` каждый документ превращается в отдельный 1D `LongTensor`.

**8. Что делают `PetitionDataset` и `DataLoader`?**
`PetitionDataset` хранит пары «последовательность индексов — метка», реализует `__len__` и `__getitem__`. `DataLoader` формирует батчи, перемешивает train (`shuffle=True`), группирует объекты с помощью `collate_fn=collate_petitions` и переносит данные (с `pin_memory`).

**9. Зачем `optimizer.zero_grad(set_to_none=True)` перед каждым шагом?**
`loss.backward()` накапливает градиенты в `.grad`. Без обнуления к градиенту текущего батча прибавились бы градиенты предыдущих батчей, шаг оптимизатора считался бы по неверному направлению, обучение могло бы разойтись. `set_to_none=True` ещё и освобождает память.

**10. Почему модель возвращает логиты, а softmax не встроен в `forward`?**
`nn.CrossEntropyLoss` сам объединяет `LogSoftmax` и `NLLLoss` в численно устойчивой форме (log-sum-exp). Если применить softmax в модели и снова передать вероятности в `CrossEntropyLoss`, получится двойная нормировка и плохие градиенты. `softmax(logits)` используется отдельно в ячейке 18 только для получения вероятностей; `argmax` по логитам и по вероятностям совпадает.

**11. Как работает `CrossEntropyLoss(weight=class_weights)`?**
Для объекта с истинным классом $y$ потеря равна $-w_y \log \operatorname{softmax}(z)_y$, затем усредняется по батчу. Вес класса умножает вклад каждого объекта этого класса; градиент по логитам масштабируется тем же весом. В коде веса `(15,)` вычислены по train и перенесены на `device`.

**12. Как считаются веса классов и почему `sqrt`, а не обычная обратная частота?**
$w_c^{\text{raw}}=\sqrt{N/(C n_c)}$, затем деление на среднее по классам, чтобы средний вес был 1. `sqrt` — смягчённая версия обратной частоты: для «Благоустройства» вес 0.135, для «Подвалов» 1.743 (отношение ~12.9), тогда как отношение частот ~167. Полная обратная частота дала бы редким классам слишком огромные веса и могла бы ухудшить качество на крупных классах. Веса считаются только по train, чтобы не было утечки.

**13. Почему веса классов считаются только по train?**
Чтобы информация о распределении классов в val/test не влияла на обучение — это избежание leakage. В `metrics.json` видно, что те же веса используются и для `test_loss`, но для сравнения моделей это одинаково для всех.

**14. Как устроен GRU-вентиль в `CustomGRU`?**
Считаются проекции входа `gates_x = x_t @ W_ih^T + b_ih` и предыдущего состояния `gates_h = h @ W_hh^T + b_hh`, каждая `(B, 3H)`, делятся `chunk(3)` на `(r, z, n)`: `r = sigmoid(x_r + h_r)`, `z = sigmoid(x_z + h_z)`, `n = tanh(x_n + r * h_n)`, `h = (1-z)*n + z*h`. `r` управляет, сколько прошлого состояния допустить в кандидата, `z` — какую долю сохранить от старого `h` и какую взять от нового кандидата.

**15. Почему порядок вентилей в `CustomGRU` именно `(r, z, n)`?**
Так устроен `nn.GRU` в PyTorch: его веса хранятся блоками `W_ir|W_iz|W_in` (и аналогично `W_hr|W_hz|W_hn`), смещения — так же. Соблюдая этот порядок, можно скопировать веса `nn.GRU` в `CustomGRU` и сравнить выходы без перестановок; это и делает проверка.

**16. Как проверяется корректность `CustomGRU` относительно `nn.GRU`?**
Создаются оба слоя с `input_size=100`, `hidden_size=128`, оба переводятся в `float64` на `device`; веса `nn.GRU` копируются в `CustomGRU` (`weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`, `bias_hh_l0`) под `torch.no_grad()`; на случайном входе `(8, 15, 100)` сравниваются `outputs` и `h_n`. Получено `max diff` 9.44e-16 и 3.33e-16, `assert` требует `< 1e-10`.

**17. Почему проверка делается в `float64`, а почему на GPU в `float32` возможны отличия ~1e-4?**
В `float64` (~16 значащих цифр) порядок суммирования почти не влияет, поэтому любое логическое расхождение (перепутанные вентили, знаки, смещения) сразу дало бы ошибку много больше `1e-10`. В `float32` точность ~1e-7, а на GPU с TF32 (урезанная мантисса в тензорных ядрах) и разным порядком суммирования в cuDNN и Python-цикле накапливаются отличия порядка `1e-4` — это нормальная численная погрешность, не ошибка реализации.

**18. Откуда берутся эмбеддинги и почему их можно использовать в ЛР2?**
В ячейке 6 загружаются файлы ЛР1 `words_metadata.tsv` (5254 слова) и `words_skipgram_full.tsv` (`5254×100`). SkipGram обучен в ЛР1 на тех же 25 000 документах без использования меток категорий; `random_state=42` даёт ту же подвыборку. Строка 0 матрицы — `<PAD>` (нули), строки 1…5254 — векторы слов. В `RecurrentClassifier` слой `nn.Embedding.from_pretrained(..., freeze=False, padding_idx=0)` загружает матрицу и дообучает её.

**19. Что означает `freeze=False` в `from_pretrained`?**
Эмбеддинги не заморожены: `requires_grad=True`, их веса обновляются градиентами вместе с классификатором (fine-tuning). Если бы было `freeze=True`, они были бы константами.

**20. Почему после лемматизации всё равно остались OOV и что с ними делают?**
В словаре ЛР1 5254 слова, а уникальных лемм в подвыборке 11 355; не все попали в SkipGram-словарь. При кодировании `encoded_docs = [[word2idx[t] for t in doc if t in word2idx] ...]` OOV просто пропускаются. 12 документов после этого стали пустыми (24988 из 25000 остались), остальные используют 94.0% токенов (с учётом обрезки до 64).

**21. Почему тексты обрезаются до 64 токенов и что теряется?**
95% документов после кодирования имеют длину ≤31, 99% — ≤70.1; отсечение на 64 сохраняет большинство документов целиком и ограничивает число шагов рекуррентности. Теряется «хвост» длинных обращений (≈1–5% документов), а также 12 пустых после фильтрации документов. Для классификации по коротким обращениям это приемлемый компромисс.

**22. Что происходит в `evaluate` и почему `model.eval()` и `torch.no_grad()`?**
`model.eval()` отключает dropout (и переводит модули в режим оценки), `torch.no_grad()` не строит граф вычислений — быстрее и экономнее по памяти. Потери суммируются как `loss_batch * len(yb)`, затем делятся на число объектов; собираются `y_true`, `y_pred` (argmax логитов) и все логиты для расчёта метрик и вероятностей.

**23. Как работает early stopping и что загружается для теста?**
После каждой эпохи считается `val_loss`. Если `val_loss < best_val_loss - 1e-4`, сохраняется копия `state_dict` и `best_epoch`, счётчик плохих эпох сбрасывается; иначе счётчик растёт. При 5 плохих эпохах цикл прерывается. После цикла `model.load_state_dict(best_state)` возвращает веса лучшей эпохи по `val_loss`; именно они оцениваются на тесте.

**24. Зачем `ReduceLROnPlateau` и как он влияет?**
Если `val_loss` не улучшается (с `patience=2`), lr умножается на 0.5. В историях видно: LSTM снизил lr на 10-й эпохе, GRU и CustomGRU — на 9-й, RNN — на 8-й и 16-й. Это помогает тоньше настроиться у плато/минимума, хотя после снижения lr val loss часто уже не улучшался (модели останавливались по early stopping).

**25. Зачем `clip_grad_norm_(..., max_norm=1.0)`?**
Рекуррентные сети склонны к взрыву градиентов. Функция считает глобальную L2-норму градиентов всех параметров и, если она больше 1.0, масштабирует все градиенты так, чтобы норма стала ≤1.0. Если норма меньше 1.0, градиенты не меняются. Вызывается после `backward()` и до `step()`.

**26. Что делает `Dropout(0.2)` на эмбеддингах и `Dropout(0.3)` в голове?**
Во время обучения случайно обнуляет долю активаций (20% координат эмбеддингов каждого токена и 30% скрытых нейронов головы) и масштабирует оставшиеся; это регуляризация против переобучения. В `eval()` dropout выключен. На паддингах нулевые эмбеддинги остаются нулевыми.

**27. Почему у `CustomGRU` и `nn.GRU` одинаковое число параметров, а у LSTM больше?**
У GRU три набора матриц (`3H×D`, `3H×H`, два смещения `3H`), у LSTM — четыре (`4H×D`, `4H×H`, два смещения `4H`). Подставляя `H=128`, `D=100`: GRU/CustomGRU — 88 320, LSTM — 117 760. Embedding (525 500) и голова (9 231) одинаковы, отсюда итоги 623 051 у GRU/CustomGRU, 652 491 у LSTM и 564 171 у RNN.

**28. Почему CustomGRU обучается в 13 раз дольше GRU, если параметров столько же?**
Число параметров определяет объём вычислений, но не эффективность их выполнения. `nn.GRU` использует оптимизированную реализацию (на GPU — cuDNN) с меньшим числом запусков ядер, а `CustomGRU` выполняет Python-цикл по шагам и на каждом шаге много отдельных небольших операций; накладные расходы на запуск ядер и интерпретатор Python доминируют. Время: 152.37 с против 11.62 с при 11 эпохах у обоих.

**29. Почему accuracy высокая, а macro-F1 заметно ниже? Приведите числа.**
«Благоустройство» — 58.4% корпуса, вместе с «Содержанием МКД» >82%; accuracy и weighted-F1 определяются крупными классами (accuracy 0.916, weighted-F1 0.916 у CustomGRU). Macro-F1 даёт равный вес каждому из 15 классов, включая классы с 13–52 тестовыми примерами; их F1 0.64–0.88 тянет среднее вниз (macro-F1 0.827). Baseline «всегда Благоустройство» имеет accuracy 0.584, но macro-F1 ≈0.049.

**30. Почему лучшая модель выбирается по macro-F1, а не по accuracy?**
При сильном дисбалансе accuracy обманчива: можно почти не распознавать редкие классы и всё равно иметь высокую accuracy. Macro-F1 учитывает качество каждого класса одинаково, поэтому `best_model_name = metrics_table["macro_f1"].idxmax()` даёт CustomGRU.

**31. Почему для CustomGRU и GRU best epoch = 6, а обучение шло 11 эпох?**
Лучший `val_loss` зафиксирован на эпохе 6; затем 5 эпох (7–11) без улучшения (с допуском 1e-4) — сработал early stopping с `patience=5` на 11-й эпохе. Для теста загружены веса 6-й эпохи.

**32. Почему у RNN в логах на 18-й эпохе `val_macroF1=0.7563`, а тестовая macro-F1 = 0.7693?**
Потому что тест считается после `model.load_state_dict(best_state)` с весами 13-й эпохи (там `val_macroF1=0.7285`), а не с последней 18-й. Тестовая выборка — другие 3749 объектов, поэтому 0.7693 не обязана совпадать с val 0.7285; это просто метрика на тесте для чекпойнта 13-й эпохи.

**33. Почему `test_loss` в таблице — не то же самое, что обычная кросс-энтропия?**
Потому что в `criterion_eval = nn.CrossEntropyLoss(weight=class_weights)` переданы веса `sqrt-balanced`, поэтому это взвешенная кросс-энтропия (среднее по объектам с учётом веса их истинного класса). Сравнивать её между моделями можно, а с невзвешенной CE — нет.

**34. Что делает `assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)`?**
Проверяет, что после `softmax(logits, dim=1)` каждая строка вероятностей суммируется в 1 с допуском `1e-5`. В выводе напечатано `min=1.000000, max=1.000000` — проверка пройдена. В сохранённом `test_predictions.npz` вероятности лежат в `float32`, поэтому там суммы могут немного отличаться в пределах ~1e-7.

**35. Почему нормированная матрица ошибок делится на сумму строки, а не столбца?**
Деление на сумму по строке (истинный класс) даёт $CM_{ij}/\sum_j CM_{ij}$: на диагонали — recall (доля правильно распознанных объектов истинного класса), а в строке — распределение ошибок данного истинного класса по предсказанным. Это удобно для анализа «куда уходят ошибки класса»; деление по столбцу давало бы precision-подобную картину.

---

## 7. Подводные камни и ограничения (что стоит помнить и честно сказать преподавателю)

1. **Лучший чекпойнт выбирается по `val_loss`, а не по `val_macro_f1`.** Это видно в `train_model`: `improved = val_loss < best_val_loss - 1e-4`, `best_state` сохраняется по `val_loss`. По `val_macro_f1` максимум достигается позже (RNN — эпоха 18, LSTM — 12, GRU — 10, CustomGRU — 11), но эти веса не используются. Для целевой метрики macro-F1 логичнее было бы выбирать чекпойнт по ней (или по компромиссу).
2. **Разница между LSTM, GRU и CustomGRU по macro-F1 мала и статистически хрупка.** CustomGRU (0.8270) лучше GRU (0.8225) на 0.0045 и LSTM (0.8203) на 0.0067, а тестовые множества редких классов содержат 13–15 объектов: одна ошибка меняет recall класса на 7–8 п.п. и macro-F1 на ~0.005–0.01. Утверждение «CustomGRU лучше» корректно только как факт данного запуска/разбиения, а не как устойчивый вывод о превосходстве архитектуры.
3. **CustomGRU проверен только по прямому проходу**, на одном случайном входе `(8, 15, 100)` в `float64`, и только относительно `outputs`/`h_n`. Градиенты не сравнивались (хотя они вычисляются автоградом PyTorch из тех же операций, и ошибка в формулах прямого прохода — главный риск). Проверка не покрывает `h_0 != None`, разные `T`, `batch_size=0` и т.п.
4. **Скорость CustomGRU.** 152.37 с против 11.62 с у GRU — ~13× медленнее из-за Python-цикла по шагам; для продакшена/больших данных такая реализация не годится, это учебный код. Кроме того, `elapsed_sec` включает всё время цикла обучения (включая eval на val и deepcopy), но не `load_state_dict(best_state)`.
5. **Паддинг не оптимизирован.** Рекуррентные слои обрабатывают `<PAD>`-позиции (до `T = max_len` в батче), хотя они не используются в ответе; `pack_padded_sequence` не применяется. Это не влияет на качество (благодаря `lengths-1`), но тратит вычисления, особенно при большом разбросе длин в батче.
6. **Утечка/предобучение эмбеддингов.** SkipGram-эмбеддинги ЛР1 обучены на всех 25 000 документах, включая те, что затем попали в val/test. Метки классов при обучении эмбеддингов не использовались (это unsupervised pretraining), но формально тестовые тексты участвовали в построении представлений; для честной оценки «на совершенно новых данных» следовало бы обучать эмбеддинги только на train-части (или как минимум оговорить это).
7. **Потери при предобработке.** OOV-леммы молча отбрасываются; 12 документов стали пустыми и исключены (24988 из 25000); 94.0% токенов сохранено (с учётом обрезки до 64); хвосты длинных документов >64 токенов теряются. Удалённые стоп-слова могут иногда нести слабую категориальную информацию, но в целом это стандартная чистка.
8. **Порог `patience=2` у планировщика и `patience=5` у early stopping — разные вещи**, и планировщик использует внутренние пороги PyTorch (по умолчанию `threshold=1e-4`, `threshold_mode='rel'`), а early stopping — абсолютный `1e-4`. В историях lr снижается после 3-й подряд эпохи без улучшения (например, RNN на 8-й, 16-й), что соответствует `ReduceLROnPlateau` с `patience=2` (снижение при `num_bad_epochs > patience`).
9. **Нет полной детерминированности.** `set_seed` фиксирует seed, но не включает `torch.backends.cudnn.deterministic=True` / `benchmark=False` и не фиксирует `PYTHONHASHSEED`; на GPU побитовое совпадение прогонов не гарантировано. Кроме того, `train_loss` в логах усредняется по эпохе в режиме train (с dropout, веса меняются), а `val_loss` — в `eval()`; сравнивать их напрямую как одну и ту же величину нельзя, хотя gap показателен.
10. **`test_predictions.npz` хранит вероятности в `float32`**, а `assert` суммы 1 проверялся в `float64` до сохранения; при чтении `.npz` суммы строк могут быть 0.99999964…1.0000004 — это нормально.
11. **Некоторые детали markdown не совпадают с кодом/данными формально:** в ячейке 23 упомянут порог «`max diff < 1e-5`», тогда как фактический `assert` — `< 1e-10` (и реально ~1e-16); в ячейке 23 к хуже распознаваемым отнесены «водоснабжение, подвалы, кровля», но по факту у CustomGRU F1 «Водоснабжения» 0.878 (нормально), а худшие — «Центральное отопление» (0.638), «Фасад» (0.690), «Состояние рекламных конструкций» (0.743), «Нарушение порядка…» (0.759). Также фраза «у всех моделей одинаковое число параметров (кроме типа рекуррентного слоя)» верна лишь для embedding+головы: рекуррентная часть у RNN/LSTM/GRU различается.
12. **Мелкие особенности кода:** в `train_model` `best_state = copy.deepcopy(model.state_dict())` копирует тензоры на устройство модели (GPU) — для 4 моделей приемлемо, но занимает память; в `evaluate` при `criterion=None` возвращается `loss=0.0`; в пробной ячейке 12 переменная `_` получает `yb.to(device)`, но не используется; `Counter` импортирован, но не используется; `NUM_CLASSES` дважды определяется (15, затем `len(class_names)=15`); `class_names` в `metrics.json` — алфавитный порядок `LabelEncoder`, а не порядок частоты.
13. **Что можно улучшить (рекомендации, не факты эксперимента):** выбирать чекпойнт по `val_macro_f1`; использовать `pack_padded_sequence` или сортировку по длине; добавить внимание/пулинг по состояниям вместо только последнего; перейти на предобученные трансформеры (ruBERT) или хотя бы быстрый `nn.GRU`; для редких классов — кросс-валидацию/несколько сидов и доверительные интервалы; попробовать иные веса классов/focal loss; аккуратно обработать OOV и длинные тексты.

---

## 8. Краткая шпаргалка (для быстрого повторения)

1. **Задача:** 15 классов обращений жильцов, подвыборка 25 000 (та же, что в ЛР1), после чистки 24 988 документов; split 70/15/15 стратифицированно: train 17 491, val 3 748, test 3 749.
2. **Данные:** «Благоустройство» 58.4% корпуса, «Содержание МКД» ~24%, «Подвалы» 0.35%; поэтому accuracy/weighted-F1 высокие, а macro-F1 — главная метрика.
3. **Предобработка:** lower, `ё→е`, регулярка `[а-я]+`, стоп-слова (обычные + доменные `просьба/прошу/...`), `pymorphy3`-лемматизация с `lru_cache`, длина ≥2, OOV пропускаются.
4. **Эмбеддинги:** SkipGram ЛР1 `(5254, 100)`, строка 0 — `<PAD>` (нули), словарь 5255; `nn.Embedding.from_pretrained(..., freeze=False, padding_idx=0)` — дообучаются, `<PAD>` не обновляется.
5. **Dynamic padding:** `PetitionDataset` хранит обрезанные до 64 последовательности; `collate_petitions` паддит до максимума в батче (`pad_sequence(batch_first=True)`), возвращает `x (B,T)`, `lengths (B,)`, `y (B,)`.
6. **Many-to-one:** `outputs, h_n = rnn(emb)`; берётся `outputs[arange(B), lengths-1]` → `(B,128)` → голова `Linear(128→64)→ReLU→Dropout(0.3)→Linear(64→15)` → логиты `(B,15)`. `h_n` не используется, потому что после паддингов он «загрязнён».
7. **Архитектуры:** RNN (`tanh`) 564 171 параметр; LSTM 652 491; GRU 623 051; CustomGRU 623 051. Embedding 525 500 и голова 9 231 общие; различается рекуррентный слой (RNN 29 440, LSTM 117 760, GRU/CustomGRU 88 320).
8. **CustomGRU:** свои параметры `weight_ih_l0 (3H,D)`, `weight_hh_l0 (3H,H)`, `bias_ih_l0`, `bias_hh_l0`; порядок вентилей `(r, z, n)`; `r=sigmoid(x_r+h_r)`, `z=sigmoid(x_z+h_z)`, `n=tanh(x_n+r*h_n)`, `h=(1-z)*n+z*h`; возвращает `outputs (B,T,H)` и `h_n (1,B,H)`.
9. **Проверка CustomGRU:** копирование весов из `nn.GRU`, `float64`, вход `(8,15,100)`; фактические расхождения `9.44e-16` (outputs) и `3.33e-16` (h_n), `assert < 1e-10`; в `float32` на GPU ~`1e-4` — нормально из-за порядка суммирования/TF32.
10. **Функция потерь:** `CrossEntropyLoss(weight=class_weights)` принимает логиты; формула $-w_y z_y + w_y \log\sum_c e^{z_c}$, усреднение по батчу; `softmax` только для вероятностей и проверки суммы 1.
11. **Веса классов:** `w = sqrt(N/(C·n_c))`, затем нормировка к среднему 1, только по train; разброс 0.135 («Благоустройство») … 1.743 («Подвалы»), отношение ~12.9 вместо ~167 у обратной частоты.
12. **Обучение:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `zero_grad(set_to_none=True)` перед каждым батчем, `clip_grad_norm_(1.0)` после `backward()`, `Dropout(0.2)` на эмбеддингах и `Dropout(0.3)` в голове, `ReduceLROnPlateau(factor=0.5, patience=2)`, early stopping `patience=5` по `val_loss` с допуском `1e-4`; после обучения загружается `best_state`.
13. **Фактические результаты на тесте:** RNN acc 0.9021 / macro-F1 0.7693 / loss 0.5231 / 19.56 с; LSTM 0.9162 / 0.8203 / 0.4083 / 13.11 с; GRU 0.9154 / 0.8225 / 0.4040 / 11.62 с; CustomGRU 0.9157 / **0.8270** / 0.4056 / 152.37 с. Лучшая по macro-F1 — CustomGRU (выбрана автоматически), самая быстрая — GRU.
14. **Почему CustomGRU лучший, но медленный:** разница с GRU по macro-F1 всего 0.0045 (в пределах шума малых классов), а по скорости он в ~13 раз медленнее из-за Python-цикла по временным шагам вместо cuDNN-ядра `nn.GRU`.
15. **Ошибки:** 316 из 3749; основные — «Благоустройство» ↔ «Содержание МКД» (69 и 50), «Фасад» → «Содержание МКД» (17) / «Благоустройство» (12), мелкие «уличные/рекламные» классы уходят в «Благоустройство»; худшие F1 у CustomGRU — «Центральное отопление» 0.638, «Фасад» 0.690, «Состояние рекламных…» 0.743.
