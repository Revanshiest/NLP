# Практическая задача №2: подробное объяснение кода для защиты
**Проект:** `NLP/practice2_attention/practice2_attention.ipynb`  
**Задача:** реализовать attention-слой для классической RNN/LSTM/GRU, встроить его в классификатор обращений жильцов и сравнить с baseline из ЛР2.  
**Что разобрано:** все 19 ячеек ноутбука (9 кодовых и 10 markdown), `results/metrics_attention.json`, `results/comparison_attention_vs_baseline.csv`, `results/histories_attention.json`, `results/test_predictions_attention.npz`, графики `fig01`–`fig03`, а для сверки — `lab2/02_rnn_text_classification.ipynb` и `lab2/results/metrics.json`.

Цель документа — не пересказать ноутбук, а дать связное объяснение: **что именно делает каждая строка, зачем она нужна, какие размерности получаются и что реально показали эксперименты**. Отдельно разобраны честные ограничения результата: все три модели с вниманием немного уступили baseline по accuracy и F1, поэтому на защите нужно говорить не о «росте качества», а о реализованном механизме, корректности слоя, сравнении и интерпретации.

---

## 1. Карта ноутбука
Нумерация ячеек ниже — это индексы в JSON ноутбука (отсчёт с нуля).

| Раздел | Ячейки | Содержание |
|---|---|---|
| Заголовок и постановка | md 0 | Формула из задания: `e_i = h_i^T h_n`, `α = softmax(e)`, `c = [h_n | Σ α_i h_i]` |
| 0. Импорт и настройка | md 1, code 2 | Импорты, константы, `set_seed`, выбор устройства, пути, создание папок |
| 1. Данные и эмбеддинги | md 3, code 4 | Загрузка `Petitions.csv`, подвыборка, лемматизация, SkipGram из ЛР1, split, проверка `y_test`, веса классов, `Dataset`/`DataLoader` |
| 2. Attention-слой | md 5, code 6 | Класс `DotProductAttention`, ручной тест слоя на случайном тензоре |
| 3. Модели с вниманием | md 7, code 8 | Класс `AttentionClassifier`, проверка формы выхода и числа параметров |
| 4. Обучение и оценка | md 9, code 10 | `evaluate`, `train_model`, цикл обучения RNN/LSTM/GRU, сохранение моделей и историй |
| 4.1. Кривые обучения | md 11, code 12 | График `fig01_attention_loss_curves.png` |
| 5. Метрики и сравнение | md 13, code 14, code 15 | Тестовые метрики, сравнение с ЛР2, CSV/JSON/NPZ, график `fig02_comparison_baseline_vs_attention.png` |
| 6. Интерпретация внимания | md 16, code 17 | Выбор трёх примеров, вывод топ-10 токенов по `α`, график `fig03_attention_weights_example.png` |
| 7. Выводы | md 18 | Итоги и заготовка ответов на вопросы для защиты |

Среда выполнения из вывода ноутбука: PyTorch `2.5.1+cu124`, CUDA, GPU NVIDIA GeForce RTX 3060.

---

## 2. Идеи и математика
### 2.1. Baseline ЛР2: почему последнее состояние — узкое место
В ЛР2 каждая модель была **many-to-one** классификатором:

1. Текст кодируется последовательностью индексов `x_1, ..., x_T`.
2. Эмбеддинги `emb` формы `(B, T, 100)` подаются в RNN/LSTM/GRU.
3. Рекуррентный слой возвращает `outputs` формы `(B, T, H)` — скрытое состояние после каждого шага — и финальное состояние.
4. Классификатор получал **только одно состояние** — выход на последнем реальном токене:
   `last_real = outputs[batch_idx, lengths - 1]`, форма `(B, H)`, где `H = 128`.
5. Далее шёл `head: Linear(128 → 64) → ReLU → Dropout(0.3) → Linear(64 → 15)`.

Проблема такого подхода: вектор фиксированной длины `H = 128` должен «упаковать» весь документ. Для простой RNN информация из начала последовательности постепенно затухает; даже LSTM/GRU с вентилями не гарантируют, что редкий, но важный токен в начале длинного текста сохранится в `h_n` в удобном для классификатора виде. Это и есть **bottleneck** (узкое место): один вектор — и для всего текста, и для принятия решения.

### 2.2. Идея внимания
Attention не заменяет рекуррентную сеть, а добавляет к ней **механизм взвешенного «перечитывания» всех скрытых состояний**:

- каждое скрытое состояние `h_i` (позиция `i` текста) получает оценку `e_i`;
- оценки нормируются в вероятностное распределение `α_i` по реальным токенам;
- строится контекст — взвешенная сумма `context = Σ α_i h_i`;
- итоговое представление документа `c` объединяет финальное состояние `h_n` и контекст: `c = [h_n | context]`;
- именно `c` (размерность `2H = 256`) подаётся в полносвязный классификатор.

В коде роль `query` играет `h_n`, роль `key` и `value` одновременно — все `h_i`. В отличие от трансформера, здесь нет обучаемых матриц `W_Q, W_K, W_V`, нет нескольких голов и нет масштабирования на `sqrt(d)`: это простая dot-product attention с одним «запросом» от всей последовательности.

### 2.3. Формулы из задания и их соответствие коду
Для батча из `B` документов и максимальной длины `T`:

$$
h_i \in \mathbb{R}^{H},\qquad h_n = \text{outputs}[b,\, \text{lengths}[b]-1] \in \mathbb{R}^{H}
$$

$$
e_i = \langle h_i, h_n \rangle = h_i^\top h_n
$$

$$
\tilde e_i =
\begin{cases}
h_i^\top h_n, & i < \text{lengths}[b],\\
-\infty, & i \ge \text{lengths}[b]
\end{cases}
$$

$$
\alpha_i = \frac{\exp(\tilde e_i)}{\sum_{j=0}^{T-1}\exp(\tilde e_j)},
\qquad
\text{context} = \sum_{i=0}^{T-1}\alpha_i h_i
$$

$$
c = [\,h_n \;\|\; \text{context}\,] \in \mathbb{R}^{2H}
$$

Соответствие с кодом:

| Математика | Код в `DotProductAttention.forward` | Форма |
|---|---|---|
| `h_i` для всех позиций | `outputs` | `(B, T, H)` |
| `h_n` | `h_n = outputs[batch_idx, lengths - 1]` | `(B, H)` |
| `e_i = h_i^T h_n` | `scores = torch.bmm(outputs, h_n.unsqueeze(2)).squeeze(2)` | `(B, T)` |
| маска `<PAD>` | `scores = scores.masked_fill(~valid_mask, float("-inf"))` | `(B, T)` |
| `α_i` | `alpha = torch.softmax(scores, dim=1)` | `(B, T)` |
| `context = Σ α_i h_i` | `context = torch.bmm(alpha.unsqueeze(1), outputs).squeeze(1)` | `(B, H)` |
| `c = [h_n | context]` | `c = torch.cat([h_n, context], dim=1)` | `(B, 2H)` |

Для `H = 128` итоговая форма `c` — `(B, 256)`.

### 2.4. Почему `h_n` берётся как `outputs[b, lengths[b]-1]`
В PyTorch при вызове `self.rnn(emb)` без передачи длин сеть обрабатывает **все** `T` позиций батча, включая `<PAD>`. Возвращаемое состояние `h_n` от `nn.RNN/GRU/LSTM` — это состояние после последнего шага `T`, то есть после «просмотра» паддингов. Для батча с разной длиной это не одно и то же, что состояние на последнем реальном токене.

Поэтому в коде сознательно:

- игнорируется `h_n`, возвращённый рекуррентным слоем (для LSTM это вообще кортеж `(h_n, c_n)`, который здесь не нужен);
- берётся `outputs[b, lengths[b] - 1]` — выход ровно на последнем реальном токене документа.

Это важно по двум причинам:

1. **Согласованность с baseline ЛР2.** В ЛР2 классификатор тоже получал `outputs[batch_idx, lengths - 1]`. Значит, сравнение «с attention / без attention» не подменяет `h_n` паддинговым состоянием.
2. **Корректная маска.** Позиции `i >= lengths[b]` — это `<PAD>`; они не должны попадать в `h_n`, в `scores` и в `context`.

Для примера из теста слоя `lengths = [7, 5, 3, 1]` при `T = 7`:

- `h_n[0] = outputs[0, 6]`, `h_n[1] = outputs[1, 4]`, `h_n[2] = outputs[2, 2]`, `h_n[3] = outputs[3, 0]`;
- для третьего документа валидны позиции `0, 1, 2`, а `3..6` — паддинг, их `α` равны нулю.

### 2.5. Зачем маска `<PAD>` и почему именно `-inf` до softmax
После `nn.utils.rnn.pad_sequence` все документы в батче дополнены нулевыми индексами `PAD_IDX = 0` до длины самого длинного документа в батче. Эмбеддинг паддинга нулевой, но **скрытые состояния на позициях `<PAD>` не нулевые**: RNN продолжает пересчитывать состояние с учётом bias и рекуррентности, а LSTM/GRU — с учётом вентилей. Если не замаскировать эти позиции:

- они получат ненулевые `e_i` и, следовательно, ненулевые `α_i`;
- `context` начнёт включать «мусорные» состояния после конца документа;
- особенно сильно это проявится на коротких текстах, где доля паддинга велика.

Маска строится по длинам:

```python
valid_mask = torch.arange(T, device=outputs.device)[None, :] < lengths[:, None]
```

`arange(T)[None, :]` имеет форму `(1, T)`, `lengths[:, None]` — `(B, 1)`; сравнение даёт булеву матрицу `(B, T)`: `True` только для реальных токенов.

Ключевой приём: невалидным позициям присваивается `-inf` **до** softmax:

```python
scores = scores.masked_fill(~valid_mask, float("-inf"))
alpha = torch.softmax(scores, dim=1)
```

Почему не ноль до softmax? Потому что `exp(0) = 1`, и паддинг получил бы положительный вес. А `exp(-inf) = 0`, поэтому после нормировки вес паддинга равен ровно нулю, а сумма `α` по реальным токенам равна 1. Softmax вдоль `dim=1` (ось времени) нормирует веса **отдельно для каждого документа** батча.

### 2.6. Почему классификатор получает `2H = 256`
`c = torch.cat([h_n, context], dim=1)` склеивает два вектора длины `H = 128`:

- `h_n` — итоговое состояние, накопленное рекуррентно слева направо (как в baseline);
- `context` — взвешенную сумму всех реальных `h_i` с весами `α_i`.

Получается `2H = 256`. Это прямо соответствует формуле из задания `c = [h_n | Σ α_i h_i]`. Классификатор не выбирает «только контекст» и не суммирует `h_n` с контекстом покомпонентно, а получает оба вектора и сам учится использовать их координаты. Цена: первый слой `head` теперь `Linear(256 → 64)` вместо `Linear(128 → 64)`, то есть +8192 параметра на архитектуру (подробный расчёт — в разделе 3.7).

---

## 3. Подробный разбор кода
### 3.1. Константы, seed, устройство и пути (code 2)
```python
RANDOM_STATE = 42
N_DOCS = 25_000
MAX_LEN = 64
BATCH_SIZE = 128
EMBEDDING_DIM = 100
HIDDEN_DIM = 128
EPOCHS = 18
PATIENCE = 5
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
PAD_IDX = 0
```

- `set_seed()` фиксирует `random`, `numpy`, `torch.manual_seed` и CUDA-генераторы — для воспроизводимости.
- `device = cuda if available else cpu`; все тензоры и модели переносятся на `device`.
- `ROOT` определяется так: если текущая папка называется `practice2_attention`, корнем считается родительская папка, иначе текущая. Это позволяет запускать ноутбук из корня проекта или из папки задачи.
- `DATA_DIR = ROOT / "data"`, `LAB2_DIR = ROOT / "lab2" / "results"`, `OUT_DIR = ROOT / "practice2_attention" / "results"`, подпапки `figures` и `models` создаются автоматически.

### 3.2. Данные и предобработка (code 4)
Конвейер намеренно повторяет ЛР2, чтобы сравнение было честным.

1. **Подвыборка.** `petitions = pd.read_csv(DATA_DIR / "Petitions.csv")`; `docs_df = petitions.sample(n=N_DOCS, random_state=RANDOM_STATE).reset_index(drop=True)` — те же 25 000 документов и тот же `random_state=42`, что в ЛР2.
2. **Очистка текста.**
   - `TOKEN_RE = re.compile(r"[а-я]+")` — только кириллические последовательности; цифры, латиница и пунктуация отбрасываются.
   - текст приводится к нижнему регистру, `ё` заменяется на `е`;
   - удаляются слова короче 2 символов и стоп-слова (`STOPWORDS_RU` + доменные `EXTRA_STOPWORDS`: «просьба», «прошу», «пожалуйста», «нужно», «надо» и т.п.);
   - лемматизация через `pymorphy3.MorphAnalyzer()`, результат `morph.parse(word)[0].normal_form` кэшируется `@functools.lru_cache(maxsize=None)`;
   - после лемматизации повторно проверяются длина и стоп-слова.
3. **Эмбеддинги SkipGram из ЛР1.**
   - `meta = pd.read_csv(LAB1_EMB_DIR / "words_metadata.tsv", sep="\t")` — 5254 слова;
   - `skipgram_vectors = np.loadtxt(.../words_skipgram_full.tsv, ...)` — матрица `(5254, 100)`;
   - `word2idx = {w: i + 1 ...}` — индексы с 1, `PAD_IDX = 0`;
   - `VOCAB_SIZE = len(word2idx) + 1 = 5255`;
   - `embedding_matrix` формы `(5255, 100)` заполняется нулями, строки `1:` копируются из SkipGram. Нулевая строка — `<PAD>`.
4. **Кодирование и фильтрация.**
   - `encoded_docs = [[word2idx[t] for t in doc if t in word2idx] for doc in tokenized_docs]` — OOV-токены пропускаются;
   - `keep_mask = np.array([len(d) > 0 for d in encoded_docs])` — удаляются документы, в которых не осталось ни одного известного токена;
   - `X_all` — объектный numpy-массив переменных списков; `y_all` получается `LabelEncoder` по `reason_category` отфильтрованных документов, `class_names = le.classes_.tolist()`, `NUM_CLASSES = 15`.
   - В ноутбуке напечатано: **документов 24988**, классов 15.
5. **Стратифицированное разбиение 70/15/15.**
   - первый `train_test_split(..., test_size=0.30, stratify=y_all, random_state=42)` отделяет train от временной части;
   - второй `train_test_split(..., test_size=0.50, stratify=y_temp, random_state=42)` делит временную часть пополам на val и test;
   - фактические размеры: **train = 17491, val = 3748, test = 3749**.
6. **Проверка совпадения с ЛР2.**

```python
lab2 = np.load(LAB2_DIR / "test_predictions.npz")
assert np.array_equal(lab2["y_true"], y_test), "Тестовая выборка не совпадает с ЛР2!"
```

Сравниваются истинные метки тестовой выборки: если порядок документов и метки совпали, значит, тестовая выборка та же и метрики можно сопоставлять напрямую. Вывод ноутбука: `OK: y_test совпадает с ЛР2`. Замечание: проверяется только `y_true`, а не сами `X_test`; равенство `X_test` следует из того, что весь конвейер детерминирован и повторяет ЛР2 (тот же файл, `random_state`, код предобработки, split).

### 3.3. Веса классов
```python
train_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float64)
cw = np.sqrt(len(y_train) / (NUM_CLASSES * train_counts))
cw = cw / cw.mean()
class_weights = torch.tensor(cw, dtype=torch.float32, device=device)
```

- Считаются **только по train**, чтобы не было утечки информации из val/test.
- Формула `sqrt(len(train) / (NUM_CLASSES * count_c))` — смягчённый обратно-частотный вес: если класс в `k` раз меньше среднего, его вес больше в `sqrt(k)` раз, а не в `k` раз. Это уменьшает дисбаланс (крупнейший класс «Благоустройство» занимает больше половины корпуса), но не приводит к полному «раздуванию» редких классов.
- Нормировка на среднее делает средний вес равным 1.
- Те же веса используются в `nn.CrossEntropyLoss(weight=class_weights)` при обучении и при вычислении `test_loss`, что совпадает с ЛР2.

### 3.4. `PetitionDataset` и `collate_petitions`
```python
class PetitionDataset(Dataset):
    def __init__(self, docs, labels):
        self.sequences = [torch.tensor(list(doc[:MAX_LEN]), dtype=torch.long) for doc in docs]
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.sequences[idx], self.labels[idx]
```

- Каждый документ обрезается до `MAX_LEN = 64` токенов; `X_test[idx]` для интерпретации — это уже обрезанный список индексов, поэтому длины в интерпретации ≤ 64.
- `collate_petitions` для батча считает `lengths` (длины до паддинга), затем `nn.utils.rnn.pad_sequence(..., batch_first=True, padding_value=0)` дополняет последовательности нулями до `T_max` этого батча.
- `DataLoader`: train — `batch_size=128, shuffle=True`; val и test — `batch_size=256, shuffle=False`; везде `collate_fn=collate_petitions`, `pin_memory=True`.
- Паддинг динамический: `T` меняется от батча к батчу, но `DotProductAttention` работает с любым `T`.

### 3.5. `DotProductAttention.forward` — построчный разбор (code 6)
```python
class DotProductAttention(nn.Module):
    """Внимание по скалярному произведению скрытых состояний с финальным состоянием h_n."""

    def forward(self, outputs: torch.Tensor, lengths: torch.Tensor):
        B, T, H = outputs.shape
        batch_idx = torch.arange(B, device=outputs.device)
        h_n = outputs[batch_idx, lengths - 1]                              # (B, H)
        scores = torch.bmm(outputs, h_n.unsqueeze(2)).squeeze(2)          # (B, T): e_i = h_i^T h_n
        valid_mask = torch.arange(T, device=outputs.device)[None, :] < lengths[:, None]
        scores = scores.masked_fill(~valid_mask, float("-inf"))
        alpha = torch.softmax(scores, dim=1)                              # (B, T), нули на <PAD>
        alpha = torch.nan_to_num(alpha, nan=0.0)                          # защита от полностью пустых строк
        context = torch.bmm(alpha.unsqueeze(1), outputs).squeeze(1)       # (B, H): сумма alpha_i h_i
        c = torch.cat([h_n, context], dim=1)                              # (B, 2H): [h_n | context]
        return c, alpha
```

По строкам:

1. **`B, T, H = outputs.shape`** — `outputs` приходит от `self.rnn(emb)` и имеет форму `(batch, время, hidden)`. В проекте `B` — размер батча (128 в train, 256 в val/test), `T ≤ 64`, `H = 128`. Для LSTM `outputs` — это скрытые состояния `h_t` со всех шагов, а не ячейки памяти `c_t`; последний размер всё равно `H = 128` (сеть однонаправленная).
2. **`batch_idx = torch.arange(B, device=outputs.device)`** — индексы `[0, 1, ..., B-1]` на том же устройстве, что и `outputs`, чтобы advanced indexing работал и на GPU.
3. **`h_n = outputs[batch_idx, lengths - 1]`** — для каждого элемента батча берётся срез `outputs[b, lengths[b]-1]`. Результат — `(B, H)`. Это последний реальный токен; паддинги в `h_n` не попадают. Если длина равна 1, берётся позиция 0.
4. **`scores = torch.bmm(outputs, h_n.unsqueeze(2)).squeeze(2)`** — вычисление `e_i = h_i^T h_n` сразу для всего батча:
   - `outputs`: `(B, T, H)`;
   - `h_n.unsqueeze(2)`: `(B, H, 1)`;
   - `torch.bmm` — batched matrix multiplication: для каждого `b` матрица `(T, H)` умножается на `(H, 1)`, получается `(T, 1)`;
   - итог `(B, T, 1)`, после `squeeze(2)` — `(B, T)`.
   - `bmm` здесь вместо цикла/`einsum` потому что это одна батчевая операция на GPU; эквивалент: `torch.einsum("bth,bh->bt", outputs, h_n)`.
5. **`valid_mask = torch.arange(T, ...)[None, :] < lengths[:, None]`** — булева маска `(B, T)`, `True` на реальных токенах. `arange(T)` — `(1, T)`, `lengths[:, None]` — `(B, 1)`, broadcasting даёт `(B, T)`.
6. **`scores = scores.masked_fill(~valid_mask, float("-inf"))`** — на паддингах `-inf`. `~valid_mask` инвертирует булеву маску: `True` там, где позиция невалидна. `masked_fill` не меняет форму.
7. **`alpha = torch.softmax(scores, dim=1)`** — softmax по времени `T` для каждого документа отдельно. Для валидных позиций сумма `α` равна 1, для паддингов `exp(-inf) = 0`. Форма `(B, T)`.
8. **`alpha = torch.nan_to_num(alpha, nan=0.0)`** — страховка: если бы у какого-то документа длина была 0, все `scores` в строке оказались бы `-inf`, и `softmax` вернул бы `NaN`. `nan_to_num` заменяет `NaN` на 0. В этом датасете пустые документы отфильтрованы `keep_mask`, поэтому на практике ветка не срабатывает; тест слоя тоже использует длины ≥ 1. Важно: для нулевой длины это лечит только `alpha`, но `h_n = outputs[b, -1]` взял бы последний паддинг — то есть нулевые длины всё равно нельзя допускать.
9. **`context = torch.bmm(alpha.unsqueeze(1), outputs).squeeze(1)`** — взвешенная сумма:
   - `alpha.unsqueeze(1)`: `(B, 1, T)`;
   - `outputs`: `(B, T, H)`;
   - `bmm`: `(B, 1, T) × (B, T, H) → (B, 1, H)`, после `squeeze(1)` — `(B, H)`;
   - по компонентам: `context[b, d] = Σ_i alpha[b, i] * outputs[b, i, d]`. Так как `α_i ≥ 0` и `Σ α_i = 1` по реальным токенам, `context` — выпуклая комбинация скрытых состояний.
10. **`c = torch.cat([h_n, context], dim=1)`** — конкатенация по признакам: `(B, H)` и `(B, H)` → `(B, 2H) = (B, 256)`. Первые 128 координат — `h_n`, последние 128 — `context`.
11. **`return c, alpha`** — слой возвращает и итоговый вектор, и веса внимания. `alpha` нужна для интерпретации; в обучении она не используется как отдельный лосс.

**Есть ли у слоя обучаемые параметры?** Нет: в `DotProductAttention` нет ни одного `nn.Parameter` и ни одного параметрического подмодуля. Но это не значит, что слой «не обучается»: `α` дифференцируемо зависит от `h_i` и `h_n`, а `context` — от `α` и `h_i`. Градиенты от `CrossEntropyLoss` текут через `c` в `head`, затем в `context`/`h_n`, через `softmax` и `bmm` обратно в рекуррентный слой и эмбеддинги. Внимание здесь — дифференцируемый pooling, а не отдельный набор весов.

### 3.6. Тесты attention-слоя (code 6)
```python
attention = DotProductAttention().to(device)
with torch.no_grad():
    test_out = torch.randn(4, 7, 16, device=device)
    test_len = torch.tensor([7, 5, 3, 1], device=device)
    c_test, a_test = attention(test_out, test_len)
```

Проверяются четыре инварианта:

1. **Формы.** `c` имеет форму `(4, 32)` (`B=4`, `2H=32` при `H=16`), `alpha` — `(4, 7)`. В ноутбуке напечатано `c: (4, 32) | alpha: (4, 7)`.
2. **Нормировка.** `a_test.sum(dim=1)` близка к 1: напечатаны значения `[1.0000001, 0.99999994, 1.0, 1.0]`; assert `torch.allclose(..., torch.ones(4), atol=1e-5)`.
3. **Маскирование.** Для третьего документа длины 3 позиции `3..6` — паддинг; напечатано `Веса на <PAD> для длины 3: [0.0, 0.0, 0.0, 0.0]`; assert сравнивает их с нулями (`atol=1e-7`).
4. **Структура `c`.** Первая половина `c` должна совпадать с `h_last = test_out[arange(4), test_len - 1]`: напечатано `Макс. отличие первой половины c от h_n: 0.0`; assert `atol=1e-6`.

Итог: `Attention-слой корректен: веса нормированы, <PAD> замаскирован, c = [h_n | context].` Тест не проверяет отдельно численное значение `context` (это можно сделать вручную через `einsum` или для длины 1: тогда `α=[1]`, `context=h_0`, `c=[h_0|h_0]`) и не проверяет градиенты, но покрывает основные инварианты формулы.

### 3.7. `AttentionClassifier` (code 8)
Аргументы: `cell_type` (`"RNN"`, `"LSTM"`, `"GRU"`), `embedding_matrix` (матрица 5255×100), `hidden_dim=128`, `num_classes=15`, `dropout=0.3`.

Слои:

- `nn.Embedding.from_pretrained(emb_tensor, freeze=False, padding_idx=0)` — инициализация SkipGram-векторами из ЛР1, дообучение разрешено (`freeze=False`). `padding_idx=0` закрепляет нулевую строку `<PAD>` (её градиент не обновляется).
- `nn.Dropout(0.2)` на эмбеддингах — как в ЛР2.
- Рекуррентный слой: `input_size=100`, `hidden_size=128`, `batch_first=True`; для RNN явно `nonlinearity="tanh"`; LSTM/GRU — стандартные настройки PyTorch.
- `self.attention = DotProductAttention()` — без параметров.
- `self.head`: `Linear(2*128=256 → 64) → ReLU → Dropout(0.3) → Linear(64 → 15)`. Возвращаются **логиты**, а не вероятности; `CrossEntropyLoss` сам делает численно устойчивый `log_softmax`.

`forward`:

```python
def forward(self, x: torch.Tensor, lengths: torch.Tensor, return_attention: bool = False):
    emb = self.emb_dropout(self.embedding(x))
    outputs, h_n = self.rnn(emb)
    c, alpha = self.attention(outputs, lengths)
    logits = self.head(c)
    if return_attention:
        return logits, alpha
    return logits
```

- `x` — `(B, T)` индексов; `lengths` — `(B,)`; после эмбеддинга `(B, T, 100)`.
- `outputs` — `(B, T, 128)`, `h_n` от рекуррентного слоя не используется.
- `c` — `(B, 256)`, `alpha` — `(B, T)`.
- `return_attention=False` по умолчанию: в обучении и `evaluate` возвращаются только логиты `(B, 15)`. При `return_attention=True` (интерпретация в code 17) возвращается пара `(logits, alpha)`.

**Отличие от baseline ЛР2 (`RecurrentClassifier`):**

| Компонент | Baseline ЛР2 | `AttentionClassifier` |
|---|---|---|
| Эмбеддинги | SkipGram 100D, `freeze=False`, `padding_idx=0` | так же |
| Dropout эмбеддингов | 0.2 | 0.2 |
| Рекуррентный слой | RNN(tanh)/LSTM/GRU, H=128, `batch_first=True` | так же |
| Что идёт в классификатор | `last_real = outputs[b, lengths-1]` → `(B, 128)` | `c = [h_n | context]` → `(B, 256)` |
| `head` | `Linear(128→64) → ReLU → Dropout(0.3) → Linear(64→15)` | `Linear(256→64) → ReLU → Dropout(0.3) → Linear(64→15)` |
| Дополнительный слой | нет | `DotProductAttention` (без параметров) |
| Параметров (RNN/LSTM/GRU) | 564171 / 652491 / 623051 | 572363 / 660683 / 631243 (+8192) |

Проверка в code 8: для `AttentionClassifier("GRU", embedding_matrix)` на случайных индексах формы `(4, 10)` и длинах `[10, 7, 4, 1]` получены `logits (4, 15)`, `alpha (4, 10)`, число параметров **631 243** — совпадает с итоговым `metrics_attention.json` для GRU+Attention.

**Откуда 8192 дополнительных параметра.** Это разница только в первом линейном слое `head`:

- baseline: `128 * 64 + 64 = 8256` весов и смещений; второй слой `64 * 15 + 15 = 975`; итого `9231`;
- с attention: `256 * 64 + 64 = 16448`; плюс те же `975`; итого `17423`;
- разница: `17423 − 9231 = 8192`.

Полные параметры (при словаре 5254 слова + `<PAD>`, матрица эмбеддингов `5255 * 100 = 525500`):

| Архитектура | Эмбеддинги | Рекуррентный слой | `head` с attention | Всего с attention | Всего baseline |
|---|---:|---:|---:|---:|---:|
| RNN | 525500 | 29440 | 17423 | **572363** | 564171 |
| LSTM | 525500 | 117760 | 17423 | **660683** | 652491 |
| GRU | 525500 | 88320 | 17423 | **631243** | 623051 |

### 3.8. `evaluate` (code 10)
```python
def evaluate(model, loader, criterion=None):
    model.eval()
    ys, ps, logits_all = [], [], []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for xb, lens, yb in loader:
            ...
            logits = model(xb, lens)
            if criterion is not None:
                total_loss += criterion(logits, yb).item() * len(yb); total_n += len(yb)
            ys.append(yb.cpu().numpy()); ps.append(logits.argmax(dim=1).cpu().numpy()); logits_all.append(logits.cpu())
    y_true = np.concatenate(ys); y_pred = np.concatenate(ps)
    return total_loss / max(total_n, 1), accuracy_score(...), f1_score(..., average="macro", zero_division=0), y_true, y_pred, torch.cat(logits_all)
```

- `model.eval()` выключает dropout; `torch.no_grad()` не строит граф и экономит память/время.
- Логиты `(B, 15)`; `argmax(dim=1)` даёт предсказанные классы.
- Loss взвешивается по размеру батча: `criterion(logits, yb).item()` — средний weighted CE по батчу, умножается на `len(yb)`, затем делится на общее число примеров. Это честное среднее по выборке; `max(total_n, 1)` защищает от деления на 0.
- Возвращает `(loss, accuracy, macro_f1, y_true, y_pred, logits)`. `macro_f1` — среднее F1 по классам без учёта их размера; `zero_division=0` задаёт F1=0 для классов без предсказаний.
- Если `criterion=None`, loss не считается и возвращается 0; в обучении всегда передаётся `criterion` с весами классов.

### 3.9. `train_model`, `zero_grad`, early stopping, сохранение (code 10)
- `set_seed()` вызывается **перед каждой архитектурой**; создаётся `AttentionClassifier(cell_type, embedding_matrix).to(device)`, `criterion = nn.CrossEntropyLoss(weight=class_weights)`, `optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)` (`lr=1e-3`, `wd=1e-4`, как в ЛР2) и `scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)` — LR уменьшается вдвое, если `val_loss` не улучшается 2 эпохи; `scheduler.step(val_loss)` вызывается после валидации.
- В историю пишутся `epoch`, `train_loss`, `val_loss`, `val_acc`, `val_macro_f1` (в ЛР2 ещё писался `lr`, здесь — нет).

Внутри эпохи:
```python
model.train(); running_loss, seen = 0.0, 0
for xb, lens, yb in train_loader:
    ...
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(xb, lens), yb)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    running_loss += loss.item() * len(yb); seen += len(yb)
train_loss = running_loss / seen
```
- **`optimizer.zero_grad(set_to_none=True)`** обязателен перед `backward()`: PyTorch **накапливает** градиенты в `.grad`, и без обнуления к градиенту текущего батча прибавлялись бы градиенты предыдущих. `set_to_none=True` не зануляет, а освобождает буферы (экономия памяти).
- `model.train()` включает dropout обратно после `evaluate`; `running_loss` делится на `seen`, то есть `train_loss` — среднее по примерам, а не по батчам.
- `clip_grad_norm_(model.parameters(), 1.0)` ограничивает глобальную норму градиентов единицей — защита от взрывных градиентов, типичных для RNN.

Критерий улучшения и early stopping (в коде без отдельного блока):
- `improved = val_loss < best_val_loss - 1e-4` — улучшением считается снижение `val_loss` хотя бы на `1e-4` (защита от шума).
- При улучшении сохраняются `best_val_loss`, `best_epoch`, `bad_epochs = 0` и `best_state = copy.deepcopy(model.state_dict())`; иначе `bad_epochs += 1`.
- При `bad_epochs >= patience` (`patience=5`) цикл прерывается; после цикла всегда вызывается `model.load_state_dict(best_state)`, то есть загружаются лучшие веса по **validation loss**, а не по accuracy или macro-F1. В историю добавляются `best_epoch` и `elapsed_sec`.

Сохранение:
```python
for cell_type in ["RNN", "LSTM", "GRU"]:
    model, history = train_model(cell_type)
    torch.save({"state_dict": model.state_dict(), "cell_type": cell_type, "history": history},
               MODEL_DIR / f"{cell_type.lower()}_attention.pt")
```
Сохраняются `rnn_attention.pt`, `lstm_attention.pt`, `gru_attention.pt` (state_dict + тип + история); после цикла `histories_attention.json` записывается один раз. Фактические результаты обучения:

| Модель | Эпох пройдено | Лучшая эпоха | Лучший `val_loss` | `val_acc` / `val_macro_f1` на лучшей эпохе | Время, с |
|---|---:|---:|---:|---|---:|
| RNN+Attention | 13 (early stop) | 8 | 0.5738 | 0.8949 / 0.7257 | 16.3 |
| LSTM+Attention | 12 (early stop) | 7 | 0.4021 | 0.9047 / 0.7820 | 17.7 |
| GRU+Attention | 10 (early stop) | 5 | 0.3896 | 0.9077 / 0.7724 | 12.8 |

Важный нюанс: на эпохе 10 у LSTM+Attention `val_acc=0.9205`, `val_macro_f1=0.8172`, но `val_loss=0.4711`; у GRU+Attention на эпохе 10 `val_acc=0.9157`, `val_macro_f1=0.8234`, но `val_loss=0.3998`. Поскольку чекпоинт выбирается по минимальному `val_loss`, загружены эпохи 7 и 5. Это особенность критерия early stopping, которая могла повлиять на итоговые метрики.

### 3.10. Метрики, сравнение и сохранение артефактов (code 14)
1. Из `lab2/results/metrics.json` читаются baseline-метрики RNN, LSTM, GRU (ключ `"metrics"`). `CustomGRU` в сравнение не входит.
2. `criterion_eval = nn.CrossEntropyLoss(weight=class_weights)` — тот же weighted CE, что при обучении.
3. Для каждой обученной модели: `evaluate(model, test_loader, criterion_eval)` → `test_loss, accuracy, macro_f1, y_true, y_pred, logits`.
4. Дополнительно считаются `macro_precision`, `macro_recall`, `weighted_f1`; `probs = softmax(logits)` вычисляется, но в этом ноутбуке дальше не используется и не сохраняется.
5. Формируется `comparison` с колонками «без attn / с attn / Δ»; печатается таблица; сохраняется `comparison_attention_vs_baseline.csv` (UTF-8 с BOM).
6. `metrics_attention.json` содержит два блока: `"attention"` (RNN/LSTM/GRU с метриками, `best_epoch`, `elapsed_sec`, `n_params`) и `"baseline_lab2"` (только RNN/LSTM/GRU из ЛР2).
7. `test_predictions_attention.npz` содержит `y_true` (3749) и `pred_RNN`, `pred_LSTM`, `pred_GRU` (по 3749).
8. `best_attn = max(attn_metrics, key=...["macro_f1"])` — лучшая модель с вниманием по macro-F1; в выводе это GRU (macro-F1 0.8103, accuracy 0.9101).

Важно: `best_attn` выбирается по **тестовой** macro-F1 только для визуализации/интерпретации, а не для выбора модели в честном эксперименте; метрики всех трёх моделей уже зафиксированы.

### 3.11. Графики
- **`fig01_attention_loss_curves.png`** (code 12): три подграфика для RNN/LSTM/GRU+Attention; сплошная линия — `train_loss`, пунктир — `val_loss`, вертикальная пунктирная линия — `best_epoch`. Видно переобучение: `train_loss` падает до 0.2875 (RNN), 0.1640 (LSTM), 0.1812 (GRU), а `val_loss` после лучшей эпохи растёт или колеблется. У RNN самая нестабильная валидационная кривая; LSTM/GRU сходятся быстрее, но также переобучаются.
- **`fig02_comparison_baseline_vs_attention.png`** (code 15): сгруппированные столбцы accuracy и macro-F1 для RNN/LSTM/GRU, светло-синие — baseline ЛР2, оранжевые — с вниманием; на столбцах подписаны значения, ось Y обрезана от 0.5 до 1.02. На обоих графиках оранжевые столбцы ниже синих для всех трёх архитектур.
- **`fig03_attention_weights_example.png`** (code 17): для самого длинного из трёх выбранных примеров (пример #15, 35 токенов) слева столбчатая диаграмма `α` по токенам, справа — текст с весами в квадратных скобках (округление до 0.01, показываются первые 35 токенов и не более 14 строк текстовой панели).

---

## 4. Сравнение с baseline ЛР2
### 4.1. Основная таблица
Значения округлены до 4 знаков; Δ = «с attention» − «без attention» (отрицательное Δ означает ухудшение).

| Модель | Accuracy без | Accuracy с | Δacc | Macro-F1 без | Macro-F1 с | Δmacro | Weighted-F1 без | Weighted-F1 с | Δweighted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 0.9021 | 0.8941 | −0.0080 | 0.7693 | 0.7241 | −0.0452 | 0.9047 | 0.8959 | −0.0087 |
| LSTM | 0.9162 | 0.9085 | −0.0077 | 0.8203 | 0.8036 | −0.0167 | 0.9164 | 0.9106 | −0.0058 |
| GRU | 0.9154 | 0.9101 | −0.0053 | 0.8225 | 0.8103 | −0.0122 | 0.9159 | 0.9112 | −0.0047 |

### 4.2. Loss, эпохи, параметры, время
| Модель | Test loss без | Test loss с | Δloss | Best epoch без → с | Параметров без → с | Время без → с, с |
|---|---:|---:|---:|---:|---:|---:|
| RNN | 0.5231 | 0.5710 | +0.0479 | 13 → 8 | 564171 → 572363 | 19.6 → 16.3 |
| LSTM | 0.4083 | 0.3977 | −0.0106 | 7 → 7 | 652491 → 660683 | 13.1 → 17.7 |
| GRU | 0.4040 | 0.3639 | −0.0401 | 6 → 5 | 623051 → 631243 | 11.6 → 12.8 |

### 4.3. Что показывают цифры
1. **Все три модели с attention уступили baseline по accuracy, macro-F1 и weighted-F1.** Ни у одной архитектуры нет прироста ни по одной из этих трёх метрик.
2. **Лучшая модель с вниманием — GRU+Attention:** accuracy `0.9101`, macro-F1 `0.8103`, weighted-F1 `0.9112`. Но baseline GRU имеет accuracy `0.9154` и macro-F1 `0.8225`, а baseline LSTM — accuracy `0.9162`. То есть лучшая attention-модель всё ещё ниже baseline GRU и baseline LSTM по accuracy и ниже baseline GRU по macro-F1.
3. **Сильнее всего пострадала RNN:** Δaccuracy −0.0080, Δmacro-F1 −0.0452 (самое большое падение), Δweighted-F1 −0.0087. У RNN+Attention вырос и test loss: 0.5231 → 0.5710 (+0.0479).
4. **У LSTM и GRU test loss снизился:** LSTM 0.4083 → 0.3977 (−0.0106), GRU 0.4040 → 0.3639 (−0.0401). При этом accuracy и F1 у них тоже ниже baseline. Loss и метрики по argmax-предсказаниям разошлись — это возможно (см. ниже).
5. **Δaccuracy в пересчёте на документы:** тест содержит 3749 примеров, поэтому Δ −0.0053 / −0.0077 / −0.0080 — это примерно 20 / 29 / 30 документов из 3749. Различия небольшие по абсолютной величине, но они систематически отрицательны для всех трёх архитектур.
6. **Precision/recall по классам (macro).** У LSTM и GRU с вниманием macro-recall вырос (LSTM 0.8451 → 0.8605, GRU 0.8491 → 0.8656), но macro-precision упал (LSTM 0.8109 → 0.7663, GRU 0.8118 → 0.7725), поэтому итоговый macro-F1 снизился. У RNN упали и precision (0.7492 → 0.7154), и recall (0.8038 → 0.7479). То есть модели с вниманием стали чаще «накрывать» редкие классы, но менее точно.
7. **Число параметров выросло ровно на 8192** у каждой архитектуры — из-за входа `head` `2H=256` вместо `H=128`. Сам `DotProductAttention` параметров не добавляет.
8. **Время обучения не является чистым сравнением:** модели останавливались на разных эпохах (RNN 13, LSTM 12, GRU 10), а baseline — на своих (лучшие эпохи 13/7/6, но число пройденных эпох в ЛР2 могло отличаться). Поэтому 16.3 с против 19.6 с у RNN или 17.7 с против 13.1 с у LSTM нельзя интерпретировать как «attention ускоряет/замедляет» без одинакового бюджета эпох и замера на одной машине.

### 4.4. Почему на коротких текстах выигрыш не проявился
Это ключевой вопрос защиты. Честный ответ состоит из нескольких причин, а не одной:

- **Тексты после предобработки короткие.** По выводам ЛР2 исходные обращения короткие (медиана около 7 слов), а после удаления стоп-слов и лемматизации медиана — порядка 5–7 лемм. При `MAX_LEN=64` большинство документов далеко от лимита. Для короткой последовательности последнее состояние `h_n` уже неплохо удерживает содержание; проблема «забывания начала длинного текста», для которой внимание особенно полезно, проявляется слабо. Примеры для интерпретации в code 17 специально отбираются с длиной ≥ 18 токенов — это хвост распределения, а не типичный документ.
- **Baseline LSTM/GRU уже сильные.** LSTM и GRU с вентилями хорошо справляются с короткими текстами; их accuracy 0.9162 и 0.9154, macro-F1 0.8203 и 0.8225. Baseline RNN слабее (macro-F1 0.7693), и именно у RNN+Attention самое большое падение macro-F1, но и здесь выигрыша нет.
- **Контекст часто дублирует `h_n`.** Запрос — сам `h_n`; веса `α_i` повышают состояния `h_i`, похожие на `h_n` по скалярному произведению. Взвешенная сумма таких состояний во многом повторяет информацию, уже содержащуюся в `h_n`, а `c = [h_n | context]` даёт классификатору две коррелированные половины. Это не гарантирует новой полезной информации.
- **Больше параметров — риск переобучения.** Вход `head` удвоен (256 вместо 128), добавлено 8192 параметра на архитектуру при 17 491 обучающем документе и 15 классах с редкими категориями. На кривых видно переобучение: `train_loss` продолжает падать, а `val_loss` после лучшей эпохи растёт.
- **Гиперпараметры и early stopping взяты из ЛР2 без подбора.** `EPOCHS=18`, `PATIENCE=5`, `LR=1e-3`, `DROPOUT=0.3`, архитектура `head` — всё как в baseline. Attention-модель могла бы требовать другого LR, dropout или числа эпох; это не проверялось. Кроме того, чекпоинт выбирается по `val_loss`, а не по `val_macro_f1`: у LSTM+Attention и GRU+Attention более поздние эпохи имели лучший `val_macro_f1`, но худший `val_loss` и не были загружены.
- **Один запуск с фиксированным seed.** Нет нескольких seed, доверительных интервалов и статистического теста; разница в 20–30 документах из 3749 может быть чувствительна к инициализации и порядку батчей. Нельзя утверждать, что attention «всегда ухудшает» модель, — корректно сказать: **в данном эксперименте и данном протоколе прироста не наблюдалось**.

### 4.5. Почему нельзя говорить о росте метрик
- По accuracy, macro-F1 и weighted-F1 **все три attention-модели ниже baseline**; ни одна метрика качества классификации не выросла.
- Снижение `test_loss` у LSTM и GRU — факт, но это **не рост метрик классификации**: weighted cross-entropy оценивает вероятности/уверенность с учётом весов классов, а accuracy и F1 считаются по `argmax`. Модель может лучше калиброваться по вероятностям, но чаще ошибаться на редких классах; у RNN loss при этом вырос (0.5231 → 0.5710), так что эффект неоднороден.
- Лучшая attention-модель (GRU: accuracy 0.9101, macro-F1 0.8103) не превосходит ни baseline GRU (0.9154 / 0.8225), ни baseline LSTM по accuracy (0.9162).
- Корректный вывод: **цель работы — реализовать и проверить слой — выполнена; гипотеза о приросте качества на этом наборе и с этими гиперпараметрами не подтвердилась.** Это отрицательный, но полноценный результат; его нужно защищать честно, объясняя причины и ограничения.

---

## 5. Интерпретация внимания
### 5.1. Как выбираются примеры (code 17)
Сначала в ноутбуке строится список `candidate_indices` из первых 100 примеров с `len >= 25`, но **дальше он нигде не используется** — это мёртвый код. Реальный отбор выглядит так:
```python
selected_idx = []
used_classes = set()
for idx in range(len(X_test)):
    if len(X_test[idx]) >= 18 and int(y_test[idx]) not in used_classes:
        selected_idx.append(idx); used_classes.add(int(y_test[idx]))
    if len(selected_idx) == 3:
        break
```
- Линейным проходом по тесту (в порядке `X_test`) берутся первые три документа длиной ≥ 18 с разными истинными классами. В результате выбраны примеры **#3, #15, #30**: «Благоустройство», «Содержание МКД», «Водоснабжение».
- Это не случайная выборка и не примеры с максимальной ошибкой; правило детерминированное и опирается на порядок тестовой выборки. По трём примерам нельзя делать статистические выводы о поведении модели в целом.
- `best_model = models[best_attn]` — это GRU+Attention; `best_model.eval()`. Для каждого примера тензор `ids` формы `(1, len)` и `lens` формы `(1,)`; `logits, alpha = best_model(ids, lens, return_attention=True)`; `pred = argmax`; `tokens = [idx2word.get(int(i), "?") ...]`; `top_pos = np.argsort(-alpha_np)[:10]` — индексы топ-10 токенов по убыванию веса.
- Для каждого примера печатаются истинный класс, предсказание, первые 45 токенов (в выводе они все короче), топ-10 токенов с весами и сумма весов по реальным токенам (во всех трёх примерах 1.0000).

### 5.2. Как читать веса `α`
`α` — распределение внимания по реальным токенам документа: `α_i ≥ 0`, `Σ α_i = 1` по валидным позициям, на `<PAD>` — нули. Вес `α_i` показывает, какую долю в `context = Σ α_i h_i` вносит скрытое состояние `h_i`. Чем больше `α_i`, тем сильнее соответствующее состояние похоже на `h_n` (больше скалярное произведение) и тем больше оно влияет на вектор `c`, а значит, и на логиты классификатора.

Важно: высокий `α_i` — это **не причинное объяснение** и не обязательно «самое важное слово» с точки зрения человека. Это лишь вес, который выучила конкретная модель при данном `h_n` и данном чекпоинте. Тем не менее веса полезны как диагностика: они показывают, на какие фрагменты текста модель опиралась при формировании контекста.

### 5.3. Фактические примеры и что в них видно
| Пример | Истина | Прогноз | Топ токенов по `α` |
|---|---|---|---|
| #3 | Благоустройство | Повреждения или неисправность элементов уличной инфраструктуры (ошибка) | люк 0.293, человек 0.153, лужа 0.130, принять 0.084, вынудить 0.061, мера 0.051, устранение 0.050, ходить 0.048, газон 0.047, ситуация 0.033 |
| #15 | Содержание МКД | Содержание МКД (верно) | чёрный 0.275, стена 0.129, загрузить 0.118, грязный 0.085, пятно 0.072, этаж 0.069, грязный 0.060, ограничение 0.042, количество 0.036, тк 0.027 |
| #30 | Водоснабжение | Водоснабжение (верно) | портиться 0.275, вода 0.257, холодный 0.134, гвс 0.084, выходить 0.051, душа 0.043, вода 0.043, стояк 0.035, строй 0.022, горячий 0.011 |

Интерпретация:

- **Пример #3 (ошибка).** Модель ошиблась, но внимание показывает, почему: наибольший вес у токена «люк» (0.293), затем «человек» и «лужа». «Люк» и «лужа» действительно относятся к уличной инфраструктуре/благоустройству, и модель отнесла обращение к близкому классу «Повреждения или неисправность элементов уличной инфраструктуры». Внимание объясняет решение модели, но не делает его правильным.
- **Пример #15 (верно, «Содержание МКД»).** Высокие веса получают тематические токены «чёрный» (0.275), «стена» (0.129), «грязный» (0.085), «пятно» (0.072), «этаж» (0.069) — это соответствует описанию грязной стены/потолка/подъезда, то есть классу содержания МКД. Но также высокие веса у «загрузить» (0.118), «ограничение» (0.042), «количество» (0.036), «тк» (0.027) — это служебные/шаблонные слова из текста обращения (вероятно, следы формы подачи с фото). Значит, внимание не является чисто семантическим: оно реагирует и на шаблонные фрагменты.
- **Пример #30 (верно, «Водоснабжение»).** Доминируют «портиться» (0.275), «вода» (0.257), «холодный» (0.134), «гвс» (0.084), «стояк» (0.035) — прямое попадание в тематику водоснабжения. При этом два вхождения «вода» получили разные веса: первое 0.257, второе 0.043. Это нормально: `h_i` зависит от контекста позиции, поэтому одинаковые токены в разных местах имеют разные скрытые состояния и разные веса.
- На графике `fig03` для примера #15 (35 токенов) видно, что основная масса веса сосредоточена на нескольких токенах во второй половине текста; у многих токенов в начале вес ≈ 0.00. Это иллюстрирует, что attention умеет концентрироваться на подмножестве позиций, но не гарантирует, что это подмножество оптимально для правильного класса.

### 5.4. Ограничения визуализации
- Показаны только **3 примера** из 3749, выбранные детерминированным правилом (первые длинные с разными классами), а не случайно и не по ошибкам/уверенности модели.
- В `fig03` показан **один** пример (#15), только **первые 35 токенов**; если бы документ был длиннее, хвост не попал бы на график. Текстовая панель дополнительно обрезана `lines[:14]` и округляет веса до 0.01.
- Визуализирована только **одна модель** (GRU+Attention) и только **одна голова** внимания (в слое она одна по построению); нет усреднения по нескольким запускам/эпохам.
- Веса — это внутренние коэффициенты конкретного чекпоинта; они не являются строгим доказательством причинно-следственной важности токенов. Для проверки «верности» объяснения нужны отдельные эксперименты (например, удаление/замена токенов с высоким весом и измерение падения качества).
- Токены — результат лемматизации и фильтрации OOV; в примерах встречаются артефакты вроде «тк», «строй», «душа», «гвс», поэтому часть весов может объясняться особенностями предобработки и шаблонными словами, а не смыслом обращения.
- Высокая концентрация внимания на одном-двух токенах не означает, что классификатор использует только их: `c` содержит также `h_n`, а `head` смешивает все 256 координат.

---

## 6. Возможные вопросы преподавателя и ответы
**1. Зачем вообще attention после RNN, если есть `h_n`?**  
`h_n` — один вектор фиксированной длины, который должен уместить весь документ; это узкое место, особенно для длинных текстов и простой RNN. Attention даёт классификатору динамически собранную взвешенную сумму всех `h_i` и позволяет явно учитывать состояния, похожие на итоговое `h_n`, не «переупаковывая» всё только в один вектор.

**2. Почему в роли query используется именно `h_n`, а не обучаемый вектор?**  
Так задано формулой `e_i = h_i^T h_n`: `h_n` — итоговое состояние документа, и `e_i` измеряет, насколько состояние позиции `i` согласовано с итоговым представлением. Обучаемый query-вектор или несколько голов — возможное развитие, но в этой реализации их нет: `DotProductAttention` не имеет параметров.

**3. Почему `h_n` вычисляется как `outputs[b, lengths[b]-1]`, а не берётся готовый `h_n` из `self.rnn`?**  
Потому что `self.rnn(emb)` обрабатывает все `T` шагов, включая `<PAD>`, и его финальное состояние — это состояние после паддингов. Для батча с разной длиной это не состояние последнего реального токена. `outputs[b, lengths[b]-1]` — ровно последний реальный токен; так же устроен many-to-one в baseline ЛР2. Для LSTM возвращаемый `h_n` — кортеж `(h, c)`, но он здесь не используется.

**4. Что произойдёт, если убрать маску для `<PAD>`?**  
Скрытые состояния на позициях паддинга не нулевые (RNN продолжает считать состояние после конца документа), поэтому они получат ненулевые `scores` и `α`, попадут в `context` и исказят представление. Особенно пострадают короткие документы, где паддинга много. Маска по `lengths` переводит такие `scores` в `-inf`, после softmax их `α` равны 0.

**5. Почему нельзя просто положить `scores` паддингов равными 0 до softmax?**  
Потому что `exp(0)=1`, и паддинг получил бы положительный вес. Нужно значение, экспонента которого равна нулю, — `-inf`: `exp(-inf)=0`. Тогда после деления на сумму веса паддингов равны 0, а сумма по реальным токенам равна 1.

**6. Почему softmax берётся по `dim=1`?**  
`alpha` имеет форму `(B, T)`: ось 0 — батч, ось 1 — время. Нормировать веса нужно по токенам **внутри каждого документа**, чтобы для каждого `b` выполнялось `Σ_i α_{b,i} = 1`; `dim=0` нормировал бы по батчу, что бессмысленно.

**7. Почему в коде `torch.bmm`, и зачем `squeeze(2)` / `squeeze(1)`?**  
`bmm` — батчевое матричное умножение: `(B,T,H) × (B,H,1) → (B,T,1)` для оценок и `(B,1,T) × (B,T,H) → (B,1,H)` для контекста; это одна векторизованная операция на GPU, эквивалентная `einsum("bth,bh->bt")` и `einsum("bt,bth->bh")`. `bmm` всегда возвращает 3D-тензор, поэтому `squeeze(2)` убирает единичную последнюю ось у `scores` → `(B,T)`, а `squeeze(1)` убирает ось одного запроса у `context` → `(B,H)`; без этого `torch.cat` не совпал бы по размерностям.

**8. Зачем `alpha = torch.nan_to_num(alpha, nan=0.0)`?**  
Если бы у документа длина была 0, все `scores` в его строке стали бы `-inf`, а `softmax` от полностью `-inf` строки даёт `NaN`; `nan_to_num` заменяет `NaN` на 0. Пустые документы удалены `keep_mask`, поэтому на практике этого не происходит. Это лишь страховка для `alpha`: для нулевой длины `h_n = outputs[b, -1]` всё равно взял бы паддинг, поэтому длины 0 недопустимы.

**9. Почему классификатор получает 256 признаков, а не 128, и зачем конкатенировать `h_n` с контекстом?**  
`c = torch.cat([h_n, context], dim=1)` склеивает два вектора по 128 → `2H = 256`. `h_n` — проверенный baseline-признак, `context` — взвешенная сумма; конкатенация сохраняет оба без изменений, и классификатор сам решает, на какую часть опираться. Это прямо соответствует формуле `c = [h_n | Σ α_i h_i]`; вариант «только context» в работе не проверялся.

**10. У attention-слоя есть обучаемые параметры? Откуда +8192 параметра?**  
У `DotProductAttention` параметров нет: только `bmm`, маска, `softmax`, `cat`, но градиенты текут через `α` и `context` в RNN и эмбеддинги. +8192 параметра даёт первый слой `head`: `Linear(256→64)` вместо `Linear(128→64)` — `16448 − 8256 = 8192`. Итоговые числа: RNN 572363 vs 564171, LSTM 660683 vs 652491, GRU 631243 vs 623051.

**11. Чем `AttentionClassifier` отличается от baseline `RecurrentClassifier` и зачем `return_attention`?**  
Эмбеддинги, dropout, рекуррентный слой, гиперпараметры и второй слой `head` совпадают. Отличия: после RNN стоит `DotProductAttention`; `head` получает `c` размерности 256 вместо `last_real` размерности 128, поэтому первый слой `head` — `Linear(256→64)`. `return_attention=False` по умолчанию: в обучении и `evaluate` возвращаются только логиты `(B,15)`; при `True` (code 17) возвращается пара `(logits, alpha)`.

**12. Почему attention не улучшил метрики? Это ошибка реализации?**  
Нет, слой проверен тестами и соответствует формуле. Причины: короткие тексты, уже сильный baseline LSTM/GRU, `context` коррелирует с `h_n` (query — сам `h_n`), +8192 параметров и переобучение, гиперпараметры и early stopping взяты из ЛР2 без подбора, один seed. Факт: все три модели с attention ниже baseline по accuracy/macro-F1/weighted-F1; лучшая GRU+Attention — 0.9101/0.8103 против baseline GRU 0.9154/0.8225. Это отрицательный результат, а не баг.

**13. Почему test loss у LSTM/GRU с attention ниже, а accuracy и F1 — тоже ниже?**  
Loss — weighted cross-entropy, она зависит от вероятностей и уверенности, а accuracy/F1 — от `argmax`. Модель может уменьшить weighted loss, но чаще ошибаться на редких классах: у LSTM/GRU+Attention вырос macro-recall, но упал macro-precision. У RNN loss при этом вырос (0.5231 → 0.5710), так что эффект неоднороден.

**14. Как проверялась корректность attention-слоя?**  
В code 6 на случайном тензоре `(4,7,16)` с длинами `[7,5,3,1]` проверены: формы `c (4,32)` и `alpha (4,7)`; суммы `alpha` по времени равны 1 (`allclose`, `atol=1e-5`); веса на `<PAD>` для длины 3 равны 0 (`atol=1e-7`); первая половина `c` совпадает с `h_last` (`atol=1e-6`, фактически 0.0). Дополнительно в code 8 проверены формы выхода классификатора `(4,15)`/`(4,10)` и число параметров 631243 для GRU.

**15. Чем это внимание отличается от self-attention в трансформере?**  
Здесь один «запрос» — `h_n` (вектор всего документа), ключи и значения — все `h_i`; одна голова; нет обучаемых проекций `W_Q, W_K, W_V`, масштабирования на `sqrt(d_k)`, позиционного кодирования, residual-связей, LayerNorm и FFN; слой используется как pooling перед классификатором. В трансформере каждый токен — query, есть multi-head self-attention с проекциями и масштабированием, несколько блоков и causal- или padding-маска.

**16. Это causal attention? В конспекте ноутбука написано «causal softmax».**  
Нет, фразу «causal softmax» из заготовки ответов использовать не стоит: она неточна. Здесь маска — **padding mask**: она запрещает только `<PAD>`, а все реальные токены доступны одновременно, и `h_n` уже содержит информацию со всей последовательности. Causal-маска запрещала бы токену `i` смотреть на позиции `> i`; в этой задаче такого ограничения нет.

**17. В задании сказано, что слой принимает `out` и `h_n`, а в коде — только `outputs` и `lengths`. Это ошибка?**  
Нет: `DotProductAttention` сам извлекает `h_n = outputs[b, lengths-1]`, и для many-to-one это и есть последнее реальное состояние. В `AttentionClassifier` переменная `h_n` из `self.rnn` формально есть, но не используется (для LSTM это кортеж). Передача `h_n` явно дала бы тот же результат при условии, что это `outputs[b, lengths-1]`, а не состояние после паддингов.

**18. Зачем `optimizer.zero_grad(set_to_none=True)` и что будет без него?**  
`loss.backward()` **прибавляет** градиенты к уже существующим `.grad`. Без обнуления перед каждым батчем градиенты накапливались бы, шаг AdamW считался бы по сумме градиентов нескольких батчей, и обучение пошло бы неверно. `set_to_none=True` устанавливает градиенты в `None`, освобождая память.

**19. Зачем `clip_grad_norm_(model.parameters(), 1.0)`?**  
В RNN/LSTM/GRU возможны взрывные градиенты из-за многократного умножения на рекуррентные веса. `clip_grad_norm_` ограничивает глобальную норму градиентов единицей: если норма больше 1.0, все градиенты масштабируются вниз. Это стабилизирует обучение; в ЛР2 использовалось то же самое.

**20. Как работает early stopping и почему выбраны именно эти эпохи?**  
Улучшение — снижение `val_loss` больше чем на `1e-4`; если 5 эпох подряд улучшения нет (`patience=5`), цикл прерывается, а лучший `state_dict` из `best_state` загружается после обучения. RNN+Attention остановился на 13-й эпохе (лучшая 8-я), LSTM — на 12-й (7-я), GRU — на 10-й (5-я). Критерий — `val_loss`, а не `val_macro_f1`: у GRU+Attention эпоха 10 с `val_macro_f1=0.8234` не загружена, так как её `val_loss=0.3998` хуже, чем 0.3896 на эпохе 5.

**21. Почему `y_test` сравнивается с ЛР2 через `np.array_equal` и достаточно ли этого?**  
Одинаковые `y_true` в одинаковом порядке означают, что тестовая выборка и порядок примеров совпали, а accuracy/F1/Loss считаются на одних и тех же 3749 объектах — это ключевое условие сравнения с `lab2/results/metrics.json`. Сами `X_test` не сравниваются, но они детерминированно получаются тем же кодом из того же `Petitions.csv` с тем же `random_state=42`; для строгости можно было бы сверить и последовательности.

**22. Почему веса классов считаются как `sqrt(...)`, а не как обратная частота?**  
Полная обратная частота `N/(C*n_c)` сильно завышает вес очень редких классов и может дестабилизировать обучение; квадратный корень смягчает дисбаланс, сохраняя приоритет редких классов. Нормировка на среднее удерживает средний вес равным 1. Веса считаются только по train и используются в `CrossEntropyLoss` и при обучении, и при оценке test loss — как в ЛР2.

**23. Как проверить, что attention действительно влияет на решение, а не декоративен?**  
Сравнить предсказания/логиты с baseline на одних и тех же примерах (они различаются, метрики в таблице это показывают) и провести ablation: заменить `context` нулями или усреднением, заменить `α` на равномерные, обучить без attention при том же бюджете. В ноутбуке такого ablation нет; есть сравнение с baseline ЛР2 и визуализация `α`.

**24. Зачем `model.eval()` / `torch.no_grad()` в `evaluate` и `ReduceLROnPlateau` в обучении?**  
`model.eval()` выключает `Dropout(0.2)` и `Dropout(0.3)` на время оценки, `torch.no_grad()` отключает граф вычислений (быстрее и экономнее по памяти); перед эпохой вызывается `model.train()`. `ReduceLROnPlateau(mode="min", factor=0.5, patience=2)` следит за `val_loss` и вдвое уменьшает LR, если он не улучшается 2 эпохи; `scheduler.step(val_loss)` вызывается после валидации.

---

## 7. Подводные камни и ограничения
1. **Главное: метрики не выросли.** Не говорить «attention улучшил модель»; все три архитектуры ниже baseline по accuracy, macro-F1 и weighted-F1. Снижение test loss у LSTM/GRU — отдельный факт, не отменяющий падения метрик классификации.
2. **Loss ≠ accuracy/F1.** Weighted CE оценивает вероятности, а accuracy/F1 — argmax-решения; они могут расходиться. Не путать снижение loss с ростом качества.
3. **Early stopping по `val_loss`, а не по macro-F1.** У LSTM+Attention и GRU+Attention более поздние эпохи имели лучший `val_macro_f1`, но худший `val_loss` и не были загружены. Это ограничение протокола; для вывода о качестве attention стоит отдельно сравнить выбор чекпоинта по F1.
4. **Один seed, нет статистики.** Нет нескольких запусков, доверительных интервалов, парных тестов; Δaccuracy соответствует 20–30 документам из 3749. Нельзя утверждать статистическую значимость различий или их отсутствие без доп. экспериментов.
5. **Нет подбора гиперпараметров под attention.** LR, dropout, эпохи, размер `head` взяты из baseline; возможно, attention-модели нужен другой режим обучения.
6. **+8192 параметра в `head`.** Рост числа параметров — не «параметры внимания», а удвоение входа классификатора; это увеличивает риск переобучения на 17 491 train-примере.
7. **Внимание без параметров.** Не говорить, что слой «выучивает веса внимания» как отдельные параметры; он вычисляет их из `h_i` и `h_n`, а обучаются RNN/эмбеддинги/`head`.
8. **Ошибка в заготовке ответов ноутбука: «causal softmax».** Здесь softmax с **padding-маской**, а не causal: все реальные токены видны одновременно. На защите называть вещи правильно.
9. **`nan_to_num` — не полноценная защита от пустых документов.** Для длины 0 `alpha` обнулится, но `h_n = outputs[b, -1]` возьмёт последний паддинг; сейчас пустые документы удалены `keep_mask`, и при изменении пайплайна это нужно сохранять.
10. **Мёртвый код и детерминированный отбор примеров.** `candidate_indices` в code 17 не используется; примеры — первые три длинных с разными классами, а не случайная выборка. В code 14 переменная `probs` вычисляется, но не сохраняется и не используется.
11. **Ограничения визуализации.** Один пример на графике, первые 35 токенов, одна модель, одна голова, округление до 0.01, текстовая панель обрезана; веса не доказывают причинную важность токенов.
12. **Шаблонные и артефактные токены.** В примере #15 высокие веса у «загрузить», «ограничение», «количество», «тк»; в примерах встречаются «гвс», «строй», «душа». Лемматизация, OOV-фильтрация и шаблоны обращений влияют на токены и веса; интерпретировать `α` нужно с оговоркой.
13. **Повторяющиеся токены имеют разные веса.** Два вхождения «вода» в #30 — 0.257 и 0.043; две «стена»/«грязный» в #15 — разные веса. Это не ошибка: `h_i` контекстно-зависимы, но при чтении графиков об этом легко забыть.
14. **Обрезка до 64 токенов и OOV.** Attention работает только с первыми ≤64 токенами и только со словарём ЛР1 (5254 слова); редкие слова отбрасываются, что ограничивает пользу внимания на длинных/нестандартных текстах.
15. **Проверка `y_test` не сравнивает `X_test`.** Assert проверяет только метки; равенство признаков обеспечивается детерминированностью конвейера, но явной проверки `X_test` нет. Для строгой воспроизводимости можно было бы добавить сверку и последовательностей.
16. **Времена обучения несопоставимы напрямую.** Разное число эпох до early stopping и разные условия запуска; не делать выводов об ускорении/замедлении по 16.3 vs 19.6 с и т.п.
17. **CUDA и детерминизм.** `set_seed` фиксирует генераторы, но не включает строгий deterministic-режим cuDNN; возможны небольшие численные вариации между запусками на GPU.

---

## 8. Краткая шпаргалка (для ответа у доски)
1. **Данные:** `Petitions.csv`, подвыборка 25 000 (`random_state=42`), после фильтрации пустых — 24 988 документов, 15 классов; split 70/15/15 → train 17 491, val 3 748, test 3 749; `y_test` совпадает с ЛР2 (assert).
2. **Признаки:** очистка `[а-я]+`, нижний регистр, `ё→е`, стоп-слова, лемматизация `pymorphy3`; SkipGram-эмбеддинги ЛР1: 5254 слова × 100, с `<PAD>` матрица 5255×100; OOV отбрасываются; `MAX_LEN=64`.
3. **Модель:** `Embedding(100, trainable, padding_idx=0)` → Dropout 0.2 → RNN(tanh)/LSTM/GRU (`hidden=128`) → `DotProductAttention` → `c` (256) → `Linear(256→64) → ReLU → Dropout 0.3 → Linear(64→15)`.
4. **Формулы:** `h_n = outputs[b, lengths[b]-1]`; `e_i = h_i^T h_n`; маска `-inf` для `i ≥ lengths[b]`; `α = softmax(e)` по времени; `context = Σ α_i h_i`; `c = [h_n | context]`.
5. **Формы:** `outputs (B,T,128)`, `scores (B,T)`, `alpha (B,T)`, `context (B,128)`, `c (B,256)`, `logits (B,15)`.
6. **Маска:** нужна, потому что скрытые состояния на `<PAD>` не нулевые; `-inf` до softmax даёт `α=0` на паддингах; `nan_to_num` — страховка от полностью замаскированной строки.
7. **Параметры:** у attention их нет; +8192 параметра только из-за `Linear(256→64)` вместо `Linear(128→64)`; итого RNN 572 363, LSTM 660 683, GRU 631 243.
8. **Обучение:** `CrossEntropyLoss(weight=sqrt-balanced class weights)`, AdamW (`lr=1e-3`, `wd=1e-4`), `ReduceLROnPlateau(0.5, patience=2)`, `clip_grad_norm_(1.0)`, `zero_grad(set_to_none=True)`, 18 эпох, early stopping patience 5 по `val_loss`, загрузка лучшего `state_dict`.
9. **Метрики baseline → attention (accuracy / macro-F1):** RNN 0.9021/0.7693 → 0.8941/0.7241; LSTM 0.9162/0.8203 → 0.9085/0.8036; GRU 0.9154/0.8225 → 0.9101/0.8103.
10. **Weighted-F1:** RNN 0.9047 → 0.8959; LSTM 0.9164 → 0.9106; GRU 0.9159 → 0.9112. **Test loss:** RNN 0.5231 → 0.5710 (хуже); LSTM 0.4083 → 0.3977 (лучше); GRU 0.4040 → 0.3639 (лучше).
11. **Лучшая с attention:** GRU+Attention, accuracy 0.9101, macro-F1 0.8103, weighted-F1 0.9112 — всё равно ниже baseline GRU и baseline LSTM (по accuracy).
12. **Вывод:** слой реализован и протестирован; гипотеза о приросте качества на коротких обращениях с гиперпараметрами ЛР2 не подтвердилась; причины — короткие тексты, сильный baseline, коррелированность `context` с `h_n`, переобучение из-за +8192 параметров, один seed, выбор чекпоинта по `val_loss`.
13. **Интерпретация:** `α` — доли внимания по реальным токенам (сумма 1); высокие веса у тематических слов в удачных примерах (#15 «чёрный», «стена», «грязный», «пятно»; #30 «портиться», «вода», «холодный», «гвс»), но в ошибочном #3 веса на «люк», «человек», «лужа» объясняют путаницу с уличной инфраструктурой; визуализация ограничена 3 примерами, одним графиком и не доказывает причинность.
14. **Отличие от трансформера:** query = `h_n`, key = value = `h_i`, одна голова, нет обучаемых проекций и масштабирования, нет residual/LayerNorm/FFN; это pooling-слой над выходами RNN, а не self-attention-блок.
15. **Фраза для защиты:** «Attention-слой корректен по тестам (нормировка, маска, структура `c`), сравнение честное по данным и split; на тесте прирост не получен — все три модели немного уступили baseline по accuracy/F1, при этом LSTM/GRU с attention снизили weighted test loss; результат объясняется короткими текстами и протоколом обучения, а веса `α` демонстрируют интерпретируемость, но не гарантируют правильность решения».
