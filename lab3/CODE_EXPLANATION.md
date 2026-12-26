# Учебное объяснение кода `03_gpt_tinystories.ipynb`

## 1. Цель работы и карта ноутбука

**Цель лабораторной:** понять устройство decoder-only Transformer (GPT), реализовать его вручную на базовых слоях PyTorch (`nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, `nn.Dropout`, `F.softmax`, `F.cross_entropy`) без `nn.Transformer` и `nn.MultiheadAttention`, обучить собственную BPE-токенизацию и небольшую языковую модель на TinyStories, а затем оценить её по perplexity и авторегрессионной генерации.

Ноутбук состоит из **19 ячеек**: 10 markdown и 9 кодовых. Кодовая часть устроена так:

| Ячейка | Раздел | Что происходит |
|---|---|---|
| 2 | 0. Импорт и настройка | импорты, пути, все гиперпараметры, `set_seed`, выбор `device` |
| 4 | 1. Данные | `load_stories`, загрузка train/valid, подвыборки, статистика длин, график |
| 6 | 2. Токенизация | `train_bpe`, обучение Byte-Level BPE на 4096 токенов, сохранение `bpe_tokenizer.json` |
| 7 | 2. Токенизация | `encode_story`, `split_story`, кодирование историй, потоки токенов, фиксированные `val_x/val_y` |
| 9 | 3. Модель | `CausalSelfAttention`, `FeedForward`, `TransformerBlock`, `GPT`, подсчёт параметров, проверка причинности маски |
| 11 | 4. Обучение | AdamW, `get_lr`, `autocast_context`, `estimate_validation_loss`, цикл на 5000 шагов, сохранение лучшего чекпоинта |
| 13 | 4.1. Графики | графики train/val loss и perplexity, отдельный график расписания LR |
| 15 | 5. Оценка | `suffix_nll`, suffix-perplexity на второй половине историй, `estimate_validation_loss`, сохранение `test_metrics.json` |
| 17 | 6. Инференс | `generate_from_ids`, `generate_from_text`, примеры greedy- и sampling-генерации |

Фактические артефакты в `results/`: `bpe_tokenizer.json`, `gpt_best.pt`, `training_history.json`, `test_metrics.json`, `figures/fig01_data_examples.png`, `figures/fig02_training_curves.png`, `figures/fig03_lr_schedule.png`.

---

## 2. Идеи и математика

### 2.1. Byte-Level BPE

BPE (Byte Pair Encoding) — субсловный токенизатор. Он начинает с базового алфавита и итеративно сливает самые частые соседние пары токенов в один новый токен, пока не достигнет заданного размера словаря.

В этой работе используется **Byte-Level BPE**:

- базовый алфавит — 256 возможных байтов; `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()` гарантирует, что все байты входят в начальный словарь;
- `pre_tokenizers.ByteLevel(add_prefix_space=False)` отображает байты UTF-8 в видимые Unicode-символы (пробел часто выглядит как `Ġ`, например `Ġupon`); `add_prefix_space=False` не добавляет искусственный пробел в начало текста;
- `decoders.ByteLevel()` выполняет обратное преобразование токенов в байты и строку;
- `models.BPE(unk_token="<unk>")` задаёт модель BPE и запасной токен для неизвестного символа.

Почему именно Byte-Level: не бывает «неизвестных слов» (любая строка раскладывается на байты), поддерживается любой Unicode и опечатки, а словарь остаётся компактным. Пословный токенизатор имел бы огромный словарь и проблему OOV, посимвольный — слишком длинные последовательности. При 4096 BPE-токенах в выводе ноутбука 703 символа превращаются в 177 токенов (в среднем около 4 символов на токен).

Спецтокены перечислены в `special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"]` **в этом порядке**, поэтому trainer назначает им ID `0, 1, 2, 3` (это подтверждают `added_tokens` в `bpe_tokenizer.json` и вывод `pad=0, bos=1, eos=2, unk=3`). Остальные 4092 ID занимают байты и BPE-слияния. `min_frequency=2` означает, что пара с частотой меньше 2 не сливается. `vocab_size=4096` — общий размер словаря, включая спецтокены. Обучение идёт только на `train_stories`, без утечки valid.

### 2.2. Языковое моделирование «предскажи следующий токен»

Пусть история — последовательность токенов `w_1, ..., w_T`. Авторегрессионная модель факторизует вероятность:

`p(w_1, ..., w_T) = Π_t p_θ(w_t | w_1, ..., w_{t-1})`.

Модель получает на вход `idx` формы `[B, T]` и для каждой позиции `t` выдаёт **логиты** `z_t ∈ R^V` (`V=4096`). Логиты — сырые, не нормированные в вероятности числа. Вероятность токена получается через softmax:

`p_θ(w_t | контекст) = softmax(z_t)[w_t] = exp(z_t[w_t]) / Σ_j exp(z_t[j])`.

В обучении цель сдвинута на один токен: `xb[:, t] = stream[s+t]`, `yb[:, t] = stream[s+t+1]`. То есть логиты в позиции `t` должны предсказать токен `yb[:, t]`, который в исходном потоке стоит на позиции `t+1`. Сдвиг делается **снаружи**, в ячейке обучения и при построении `val_y`; сам `GPT.forward` сдвиг не выполняет.

Функция потерь — кросс-энтропия (натуральный логарифм, единицы — наты):

`L = -(1/N) Σ_{n=1}^N log p_θ(y_n | x_n) = -(1/N) Σ_{n=1}^N log softmax(z_n)[y_n]`.

`F.cross_entropy` принимает именно сырые логиты: внутри она численно устойчиво вычисляет `log_softmax` и NLL. Поэтому передавать в неё `softmax(logits)` не нужно и вредно (двойное применение softmax ухудшит обучение). Градиент кросс-энтропии по логитам простой: `p - one_hot(y)`.

### 2.3. Perplexity

Perplexity (перплексия) на токен:

`PPL = exp(L) = exp( -(1/N) Σ log p(y_n | x_n) )`.

Это геометрическое среднее обратных вероятностей правильных токенов; смысловой ориентир — «эффективное число равновероятных вариантов», среди которых модель выбирает следующий токен. Меньше PPL — лучше. Например, `val_loss = 2.7417` ната соответствует `exp(2.7417) = 15.51`. PPL считается **на BPE-токенах**, а не на символах или словах, поэтому её нельзя напрямую сравнивать с PPL другой токенизации.

### 2.4. Decoder-only Transformer и self-attention

Decoder-only означает, что нет отдельного энкодера: один и тот же блок Transformer повторяется `N_LAYERS=4` раза, а на выходе линейный слой `lm_head` выдаёт распределение над словарём для каждого предиктивного токена. Причинная маска делает модель авторегрессионной: предсказание для позиции `t` зависит только от токенов на позициях `≤ t`.

Для входа `X ∈ R^{B×T×d}` в одном блоке внимания:

1. Линейная проекция `X` в `Q, K, V` (в коде одним слоем `qkv` на `3d`): `Q=XW_Q`, `K=XW_K`, `V=XW_V`.
2. Разбиение на `H` голов: `Q, K, V` принимают форму `[B, H, T, D]`, где `D = d/H = head_dim`. Здесь `d=192`, `H=4`, `D=48`.
3. Для каждой головы: `scores = Q K^T / sqrt(D)`, форма `[B, H, T, T]`.
4. Причинная маска: для запроса в позиции `t` разрешены ключи `s ≤ t`; элементы `s > t` заменяются на `-∞` до softmax.
5. `weights = softmax(scores, dim=-1)` по последней оси (ключи); каждая строка вероятностей суммируется в 1.
6. Выход головы: `out = weights @ V`, форма `[B, H, T, D]`.
7. Головы склеиваются обратно в `[B, T, H·D] = [B, T, d]` и проходят выходную проекцию `W_O` (`proj`).

Содержательно: `Q` — «что я ищу», `K` — «что я предлагаю как ключ», `V` — «какую информацию я передаю». Скалярное произведение `q_t · k_s` измеряет совместимость запроса и ключа; softmax превращает её в веса внимания; выход — взвешенное среднее векторов `V`.

**Зачем делить на `sqrt(D)`.** Если компоненты `q` и `k` имеют порядок единицы и примерно нулевое среднее, дисперсия их скалярного произведения растёт как `D`. При `D=48` логиты внимания были бы крупными, softmax — слишком «острым» (почти one-hot), а градиенты через насыщенный softmax — маленькими. Деление на `sqrt(D)` возвращает дисперсию scores к порядку единицы и стабилизирует обучение.

**Зачем несколько голов.** Одна голова усредняет всё в одном подпространстве. Несколько голов учат разные проекции `Q, K, V` и могут фокусироваться на разных типах связей (соседние слова, персонажи, повторы); результаты затем смешиваются проекцией `W_O`.

**Причинная маска в коде.** `self.mask` — нижнетреугольная булева матрица `[block_size, block_size]`: `mask[t, s] = True`, если `s ≤ t`. В `forward` берётся срез `self.mask[:T, :T]`, а к `scores` применяется `masked_fill(~causal_mask, -inf)`. После softmax вероятность запрещённых позиций равна нулю. Диагональ разрешена: токен может смотреть на себя, но не вправо. Без маски модель при обучении «подсмотрела» бы правильный следующий токен (и более далёкое будущее) и не научилась бы генерировать.

### 2.5. Блок Transformer: residual, pre-LN, FFN, GELU

Блок в коде:

```
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

Это **pre-LN**: нормализация применяется к входу подслоя, а не к его выходу. Остаточная ветка `x + ...` передаёт исходное представление без изменений, поэтому градиент течёт напрямую через все слои, а подслой учит «поправку». Pre-LN устойчивее при обучении глубоких сетей, чем post-LN. В конце всей модели стоит дополнительный `ln_f` перед `lm_head`.

**FFN** работает по последней оси независимо для каждой позиции: `Linear(d → d_ff) → GELU → Linear(d_ff → d) → Dropout`. GELU (`Gaussian Error Linear Unit`, `x·Φ(x)`) — гладкая нелинейная активация, популярная в GPT; она позволяет сети моделировать нелинейные комбинации признаков. В тексте ноутбука формула записана как `d → 4d`, но фактически `D_FF=512` при `D_MODEL=192`, то есть примерно `2.67d` — уменьшенный вариант ради компактности. FFN смешивает каналы признаков внутри позиции, тогда как attention смешивает информацию между позициями.

**Позиционные эмбеддинги.** Операция self-attention без позиций эквивариантна перестановкам токенов: она не знает, кто раньше, кто позже. Поэтому к токенным эмбеддингам прибавляется обучаемая таблица `position_embedding[0..T-1]`. Позиции здесь **изучаемые**, а не синусоидальные, как в исходном Transformer; модель может выучить только позиции до `block_size=128`, поэтому в `forward` стоит `assert T <= block_size`. При генерации, когда контекст обрезается слева, оставшиеся токены нумеруются позициями `0..T-1` заново.

**Weight tying.** Матрица токенных эмбеддингов `token_embedding.weight` имеет форму `[4096, 192]`. Выходной слой `lm_head` — `Linear(192 → 4096, bias=False)`, чья матрица весов тоже имеет форму `[4096, 192]` (Linear считает `x @ W^T`). В `GPT.__init__` записано `self.lm_head.weight = self.token_embedding.weight`: это один и тот же объект `Parameter`, а не копия. Достоинства: меньше параметров (экономия 786 432 параметров), общий семантический базис входа и выхода, обычно лучше обобщение на малых данных. Градиенты от входного эмбеддинга и от `lm_head` складываются в одну матрицу; при подсчёте параметров она учитывается один раз.

### 2.6. Оптимизация: AdamW, warmup + cosine, autocast, gradient clipping

- **AdamW** — Adam с разцеплённым (decoupled) weight decay. В коде `betas=(0.9, 0.95)`, `weight_decay=0.05` применяется только к параметрам с `dim() >= 2` (весовые матрицы Linear/Embedding), а для одномерных параметров (bias, веса и сдвиги LayerNorm) weight decay равен 0. `beta2=0.95` — типичное значение для Transformer.
- **Warmup + cosine decay.** Первые 200 шагов LR линейно растёт с 0 до `3e-4`, затем по косинусу уменьшается до 10% от максимума (`3e-5`) к шагу 5000. Warmup защищает от слишком больших ранних обновлений, когда моменты Adam ещё не стабилизировались; cosine даёт плавное затухание.
- **Mixed precision / autocast.** На CUDA `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` автоматически выполняет матричные операции в `bfloat16`, оставляя веса модели в `float32`; численно чувствительные операции (например, softmax, LayerNorm, потери) обычно остаются в `float32`. `bfloat16` имеет 8 бит экспоненты, как `float32`, поэтому не требует `GradScaler` (в отличие от `float16` с его узким диапазоном). На CPU используется `contextlib.nullcontext()`, то есть обычный `float32`.
- **Gradient clipping.** `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` считает глобальную L2-норму всех градиентов `sqrt(Σ ||g_i||^2)`; если она больше 1.0, все градиенты масштабируются вниз. Это защищает от взрывных обновлений.

---

## 3. Подробный разбор кода

### 3.1. Ячейка 2: импорты, пути, гиперпараметры, `set_seed`

Импортируются стандартные модули (`contextlib`, `json`, `math`, `random`, `time`, `warnings`, `pathlib`), `numpy`, `pandas`, `matplotlib`, `torch`, `torch.nn`, `torch.nn.functional`, а из `tokenizers` — `Tokenizer`, `decoders`, `models`, `pre_tokenizers`, `trainers`. `%matplotlib inline` — магическая команда Jupyter.

`ROOT = Path.cwd().parent if Path.cwd().name == "lab3" else Path.cwd()`, далее `DATA_DIR = ROOT / "lab3" / "data"`, `OUT_DIR = ROOT / "lab3" / "results"`, `FIG_DIR = OUT_DIR / "figures"`. Если ноутбук запущен из папки `lab3`, `ROOT` — родительская папка проекта; если из корня проекта — сам корень. Каталоги результатов создаются через `mkdir(parents=True, exist_ok=True)`.

Все гиперпараметры заданы константами (полный список и обоснование — в разделе 4): `TRAIN_STORIES=12_000`, `VAL_STORIES=1_000`, `VOCAB_SIZE=4_096`, `BLOCK_SIZE=128`, `BATCH_SIZE=32`, `D_MODEL=192`, `N_HEADS=4`, `N_LAYERS=4`, `D_FF=512`, `DROPOUT=0.1`, `MAX_STEPS=5_000`, `EVAL_EVERY=500`, `EVAL_ITERS=20`, `WARMUP_STEPS=200`, `LR=3e-4`, `WEIGHT_DECAY=0.05`, `GRAD_CLIP=1.0`.

`set_seed(seed: int = RANDOM_STATE) -> None` (по умолчанию `42`) фиксирует `random`, `numpy`, `torch.manual_seed`, а при наличии CUDA — `torch.cuda.manual_seed_all`. Это делает воспроизводимыми инициализацию весов, перемешивание и сэмплирование.

`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`. В фактическом запуске: PyTorch `2.5.1+cu124`, `device=cuda`, GPU `NVIDIA GeForce RTX 3060`, память `12.9 ГБ`.

### 3.2. Ячейка 4: `load_stories` и подготовка данных

```python
def load_stories(path: Path, drop_edges: bool = True) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    parts = [p.strip() for p in raw.split("<|endoftext|>")]
    if drop_edges:
        parts = parts[1:-1]
    elif not raw.rstrip().endswith("<|endoftext|>"):
        parts = parts[:-1]
    return [p for p in parts if len(p) > 0]
```

Аргументы: `path` — путь к текстовому файлу; `drop_edges: bool = True` — отбрасывать ли крайние фрагменты. Возвращает `list[str]` — список непустых историй без маркеров.

Как работает: файл читается целиком как UTF-8 (`errors="replace"` не даёт упасть на редких битых байтах), разбивается по строке-разделителю `<|endoftext|>`, каждый кусок очищается `strip()`. При `drop_edges=True` берётся `parts[1:-1]`: в обоих файлах нет разделителя в самом начале и в самом конце, поэтому `parts[0]` — обрывок истории до первого маркера (в valid это 348 символов, в train-subset — 699), а `parts[-1]` — краевой кусок после последнего маркера, который тоже отбрасывается как потенциально неполный. Если `drop_edges=False`, последний элемент отбрасывается только тогда, когда файл не заканчивается разделителем; затем пустые строки удаляются. Важно: при `drop_edges=True` первый и последний куски отбрасываются всегда, поэтому код рассчитан на файлы с краевыми фрагментами.

Фактические результаты загрузки:

- train-фрагмент: загружено `23 309` историй, используется `12 000`;
- valid: загружено `21 988` историй, используется как `test_stories` `1 000`;
- длина истории train в символах: `count=12000`, `mean=868.5`, `std=363.2`, `min=205`, `25%=667`, `50%=780`, `75%=931`, `max=4524`.

Строится гистограмма длин с обрезкой `clip(upper=3500)` и выводится первая история; рисунок сохраняется в `fig01_data_examples.png`. `test_stories` — это первые 1000 историй официального valid, которые не участвовали в обучении ни BPE, ни весах модели.

### 3.3. Ячейка 6: `train_bpe`

```python
def train_bpe(texts: list[str], vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer
```

Аргументы: `texts` — итерируемое строк (здесь `train_stories`); `vocab_size: int = VOCAB_SIZE` (по умолчанию 4096). Возвращает обученный `tokenizers.Tokenizer`.

`models.BPE(unk_token="<unk>")` задаёт модель BPE с запасным токеном; `pre_tokenizers.ByteLevel(add_prefix_space=False)` — байтовое предразбиение без принудительного пробела в начале; `decoders.ByteLevel()` — обратное декодирование. `BpeTrainer` получает `vocab_size`, `min_frequency=2`, список спецтокенов, `initial_alphabet=ByteLevel.alphabet()` (все 256 байтовых символов) и `show_progress=False`. `tokenizer.train_from_iterator(texts, trainer=trainer)` обучает BPE итеративно по текстам, не требуя создавать большой список строк; `train_bpe` возвращает токенизатор.

Затем вызывается `tokenizer = train_bpe(train_stories, VOCAB_SIZE)`. Факт: обучение заняло `1.0 с`, размер словаря `4096`. ID спецтокенов получены через `tokenizer.token_to_id`: `PAD_ID=0`, `BOS_ID=1`, `EOS_ID=2`, `UNK_ID=3`.

Вывод `list(tokenizer.get_vocab().keys())[:20]` показывает первые ключи словаря в порядке, который вернул `get_vocab()`; это **не** последовательность ID `0..19` (спецтокены в этом выводе не первые). Реальные ID определяются `token_to_id`, а не порядком ключей. Токенизатор сохраняется в `results/bpe_tokenizer.json`.

Пример из вывода: история из 703 символов → 177 BPE-токенов. Для первой истории токены начинаются как `['Once', 'Ġupon', 'Ġa', 'time', ',', ...]`; имя `Beep` разбито на `'Be'`, `'ep'`, а `tokenizer.decode(sample_ids[:40])` возвращает исходный текст. Символ `Ġ` — признак пробела перед токеном в Byte-Level BPE.

### 3.4. Ячейка 7: `encode_story`, `split_story`, потоки и `val_x/val_y`

```python
def encode_story(text: str, tokenizer: Tokenizer) -> list[int]:
    return [BOS_ID] + tokenizer.encode(text).ids + [EOS_ID]
```

`encode_story(text: str, tokenizer: Tokenizer) -> list[int]`: кодирует текст BPE и **вручную** добавляет `<bos>` в начало и `<eos>` в конец. Вручную — потому что у токенизатора нет post-processor’а, автоматически добавляющего спецтокены; `tokenizer.encode(text).ids` возвращает только содержательные BPE-токены. Результат — список ID, например `[1, ..., 2]`.

```python
def split_story(ids: list[int]) -> tuple[list[int], list[int]]:
    content = ids[1:-1]
    cut = max(1, len(content) // 2)
    return content[:cut], content[cut:]
```

`split_story(ids: list[int]) -> tuple[list[int], list[int]]`: убирает BOS и EOS (`ids[1:-1]`), делит содержательные токены на две части по `cut = max(1, len(content) // 2)`. Возвращает `(начало, конец)`. При нечётной длине вторая половина на один токен длиннее. BOS/EOS в возвращаемые половины не входят. Для пустого `content` `cut=1`, обе части пусты — на реальных историях длины достаточно велики.

Кодирование всех историй заняло `6.1 с`. Факты:

- train: `2 638 013` токенов, средняя длина истории с BOS/EOS `219.8` токена; квантили длины 50/90/99%: `195 / 319 / 615`;
- test (1000 историй valid): `197 585` токенов, средняя длина `197.6`.

Пример разбиения (тестовая история №3): начало заканчивается на `... The cow`, конец начинается с `said, "I am lonely...` — граница проходит по токенам, а не по предложениям, поэтому разрез может попасть внутрь фразы.

**Потоки токенов.**

`train_stream = torch.tensor([tok for story in train_ids_per_story for tok in story], dtype=torch.long)`; аналогично `val_stream` по `test_ids_per_story`. Обе выборки склеиваются в один длинный одномерный поток. Фактическая раскладка: `[BOS, токены истории 1, EOS, BOS, токены истории 2, EOS, ...]`. Истории не разделяются отдельным токеном: конец истории — это `<eos>`, а следующая начинается с `<bos>`. В комментарии ноутбука сказано «истории разделяются `<eos>`»; точнее говорить, что каждая история заканчивается `<eos>` и следующая начинается с `<bos>`, и оба спецтокена присутствуют в потоке. Длины потоков: train `2 638 013`, val `197 585`.

**Фиксированные валидационные окна.**

```python
gen_val = torch.Generator().manual_seed(123)
val_starts = torch.randint(0, len(val_stream) - BLOCK_SIZE - 1, (EVAL_ITERS * BATCH_SIZE,), generator=gen_val)
val_x = torch.stack([val_stream[i:i + BLOCK_SIZE] for i in val_starts]).view(EVAL_ITERS, BATCH_SIZE, BLOCK_SIZE).to(device)
val_y = torch.stack([val_stream[i + 1:i + BLOCK_SIZE + 1] for i in val_starts]).view(EVAL_ITERS, BATCH_SIZE, BLOCK_SIZE).to(device)
```

Генератор `gen_val` с seed `123` выбирает `EVAL_ITERS * BATCH_SIZE = 20 * 32 = 640` случайных стартовых позиций `i` в `val_stream`. Для каждого старта:

- `val_x` — срез `val_stream[i : i+128]` (входные токены);
- `val_y` — срез `val_stream[i+1 : i+129]` (цели, сдвинутые на 1).

После `stack` и `view` формы: `val_x` и `val_y` — `[20, 32, 128]` (итерации × батч × контекст), всего `81 920` позиций для оценки. Верхняя граница `randint` выбрана так, чтобы `i + BLOCK_SIZE + 1` не выходил за длину потока: максимальный индекс цели остаётся не больше `len(val_stream)-2`. Окна выбираются один раз и затем переиспользуются на всех проверках, поэтому `val_loss` на разных шагах сравним: меняется только модель, а не данные. Окна могут перекрываться и могут пересекать границы историй — это нормально для потокового языкового моделирования, но означает, что в валидации встречаются пары «конец истории → BOS следующей».

### 3.5. Ячейка 9: `CausalSelfAttention`

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)), persistent=False)
```

Аргументы `__init__`: `d_model: int`, `n_heads: int`, `block_size: int`, `dropout: float = 0.1`. Возвращает `None` (конструктор). `assert d_model % n_heads == 0` гарантирует целый `head_dim`; при `192/4` получается `48`.

- `qkv = Linear(d_model, 3*d_model, bias=False)` — один слой, который одной операцией считает проекции `Q`, `K`, `V`; `bias=False` экономит параметры (в GPT bias в attention-проекциях обычно не нужен). Вход `[B,T,192]` → выход `[B,T,576]`.
- `proj = Linear(d_model, d_model, bias=False)` — выходная проекция после склейки голов.
- `attn_dropout` применяется к весам внимания, `resid_dropout` — к выходу после `proj`.
- `mask` — буфер-константа `[block_size, block_size]` из `torch.tril(torch.ones(..., dtype=torch.bool))`: `True` на нижнем треугольнике включая диагональ. `register_buffer` автоматически переносит буфер на устройство модели при `.to(device)`, а `persistent=False` исключает его из `state_dict` (маска восстанавливается из кода при создании модели). В сохранённом `gpt_best.pt` ключей с `mask` нет — это ожидаемо.

```python
    def forward(self, x: torch.Tensor, return_weights: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)                         # (B, T, C)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)   # (B, H, T, D)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, H, T, T)
        causal_mask = self.mask[:T, :T]                                 # (T, T)
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights_dropped = self.attn_dropout(weights)
        out = weights_dropped @ v                                       # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)            # (B, T, C)
        out = self.resid_dropout(self.proj(out))
        if return_weights:
            return out, weights
        return out
```

Аргументы `forward`: `x: torch.Tensor` формы `[B, T, C]`; `return_weights: bool = False` — если `True`, вернуть дополнительно веса внимания. Возвращает `out` формы `[B,T,C]` либо кортеж `(out, weights)`.

Формы по шагам:

| Переменная | Операция | Форма (в обучении) |
|---|---|---|
| `x` | вход блока | `[B, T, 192]`, обычно `[32, 128, 192]` |
| `self.qkv(x)` | Linear | `[B, T, 576]` |
| `q, k, v` | `chunk(3, dim=-1)` | каждый `[B, T, 192]` |
| `q` после `view` | `[B,T,4,48]` | `[B, T, 4, 48]` |
| `q` после `transpose(1,2)` | `[B, 4, T, 48]` | `[B, H, T, D]` |
| `k`, `v` | аналогично | `[B, 4, T, 48]` |
| `k.transpose(-2,-1)` | ключи-столбцы | `[B, 4, 48, T]` |
| `scores` | `q @ k^T / sqrt(48)` | `[B, 4, T, T]` |
| `weights` | `softmax(scores, dim=-1)` | `[B, 4, T, T]` |
| `weights_dropped` | dropout весов | `[B, 4, T, T]` |
| `out` | `weights_dropped @ v` | `[B, 4, T, 48]` |
| `out` после склейки | transpose + view | `[B, T, 192]` |
| результат | `proj` + dropout | `[B, T, 192]` |

Пояснения к строкам:

- `.chunk(3, dim=-1)` делит последнюю размерность `576` на три равные части по `192`. Это возможно, потому что `qkv` — один Linear на `3*d_model`.
- `.view(B, T, H, D).transpose(1, 2)` переставляет оси в `[B, H, T, D]`, чтобы матричное умножение выполнялось независимо для каждой головы. `.contiguous()` перед обратным `.view(B, T, C)` нужен, потому что после `transpose` тензор не обязательно непрерывен в памяти; `view` требует совместимой раскладки.
- `masked_fill(~causal_mask, float("-inf"))` заменяет `scores` на `-∞` там, где маска `False` (верхний треугольник, `s > t`). В каждой строке `t` хотя бы диагональный элемент разрешён, поэтому строка не состоит целиком из `-∞` и softmax корректен. Softmax по `dim=-1` нормирует по ключам `s`.
- `weights` в `return_weights` — это вероятности **до** dropout (`weights_dropped` не возвращается). В текущем ноутбуке `return_weights=True` нигде не вызывается; параметр предусмотрен для визуализации/анализа внимания.
- Attention dropout применяется к вероятностям, а `resid_dropout` — к выходу подслоя; в `eval()` оба выключаются.

### 3.6. `FeedForward` и `TransformerBlock`

`FeedForward.__init__(d_model: int, d_ff: int, dropout: float)` — без значений по умолчанию; создаёт `self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model), nn.Dropout(dropout))`. `forward(x: torch.Tensor) -> torch.Tensor` возвращает `self.net(x)`. Все слои используют стандартные `bias=True` у `Linear`. Формы: `[B,T,192] → Linear → [B,T,512] → GELU → [B,T,512] → Linear → [B,T,192] → Dropout → [B,T,192]`. GELU действует поэлементно, линейные слои — по последней оси.

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x
```

Аргументы конструктора: `(d_model, n_heads, block_size, d_ff, dropout)` — все обязательные. `LayerNorm(d_model)` с параметрами по умолчанию (`eps=1e-5`, `elementwise_affine=True`) имеет обучаемые `weight` и `bias` по 192 элемента. Форма `x` на входе и выходе одна и та же — `[B,T,192]`. Сначала pre-LN attention с residual, затем pre-LN FFN с residual.

### 3.7. `GPT`: конструктор, инициализация, `forward`

```python
class GPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, d_model: int, n_heads: int,
                 n_layers: int, d_ff: int, dropout: float = 0.1) -> None:
```

Аргументы и фактические значения: `vocab_size=4096`, `block_size=128`, `d_model=192`, `n_heads=4`, `n_layers=4`, `d_ff=512`, `dropout=0.1` (единственный аргумент со значением по умолчанию).

Компоненты:

- `token_embedding = nn.Embedding(4096, 192)` — таблица токенных эмбеддингов;
- `position_embedding = nn.Embedding(128, 192)` — обучаемые позиционные эмбеддинги для позиций `0..127`;
- `dropout = nn.Dropout(0.1)` — dropout на сумме эмбеддингов;
- `blocks = nn.ModuleList([TransformerBlock(...) for _ in range(4)])`;
- `ln_f = nn.LayerNorm(192)` — финальная нормализация;
- `lm_head = nn.Linear(192, 4096, bias=False)`;
- `self.lm_head.weight = self.token_embedding.weight` — weight tying (одна матрица `[4096,192]`);
- `self.apply(self._init_weights)` — инициализация;
- цикл по `named_parameters()`: для имён, оканчивающихся на `proj.weight` или `net.2.weight`, повторная инициализация `N(0, 0.02/sqrt(2*n_layers))`. При `n_layers=4` это `0.02/sqrt(8) ≈ 0.00707`. Это выходная проекция attention и второй Linear FFN — именно они пишут в остаточную ветку; уменьшенная дисперсия (как в GPT-2) стабилизирует глубокую сеть.

```python
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

`_init_weights(module)` вызывается `apply` для каждого подмодуля. Linear-веса и Embedding-веса получают `N(0, 0.02)`, bias Linear обнуляются. LayerNorm не попадает ни в одну ветку и остаётся со стандартной инициализацией PyTorch (`weight=1`, `bias=0`). Поскольку `lm_head.weight` уже связан с `token_embedding.weight`, `apply` может повторно инициализировать ту же матрицу через `lm_head`; распределение то же самое, связь не теряется. `named_parameters()` по умолчанию убирает дубликаты, поэтому масштабирование residual-проекций не затрагивает связанную матрицу эмбеддингов.

**Число параметров.** Фактический вывод: `2 193 536` обучаемых параметров (`2.19 млн`). Слагаемые: `token_embedding` `4096×192=786 432`, `position_embedding` `128×192=24 576`, один блок `2·LayerNorm 768 + qkv 192×576=110 592 + proj 192×192=36 864 + FFN (192×512+512)+(512×192+192)=197 312`, итого блок `345 536`; четыре блока `1 382 144`; `ln_f` `384`. Сумма: `786 432 + 24 576 + 1 382 144 + 384 = 2 193 536`. Без weight tying добавились бы ещё 786 432 параметра (`lm_head`), итого было бы 2 979 968. Файл чекпоинта содержит 45 ключей; `token_embedding.weight` и `lm_head.weight` в нём указывают на одну и ту же область памяти.

```python
    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.block_size, ...
        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                    # (B, T, vocab_size)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD_ID)
        return logits, loss
```

Аргументы: `idx: torch.Tensor` формы `[B,T]` с целыми ID токенов; `targets: torch.Tensor | None = None` формы `[B,T]` с целевыми ID (уже сдвинутыми вызывающим кодом). Возвращает `logits` формы `[B,T,4096]`, если `targets is None`, иначе кортеж `(logits, loss)`, где `loss` — скаляр (среднее по неигнорируемым позициям).

Формы и смысл:

- `B, T = idx.shape`; `assert T <= 128` не позволяет превысить размер таблицы позиций.
- `positions = arange(T)` — вектор `[0, 1, ..., T-1]` на устройстве `idx`.
- `token_embedding(idx)` — `[B,T,192]`; `position_embedding(positions)` — `[T,192]`, после `[None,:,:]` — `[1,T,192]`; сложение broadcasting даёт `[B,T,192]`.
- `dropout`, 4 блока, `ln_f` сохраняют форму `[B,T,192]`.
- `lm_head(x)` — `[B,T,4096]`: для каждой позиции вектор логитов по всему словарю.
- При наличии целей `logits.reshape(-1, 4096)` — `[B·T, 4096]`, `targets.reshape(-1)` — `[B·T]`. `F.cross_entropy` считает среднюю CE по всем позициям, **кроме** позиций, где target равен `PAD_ID=0`. В потоковом обучении PAD не встречается, поэтому `ignore_index` фактически не срабатывает; `<eos>` имеет ID 2 и не игнорируется — модель учится предсказывать конец истории как обычный токен. Если бы батчи дополнялись PAD до фиксированной длины, `ignore_index` исключил бы такие позиции из лосса (но не из внимания — маску внимания для PAD здесь никто не строит).
- `targets` не сдвигаются внутри `forward`: это ответственность вызывающего кода (`val_y`, `yb`, `suffix_nll`).

### 3.8. `GPT.generate` и проверка причинности

```python
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = 40, eos_id: int | None = None) -> torch.Tensor:
```

Аргументы: `idx: torch.Tensor` формы `[B, L]` (в ноутбуке `B=1`); `max_new_tokens: int` — сколько новых токенов максимум добавить; `temperature: float = 0.8`; `top_k: int | None = 40`; `eos_id: int | None = None`. Возвращает `torch.Tensor` формы `[B, L + добавлено]` — **всю последовательность**, включая исходный `idx`.

```python
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)[:, -1, :]                     # логиты следующего токена
            if temperature == 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)  # greedy
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    top_vals, _ = torch.topk(logits, k, dim=-1)
                    logits = logits.masked_fill(logits < top_vals[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
            if eos_id is not None and next_token.item() == eos_id:
                break
        return idx
```

Логика по шагам:

1. `self.eval()` выключает dropout (и переводит модель в режим инференса); декоратор `@torch.no_grad()` отключает построение графа и экономит память. `generate` не возвращает модель обратно в `train()` — это важно, если после генерации продолжить обучение без явного `model.train()`.
2. `idx_cond = idx[:, -self.block_size:]` обрезает контекст слева до последних 128 токенов, чтобы не нарушить `assert T <= block_size`. Возвращаемая последовательность `idx` при этом не обрезается.
3. `logits = self(idx_cond)[:, -1, :]`: полный `forward` даёт `[B, T_cond, 4096]`; берётся только последняя позиция — вектор следующего токена `[B, 4096]`.
4. Ветка `temperature == 0.0` — **greedy**: `argmax(dim=-1, keepdim=True)` возвращает `[B,1]`, `top_k` в этой ветке игнорируется.
5. Иначе логиты делятся на `temperature`: меньшее значение делает распределение острее (увереннее), большее — более плоским и случайным; `0.8` — компромисс. При `top_k is not None`: `top_vals` содержит `k` наибольших логитов на строку, `top_vals[:, [-1]]` — порог (k-й по величине); все логиты ниже порога заменяются на `-∞`, после чего softmax перенормирует вероятности только по top-k. `k = min(top_k, 4096)` защищает от `top_k` больше словаря. Нюанс: при равных логитах на границе порога может остаться больше `k` кандидатов, но это редкий случай.
6. `F.softmax` даёт `probs` `[B,4096]`, `torch.multinomial(probs, num_samples=1)` сэмплирует один индекс из категориального распределения → `next_token` `[B,1]`.
7. `torch.cat([idx, next_token], dim=1)` дописывает токен в конец. Если `eos_id` задан и сгенерирован EOS — цикл прерывается. Условие `next_token.item() == eos_id` корректно только при `B=1` (в ноутбуке так и есть).
8. После цикла возвращается `idx` целиком; `generate_from_ids` затем декодирует его с `skip_special_tokens=True`.

**Проверка причинной маски (ячейка 9).** После создания модели:

```python
model.eval()
with torch.no_grad():
    probe = torch.randint(0, VOCAB_SIZE, (2, 16), device=device)
    probe2 = probe.clone(); probe2[:, 10] = (probe2[:, 10] + 1) % VOCAB_SIZE
    logits1, logits2 = model(probe), model(probe2)
    diff_past = (logits1[:, :10] - logits2[:, :10]).abs().max().item()
    diff_future = (logits1[:, 10:] - logits2[:, 10:]).abs().max().item()
assert diff_past < 1e-6 and diff_future > 1e-6
```

Берутся два одинаковых случайных батча `[2,16]`; во втором меняется только токен на позиции `10` (11-й по счёту). Если причинность соблюдена, логиты на позициях `0..9` не должны измениться, потому что они не могут видеть токен 10; логиты на позициях `10..15` измениться обязаны, так как позиция 10 входит в их контекст. `model.eval()` отключает dropout, иначе случайный dropout сам создал бы ненулевые различия. Фактический вывод: `max diff на позициях <10 = 0.00e+00`, `на позициях >=10 = 1.89e+00`; assert проходит.

### 3.9. Ячейка 11: оптимизатор, `get_lr`, `autocast_context`, валидация и цикл обучения

**Оптимизатор.**

```python
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.dim() >= 2],
    lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY
)
optimizer.add_param_group({"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0})
```

Две группы параметров: двумерные (веса матриц Embedding/Linear) с `weight_decay=0.05`; одномерные (bias и параметры LayerNorm) с `weight_decay=0.0`. На каждом шаге LR обеих групп всё равно перезаписывается на `lr_now`. AdamW с `betas=(0.9,0.95)` и `eps=1e-8` по умолчанию. Tied-матрица попадает в оптимизатор один раз (итератор `parameters()` дедуплицирует общие параметры).

**Расписание LR.**

```python
def get_lr(step: int) -> float:
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
```

`get_lr(step: int) -> float` принимает **номер шага с нуля** (точнее, аргумент `step = training_step - 1`). При `step < 200`: `lr = 3e-4 * (step+1)/200`; на шаге с аргументом 0 это `1.5e-6`, на аргументе 199 — ровно `3e-4`. При `step >= 200`: `progress = (step - 200) / 4800`, ограниченный сверху 1.0; `lr = 3e-4 * (0.1 + 0.9 * 0.5 * (1 + cos(π·progress)))`. В начале cosine-фазы множитель равен `0.1 + 0.9·1 = 1.0`, в конце (`progress=1`) — `0.1 + 0.9·0 = 0.1`, то есть `3e-5`. В цикле для шага `step=1..5000` вызывается `get_lr(step - 1)`, поэтому последний учебный шаг 5000 использует `get_lr(4999)`; в истории сохранено `3.00000289e-5` — практически нижняя граница. Валидационные вызовы приходятся на шаги 500, 1000, …, 5000 и записывают LR именно этих шагов (`2.974e-4`, …, `3.000e-5`).

**Autocast.**

`autocast_context()` не принимает аргументов: если `device.type == "cuda"`, возвращает `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`, иначе — `contextlib.nullcontext()` (ничего не делает). Это контекст-менеджер для `with autocast_context():`. Используется в `with autocast_context():` вокруг `forward`/потери и вокруг вызова модели в `suffix_nll`. Веса остаются `float32`; `bfloat16` ускоряет матричные операции на GPU, не требуя loss scaling.

**Валидация.**

`@torch.no_grad() def estimate_validation_loss() -> float` не принимает аргументов и возвращает `float`. Она вызывает `model.eval()`, создаёт список `losses`, в цикле `for i in range(EVAL_ITERS)` (20 итераций) под `with autocast_context():` делает `_, loss = model(val_x[i], val_y[i])` и добавляет `loss.item()`, затем вызывает `model.train()` и возвращает `float(np.mean(losses))` — средний CE-loss по 20 батчам `val_x[i]` формы `[32,128]` и `val_y[i]`. `@torch.no_grad()` и `model.eval()` отключают градиенты и dropout. Для каждого батча берётся средний loss по его 4096 позициям; поскольку все батчи одинакового размера и без PAD, среднее средних равно среднему по всем 81 920 позициям. После цикла всегда вызывается `model.train()`.

**Цикл обучения.** Перед циклом: `set_seed()` (сброс глобального RNG), при CUDA — `torch.cuda.empty_cache()`, `gen_train = torch.Generator().manual_seed(43)` (отдельный генератор для выбора train-окон), `history` с ключами `step, train_loss, val_loss, val_perplexity, lr`, `best_val_loss = inf`, `train_losses_window = []`, `t0 = time.time()`, `model.train()`.

На каждом шаге `step` от 1 до 5000:

1. `lr_now = get_lr(step - 1)`; для всех `param_group` устанавливается `group["lr"] = lr_now`.
2. `starts = torch.randint(0, len(train_stream) - BLOCK_SIZE - 1, (BATCH_SIZE,), generator=gen_train)` — 32 случайных стартов в train-потоке.
3. `xb = torch.stack([train_stream[i:i + BLOCK_SIZE] for i in starts]).to(device, non_blocking=True)` — форма `[32,128]`; `yb = torch.stack([train_stream[i+1 : i+BLOCK_SIZE+1] for i in starts]).to(device, non_blocking=True)` — `[32,128]`, цели, сдвинутые на один токен. Те же границы безопасности, что и для `val_x/val_y`. Окна могут пересекать границы историй и повторяться между шагами.
4. `optimizer.zero_grad(set_to_none=True)` — обнулить/освободить старые градиенты.
5. `with autocast_context(): _, loss = model(xb, yb)` — прямой проход в bf16 на CUDA, `loss` — средняя CE по 4096 позициям.
6. `loss.backward()` — обратный проход; `nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)` — обрезка глобальной нормы градиентов до 1.0.
7. `optimizer.step()` — обновление параметров; `train_losses_window.append(loss.item())` — сохранить числовое значение loss (без графа).
8. Если `step % 500 == 0` или `step == 5000`: `train_loss = mean(train_losses_window)` — среднее train-loss за последние 500 шагов (на первом чекпоинте — за шаги 1..500); `val_loss = estimate_validation_loss()`, `val_ppl = exp(val_loss)`; в `history` добавляются шаг, train_loss, val_perplexity, val_loss, `lr_now`; окно train-loss очищается. Если `val_loss < best_val_loss`, сохраняется `state_dict` в `gpt_best.pt` и печатается звёздочка `*`. В конце печатаются `train_loss`, `val_loss`, `val_ppl`, `lr_now`, прошедшее время и `tok/s ≈ step * BATCH_SIZE * BLOCK_SIZE / elapsed`. Здесь `elapsed` — время от начала цикла, включая валидации и сохранения; `step*32*128` — число обработанных позиций (с учётом повторов), а не уникальных токенов.

После цикла: печать общего времени и лучшего `val_loss`; `model.load_state_dict(torch.load(OUT_DIR / "gpt_best.pt", map_location=device))` — загрузка лучших весов; сохранение `history` в `training_history.json`. Поскольку `val_loss` улучшался на каждой из 10 проверок, лучшим оказался последний шаг 5000, и загруженный чекпоинт совпадает с финальным. Обучение не останавливается по early stopping; лучшие веса выбираются только по сохранённой копии.

Фактическая история (все 10 точек отмечены `*`):

| Шаг | train_loss | val_loss | val_perplexity | lr |
|---:|---:|---:|---:|---:|
| 500 | 5.2226 | 3.9203 | 50.42 | 2.974e-4 |
| 1000 | 3.7327 | 3.4517 | 31.55 | 2.820e-4 |
| 1500 | 3.4049 | 3.2102 | 24.79 | 2.541e-4 |
| 2000 | 3.2159 | 3.0551 | 21.22 | 2.167e-4 |
| 2500 | 3.0844 | 2.9526 | 19.16 | 1.739e-4 |
| 3000 | 2.9929 | 2.8680 | 17.60 | 1.301e-4 |
| 3500 | 2.9205 | 2.8159 | 16.71 | 9.007e-5 |
| 4000 | 2.8792 | 2.7787 | 16.10 | 5.795e-5 |
| 4500 | 2.8495 | 2.7562 | 15.74 | 3.719e-5 |
| 5000 | 2.8329 | 2.7417 | 15.51 | 3.000e-5 |

Ячейка 13 строит два графика: loss (train/val) и val perplexity, с пунктирной кривой LR на второй оси `twinx()`; сохраняет `fig02_training_curves.png`. Отдельный график `fig03_lr_schedule.png` рисует `get_lr(s-1)` для всех `s=1..5000`.

### 3.10. Ячейка 15: `suffix_nll` и оценка на второй половине историй

```python
@torch.no_grad()
def suffix_nll(model: GPT, ids: list[int], block_size: int = BLOCK_SIZE, stride: int | None = None):
    model.eval()
    n = len(ids)
    cut = max(1, (n - 2) // 2)              # содержательные токены: ids[1:-1]
    suffix_start = 1 + cut                  # индекс первого токена цели в ids
    if suffix_start >= n:
        return 0.0, 0
    stride = stride or max(1, block_size // 2)
    idx_tensor = torch.tensor(ids, dtype=torch.long, device=device)
    covered = torch.zeros(n, dtype=torch.bool, device=device)
    total_nll = 0.0
    total_count = 0
    start = 0
    while start < n - 1 and not bool(covered[suffix_start:].all()):
        end = min(start + block_size, n - 1)          # число предсказываемых позиций
        x = idx_tensor[start:end].unsqueeze(0)
        targets_idx = torch.arange(start + 1, end + 1, device=device)
        eligible = (targets_idx >= suffix_start) & (~covered[targets_idx])
        if eligible.any():
            with autocast_context():
                logits = model(x)[0]                  # (T, V)
            sel_positions = targets_idx[eligible] - (start + 1)
            sel_targets = idx_tensor[targets_idx[eligible]]
            nll = F.cross_entropy(logits[sel_positions].float(), sel_targets, reduction="sum")
            total_nll += nll.item()
            total_count += int(eligible.sum().item())
            covered[targets_idx[eligible]] = True
        start += stride
    return total_nll, total_count
```

Аргументы: `model: GPT`; `ids: list[int]` — полная история `[BOS, ..., EOS]`; `block_size: int = BLOCK_SIZE` (128); `stride: int | None = None` (по умолчанию `max(1, block_size//2) = 64`). Возвращает кортеж `(total_nll: float, total_count: int)` — сумма NLL и число оценённых целевых токенов.

Разбор:

- `@torch.no_grad()` и `model.eval()` — без градиентов и dropout.
- `n = len(ids)`; содержательные токены — `ids[1:-1]`, их `n-2`. `cut = max(1, (n-2)//2)` совпадает с логикой `split_story`. `suffix_start = 1 + cut` — абсолютный индекс в `ids` первого токена второй половины. Если история слишком короткая и `suffix_start >= n`, возвращается `(0.0, 0)`. В нормальной истории цели — это все позиции от `suffix_start` до `n-1` включительно, то есть вторая половина содержательных токенов **плюс завершающий `<eos>`**; BOS и первая половина не оцениваются. Для целей `suffix_nll` не вызывает `split_story`, но формула та же.
- `covered` — булев вектор длины `n` на устройстве; отмечает, какие позиции-цели уже получили NLL, чтобы не учитывать токен дважды при перекрытии окон.
- Окно начинается с `start` (сначала 0), `start` растёт на `stride=64`. `end = min(start + block_size, n - 1)`. Вход `x = idx_tensor[start:end]` имеет длину `end - start`, после `unsqueeze(0)` — форму `[1, T_window]`. `targets_idx = arange(start+1, end+1)` — абсолютные позиции целей, которые предсказывают строки логитов этого окна: строка `j` входа (абсолютный индекс `start+j`) предсказывает токен `start+j+1`. Последняя цель `end` не выходит за `n-1`, так что `x` не содержит целевой токен последней позиции.
- `eligible = (targets_idx >= suffix_start) & (~covered[targets_idx])` — цели, которые относятся ко второй половине и ещё не оценены. Если таких нет, модель даже не вызывается (`if eligible.any()`).
- `logits = model(x)[0]`: `model(x)` при `targets=None` возвращает `[1, T_window, 4096]`, `[0]` даёт `[T_window, 4096]`.
- `sel_positions = targets_idx[eligible] - (start + 1)` — индексы строк логитов, соответствующие выбранным целям (строка 0 предсказывает `start+1`, строка 1 — `start+2` и т.д.). `sel_targets = idx_tensor[targets_idx[eligible]]` — правильные токены. `logits[sel_positions]` — `[m, 4096]`, `sel_targets` — `[m]`.
- `F.cross_entropy(..., reduction="sum")` считает **сумму** NLL по `m` токенам (а не среднее); `.float()` переводит срез в `float32` перед потерей, вызов находится уже вне блока `autocast`. Результат `.item()` прибавляется к `total_nll`; `covered` для этих позиций становится `True`.
- После цикла `total_nll` и `total_count` агрегируются по всем историям: `suffix_loss = total_nll / total_tokens` — взвешенное по токенам среднее NLL, а не среднее перплексий историй; `suffix_ppl = exp(suffix_loss)`.

**Как выбираются окна и что делает `covered`.** Окна идут с шагом 64: старты `0, 64, 128, 192, ...`, каждое окно длины не более 128 предсказывает следующие позиции. Соседние окна перекрываются на 64 токена, поэтому без `covered` часть токенов посчиталась бы дважды. `covered` гарантирует, что каждый токен суффикса учитывается ровно один раз. Модель всегда видит только левый контекст и текущий токен, будущее скрыто причинной маской.

**Пример на реальной истории №0 из таблицы ноутбука (320 токенов).** `n=320`, `n-2=318`, `cut=159`, `suffix_start=160`; цели — позиции `160..319`, всего `160` токенов (159 токенов второй половины + EOS). Окно `start=0` покрывает цели `1..128` — среди них нет `>=160`, поэтому пропускается. Далее: `start=64` — цели `65..192`, впервые оцениваются `160..192` (33 токена); `start=128` — цели `129..256`, новые `193..256` (64); `start=192` — `end=min(320,319)=319`, цели `193..319`, новые `257..319` (63). Итого `33+64+63=160` токенов; после этого `covered[160:]` полностью `True`, и цикл завершается. Для этой истории использованы контексты окон, начинающихся с индексов 64, 128 и 192.

Важная тонкость: в markdown-описании ноутбука сказано «с максимально доступным левым контекстом», однако окна стартуют с фиксированным шагом 64 от начала, поэтому для токена, впервые попавшего в окно со стартом 64 или 128, левый контекст короче максимально возможных 128 токенов (например, для цели 160 в окне `start=64` доступны 96 токенов контекста: позиции 64..159). На корректность (отсутствие утечки будущего и однократный учёт) это не влияет, но при интерпретации метрики стоит помнить.

**Фактическая оценка.** `N_EVAL_STORIES = 40`, цикл по `test_ids_per_story[:40]`; модель к этому моменту — загруженный лучший чекпоинт. Получено: `40` историй, `3520` токенов во второй половине, `suffix_loss = 2.6796` (`2.679575715662742` в `test_metrics.json`), `suffix_perplexity = 14.58` (`14.57890638183608`), perplexity на фиксированных окнах valid `15.51` (вызов `estimate_validation_loss()` уже после оценки). В `test_metrics.json` также записаны `best_val_loss = 2.7417190790176393`, `best_val_perplexity = 15.513631344406367`, `train_time_min = 1.8933998465538024`, `n_params = 2193536`.

Почему suffix-PPL (`14.58`) ниже val-PPL (`15.51`) — не ошибка: метрики считаются на разных данных и условиях. Val-PPL — среднее по 81 920 позициям случайных фиксированных окон потока valid; suffix-PPL — по 3520 токенам вторых половин 40 историй при условии уже данного начала истории, причём для каждого токена целевой части доступен некоторый левый контекст, а сама задача «продолжить уже начатую историю» может быть проще. Кроме того, 40 историй — маленькая выборка с большим статистическим разбросом; и строго говоря, эти 40 историй входят в те же 1000 valid-историй, по окнам которых выбирался лучший чекпоинт, поэтому это скорее контрольная, чем полностью независимая тестовая оценка. В ноутбуке также выводится таблица первых 5 разбиений `начало → конец` (например, история 0: 320 всего, 159 начало, 159 конец; история 1: 131 всего, 64 и 65).

### 3.11. Ячейка 17: обёртки генерации и примеры

`generate_from_ids(prompt_ids: list[int], max_new_tokens: int = 120, temperature: float = 0.8, top_k: int | None = 40, seed: int | None = None) -> str`: при заданном `seed` вызывает `set_seed(seed)` (сбрасывает глобальные генераторы, что делает sampling воспроизводимым; для greedy seed фактически не важен). Собирает `idx = torch.tensor([[BOS_ID] + prompt_ids], dtype=torch.long, device=device)` формы `[1, 1+len(prompt_ids)]`, вручную добавляя `BOS_ID` перед `prompt_ids`. Вызывает `model.generate(idx, max_new_tokens=..., temperature=..., top_k=..., eos_id=EOS_ID)`, декодирует всю последовательность `tokenizer.decode(out[0].tolist(), skip_special_tokens=True)` и возвращает строку, включающую исходный промпт и сгенерированное продолжение.

`generate_from_text(prompt: str, max_new_tokens: int = 120, temperature: float = 0.8, top_k: int | None = 40, seed: int | None = None) -> str` — обёртка с теми же значениями по умолчанию: кодирует текст без спецтокенов (`tokenizer.encode(prompt).ids`) и передаёт результат в `generate_from_ids`, где BOS добавляется. Возвращает строку.

Фактические примеры:

- **Истории из valid (индексы 1, 4, 7)**: начало декодируется из первой половины, реальный конец — из второй; генерация greedy (`temperature=0.0`, `max_new_tokens=100`, `seed=42`). На истории про собаку Макса и ромашку Дейзи модель сначала связно продолжает (`... His name was Max. Max was very happy and wanted to play with his friends.`), но затем зацикливается на диалоге `Max said, "I want to play with you..."`. В историях №4 и №7 также видны повторы (`He tried to get it, but it was too late.`, `Max was sad and didn't know what to do.`). Это типичная деградация greedy-декодирования маленькой модели.
- **Собственные затравки (3 штуки)**: `temperature=0.8`, `top_k=40`, `max_new_tokens=130`, seed’ы `100, 101, 102`. Тексты сохраняют сказочный стиль и локальную грамматику, но сэмплирование более разнообразно и менее управляемо: появляются новые имена (Lily, Tom, Sam, Tim), скачки сущностей и странные фразы. Пример первой затравки начинается с `Once upon a time, there was a little girl named Anna...`, а продолжение уходит к `"Hi, Lily, stop it!" Tom said`. Это иллюстрирует компромисс greedy (детерминированно, но склонно к циклам) и sampling (разнообразнее, но может терять связность).

---

## 4. Почему выбраны такие гиперпараметры

Значения зафиксированы в ячейке 2; ниже — обоснование, вытекающее из кода, выводов ноутбука и бюджета времени.

| Параметр | Значение | Обоснование по коду и результатам |
|---|---:|---|
| `TRAIN_STORIES` | 12 000 | Полный TinyStories train ≈1.9 ГБ; в репозитории лежит фрагмент 20 МБ (23 309 историй). 12 000 историй дают 2.638 млн токенов (в среднем 219.8 токена на историю) — достаточно для демонстрации и обучения за минуты, без скачивания гигабайтов. |
| `VAL_STORIES` | 1 000 | Официальный valid не используется для обучения; 1000 историй = 197 585 токенов. Из них строятся 640 фиксированных окон (`EVAL_ITERS×BATCH_SIZE`) для валидации; для suffix-оценки берутся первые 40 историй. |
| `VOCAB_SIZE` | 4 096 | Компактный Byte-Level BPE: покрывает байты и частые подслова, не даёт OOV, ограничивает размер `token_embedding`/`lm_head` (786 432 параметра в связанной матрице) и softmax. Факт: BPE обучен за 1.0 с; 703 символа → 177 токенов. |
| `BLOCK_SIZE` | 128 | Контекст 128 токенов: стандартная степень двойки, позиционная таблица `Embedding(128,192)`, приемлемая цена attention `O(T^2)` и памяти. Истории в среднем длиннее (219.8 токена), поэтому модель видит лишь локальное окно, но для коротких сказок этого достаточно для демонстрации. |
| `BATCH_SIZE` | 32 | Один шаг обрабатывает `32×128 = 4096` позиций; батч хорошо заполняет GPU и даёт устойчивую оценку градиента при малом числе шагов. 5000 шагов × 4096 = 20.48 млн обработанных позиций (≈7.8 прохода по потоку train в пересчёте на позиции). |
| `D_MODEL` | 192 | Небольшая ширина, делится на 4 головы (`head_dim=48`), позволяет держать модель на 2.19 млн параметров и обучать её за ~2 минуты на RTX 3060. |
| `N_HEADS` | 4 | Четыре независимых подпространства внимания по 48 измерений; достаточно для разных типов зависимостей при компактной модели, `assert d_model % n_heads == 0` выполняется. |
| `N_LAYERS` | 4 | Четыре блока Transformer: достаточная глубина для изучения простых языковых закономерностей и при этом быстрый проход. От числа слоёв зависит масштаб инициализации residual-проекций `0.02/sqrt(2·4)`. |
| `D_FF` | 512 | Расширение FFN примерно в 2.67 раза (`512/192`), степень двойки; меньше классического `4d=768`, что снижает число параметров и время, сохраняя нелинейность. В выводе FFN — самая крупная часть блока (197 312 из 345 536 параметров). |
| `DROPOUT` | 0.1 | Умеренная регуляризация (эмбеддинги, веса внимания, выход attention, выход FFN). На маленькой модели и 12 тыс. историй риск переобучения есть, но loss на val продолжает падать; 0.1 — стандартное безопасное значение. |
| `MAX_STEPS` | 5 000 | Ограничение времени обучения (фактически 113.6 с). Кривые на шаге 5000 ещё снижаются, то есть модель не вышла на полное плато; 5000 — компромисс «показать обучение за пару минут». |
| `EVAL_EVERY` | 500 | 10 точек оценки (500, 1000, …, 5000) — достаточно для графиков и выбора лучшего чекпоинта, при этом валидация не занимает много времени. |
| `EVAL_ITERS` | 20 | Валидация по 20 батчам × 32 окна × 128 = 81 920 токенов; приемлемая точность оценки без больших затрат. |
| `WARMUP_STEPS` | 200 | 4% от 5000 шагов: LR растёт линейно от `1.5e-6` до `3e-4`, чтобы ранние шаги AdamW не дестабилизировали модель. |
| `LR` | 3e-4 | Типичный стартовый LR для небольших Transformer с AdamW; с warmup и cosine даёт плавное падение loss (val loss 3.92 → 2.74). |
| `WEIGHT_DECAY` | 0.05 | Стандартная L2-регуляризация матриц в AdamW; bias и LayerNorm не штрафуются (`weight_decay=0.0`), чтобы не искажать масштабы и сдвиги. |
| `GRAD_CLIP` | 1.0 | Ограничение глобальной нормы градиента; страховка от редких больших шагов, особенно в начале обучения. |
| `RANDOM_STATE` | 42 | Воспроизводимость инициализации, выбора train-окон (через отдельный генератор с seed 43) и примеров; `gen_val` имеет seed 123, seed’ы генерации — 42, 100, 101, 102. |

---

## 5. Фактические результаты

**Данные и токенизация.** Train: 12 000 историй, 2 638 013 токенов, средняя длина 219.8 токена; valid/test: 1000 историй, 197 585 токенов, средняя длина 197.6. Длины train в символах: среднее 868.5, медиана 780, 99-й процентиль 4524. BPE: словарь 4096, `<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3`, обучение 1.0 с, кодирование 6.1 с.

**Модель.** 2 193 536 параметров (2.19 млн), 4 слоя, 4 головы, `d_model=192`, `head_dim=48`, `d_ff=512`, контекст 128. Проверка причинности: различие логитов на прошлых позициях `0.00e+00`, на изменённых/будущих — `1.89e+00`.

**Обучение.** 5000 шагов, 113.6 с = 1.9 мин, средний темп на последней печати `≈180 276 tok/s` (кумулятивно, с учётом валидаций). `best_val_loss=2.7417`, `best_val_perplexity=15.51` на шаге 5000; все 10 проверок улучшали результат и сохраняли `gpt_best.pt`. Финальный LR `3.00e-5` (10% от пикового `3e-4`). Кривая: train_loss 5.22 → 2.83, val_loss 3.92 → 2.74, val PPL 50.42 → 15.51. К концу обучения val loss ещё снижается, то есть 5000 шагов — не точка насыщения.

**Оценка на второй половине историй.** 40 историй, 3520 целевых токенов: `suffix_loss=2.6796`, `suffix_perplexity=14.58`. На фиксированных валидационных окнах: `15.51`. Средняя perplexity на целевом токене около 15 означает, что модель в среднем ведёт себя так, будто выбирает примерно из 15 равновероятных BPE-токенов; это заметно лучше случайного выбора из 4096, но далеко от качества больших LLM.

**Генерация.** Greedy-продолжения историй valid (100 новых токенов) начинаются связно и в стиле сказки, но затем зацикливаются на повторяющихся фразах; sampling с `temperature=0.8, top_k=40` (130 токенов) даёт более разнообразные, но менее связные тексты с путаницей имён и сущностей. Примеры приведены в ячейке 17 и кратко разобраны в разделе 3.11.

---

## 6. Возможные вопросы преподавателя и ответы

1. **Зачем в `load_stories` параметр `drop_edges=True` и почему берётся `parts[1:-1]`?** Файл делится по `<|endoftext|>`. В обрезанном фрагменте train первый и последний куски могут быть обрывками историй, а у официального valid по краям идут пустые/служебные части. `parts[1:-1]` гарантированно убирает оба края; затем `[p for p in parts if len(p) > 0]` удаляет пустые строки. При `drop_edges=False` отбрасывается только незавершённый последний кусок.
2. **Почему Byte-Level BPE, а не пословная или посимвольная токенизация?** Пословная требует огромного словаря и сталкивается с OOV; посимвольная даёт слишком длинные последовательности и слабую семантику. Byte-Level BPE начинает с 256 байтов (нет неизвестных символов, поддержка Unicode и опечаток), а частые пары сливает в подслова; словарь 4096 — компромисс по размеру эмбеддингов и длине контекста. В выводе 703 символа сжимаются в 177 токенов.
3. **Как обучается токенизатор в `train_bpe` и что значат его параметры?** BPE-тренер проходит по `texts`, считает частоты соседних пар токенов и сливает самую частую пару в новый токен; процесс повторяется, пока размер словаря не достигнет `vocab_size=4096` или не останется пар с частотой ≥ `min_frequency=2`. `initial_alphabet=ByteLevel.alphabet()` заранее включает все байтовые символы, `special_tokens=[...]` резервирует 4 спецтокена, `train_from_iterator` обучает без обязательного создания полного списка строк. После обучения токенизатор сохраняется в JSON.
4. **Как `split_story` делит историю и почему в тесте начало/конец могут быть разной длины?** `content = ids[1:-1]` убирает BOS и EOS. `cut = max(1, len(content)//2)`, возвращаются `content[:cut]` и `content[cut:]`. При нечётной длине вторая часть на один токен длиннее; при чётной — равны. Разрез идёт по границе токенов, а не по предложениям. `max(1, ...)` защищает от нулевого разреза на крошечных последовательностях.
5. **Как устроен `train_stream` и почему в нём нет отдельного разделителя между историями?** Поток — конкатенация всех `encode_story(history)`: `[BOS, ..., EOS, BOS, ..., EOS, ...]`. Конец истории обозначается `<eos>`, начало следующей — `<bos>`; этих двух спецтокенов достаточно, чтобы модель видела границы документов. Обучение на случайных окнах потока может захватывать переход `EOS → BOS`, что позволяет модели выучить и завершение, и начало истории; отдельная маска, запрещающая внимание через границу документа, не используется.
6. **Как строятся `val_x` и `val_y`, почему форма `(20, 32, 128)` и почему `i+1`?** `gen_val` с seed 123 выбирает 640 стартов `i`. Для каждого старта `val_x` — окно `[i, i+127]`, а `val_y` — `[i+1, i+128]`, то есть цели сдвинуты на один токен вперёд: логит на позиции `t` окна предсказывает токен `t+1`. После `stack` и `view(20, 32, 128)` получается 20 батчей по 32 окна длины 128 — ровно под `EVAL_ITERS` и `BATCH_SIZE`. Фиксированный seed обеспечивает одинаковые окна на всех проверках.
7. **Что делает `self.qkv(x).chunk(3, dim=-1)` и почему `qkv` — один слой?** `qkv` — `Linear(192 → 576, bias=False)`. `chunk(3, dim=-1)` делит последнюю ось на три равные части по 192, соответствующие `Q`, `K`, `V`. Один слой на `3d` вместо трёх отдельных — компактнее и быстрее (одно матричное умножение). `bias=False` уменьшает число параметров; смещения при необходимости могут быть выучены следующими слоями.
8. **Почему `scores` делятся на `sqrt(head_dim)`?** `head_dim=48`, и скалярное произведение двух векторов размерности 48 имеет дисперсию порядка 48. Без масштабирования значения `scores` были бы крупными, softmax — слишком острым, градиенты через него — маленькими. Деление на `sqrt(48)` нормирует дисперсию к порядку 1 и стабилизирует обучение.
9. **Как именно работает причинная маска в коде и почему `persistent=False`?** `torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))` даёт `True` для `s <= t`. В `forward` берётся срез `mask[:T,:T]`, затем `scores.masked_fill(~causal_mask, -inf)` заменяет все позиции `s > t` на `-∞`, и softmax по ключам даёт там 0. `register_buffer` переносит маску на GPU вместе с моделью, а `persistent=False` не сохраняет её в `state_dict` — при загрузке маска всё равно создаётся конструктором. Это видно по `gpt_best.pt`: ключа `mask` там нет.
10. **Почему `softmax` вызывается по `dim=-1`, и что возвращает `return_weights=True`?** `scores` имеет форму `[B,H,T,T]`, последняя ось — ключи `s`. Softmax по `dim=-1` нормирует каждую строку запроса `t` так, чтобы сумма весов по разрешённым ключам была 1. `dim` нельзя путать с осью запросов. При `return_weights=True` возвращается `(out, weights)`, где `weights` — вероятности, полученные сразу после `F.softmax`, **до** `attn_dropout`; в основном коде параметр не используется.
11. **Зачем в `TransformerBlock` pre-LN и residual connection? Почему `ln_f` стоит в конце?** Residual `x + f(x)` даёт градиенту прямой путь через все блоки и заставляет подслой учить поправку, а не всё представление заново. Pre-LN (`LayerNorm` перед attention/FFN) оставляет residual-поток ненормированным и устойчивее для глубоких сетей, чем post-LN. Финальный `ln_f` нормирует накопленное представление перед `lm_head`, стабилизируя логиты.
12. **Зачем нужен `FeedForward`, почему GELU и почему `D_FF=512`, а не `4·192=768`?** Attention смешивает информацию между позициями, но внутри позиции признаки преобразуются только линейными проекциями; FFN добавляет нелинейность и расширяет пространство признаков до 512, а затем сжимает обратно до 192. GELU — гладкая активация, стандартная для GPT. `D_FF=512` — степень двойки, примерно `2.67·d_model`; это уменьшенный вариант ради компактности модели и скорости, хотя в тексте ноутбука формула упомянута как `4d`. Dropout стоит после второго Linear.
13. **Зачем позиционные эмбеддинги и почему `position_embedding(positions)[None, :, :]`?** Без позиций self-attention не различает порядок токенов. `positions = arange(T)` даёт `[T]`; `position_embedding` возвращает `[T,192]`, а `[None,:,:]` добавляет ось батча → `[1,T,192]`, что broadcasting-сложением складывается с `[B,T,192]`. Позиции 0..127 обучаемые, как в GPT-2; `assert T <= block_size` не даёт выйти за пределы таблицы. В отличие от синусоид, позиционные векторы выучиваются вместе с моделью.
14. **Что такое weight tying, как он реализован и на что влияет?** Одна и та же матрица `[4096,192]` используется как `token_embedding.weight` и как `lm_head.weight` (`lm_head.weight = token_embedding.weight`). Это не копирование, а один `Parameter`: градиенты от входа и выхода суммируются, число параметров уменьшается на 786 432 (с 2 979 968 до 2 193 536), а входные и выходные токенные представления живут в общем пространстве. `lm_head` без bias, чтобы формы и операция `x @ W^T` были согласованы. В `gpt_best.pt` обе записи разделяют память.
15. **Зачем `_init_weights` и отдельный цикл для `proj.weight` и `net.2.weight`?** `_init_weights` задаёт нормальную инициализацию `N(0,0.02)` для Linear/Embedding и нулевые bias; LayerNorm остаётся со стандартными `1/0`. Выходные проекции attention (`proj.weight`) и FFN (`net.2.weight`) пишут в residual-ветку, поэтому им уменьшают std до `0.02/sqrt(2·n_layers) ≈ 0.00707`, как в GPT-2: это предотвращает рост дисперсии остатка с глубиной и стабилизирует обучение. `named_parameters()` не дублирует связанный вес, поэтому масштабирование не ломает weight tying.
16. **Почему `forward` не сдвигает `targets`, а требует уже сдвинутые?** `forward` — универсальный метод: он просто сопоставляет логит позиции `t` с `targets[:, t]`. Сдвиг — обязанность вызывающего кода: в обучении `yb` берётся из `train_stream[i+1:i+129]`, в валидации `val_y` — из `val_stream[i+1:i+129]`, в `suffix_nll` цели сдвинуты через `targets_idx = start+1..end`. Если бы `forward` сдвигал сам, это усложнило бы использование произвольных целей и `suffix_nll`.
17. **Почему `F.cross_entropy` применяется к `logits`, а не к вероятностям? Что такое `ignore_index=PAD_ID`?** `logits` — сырые оценки `[B,T,4096]`; `F.cross_entropy` внутри сам делает численно устойчивый `log_softmax` и NLL, поэтому передавать softmax-вероятности не нужно. `logits.reshape(-1,4096)` и `targets.reshape(-1)` выравнивают все `B·T` позиций. `ignore_index=0` исключает из среднего позиции, где target равен `<pad>`; в потоковых окнах PAD нет, так что это запасной механизм, а `<eos>=2` учитывается как обычная цель.
18. **Как считается perplexity и что означает значение 15.51?** `val_ppl = exp(val_loss)`. Если средняя кросс-энтропия на токен равна 2.7417 ната, то `exp(2.7417)=15.51`. Это геометрическое среднее `1/p(правильный токен)`; интерпретация — эффективное число равновероятных вариантов, из которых модель «выбирает» следующий BPE-токен. Сравнивать PPL можно только при одинаковой токенизации и одинаковой области оценки.
19. **Как работает `GPT.generate` и почему `idx_cond = idx[:, -self.block_size:]`?** Это авторегрессионный цикл: на каждом шаге берутся последние не более 128 токенов `idx_cond`, модель возвращает логиты всех позиций, выбирается только последняя `[:, -1, :]` — распределение следующего токена. Токен добавляется в `idx`, и процесс повторяется до `max_new_tokens` или до `eos_id`. Обрезка нужна из-за `assert T <= block_size` и таблицы позиций на 128; при этом старые токены перестают влиять на условие, но остаются в возвращаемом `idx`. Кэша ключей/значений нет, поэтому каждый шаг заново считает весь контекст.
20. **Чем greedy отличается от sampling с temperature и top-k в коде?** При `temperature == 0.0` берётся `argmax` логитов — детерминированный, самый вероятный токен; `top_k` не используется. При `temperature > 0` логиты делятся на температуру (меньше — распределение острее, больше — площе), затем при `top_k=40` остаются только 40 наибольших логитов (остальные `-inf`), softmax перенормирует вероятности, и `torch.multinomial` сэмплирует токен. Greedy склонен к повторам (видно в примерах valid), sampling разнообразнее, но может уходить от темы.
21. **Что делают `@torch.no_grad()` и `self.eval()` в `generate`? Что будет, если забыть `eval()`?** `no_grad` отключает построение графа вычислений и экономит память/время на инференсе. `eval()` выключает dropout (и переводит LayerNorm в eval-режим, хотя здесь он не зависит от батча); без `eval()` dropout продолжал бы случайно занулять веса внимания и активации, и генерация стала бы недетерминированной даже при greedy. `generate` не вызывает `model.train()` в конце, поэтому после инференса модель остаётся в eval-режиме.
22. **Как проверяется, что маска действительно причинная, и почему `probe2[:, 10]` меняется именно так?** В `probe2` изменяется только токен на позиции 10 (`(значение+1) % VOCAB_SIZE`). Сравниваются логиты двух проходов: на позициях `0..9` максимальное абсолютное различие должно быть 0, потому что они не видят позицию 10; на позициях `10..15` различие должно быть >0, потому что позиция 10 и последующие её видят. `model.eval()` убирает случайность dropout, `torch.no_grad()` ускоряет проверку. Факт: `0.00e+00` и `1.89e+00`, assert проходит.
23. **Зачем в AdamW две группы параметров и почему `weight_decay` не применяется к одномерным?** Матричные веса (Embedding/Linear) регуляризуются через `weight_decay=0.05`, чтобы ограничивать их рост и улучшать обобщение. Bias и параметры LayerNorm (одномерные) — это сдвиги и масштабы, их штрафование смещало бы нормализацию и ухудшало обучение, поэтому для них `weight_decay=0.0`. В AdamW weight decay разцеплён с градиентом, то есть не добавляется в момент второго момента. `betas=(0.9,0.95)` — стандартные для Transformer.
24. **Как работает `get_lr`, почему в цикле передаётся `step - 1` и чему равен LR в конце?** До шага с аргументом 199 (первые 200 учебных шагов) LR линейно растёт: `3e-4*(arg+1)/200`, от `1.5e-6` до `3e-4`. Далее `progress=(arg-200)/4800`, LR `=3e-4*(0.1+0.9*0.5*(1+cos(π·progress)))`, то есть плавно падает до `3e-5` (10% от пика) при `progress=1`. Передача `step-1` означает, что учебный шаг 1 использует аргумент 0, а шаг 5000 — аргумент 4999; в истории последний LR `3.00000289e-5`, практически нижняя граница. Отдельного `scheduler.step()` нет: LR вручную присваивается группам оптимизатора.
25. **Что делает `autocast_context`, почему `bfloat16` и почему нет `GradScaler`?** На CUDA функция возвращает `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`: матричные операции идут в bf16 быстрее, веса остаются fp32; на CPU возвращается `nullcontext()` и всё считается в fp32. `bfloat16` имеет широкий диапазон экспоненты (8 бит), поэтому переполнения/недополнения менее опасны, чем у fp16, и масштабирование лосса `GradScaler` не требуется. Autocast оборачивает `forward` и вычисление loss, а также прямой проход в `suffix_nll`.
26. **Как работает `estimate_validation_loss` и почему она возвращает честное среднее по токенам?** Функция идёт по 20 фиксированным батчам `val_x[i]`, `val_y[i]`, в `model.eval()` и `no_grad` считает `loss` (среднюю CE на 4096 позиций каждого батча), накапливает `loss.item()` и возвращает `np.mean(losses)`. Все батчи имеют одинаковый размер `[32,128]` и не содержат PAD, поэтому среднее батчевых средних равно среднему по всем 81 920 позициям. В конце вызывается `model.train()`, чтобы вернуть режим обучения. Фиксированные окна делают метрику сравнимой между шагами.
27. **Как работает `suffix_nll`: зачем `cut`, `suffix_start`, `covered`, `eligible`, `sel_positions`?** `cut=max(1,(n-2)//2)` отделяет вторую половину содержательных токенов, `suffix_start=1+cut` — абсолютный индекс её первого токена (с учётом BOS). `covered` длины `n` не даёт посчитать один целевой токен дважды при перекрытии окон. Окно `start` предсказывает цели `start+1..end`; `eligible` оставляет только цели `>= suffix_start` и ещё не покрытые. `sel_positions = targets_idx[eligible] - (start+1)` переводит абсолютные позиции целей в индексы строк логитов `[T_window,4096]`; `sel_targets` — соответствующие правильные ID. `F.cross_entropy(..., reduction="sum")` даёт сумму NLL, `covered` обновляется. Возвращаются `(total_nll, total_count)`; итоговый loss — отношение сумм, а не среднее перплексий.
28. **Почему `suffix_perplexity` (14.58) ниже `val_perplexity` (15.51)?** Это разные протоколы. Val-PPL — среднее по 81 920 позициям случайных фиксированных окон потока valid; suffix-PPL — по 3520 токенам вторых половин 40 историй при уже заданном начале (модель продолжает конкретную историю, а не начинает с произвольного места). Плюс сказывается малый объём выборки (40 историй) и разная структура целей. Обе метрики корректны, но не должны совпадать. Строгая оговорка: эти 40 историй входят в 1000 valid-историй, использованных для выбора чекпоинта по val-loss, поэтому «тест» здесь не полностью независим от выбора модели.

---

## 7. Подводные камни и ограничения

1. **Маленькая модель и малое обучение.** 2.19 млн параметров, 12 тыс. историй, 5000 шагов (≈20.48 млн обработанных позиций, ≈7.8 прохода по потоку) — это учебная демонстрация, а не конкурент LLM. Отсюда повторы при greedy и смысловые сбои при sampling. Val-loss на шаге 5000 ещё снижается, обучение можно продолжать.
2. **Контекст 128 меньше средней истории.** Средняя история — 219.8 токена; модель никогда не видит историю целиком, только локальные окна. Обучение и валидация используют случайные окна потока, которые могут начинаться и заканчиваться посреди истории и пересекать границы `EOS/BOS`. Отдельной маски «не смотреть на предыдущую историю» нет — внимание формально может захватывать соседние истории в пределах окна.
3. **«Тест» не полностью независим.** 1000 историй valid не участвовали в обучении, но по фиксированным окнам из них выбирался лучший чекпоинт, а suffix-метрика считается на первых 40 из этих же 1000 историй. Для строгой науки следовало бы выделить отдельный test или не использовать val для выбора модели. Кроме того, 40 историй / 3520 токенов — маленькая выборка.
4. **Suffix-окна и «максимальный контекст».** Окна идут с шагом 64 от начала истории, поэтому для токенов, впервые попавших в окно со стартом 64/128/..., левый контекст может быть меньше 127 токенов. `covered` обеспечивает однократный учёт, но не максимизирует контекст каждого токена. Кроме того, в цели входит завершающий `<eos>`; это часть второй половины в терминах `suffix_nll`, хотя `split_story` возвращает конец без EOS.
5. **`PAD` почти не используется.** `<pad>` зарезервирован и игнорируется в `cross_entropy`, но в потоковых окнах его нет; маски внимания для padding не строится. Если применить модель к батчам с дополнением, PAD-токены во входе всё равно будут влиять на внимание, пока не добавлена отдельная маска.
6. **Нет KV-кэша и есть квадратичная цена.** `generate` на каждом шаге заново прогоняет весь контекст до 128 токенов; это удобно и наглядно, но медленнее оптимизированных реализаций. При промпте длиннее 128 токенов начало молча отбрасывается из условия (но остаётся в возвращаемой строке).
7. **Ограничения батча в `generate`.** `if next_token.item() == eos_id: break` предполагает `B=1`; для батча больше 1 логика остановки не была бы корректной (нужно проверять по каждой строке). `top_k` с порогом `logits < top_vals[:, [-1]]` при равных логитах может оставить больше `k` кандидатов.
8. **Режим модели после инференса.** `generate` и `suffix_nll` вызывают `model.eval()`, но не возвращают `train()`; `estimate_validation_loss` возвращает `train()`. В этом ноутбуке после инференса обучение не продолжается, но при переиспользовании кода нужно явно вызвать `model.train()`.
9. **`bfloat16` только на CUDA.** `autocast_context` проверяет `device.type == "cuda"`; на CPU всё идёт в `float32`, поэтому время и численные результаты на CPU могут отличаться. `bfloat16` требует поддержки GPU (в фактическом запуске RTX 3060 её имеет). `GradScaler` не используется осознанно; для `float16` он был бы нужен.
10. **Случайность и воспроизводимость.** `set_seed` вызывается при импорте, перед созданием модели, перед обучением и внутри `generate_from_ids` при заданном `seed`, поэтому глобальный RNG сбрасывается. Для train-окон используется отдельный `torch.Generator` с seed 43, для val-окон — seed 123; это защищает выбор окон от случайных вызовов в других местах. Но результаты на другом GPU/версии PyTorch могут немного отличаться из-за недетерминированности отдельных CUDA-операций.
11. **Интерпретация `train_loss`.** Это среднее за 500 шагов, а не loss на одном шаге; сравнивать с `val_loss` на конце интервала нужно с поправкой на это и на dropout.
12. **Возможные улучшения (не реализованы):** больше данных и шагов, больший контекст, `d_model`/слои на 10–50 млн параметров, KV-кэш, отдельный test, ограничение внимания границами документа, PAD-маска, `torch.load(..., weights_only=True)` для строгой безопасности.

---

## 8. Краткая шпаргалка (10–15 тезисов)

1. **Данные:** 12 000 историй train (2.638 млн токенов) и 1000 историй valid (197 585 токенов); истории разделены `<|endoftext|>`, края отброшены `load_stories`.
2. **Токенизатор:** собственный Byte-Level BPE на 4096 токенов; ID `0..3` — `<pad>`, `<bos>`, `<eos>`, `<unk>`; каждая история кодируется `[BOS] + ids + [EOS]`.
3. **Поток и цели:** `train_stream`/`val_stream` — конкатенация историй; вход `x` и цель `y` сдвинуты на 1; `val_x/val_y` — 640 фиксированных окон формы `[20,32,128]`.
4. **Модель:** decoder-only GPT, 4 блока, `d_model=192`, 4 головы по 48, `d_ff=512`, контекст 128, 2 193 536 параметров; `nn.Transformer` не используется.
5. **Attention:** `qkv` даёт `Q,K,V` `[B,4,T,48]`; `scores = QK^T/sqrt(48)` `[B,4,T,T]`; causal mask `s<=t`; softmax по ключам; `weights @ V`; склейка голов и `proj`.
6. **Причинность:** проверена тестом — изменение токена на позиции 10 не меняет логиты позиций `<10` (diff `0.00e+00`) и меняет логиты `>=10` (`1.89e+00`).
7. **Блок:** pre-LN → causal attention → residual; pre-LN → FFN (Linear→GELU→Linear→Dropout) → residual; финальный `ln_f`.
8. **Эмбеддинги:** обучаемые токенные `[4096,192]` и позиционные `[128,192]`; складываются перед dropout; `assert T <= 128`.
9. **Weight tying:** `lm_head.weight` — та же матрица, что `token_embedding.weight`; экономия 786 432 параметров, общий базис входа/выхода.
10. **Loss и PPL:** `F.cross_entropy` по сырым логитам `[B·T,4096]` и сдвинутым целям `[B·T]`; `PPL = exp(средний NLL)`; `ignore_index=0` для PAD (в потоке PAD нет, EOS учитывается).
11. **Оптимизация:** AdamW (`lr=3e-4`, `betas=(0.9,0.95)`, weight decay 0.05 только для матриц), warmup 200 шагов + cosine до `3e-5`, `bfloat16` autocast на CUDA, обрезка нормы градиента до 1.0, 5000 шагов.
12. **Валидация и чекпоинт:** каждые 500 шагов средний train-loss за интервал, val-loss на фиксированных окнах, `val_ppl=exp(val_loss)`; сохраняется лучший `gpt_best.pt` (все 10 проверок улучшались, лучший — шаг 5000).
13. **Факт обучения:** 1.9 мин, `best_val_loss=2.7417`, `val_ppl=15.51`; train-loss 5.22 → 2.83, val-loss 3.92 → 2.74; темп ≈180 тыс. токенов/с (кумулятивно).
14. **Suffix-оценка:** только вторая половина истории + EOS, скользящие окна длины ≤128 с шагом 64, `covered` исключает повторный счёт; 40 историй, 3520 токенов, `suffix_loss=2.6796`, `suffix_perplexity=14.58`.
15. **Генерация:** `generate` берёт последние 128 токенов, последнюю позицию логитов; `temperature=0` — greedy `argmax`, иначе деление на температуру, top-k 40, softmax, `multinomial`; EOS останавливает цикл. Greedy даёт связные начала, но зацикливается; sampling (`0.8`, top-k 40) разнообразнее, но менее связен.
