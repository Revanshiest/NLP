# NLP — лабораторные и практические работы

Репозиторий с работами по курсу NLP (3 курс, 2026). Окружение — Python 3.10 в `../venv` (вне репозитория), PyTorch 2.5.1+cu124 (CUDA), RTX 3060 12 ГБ. Все ноутбуки исполнены (с выводами и графиками).

## Структура

| Папка | Работа | Основной ноутбук |
|---|---|---|
| `lab1/` | ЛР1. Полносвязные сети (R5, K8) + собственная реализация Word2Vec (CBoW, SkipGram) | `lab1/01_pytorch_mlp.ipynb`, `lab1/02_word2vec.ipynb` |
| `lab2/` | ЛР2. Классификация текстов с RNN / LSTM / GRU + собственный GRU-блок | `lab2/02_rnn_text_classification.ipynb` |
| `lab3/` | ЛР3. Decoder-only GPT на TinyStories | `lab3/03_gpt_tinystories.ipynb`; песочница с готовой моделью — `lab3/04_gpt_playground.ipynb` |
| `lab4_rag/` | ЛР4. RAG-система по Конституции РФ + FastAPI + Streamlit | `lab4_rag/lab4_rag.ipynb` |
| `practice1_hh_parser/` | Практика 1. Асинхронный/многопоточный парсинг hh.ru | `practice1_hh_parser/practice1_hh_parser.ipynb` |
| `practice2_attention/` | Практика 2. Attention в RNN/LSTM/GRU | `practice2_attention/practice2_attention.ipynb` |
| `practice3_quantization/` | Практика 3. Квантование LLM: FP16 / INT8 / INT4 | `practice3_quantization/practice3_quantization.ipynb` |
| `practice4_topic_modeling/` | Практика 4. Тематическое моделирование MLSUM: LDA / NMF / SVD | `practice4_topic_modeling/practice4_topic_modeling.ipynb` |

Данные: `data/Petitions.csv` (просьбы жильцов, 59 889 обращений), `data/R5clean.csv`, `data/K8clean.csv`; `lab3/data/` (TinyStories train-фрагмент 20 МБ + valid), `lab4_rag/data/` (Конституция РФ `.docx`, чанки), `practice4_topic_modeling/data/` (MLSUM ru train/test parquet).

## Пояснения к коду для защиты

В каждой папке лежит подробный `CODE_EXPLANATION.md`: идеи и математика, разбор кода по ячейкам, все аргументы функций и форм тензоров, фактические результаты, подводные камни, вопросы преподавателя с ответами и краткая шпаргалка.

- [lab1/CODE_EXPLANATION.md](lab1/CODE_EXPLANATION.md) — PyTorch MLP (регрессия R5, классификация K8) и Word2Vec (CBoW, SkipGram);
- [lab2/CODE_EXPLANATION.md](lab2/CODE_EXPLANATION.md) — RNN / LSTM / GRU и собственный GRU-блок;
- [lab3/CODE_EXPLANATION.md](lab3/CODE_EXPLANATION.md) — GPT на TinyStories (BPE, causal attention, обучение, генерация);
- [lab4_rag/CODE_EXPLANATION.md](lab4_rag/CODE_EXPLANATION.md) — RAG по Конституции РФ (`rag_core.py`, FastAPI, Streamlit, guardrail);
- [practice1_hh_parser/CODE_EXPLANATION.md](practice1_hh_parser/CODE_EXPLANATION.md) — асинхронный и многопоточный парсинг hh.ru;
- [practice2_attention/CODE_EXPLANATION.md](practice2_attention/CODE_EXPLANATION.md) — attention-слой для RNN/LSTM/GRU;
- [practice3_quantization/CODE_EXPLANATION.md](practice3_quantization/CODE_EXPLANATION.md) — квантование LLM FP16 / INT8 / INT4;
- [practice4_topic_modeling/CODE_EXPLANATION.md](practice4_topic_modeling/CODE_EXPLANATION.md) — тематическое моделирование MLSUM (LDA, NMF, SVD/LSA).

---

## Лабораторная работа №1 (выполнена ранее)

- **R5 (вино, регрессия):** MLP `12 → 128 → 64 → 32 → 1`, тест: MSE 0.4427, RMSE 0.6654, MAE 0.5264, R² 0.4000 (baseline RMSE 0.8599).
- **K8 (диабет, классификация, softmax):** MLP `16 → 128 → 64 → 32 → 3`, тест: Accuracy 0.8185, Macro-F1 0.4512, Weighted-F1 0.8180; сравнение схем взвешивания классов.
- **Word2Vec:** собственная реализация CBoW и SkipGram с negative sampling на PyTorch, эмбеддинги слов и документов, PCA, TSV для TensorFlow Projector, скриншоты Projector. Словарь 5 254 леммы, размерность 100; CBoW 40 эпох, SkipGram 15 эпох.

## Лабораторная работа №2. RNN / LSTM / GRU + собственный GRU

**Данные и предобработка:** подвыборка 25 000 обращений жильцов (та же, что в ЛР1), 15 категорий; лемматизация `pymorphy3`, стоп-слова, обрезка до 64 токенов; 24 988 непустых документов; стратифицированное разбиение 70/15/15 (17 491 / 3 749 / 3 748). Токены инициализируются SkipGram-эмбеддингами из ЛР1 (100D) и дообучаются; веса классов `sqrt-balanced`; `CrossEntropyLoss`, AdamW, dropout, early stopping, `zero_grad(set_to_none=True)`.

**Архитектуры:** `nn.Embedding(100) → RNN/LSTM/GRU/CustomGRU(128) → last real hidden state (many-to-one) → Linear(128→64) → ReLU → Dropout → Linear(64→15)`.

**Результаты на тесте:**

| Модель | Accuracy | Macro-F1 | Weighted-F1 | Лучшая эпоха | Время обучения |
|---|---:|---:|---:|---:|---:|
| RNN | 0.9021 | 0.7693 | 0.9047 | 13 | 19.6 с |
| LSTM | 0.9162 | 0.8203 | 0.9164 | 7 | 13.1 с |
| GRU | 0.9154 | 0.8225 | 0.9159 | 6 | 11.6 с |
| **CustomGRU** | **0.9157** | **0.8270** | 0.9158 | 6 | 152.4 с |

Собственный `CustomGRU` реализован через `weight_ih/hh`, `bias_ih/hh` и цикл по шагам времени; корректность подтверждена совпадением с `nn.GRU` в `float64` (расхождение < `1e-10`). Лучший результат по macro-F1 — у сети с собственным GRU; она же самая медленная из-за Python-цикла по 64 шагам.

**Файлы:** `lab2/02_rnn_text_classification.ipynb`, `lab2/results/` (5 графиков, `metrics.json`, `histories.json`, `per_class_f1.csv`, `test_predictions.npz`, 4 модели `.pt`).

## Лабораторная работа №3. GPT на TinyStories

**Данные:** официальный TinyStories train (взят фрагмент 20 МБ, 12 000 историй для обучения) и valid (1000 историй как тест); полный train ~1.9 ГБ не скачивался.

**Токенизация:** собственный Byte-Level BPE (`tokenizers`, словарь 4096, `<pad>/<bos>/<eos>/<unk>`), обученный только на train; каждая история кодируется `[<bos>] + токены + [<eos>]`; для теста реализовано разбиение истории на начало (prompt) и конец (цель).

**Модель:** decoder-only GPT (2 193 536 параметров): token + learned positional embeddings, 4 блока Transformer (pre-LN, causal multi-head self-attention на 4 головы, FFN `192→512→192` с GELU, dropout 0.1), финальный LayerNorm, `lm_head` с weight tying. `nn.Transformer`/`nn.MultiheadAttention` не использовались; причинность маски проверена тестом.

**Обучение:** 5000 шагов, batch 32 × context 128, AdamW (`lr=3e-4`, warmup 200 + cosine decay), bfloat16 autocast, clip grad norm 1.0; ~1.9 мин на RTX 3060.

**Результаты:** validation loss 2.7417 (perplexity 15.51); perplexity на второй половине 40 тестовых историй — **14.58** (NLL 2.6796 на 3520 токенах). Авторегрессионная генерация (greedy и sampling temperature 0.8 / top-k 40) продолжает начала историй из valid и собственные затравки; примеры в ноутбуке.

**Файлы:** `lab3/03_gpt_tinystories.ipynb`, `lab3/data/`, `lab3/results/` (`bpe_tokenizer.json`, `gpt_best.pt`, `training_history.json`, `test_metrics.json`, 3 графика).

## Лабораторная работа №4. RAG по Конституции РФ

**Стек:** эмбеддинги `BAAI/bge-m3` (1024D) → ChromaDB (персистентная коллекция, cosine) → реранкер `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (top-10 → top-3) → `Qwen/Qwen2.5-1.5B-Instruct` (FP16, локально) → FastAPI + Streamlit.

**База знаний:** `constitutionrf.docx` — 142 статьи (включая дробные номера), 9 глав, преамбула и заключительные положения; **246 чанков** ≤ ~950 символов с перекрытием; метаданные: статья, номер, часть, глава, раздел. Поиск по 246 чанкам — десятки миллисекунд.

**Промпт и guardrails:** системный промпт задаёт роль помощника по Конституции, запрещает внешние знания и требует ссылку на статью; в LLM передаются только фрагменты с `rerank_score ≥ 0.5 × top_score`; если лучший `rerank_score < 0`, LLM не вызывается и возвращается отказ. 

**Проверка:** 5 правовых вопросов (ст. 22, 118, 28, 97, 93) — ответы по тексту статей со ссылками (например, «Правосудие в Российской Федерации осуществляется только судом. [Статья 118]»); оффтоп (анекдот, погода) и prompt-инъекция — отказ, тест инструкций системного промпта **пройден**. FastAPI `/health`, `/ask` (включая валидацию 422) и Streamlit проверены; скриншоты UI встроены в ноутбук.

**Запуск:**
```powershell
# из папки NLP, в отдельных терминалах
..\venv\Scripts\python.exe -m uvicorn lab4_rag.app:app --host 127.0.0.1 --port 8000
..\venv\Scripts\python.exe -m streamlit run lab4_rag\ui.py --server.port 8501
```

**Файлы:** `lab4_rag/lab4_rag.ipynb`, `rag_core.py`, `app.py`, `ui.py`, `README.md`, `data/`, `storage/chroma/`, `results/` (JSON, графики, скриншоты UI).

---

## Практическая задача №1. Парсинг hh.ru

**Задание:** многопоточный/асинхронный сбор вакансий hh.ru (описание, зарплатная вилка, работодатель), предобработка описаний, сохранение датасета.

**Реализация:** официальное API hh.ru без токена отдаёт 403, поэтому реализованы оба пути: `collect_via_official_api_async` (токен из `HH_API_TOKEN`, Bearer, корректный User-Agent) и фактический сбор через публичные HTML-страницы с браузерным User-Agent. Сеть — `asyncio` + `aiohttp` (Semaphore, паузы, повторы, смена сессий при капче), разбор HTML — `ThreadPoolExecutor(6)`.

**Результат:** **140 уникальных вакансий** по 6 запросам (python, data scientist, аналитик данных, machine learning, nlp, тестировщик), 100 работодателей, 0 ошибок парсинга. Бенчмарк на 10 вакансиях: последовательно 10.86 с, потоки (4) 2.99 с (**×3.63**), asyncio (5) 1.97 с (**×5.53**).

**Предобработка:** очистка HTML, нижний регистр, `ё→е`, токенизация с сохранением `c++`, `c#`, `.net`, `sql`, `python`, `1с`, стоп-слова, лемматизация `pymorphy3` (`lru_cache` + исправления омонимии). Средняя длина 255.3 леммы (35 749 токенов, 4 984 уникальные леммы). Зарплата указана у 25 из 140 вакансий (17.9%), медиана вилки 130 000 ₽ (Q1–Q3 100 000–200 000 ₽). Топ навыков: Python (43), SQL (25), NLP (12), LLM (12), PyTorch (11), Docker (11), ML (10).

**Файлы:** `practice1_hh_parser/practice1_hh_parser.ipynb`, `README.md`, `data/hh_vacancies.csv` (140×22), `data/hh_vacancies_raw.csv`, `figures/` (5 графиков).

## Практическая задача №2. Внимание в RNN/LSTM/GRU

**Реализация:** `DotProductAttention(nn.Module)` по формуле $e_i=\langle h_i,h_n\rangle$, $\alpha_i=\operatorname{softmax}(e_i)$ с маской `<PAD>`, $c=[h_n\,|\,\sum_i\alpha_i h_i]$; слой встроен в те же три архитектуры ЛР2 (классификатор получает `2H=256`), гиперпараметры, split, эмбеддинги и seed совпадают; тестовая выборка сверена с ЛР2.

**Сравнение на тесте (baseline ЛР2 → с attention):**

| Модель | Accuracy | Δacc | Macro-F1 | Δmacro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| RNN | 0.9021 → 0.8941 | −0.0080 | 0.7693 → 0.7241 | −0.0452 | 0.8959 |
| LSTM | 0.9162 → 0.9085 | −0.0077 | 0.8203 → 0.8036 | −0.0167 | 0.9106 |
| GRU | 0.9154 → 0.9101 | −0.0053 | 0.8225 → 0.8103 | −0.0122 | 0.9112 |

Лучшая модель с вниманием — GRU (macro-F1 0.8103, accuracy 0.9101). На коротких обращениях (5–7 лемм) внимание не дало прироста: все три варианта немного уступили baseline по accuracy/macro-F1, хотя test loss у LSTM/GRU снизился; веса внимания визуализированы и интерпретированы.

**Файлы:** `practice2_attention/practice2_attention.ipynb`, `results/` (3 графика, `comparison_attention_vs_baseline.csv`, `metrics_attention.json`, 3 модели).

## Практическая задача №3. Квантование LLM

**Модель:** `Qwen/Qwen2.5-1.5B-Instruct`, RTX 3060 12 ГБ. **Метод:** собственное weight-only симметричное поканальное PTQ-квантование `QuantLinear` (INT8 — `int8`, INT4 — упаковка 2×4 бит в `uint8`), деквантование весов при прямом проходе; эмбеддинги/LayerNorm/смещения остаются в FP16.

| Вариант | Размер, МБ | Сжатие | Токенов/с | Задержка, с | Perplexity | QA-качество |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 3087.4 | 1.00× | 17.44 | 0.478 | 5.967 | 4/6 |
| INT8 | 2012.2 | 1.53× | 8.23 | 0.952 | 6.139 | 4/6 |
| INT4 | 1240.4 | 2.49× | 4.54 | 2.017 | 17.702 | 3/6 |

**Выводы:** INT8 экономит память без заметной потери perplexity; INT4 даёт максимальное сжатие, но без калибровки заметно теряет качество. Наивное деквантование в каждом слое медленнее FP16: для реального ускорения нужны специализированные ядра (bitsandbytes, GPTQ/AWQ, llama.cpp). Сжатие меньше «идеальных» 2×/4×, потому что эмбеддинги и часть параметров остаются в FP16.

**Файлы:** `practice3_quantization/practice3_quantization.ipynb`, `results/` (`benchmarks.json/csv`, `answer_examples.csv`, `figures/fig01_benchmarks.png`).

## Практическая задача №4. Тематическое моделирование (MLSUM ru)

**Данные:** полные MLSUM ru — train 25 556 статей, test 757 статей; для обучения взята воспроизводимая стратифицированная подвыборка train из **6 000 статей** (12 рубрик), тест использован целиком только для оценки. Предобработка: нижний регистр, `ё→е`, токенизация, стоп-слова NLTK + доменные, лемматизация `pymorphy3`, POS-фильтр; общий словарь **15 000 лемм** (`no_below=10`, `no_above=0.3`). LDA — bag-of-words, NMF и SVD/LSA — TF-IDF (`sublinear_tf=True`). Сетка K = 4…12.

**Результаты при K = 10:**

| Модель | Coherence c_v ↑ | Тестовая метрика | Реконструкция / дисперсия | NMI | ARI | Purity | Время |
|---|---:|---|---|---:|---:|---:|---:|
| LDA (gensim) | 0.6617 (максимум сетки) | perplexity test = 7761.8 | — | 0.4496 | **0.3448** | 0.6420 | 29.2 с |
| NMF (sklearn) | **0.7761** | pseudo-PPL test = 4400.6 | rel. err = 0.9589 | **0.4686** | 0.3303 | **0.6764** | **1.6 с** |
| SVD/LSA (sklearn) | 0.5455 | pseudo-PPL test = 6583.9 | rel. err = 0.9578; EVR = 0.0422 | 0.1483 | 0.0292 | 0.3435 | 0.25 с |

- **LDA:** K = 10 — максимум coherence на сетке; perplexity test растёт с K (6580 → 8239), train-perplexity падает (5099 → 4506), т.е. перплексия используется как контроль переобучения. Темы: город/стройка, происшествия, образование/наука/медицина, культура, спорт, музыка, суды/криминал, экономика/законы, политика, семья.
- **NMF:** coherence растёт с 0.6766 (K=4) до 0.7947 (K=12), ошибка реконструкции падает 0.9686 → 0.9574, pseudo-PPL 5107.6 → 4322.3; для сопоставимости и интерпретации зафиксировано K = 10 (0.7761). Самые чистые темы: семья, футбол, экономика, криминал, выборы, город/транспорт, армия/внешняя политика, медицина, культура, спорт/Олимпиада.
- **SVD/LSA:** explained variance 0.0227 → 0.0467, ошибка реконструкции 0.9681 → 0.9559; максимум coherence в сетке при K = 4 (0.6560), K = 10 зафиксировано для сопоставимости. Компоненты знаковые (спорт vs финансы, криминал vs стройка, политика vs культура и т.п.), согласие с рубриками низкое (NMI 0.148).
- **Вывод:** NMF — лучший баланс интерпретируемости, согласия с рубриками и скорости; LDA — единственная вероятностная модель с честной тестовой перплексией; SVD/LSA — быстрый, но плохо интерпретируемый базовый метод.

**Файлы:** `practice4_topic_modeling/practice4_topic_modeling.ipynb` (39 ячеек, 25 кодовых, 0 ошибок, 11 графиков), `results/` (28 файлов: `metrics_*.csv`, `model_summary.csv`, `topics_*.csv`, `examples_*.csv`, графики). В `data/` также сохранён кэш предобработанных подвыборок (`preprocessed_*_v1.parquet`, `preprocessing_stats_v1.json`).

---

## Как запускать ноутбуки

Из корня репозитория `NLP`:

```powershell
..\venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 <путь_к_ноутбуку>
```

Ноутбуки `lab2`, `lab3`, `lab4_rag`, `practice1–4` самодостаточны, читают данные из своих папок и сохраняют артефакты в `results/` (у `practice1_hh_parser` — в `data/` и `figures/`). Для `lab4_rag` дополнительно см. `lab4_rag/README.md`.
