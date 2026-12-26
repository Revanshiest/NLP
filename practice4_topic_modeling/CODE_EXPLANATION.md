# Учебное объяснение кода `practice4_topic_modeling.ipynb`

**Практическая работа №4. Тематическое моделирование MLSUM ru: LDA (gensim), NMF (scikit-learn), SVD/LSA (scikit-learn).**
Документ подготовлен для защиты: разбирает ноутбук целиком (39 ячеек, из них 25 кодовых), сохранённые метрики, темы и выводы. Код, ноутбук и данные не изменялись; все числа взяты из результатов запуска ноутбука и файлов `results/`.

---

## 1. Цель работы и общая схема

**Цель:** загрузить коллекции новостных статей MLSUM ru, выполнить предобработку, обучить три семейства тематических моделей на одном словаре, подобрать число тем $K$, оценить качество (coherence, перплексия / pseudo-perplexity, ошибка реконструкции, explained variance, согласие с рубриками), назначить темы тестовым документам и содержательно проинтерпретировать темы.

**Пайплайн ноутбука:**

1. Загрузка `mlsum_ru_train.parquet` (25 556 статей) и `mlsum_ru_test.parquet` (757 статей), просмотр рубрик и дат.
2. Воспроизводимая стратифицированная подвыборка train: **6000 статей** из 12 рубрик; тест используется целиком (757 статей).
3. Предобработка: нормализация, токенизация, стоп-слова, лемматизация `pymorphy3`, POS-фильтр; кэширование в `preprocessed_*_v1.parquet`.
4. Общий словарь `gensim.corpora.Dictionary` → `filter_extremes(no_below=10, no_above=0.3, keep_n=15000)` → 15 000 лемм; матрицы: BoW для LDA, счётчики `X_cnt` и TF-IDF `X_tfidf` (`sublinear_tf=True`, L2-норма) для NMF/SVD и pseudo-perplexity.
5. Сетка $K=4,\dots,12$ для LDA, NMF, SVD; для каждой модели — coherence $c_v$, реконструкция / перплексия, время.
6. Выбор $K$ и обучение итоговой модели при $K=10$; назначение тем тестовым документам (argmax), NMI/ARI/purity, примеры документов.
7. Сводное сравнение, графики, сохранение CSV/PNG, выводы и ограничения.

**Ключевые константы (ячейка 2):**

| Константа | Значение | Смысл |
|---|---|---|
| `SEED` | 42 | seed для подвыборки, LDA, NMF, SVD |
| `N_TRAIN_SAMPLE` | 6000 | размер подвыборки train |
| `MIN_TOPIC_DOCS` | 50 | рубрики с меньшим числом статей не входят в подвыборку |
| `K_GRID` | `range(4, 13)` | $K = 4,5,\dots,12$ (9 значений) |
| `NO_BELOW`, `NO_ABOVE`, `KEEP_N` | 10, 0.3, 15000 | пороги фильтрации словаря |
| `DPI` | 170 | dpi сохраняемых рисунков |

---

## 2. Карта ноутбука

Всего 39 ячеек: 14 markdown и 25 кодовых. Нумерация ниже — индекс ячейки в `.ipynb` (с 0).

| Ячейка | Тип | Содержание | Сохраняет |
|---:|---|---|---|
| 0–1 | md | титул, цель, содержание | — |
| 2 | code | импорт библиотек, пути (`BASE_DIR`, `DATA_DIR`, `RESULTS_DIR`), константы, `save_fig`, `shorten` | — |
| 3 | md | описание MLSUM ru | — |
| 4 | code | загрузка parquet, пропуски, даты, таблица рубрик train/test, пример статьи | — |
| 5 | code | столбчатая диаграмма долей рубрик train/test | `dataset_topics.png` |
| 6 | md | обоснование подвыборки 6000 | — |
| 7 | code | стратифицированная подвыборка (метод наибольших остатков), `train_sample`, `test_sample` | — |
| 8 | md | описание предобработки | — |
| 9 | code | стоп-слова, `pymorphy3`, `lemma_pos`, `preprocess_text`, кэш parquet, статистика | `preprocessed_*_v1.parquet`, `preprocessing_stats_v1.json` |
| 10 | code | топ-25 лемм и гистограмма длин документов | `preprocessing_overview.png` |
| 11 | md | описание словаря, признаков, метрик и критерия выбора $K$ | — |
| 12 | code | словарь gensim, `filter_extremes`, `CountVectorizer`, `TfidfVectorizer`, `vocab.csv` | `vocab.csv` |
| 13 | code | вспомогательные функции метрик и графиков | — |
| 14 | md | описание LDA | — |
| 15 | code | цикл LDA по $K$, `log_perplexity`, `CoherenceModel` | `metrics_lda.csv` |
| 16 | code | выбор `K_LDA` по максимуму coherence, графики | `lda_metrics_vs_k.png` |
| 17 | code | темы лучшей LDA, ручные названия `LDA_NAMES` | `topics_lda.csv`, `top_words_lda.png` |
| 18 | code | темы тестовых документов LDA, NMI/ARI/purity, примеры | `topic_label_composition_lda.csv`, `examples_lda.csv` |
| 19 | md | интерпретация тем LDA | — |
| 20 | md | описание NMF | — |
| 21 | code | цикл NMF по $K$: `fit_transform`, `transform`, ошибки, pseudo-PPL, coherence | `metrics_nmf.csv` |
| 22 | code | `K_NMF = 10`, графики | `nmf_metrics_vs_k.png` |
| 23 | code | темы NMF, нормализация `H`, `NMF_NAMES` | `topics_nmf.csv`, `top_words_nmf.png` |
| 24 | code | темы тестовых документов NMF, метрики, примеры | `topic_label_composition_nmf.csv`, `examples_nmf.csv` |
| 25 | md | интерпретация тем NMF | — |
| 26 | md | описание SVD/LSA | — |
| 27 | code | цикл SVD по $K$: `fit_transform`, `transform`, ошибки, pseudo-PPL, coherence по $\lvert V\rvert$ и $V>0$ | `metrics_svd.csv` |
| 28 | code | `K_SVD = 10`, графики | `svd_metrics_vs_k.png` |
| 29 | code | знаковые компоненты SVD, `SVD_NAMES` | `topics_svd.csv`, `top_words_svd.png` |
| 30 | code | темы тестовых документов SVD (по $\lvert Z\rvert$), метрики, примеры | `topic_label_composition_svd.csv`, `examples_svd.csv` |
| 31 | md | интерпретация компонент SVD | — |
| 32 | md | пояснение к сравнению моделей | — |
| 33 | code | сводная таблица при $K=10$ | `model_summary.csv` |
| 34 | code | три графика сравнения моделей | `model_comparison.png` |
| 35 | code | размеры тем на test и истинные рубрики | `topic_sizes_test.png` |
| 36 | code | тепловые карты «тема × рубрика» | `topic_label_composition.png` |
| 37 | code | перечень файлов в `results/` (28 файлов на момент запуска) | — |
| 38 | md | выводы и ограничения | — |

---

## 3. Данные MLSUM ru и подвыборка

**Загрузка (ячейка 4).** `pd.read_parquet` читает train (25 556 × 6) и test (757 × 6). Колонки: `text`, `summary`, `topic`, `url`, `title`, `date`. Пропусков нет (0 и 0). Train: 01.02.2010–31.10.2018, средняя длина текста 5321 символ; test: 01.06.2019–31.10.2019, средняя длина 6783 символа. Важно: **test — более поздний период и более длинные статьи**, это создаёт временной сдвиг.

**Распределение рубрик** (train — полная коллекция, «подвыборка» — сколько статей взято в 6000, test — полная тестовая коллекция):

| Рубрика | Train всего | Train, % | В подвыборке | Test |
|---|---:|---:|---:|---:|
| social | 7415 | 29.01 | 1747 | 203 |
| politics | 5411 | 21.17 | 1274 | 161 |
| sport | 3191 | 12.49 | 752 | 82 |
| culture | 2694 | 10.54 | 635 | 108 |
| incident | 1783 | 6.98 | 420 | 51 |
| moscow | 1540 | 6.03 | 363 | 55 |
| economics | 1537 | 6.01 | 362 | 43 |
| mosobl | 633 | 2.48 | 149 | 38 |
| editions | 609 | 2.38 | 143 | 0 |
| science | 531 | 2.08 | 125 | 15 |
| auto | 78 | 0.31 | 18 | 0 |
| specprojects | 50 | 0.20 | 12 | 1 |
| daily | 47 | 0.18 | 0 | 0 |
| nasha-moskva | 20 | 0.08 | 0 | 0 |
| zloba-dnya | 14 | 0.05 | 0 | 0 |
| new-year-2016 | 3 | 0.01 | 0 | 0 |

**Подвыборка (ячейки 6–7).** Из train исключаются 4 рубрики с числом статей меньше `MIN_TOPIC_DOCS = 50`: `daily` (47), `nasha-moskva` (20), `zloba-dnya` (14), `new-year-2016` (3) — всего 84 статьи. Остаётся 12 рубрик и 25 472 статьи. Код:

```python
counts_full = train_full["topic"].value_counts()
eligible_topics = sorted(counts_full[counts_full >= MIN_TOPIC_DOCS].index)
sub = train_full[train_full["topic"].isin(eligible_topics)].reset_index().rename(columns={"index": "orig_index"})
cnt_el = sub["topic"].value_counts()
raw_alloc = cnt_el * N_TRAIN_SAMPLE / cnt_el.sum()
alloc = np.floor(raw_alloc).astype(int)
remainders = (raw_alloc - alloc).sort_values(ascending=False)
for topic in remainders.index[: N_TRAIN_SAMPLE - int(alloc.sum())]:
    alloc[topic] += 1
parts = [g.sample(n=int(alloc[name]), random_state=SEED) for name, g in sub.groupby("topic", sort=True)]
train_sample = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
test_sample = test_full.reset_index().rename(columns={"index": "orig_index"})
```

* `raw_alloc` — идеальная пропорциональная квота по 12 рубрикам; `alloc = floor`; остаток мест (6000 − сумма floor) раздаётся рубрикам с наибольшими дробными остатками (`remainders`) — это **метод наибольших остатков**.
* Внутри каждой рубрики `g.sample(n=alloc[name], random_state=42)`; затем `pd.concat` и перемешивание `sample(frac=1.0, random_state=42)`.
* **Почему только train:** словарь, idf и параметры моделей должны оцениваться только на обучающих данных; test — hold-out для честной оценки и перплексии. Если строить словарь/векторизаторы с участием test, получим утечку информации и завышенные метрики.
* **Почему стратификация:** сохранить доли рубрик (например, `social` ≈ 29%), иначе случайная подвыборка может исказить состав; малые рубрики (3–47 статей) при пропорциональном делении дали бы от 1 до ~11 документов и неустойчивые оценки, поэтому исключены.
* `test_sample` — просто весь test с добавленным `orig_index`; метки `topic` используются только для диагностики.

---

## 4. Предобработка текстов (ячейки 8–10)

**Шаги `preprocess_text`:**

1. `text.lower().replace("ё", "е")` — нижний регистр, `ё → е`.
2. `TOKEN_RE = re.compile(r"[а-яa-z]+")` — только кириллица и латиница; цифры, пунктуация и HTML-сущности отбрасываются. `ё` уже заменена на `е`.
3. Пропуск, если `len(w) < 3` или `w in STOP_SURFACE` (поверхностная словоформа).
4. `lw, pos = lemma_pos(w)` — лемма (с заменой `ё → е`) и POS по **первому** разбору `pymorphy3.MorphAnalyzer().parse(word)[0]`.
5. Пропуск, если `pos in DROP_POS`, `len(lw) < 3`, `lw in STOP_LEMMAS` или `PATRONYMIC_RE.search(lw)` (отчества `(ович|евич|овна|евна|ична|инична)$`).
6. Иначе в результат добавляется лемма `lw`.

**Стоп-слова.** `STOP_SURFACE = set(stopwords.words("russian"))` — 151 словоформа NLTK. `EXTRA_WORDS` — расширенный список: местоименные прилагательные/наречия/частицы (`который`, `свой`, `наш`, `этот`, `уже`, `только`), общая высокочастотная лексика (`год`, `человек`, `время`, `дело`, `слово`, `работа`, `жизнь`), обобщённые прилагательные/глаголы (`новый`, `большой`, `главный`, `говорить`, `стать`, `мочь`, `получить`, `решить`), новостные клише (`сообщить`, `агентство`, `корреспондент`, `фото`, `РИА`, `ТАСС`, `пресс`, `служба`, `интернет`, `сайт` и др.). `STOP_LEMMAS` строится как множество лемм объединения `STOP_SURFACE | set(EXTRA_WORDS)` через тот же `lemma_pos`. Поэтому фильтрация идёт и по поверхности (NLTK-формы), и по лемме (расширенный список).

**POS-фильтр.** `DROP_POS = {"PREP", "CONJ", "PRCL", "NPRO", "INTJ", "PRED", "NUMR", "LATN", "UNKN"}` — удаляются предлоги, союзы, частицы, местоимения-существительные, междометия, предикативы, числительные, латиница-неизвестные. Остаются в основном существительные, прилагательные, глаголы, наречия, причастия.

**Кэш лемм.** `@lru_cache(maxsize=500_000)` на `lemma_pos(word)`: разбор `pymorphy3` — самая дорогая операция; одинаковые словоформы в 6000 длинных статьях встречаются многократно, кэш по строке слова возвращает `(normal_form, POS)`. При фактическом расчёте в выводе ячейки видно, что кэш был использован (в этом запуске ноутбук загрузил уже готовые parquet-кэши: «Предобработка загружена из кэша»).

**`preprocess_dataframe(df)`.** Для каждой строки берётся `title + ". " + text` (`fillna("")`), считаются `raw_token_count` (число токенов регуляркой до фильтрации) и `tokens` (список лемм, склеенный пробелами), `token_count`. В parquet сохраняются колонки `orig_index, topic, title, tokens, raw_token_count, token_count`. Кэш читается, только если существуют **все три** файла: `preprocessed_train_v1.parquet`, `preprocessed_test_v1.parquet`, `preprocessing_stats_v1.json`; иначе всё пересчитывается и перезаписывается.

**Статистика предобработки (из `preprocessing_stats_v1.json`):**

| Выборка | Документов | Токенов до | Токенов после | Доля оставленных | Среднее на док. | Медиана | Уникальных лемм |
|---|---:|---:|---:|---:|---:|---:|---:|
| train (подвыборка) | 6000 | 4 503 733 | **2 180 414** | 48.4% | 363.4 | 270.0 | 81 621 |
| test | 757 | 739 648 | 358 041 | 48.4% | 473.0 | 341.0 | 35 168 |

**Побочные эффекты и ограничения:** первый разбор `pymorphy3` может ошибаться в POS для омонимичных форм; лемматизация теряет порядок слов и отрицания; расширенный стоп-лист и фильтр отчеств — эвристики; кэш не пересчитывается автоматически при изменении кода/версии `pymorphy3` (нужно удалять parquet/json вручную); `81 621` уникальная лемма train — это и есть `V_raw` до фильтрации словаря.

---

## 5. Общий словарь и признаки (ячейки 11–12)

**Словарь.** `corpora.Dictionary(train_docs)` строится по 6000 обучающим документам: до фильтрации 81 621 лемма. Затем `filter_extremes(no_below=10, no_above=0.3, keep_n=15000)`:

* `no_below=10` — лемма должна встретиться минимум в 10 документах (отсекает редкие слова);
* `no_above=0.3` — лемма не должна встречаться более чем в 30% документов (≈1800 из 6000; отсекает «вездесущие» слова, которые не различают темы);
* `keep_n=15000` — оставить не более 15 000 самых частых лемм.

Результат: **15 000 лемм**. `vocab` — список лемм, упорядоченный по `dictionary.token2id` (id 0…14999); `vocab_idx` — обратный словарь `lemma → индекс`. `train_corpus = [dictionary.doc2bow(d) ...]`, `test_corpus` — аналогично; слова вне словаря (OOV) отбрасываются.

**Матрицы (ячейка 12):**

```python
analyzer = lambda doc: doc  # документ уже токенизирован и лемматизирован
cv = CountVectorizer(analyzer=analyzer, lowercase=False, vocabulary=vocab_idx, dtype=np.float64)
Xtr_cnt = cv.fit_transform(train_docs); Xte_cnt = cv.transform(test_docs)
tv = TfidfVectorizer(analyzer=analyzer, lowercase=False, vocabulary=vocab_idx,
                     sublinear_tf=True, norm="l2", dtype=np.float64)
Xtr_tfidf = tv.fit_transform(train_docs); Xte_tfidf = tv.transform(test_docs)
```

* `analyzer=lambda doc: doc` — identity-анализатор: `CountVectorizer`/`TfidfVectorizer` не должны заново резать строку регуляркой, т.к. на вход подаётся уже готовый список лемм; `lowercase=False` — не трогать регистр повторно; `vocabulary=vocab_idx` — жёстко зафиксировать словарь и **порядок колонок**: колонка `j` равна `vocab[j]`.
* `CountVectorizer` с `dtype=np.float64` даёт матрицу счётчиков (документ × слово); используется для pseudo-perplexity NMF/SVD и подсчёта токенов.
* `TfidfVectorizer` с `sublinear_tf=True, norm="l2"`: для каждого документа считается $tf(w)=1+\ln n_{dw}$ при $n_{dw}>0$ (вместо сырого счётчика), затем умножается на сглаженный idf $=\ln\frac{1+n}{1+df(w)}+1$ (`smooth_idf=True` по умолчанию) и вся строка нормируется на L2-норму. Это вход NMF и SVD.
* Строки TF-IDF имеют единичную L2-норму; поскольку пустых BoW нет (0 в train и 0 в test), $\lVert X_{tr}\rVert_F=\sqrt{6000}\approx 77.46$, $\lVert X_{te}\rVert_F=\sqrt{757}\approx 27.51$ — это используется в относительной ошибке реконструкции.

**Почему BoW для LDA и TF-IDF для NMF/SVD.** LDA — генеративная вероятностная модель счётчиков: $p(w\mid k)$ — категориальное распределение по словам, правдоподобие мультиномиальное, поэтому нужны целые частоты. TF-IDF с логарифмом и нормировкой не является счётчиками и ломает вероятностную интерпретацию LDA. NMF и SVD — линейно-алгебраические разложения неотрицательной/вещественной матрицы; TF-IDF с `sublinear_tf` снижает вклад многократных повторов в длинных статьях, idf повышает вес редких различающих слов, L2-норма делает документы сопоставимыми по длине и улучшает качество тем.

**Почему словарь общий.** `Dictionary`, `CountVectorizer`, `TfidfVectorizer` и `doc2bow` используют один и тот же `vocab_idx`; поэтому все модели и все метрики (coherence по `vocab`) работают в одном пространстве из 15 000 лемм, а индексы `H[k, i]`, `Vt[k, i]` напрямую переводятся в `vocab[i]`.

**Факты (ячейка 12):** 81 621 → 15 000 лемм; токенов train в словаре 1 915 342 из 2 180 414; токенов test в словаре 312 716; покрытие test словарём `token_cov_test = 312716 / 358041 = 0.873` (87.3%); средняя длина BoW: train 319.2 токена / 223.4 уникальных, test 413.1 / 274.3; размерности `(6000, 15000)` и `(757, 15000)`; ненулевых элементов TF-IDF: 1 340 480 и 207 627; пустых BoW: 0 / 0. Топ-10 лемм словаря по числу документов: `дом, ребенок, деньга, город, решение, власть, право, рука, история, президент`. `vocab.csv` хранит `dict_id, lemma, train_count` (общее число вхождений в train-подвыборке, `dictionary.cfs`), `train_df` (число документов, `dictionary.dfs`).

---

## 6. Математика моделей и метрик

### 6.1 BoW, TF-IDF и `sublinear_tf`

* **Bag-of-words (BoW):** документ $d$ — вектор счётчиков $n_{dw}$ по словарю; порядок слов потерян. Этого достаточно для LDA (мешок слов — часть модели).
* **TF-IDF:** $x_{dw} = \tilde{tf}_{dw}\cdot idf_w$, где при `sublinear_tf=True` $\tilde{tf}_{dw}=1+\ln n_{dw}$ ($n_{dw}>0$), иначе 0; $idf_w=\ln\frac{1+n}{1+df_w}+1$; затем строка делится на свою L2-норму. Без `sublinear_tf` было бы $\tilde{tf}=n_{dw}$.
* Смысл: слово, повторённое 100 раз, при линейном tf даёт вклад 100, при `sublinear_tf` — $1+\ln 100\approx 5.6$; редкие для корпуса, но частые в документе слова получают больший вес за счёт idf. Нормировка L2 убирает влияние длины статьи (документы становятся точками на единичной сфере).

### 6.2 LDA (Latent Dirichlet Allocation)

**Генеративный процесс** (Blei et al., 2003): есть $K$ тем; каждая тема $k$ — распределение слов $\varphi_k\sim\mathrm{Dirichlet}(\eta)$ в симплексе размерности $V=15000$; каждый документ — смесь тем $\theta_d\sim\mathrm{Dirichlet}(\alpha)$ в симплексе размерности $K$; для каждого токена $n$: $z_{dn}\sim\mathrm{Cat}(\theta_d)$, $w_{dn}\sim\mathrm{Cat}(\varphi_{z_{dn}})$. Совместное распределение: $p(\theta,z,w\mid\alpha,\eta)=\prod_d p(\theta_d\mid\alpha)\prod_n p(z_{dn}\mid\theta_d)p(w_{dn}\mid\varphi_{z_{dn}})$.

**Параметры gensim в коде:** `num_topics=K`, `passes=8` (8 проходов по корпусу), `chunksize=2000` (размер мини-батча онлайн-вариационного вывода; 6000 документов = 3 чанка на проход), `alpha="symmetric"` (симметричный документ-тематический приор; в gensim это $1/K$ на тему), `eta="auto"` (приор тема-слово оценивается из данных), `iterations=50` (максимум итераций вариационного E-шага для документа), `random_state=42`, `eval_every=None` (не считать промежуточную перплексию). Используется `LdaModel` (однопоточный онлайн-вариант вариационного байесовского вывода), а не `LdaMulticore`, т.к. на Windows многопроцессные воркеры могут зависать.

**Инференс и темы документа.** Для нового документа решается вариационная задача: приближаем апостериорное $p(\theta,z\mid w)$ факторизованным $q(\theta)q(z)$; `get_document_topics(bow, minimum_probability=0.0)` возвращает приближённые вероятности тем документа (ожидания $\theta_{dk}$); в `lda_doc_topic` они складываются в строку и нормируются. Обучение: на каждом чанке обновляются вариационные параметры тем; тема-слово $\varphi_k$ получается нормировкой тематических счётчиков слов.

**`log_perplexity` и перплексия.** В gensim `lda.log_perplexity(corpus)` возвращает **среднюю на слово нижнюю оценку логарифмического правдоподобия** (ELBO, вариационный bound) на корпусе, в натах. Код считает $\mathrm{PPL}=\exp(-\text{log\_perplexity})$. Меньше PPL — лучше (выше правдоподобие). На train документы участвовали в обучении, поэтому PPL train ниже (4545.2 при $K=10$); на test (757 unseen документов) PPL выше (7761.8). Поскольку это lower bound на log-likelihood, перплексия является верхней оценкой истинной перплексии.

**Почему PPL test растёт с $K$.** При росте $K$ модель становится гибче и лучше описывает обучающие документы: PPL train монотонно падает 5098.8 → 4506.2. Но на отложенных документах правдоподобие падает: PPL test монотонно растёт 6580.1 → 8239.1 — признак переобучения (и/или того, что тематические распределения становятся слишком специфичными для train и хуже объясняют новые документы; сказывается и приближённость вариационного вывода). Поэтому минимум PPL test (при $K=4$) не выбирают автоматически: он ведёт к модели с меньшей интерпретируемостью (coherence 0.5827 против 0.6617 при $K=10$).

### 6.3 NMF (Non-negative Matrix Factorization)

**Задача:** для неотрицательной матрицы $X\in\mathbb{R}_{\ge0}^{n\times V}$ (здесь TF-IDF, $n=6000$, $V=15000$) найти $W\in\mathbb{R}_{\ge0}^{n\times K}$ и $H\in\mathbb{R}_{\ge0}^{K\times V}$, минимизируя ошибку Фробениуса:

$$\min_{W,H\ge0}\ \lVert X-WH\rVert_F^2=\sum_{d,w}\Big(X_{dw}-\sum_{k=1}^K W_{dk}H_{kw}\Big)^2.$$

$W$ — веса тем в документах, $H$ — «словарь» тем (неотрицательные веса слов). Неотрицательность не даёт словам сокращаться/компенсироваться, поэтому тема — аддитивный набор слов с положительными весами (parts-based representation). Это **не вероятностная модель**: $W$ и $H$ не нормированы как вероятности (в ячейке 23 строки $H$ нормируются на сумму только для показа/интерпретации).

**Алгоритмы.** Классические мультипликативные обновления Ли–Сына (Lee & Seung, 1999) для ошибки Фробениуса:

$$H\leftarrow H\odot\frac{W^\top X}{W^\top W H+\varepsilon},\qquad W\leftarrow W\odot\frac{X H^\top}{W H H^\top+\varepsilon}$$

(покомпонентно, с $\varepsilon$ для защиты от деления на ноль). В sklearn выбран `solver="cd"` — координатный спуск (Cichocki & Phan, 2009): по очереди оптимизируется каждая координата $W_{dk}$ или $H_{kw}$ при фиксированных остальных, что обычно быстрее и точнее мультипликативных обновлений. `init="nndsvda"` — инициализация NNDSVD, где нули заменяются средним значением $X$ (детерминированнее, чем случайная инициализация); `beta_loss="frobenius"` — целевая функция выше; `max_iter=300`, `tol=1e-4`, `random_state=42`. В этом запуске `n_iter_` не превышал 267 (при $K=4$), при $K=10$ — 65 итераций, т.е. лимит не достигался.

**`fit_transform` / `transform`.** `nmf.fit_transform(Xtr_tfidf)` возвращает $W_{train}$ и запоминает $H$ в `nmf.components_`. `nmf.transform(Xte_tfidf)` при **фиксированном $H$** решает неотрицательную задачу наименьших квадратов для $W_{test}$ тестовых документов — $H$ на тесте не переобучается. `nmf.reconstruction_err_` — норма Фробениуса $\lVert X_{tr}-W_{tr}H\rVert_F$ (не квадрат), поэтому относительная ошибка train = `reconstruction_err_ / norm_tr`.

### 6.4 SVD / LSA (TruncatedSVD)

**Разложение:** $X\approx U\Sigma V^\top = ZV^\top$, где $U$ ($n\times K$) и $V$ ($V\times K$, в коде `Vt = V.T` размера $K\times V$) имеют ортонормированные столбцы, $\Sigma=\mathrm{diag}(\sigma_1\ge\dots\ge\sigma_K)$. Координаты документов $Z=XV=U\Sigma$ (в коде для randomized-алгоритма `Z = X @ components_.T`). В `TruncatedSVD(n_components=K, algorithm="randomized", n_iter=5, random_state=42)` — приближённый рандомизированный SVD (Halko et al.): 5 степенных итераций улучшают точность. В отличие от PCA, `TruncatedSVD` **не центрирует** матрицу.

**Свойства:** по теореме Эккарта–Янга усечённое SVD даёт наилучшее приближение ранга $K$ по норме Фробениуса: $\lVert X-ZV^\top\rVert_F^2=\sum_{j>K}\sigma_j^2$ (для точного SVD; здесь алгоритм рандомизированный, поэтому приближённо). Столбцы/строки $V$ определены с точностью до знака: если $(u,\sigma,v)$ — сингулярная тройка, то и $(-u,\sigma,-v)$ — тоже. `sklearn` вызывает `svd_flip(..., u_based_decision=False)`, чтобы знак компоненты фиксировался по максимальному по модулю элементу строки $V$ (он становится положительным). **Из-за знаков** компонента LSA — не «тема», а направление контраста: полюс «+» против полюса «−». Это видно в `topics_svd.csv` (знаковые `loading`).

**Explained variance.** В sklearn (проверено по исходнику версии 1.7.2) для `TruncatedSVD`:

$$\text{explained\_variance\_ratio}_k=\frac{\mathrm{Var}(Z_{\cdot k})}{\sum_{j=1}^{V}\mathrm{Var}(X_{\cdot j})},\qquad \mathrm{Var}\text{ — по столбцу с ddof=0}.$$

В коде суммируется `svd.explained_variance_ratio_.sum()` — доля суммарной дисперсии столбцов TF-IDF, объяснённая первыми $K$ компонентами. Она растёт с $K$: 0.0227 ($K=4$) → 0.0467 ($K=12$), при $K=10$ — **0.0422 (4.22%)**. Мало, потому что TF-IDF-матрица 15 000-мерная и сильно разреженная: несколько линейных направлений объясняют лишь малую долю дисперсии. **EVR не равен $1-\text{err}^2$**, т.к. EVR нормирован на дисперсию (центрированную), а ошибка реконструкции — на квадрат нормы Фробениуса (нецентрированный второй момент): при $K=10$ на train $0.0422+0.9634^2\approx0.970$, а не 1.

**Coherence для SVD.** Основной вариант — топ-10 слов по максимальному модулю нагрузки $\lvert V_{kw}\rvert$ (`topics_abs`); дополнительно — только по положительным нагрузкам $V_{kw}>0$ (`topics_pos`, проверка чувствительности). Второй вариант льстит SVD (при $K=4$: 0.7680 против 0.6560), но описывает лишь один полюс, а не всю компоненту; поэтому основным выбран `coherence` по $\lvert V\rvert$.

### 6.5 Coherence $c_v$

$c_v$ (Röder et al., 2015; gensim `CoherenceModel(coherence="c_v", topn=10)`) измеряет, насколько слова одной темы встречаются вместе в референсном корпусе. Алгоритм gensim:

1. Для каждой темы берутся топ-$n$ слов (в коде `topn=10`).
2. По референсному корпусу (здесь `texts=train_docs`, те же 6000 документов для всех моделей) строится скользящее окно (по умолчанию 110 токенов); для слов считаются вероятности $p(w_i)$, $p(w_i,w_j)$ по попаданиям в окна.
3. Для каждой пары слов считается нормированная взаимная информация **NPMI**:
   $$\mathrm{NPMI}(w_i,w_j)=\frac{\ln\frac{p(w_i,w_j)+\epsilon}{p(w_i)p(w_j)+\epsilon}}{-\ln(p(w_i,w_j)+\epsilon)},$$
   значения в $[-1,1]$, больше — сильнее связаны.
4. Строятся контекстные векторы слов (из NPMI с остальными словами), для пары берётся косинусная близость этих векторов (indirect cosine confirmation measure); итог темы — среднее по парам слов, итог модели — среднее по темам.

$c_v$ — основная метрика интерпретируемости, «больше — лучше», значения обычно в $[0,1]$ (в работе 0.5190–0.6617 у LDA, 0.6766–0.7947 у NMF, 0.5117–0.6560 у SVD по $\lvert V\rvert$). **Сравнивать корректно можно только при одинаковом референсном корпусе, токенизации, словаре и `topn`** — здесь это выполнено (`train_docs`, `topn=10`). $c_v$ измеряет статистическую связность слов, а не «истинность» темы.

### 6.6 Перплексия LDA и условная pseudo-perplexity NMF/SVD

**LDA (честная):** $\mathrm{PPL}_{LDA}=\exp\left(-\frac{1}{N_{test}}\text{bound}(test)\right)$, где bound — суммарный вариационный lower bound лог-правдоподобия по всем токенам тестовых документов (в словаре), $N_{test}=312\,716$ токенов. Модель вероятностная, документ не участвовал в обучении; параметры не подгоняются под test (только инференс $\theta_d$). Оговорка: это нижняя оценка log-likelihood, значит PPL — верхняя оценка; вывод приближённый.

**Pseudo-perplexity для NMF/SVD (условная).** Ни NMF, ни SVD не задают распределение $p(w\mid d)$. В `pseudo_perplexity(X_cnt, W, H, eps=1e-6)` вводится эвристическая смесь:

1. $W,H$ обрезаются снизу нулём (`np.maximum(..., 0)`); для SVD передаются $\lvert Z_{test}\rvert$ и $\lvert V^\top\rvert$.
2. Строки $H$ нормируются в распределение слов темы: $p(w\mid k)=H_{kw}/\sum_{w'}H_{kw'}$; затем сглаживание $p(w\mid k)\leftarrow(1-\varepsilon)p(w\mid k)+\varepsilon/V$ ($\varepsilon=10^{-6}$, $V=15000$).
3. Строки $W$ нормируются в веса тем документа: $p(k\mid d)=W_{dk}/\sum_{k'}W_{dk'}$; если строка нулевая — равномерное $1/K$.
4. Для каждого ненулевого вхождения $n_{dw}$ из `Xte_cnt` считается $p(w\mid d)=\sum_k p(k\mid d)\,p(w\mid k)$ и лог-правдоподобие $\sum_{d,w} n_{dw}\ln p(w\mid d)$; нормировка на общее число токенов ($n_{test}=312\,716$) даёт `pseudo_loglik_per_token` (NMF −8.3895, SVD −8.7924), а
   $$\mathrm{PPL}_{ps}=\exp\left(-\frac{\sum_{d,w} n_{dw}\ln p(w\mid d)}{\sum_{d,w} n_{dw}}\right)$$
   (NMF 4400.6, SVD 6583.9).

**Почему она «условная» и почему не сравнивается напрямую с LDA:**

* $p(k\mid d)$ получена из **того же тестового документа** (нормированные $W_{test}$ или $\lvert Z_{test}\rvert$), а не из априорного распределения/постериора с байесовским выводом; документ фактически участвует в построении «вероятности» самого себя (трансдуктивно, без честного hold-out likelihood).
* $p(w\mid k)$ — нормированные TF-IDF-веса (для NMF) или модули сингулярных векторов (для SVD), а не вероятности слова из счётчиковой модели; для SVD модуль уничтожает знак (а после нормировки строк — и ортогональность факторов); сглаживание $\varepsilon$ — произвольная добавка.
* Сравниваются две разные величины: LDA PPL — правдоподобие мультиномиальной модели в пространстве счётчиков; pseudo-PPL — качество приближения смесью нормированных факторов в пространстве TF-IDF-весов, взвешенных по счётчикам. **Числа 7761.8 (LDA) и 4400.6 (NMF) не означают, что NMF «лучше» по правдоподобию**; сравнивать их можно лишь очень условно и внутри одного семейства по $K$.

### 6.7 Относительная ошибка реконструкции

$$\mathrm{err}_{rel}=\frac{\lVert X-WH\rVert_F}{\lVert X\rVert_F},\qquad \lVert X\rVert_F=\sqrt{\sum_{d,w}X_{dw}^2}.$$

Для SVD $W=Z$, $H=V^\top$; для NMF $W=W$, $H=H$. **Как считается без плотной матрицы** (`frob_sq_sparse`):

$$\lVert X-WH\rVert_F^2=\lVert X\rVert_F^2-2\langle X,WH\rangle+\lVert WH\rVert_F^2,$$

$$\langle X,WH\rangle=\mathrm{tr}(X^\top W H)=\sum_{v,k}(X^\top W)_{vk}H_{kv}=\texttt{sum((X.T @ W) * H.T)},$$

$$\lVert WH\rVert_F^2=\mathrm{tr}(W^\top W H H^\top)=\texttt{sum((W.T @ W) * (H @ H.T))}.$$

Код: `xtw = np.asarray(X.T @ W)`, `cross = sum(xtw * H.T)`, `wh_sq = sum((W.T @ W) * (H @ H.T))`, `x_sq = sum(X^2)`, результат `max(x_sq - 2*cross + wh_sq, 0.0)` (max защищает от −1e−12 из-за округления). Для train NMF ошибка берётся из `nmf.reconstruction_err_` (это норма, не квадрат), для test — через `rel_recon_error(Xte_tfidf, W_test, H, norm_te)`. Для SVD — через `rel_recon_error` на train и test. **Меньше — лучше**; у NMF и SVD ошибки монотонно убывают с ростом $K$ (0.9686 → 0.9574 у NMF, 0.9681 → 0.9559 у SVD на test). Ошибка на test немного **ниже**, чем на train (0.9589 против 0.9648 у NMF; 0.9578 против 0.9634 у SVD): строки TF-IDF единичной нормы, поэтому относительная ошибка — среднеквадратичное по документам отклонение, а тестовые документы длиннее и плотнее (413 против 319 токенов в словаре), т.е. их TF-IDF-профили «типичнее» и легче приближаются; это не утечка и не признак переобучения.

### 6.8 NMI, ARI, purity

Для каждого тестового документа берётся доминирующая тема $\hat y_d=\arg\max_k D_{dk}$ (у LDA $D$ — вероятности тем, у NMF — нормированные $W_{test}$, у SVD — нормированные $\lvert Z_{test}\rvert$) и сравнивается с истинной рубрикой $y_d$ (`topic` из MLSUM) на 757 документах:

* **NMI** (`normalized_mutual_info_score`, по умолчанию `average_method="arithmetic"`): $\mathrm{NMI}=I(Y;\hat Y)/\frac{H(Y)+H(\hat Y)}{2}$, где $I$ — взаимная информация, $H$ — энтропии. В $[0,1]$, 1 — идеальное совпадение разбиений; не зависит от перестановки меток тем.
* **ARI** (`adjusted_rand_score`): скорректированный индекс Ранда по парам документов: $\mathrm{ARI}=(\mathrm{RI}-E[\mathrm{RI}])/(\max\mathrm{RI}-E[\mathrm{RI}])$; учитывает случайное совпадение, значения примерно от −0.5 до 1, 0 — случайный уровень.
* **Purity:** для каждой темы $k$ находится самая частая истинная рубрика среди документов с $\hat y_d=k$, затем $\text{purity}=\frac{1}{N}\sum_k \max_c \lvert\{d:\hat y_d=k,\ y_d=c\}\rvert$. В коде — `dominant_sum / len(true_labels)`. Purity не штрафует за случайность и растёт при увеличении числа тем (каждая тема легко становится «чистой»), поэтому **для выбора $K$ не используется**, только как описательная метрика согласия. Значения: LDA 0.6420 (486/757), NMF 0.6764 (512/757), SVD 0.3435 (260/757).

Эти метрики — только для интерпретации: рубрики MLSUM — разделы газеты, а не строгие классы; одна тема может законно соответствовать нескольким рубрикам. Для выбора $K$ используется coherence.

---

## 7. Подробный разбор кода по ячейкам

### 7.1 Ячейка 2: импорты, пути, константы

* `BASE_DIR = Path.cwd()`; если рядом нет `data/`, но есть `practice4_topic_modeling/data`, берётся вложенная папка — ноутбук можно запускать из корня проекта или из папки практики.
* `DATA_DIR = BASE_DIR / "data"`, `RESULTS_DIR = BASE_DIR / "results"` (создаётся `mkdir(exist_ok=True)`).
* `save_fig(fig, filename)` сохраняет PNG в `results/` с `dpi=170, bbox_inches="tight", facecolor="white"`; `shorten(text, n)` обрезает строку с многоточием; `warnings.filterwarnings("ignore")`, логгер gensim — `ERROR`, тема seaborn `whitegrid`.

### 7.2 Ячейки 3–5: загрузка и EDA

* `train_full = pd.read_parquet(DATA_DIR / "mlsum_ru_train.parquet")`, аналогично test; выводится `shape`, колонки, пропуски, диапазоны дат, средняя длина `text`.
* `topic_table` — `DataFrame` из `value_counts()` train и test, доли в %, сортировка по train; `fillna(0).astype(int)`.
* Ячейка 5: горизонтальные сдвоенные бары train/test (`barh`), подписи значений, `save_fig(fig, "dataset_topics.png")`.

### 7.3 Ячейки 6–7: подвыборка

Разобран в разделе 3. `alloc_table` показывает «в train всего / в подвыборке / в test»; порядок строк — по `counts_full`. После `sample(frac=1.0)` строки перемешаны, `orig_index` позволяет вернуться к исходной статье.

### 7.4 Ячейки 8–10: предобработка

* `STOP_SURFACE = set(stopwords.words("russian"))` — 151 словоформа; `EXTRA_WORDS` — многострочная строка, `.split()`.
* `TOKEN_RE = re.compile(r"[а-яa-z]+")`, `PATRONYMIC_RE = re.compile(r"(ович|евич|овна|евна|ична|инична)$")`, `morph = pymorphy3.MorphAnalyzer()`.
* `@lru_cache(maxsize=500_000) def lemma_pos(word)`: `p = morph.parse(word)[0]`; возвращает `p.normal_form.replace("ё","е")` и `str(p.tag.POS)`.
* `STOP_LEMMAS = {lemma_pos(w)[0] for w in STOP_SURFACE | set(EXTRA_WORDS)}`.
* `preprocess_text` (см. раздел 4); `preprocess_dataframe` добавляет заголовок к тексту, считает `raw_token_count` и `tokens`.
* Кэш: `CACHE_TRAIN`, `CACHE_TEST`, `CACHE_STATS`; если все существуют — `pd.read_parquet` + `json.loads`; иначе расчёт, запись parquet (`index=False`) и JSON (`ensure_ascii=False, indent=2`), статистика по `collections.Counter` (docs, raw_tokens, tokens, avg/median tokens, unique_lemmas, top_30).
* `train_docs = [s.split() for s in tr_pp["tokens"]]`, `test_docs` аналогично; `train_labels`, `test_labels` — списки рубрик. `stats_df` — таблица для отображения.
* Ячейка 10: `lemma_freq = Counter(...)`, топ-25 лемм (barh), гистограмма `token_count` train/test (`np.linspace(0,700,45)`), `preprocessing_overview.png`.

### 7.5 Ячейки 11–12: словарь и признаки

* `dictionary = corpora.Dictionary(train_docs)`, `V_raw = len(dictionary)`, `dictionary.filter_extremes(no_below=10, no_above=0.3, keep_n=15000)`, `V = len(dictionary)`.
* `vocab` — сортировка `token2id` по id; `vocab_idx`; `train_corpus`, `test_corpus` — `doc2bow`.
* `cv = CountVectorizer(...)`, `Xtr_cnt`, `Xte_cnt`; `tv = TfidfVectorizer(...)`, `Xtr_tfidf`, `Xte_tfidf`; `norm_tr`, `norm_te` — нормы Фробениуса TF-IDF; `bow_len_tr/te`, `uniq_tr/te`; `token_cov_test`.
* `vocab_df` с `dictionary.cfs[i]` и `dictionary.dfs[i]` → `vocab.csv`.
* Все числа вывода — в разделе 5.

### 7.6 Ячейка 13: вспомогательные функции

| Функция | Что делает |
|---|---|
| `frob_sq_sparse(X, W, H)` | $\lVert X-WH\rVert_F^2$ без плотной матрицы (формулы в 6.7); `max(...,0.0)` |
| `rel_recon_error(X, W, H, norm)` | `sqrt(frob_sq_sparse(...)) / norm` |
| `pseudo_perplexity(X_cnt, W, H, eps=1e-6)` | условная pseudo-PPL и log-likelihood на токен (6.6) |
| `coherence_from_topics(topics, topn=10)` | `CoherenceModel(topics=topics, texts=train_docs, dictionary=dictionary, coherence="c_v", topn=10, processes=1).get_coherence()` |
| `lda_doc_topic(model, corpus)` | матрица документ × тема: для каждого BoW заполняет вектор из `get_document_topics(bow, minimum_probability=0.0)`, нормирует; если сумма ≤ 0 — равномерное распределение |
| `label_diagnostics(doc_topic, true_labels)` | `dom = argmax`; для каждой темы `Counter` истинных рубрик, `top = most_common(4)`, `dominant_sum += top[0][1]`; возвращает NMI, ARI, purity, `per_topic`, `dominant` |
| `topic_label_table(diag, names)` | таблица: тема, название, число документов test (argmax), топ-3 рубрики с процентами |
| `examples_table(doc_topic, raw_test, names, model, char_limit=210)` | для каждой темы берёт документ с максимальным весом `argmax(doc_topic[:, k])`, выводит вес, истинную рубрику, заголовок (до 95 символов), аннотацию (до 210) |
| `plot_top_words_bars(...)` | сетка `ncols=4` горизонтальных barh-диаграмм по топ-8 слов темы; для `kind="svd"` цвета по знаку (зелёный ≥0, красный <0) и вертикальная линия 0; для остальных — один цвет и подпись оси; лишние оси выключаются |

### 7.7 Ячейки 14–16: LDA — сетка и выбор $K$

```python
for K in K_GRID:
    lda = LdaModel(corpus=train_corpus, id2word=dictionary, num_topics=K, passes=8, chunksize=2000,
                   alpha="symmetric", eta="auto", iterations=50, random_state=SEED, eval_every=None)
    logperp_test = float(lda.log_perplexity(test_corpus))
    logperp_train = float(lda.log_perplexity(train_corpus))
    coh = float(CoherenceModel(model=lda, texts=train_docs, dictionary=dictionary,
                               coherence="c_v", topn=10, processes=1).get_coherence())
```

* Сохраняются `ppl_test = exp(-logperp_test)`, `ppl_train = exp(-logperp_train)`, `logperp_*`, `fit_time`, `infer_time` (оба вызова `log_perplexity`), `coherence_time`; модель кладётся в `lda_models[K]`, топ-15 слов всех тем — в `lda_topics_all[K]`. Результат — `metrics_lda.csv`, `display(lda_df.round(4))`.
* Ячейка 16: `K_LDA = int(lda_df.loc[lda_df["coherence"].idxmax(), "K"])` → **10**; `K_LDA_ppl_min = int(lda_df.loc[lda_df["ppl_test"].idxmin(), "K"])` → **4**; проверка монотонности `ppl_train` (`np.all(np.diff(...) < 0)` — истинно) и `ppl_test` (монотонно растёт); два графика: `coherence` от $K$ (звезда на выбранном $K$) и `ppl_train`/`ppl_test` от $K$; `lda_metrics_vs_k.png`.
* Смысл выбора: максимум $c_v$ даёт $K=10$; минимум PPL test ($K=4$) отвергнут, т.к. там ниже coherence; вывод в ноутбуке: $K=10$ не в зоне недообучения.

### 7.8 Ячейки 17–19: темы LDA, тест, интерпретация

* `lda_best = lda_models[K_LDA]`; `lda_topics[k] = lda_best.show_topic(k, topn=15)` → список `(слово, вероятность)`, отсортированный по убыванию.
* `LDA_NAMES` — ручные названия 10 тем (составлены по топ-словам); `lda_topics_wide` — таблица для показа; `lda_long` с колонками `topic` (с 1), `topic_name`, `rank`, `word`, `weight` → `topics_lda.csv`; `plot_top_words_bars(..., kind="prob", topn=8)` → `top_words_lda.png`.
* Ячейка 18: `lda_D = lda_doc_topic(lda_best, test_corpus)`; `lda_diag = label_diagnostics(lda_D, test_labels)`; печать NMI/ARI/purity; `topic_label_table` → `topic_label_composition_lda.csv`; `examples_table(lda_D, test_sample, LDA_NAMES, model="LDA")` → `examples_lda.csv`.
* Ячейка 19 — текстовые выводы и таблица ключевых слов (см. раздел 8).

### 7.9 Ячейки 20–22: NMF — сетка и выбор $K$

```python
for K in K_GRID:
    nmf = NMF(n_components=K, init="nndsvda", solver="cd", beta_loss="frobenius",
              max_iter=300, tol=1e-4, random_state=SEED)
    W_train = nmf.fit_transform(Xtr_tfidf)
    H = nmf.components_.astype(np.float64)
    W_test = nmf.transform(Xte_tfidf)
    err_train = float(nmf.reconstruction_err_ / norm_tr)
    err_test = rel_recon_error(Xte_tfidf, W_test, H, norm_te)
    pp_test, ll_test = pseudo_perplexity(Xte_cnt, W_test, H)
    topics10 = [[vocab[i] for i in np.argsort(H[k])[::-1][:10]] for k in range(K)]
    coh = coherence_from_topics(topics10, topn=10)
```

* `nmf_models[K] = (nmf, H)`; в CSV: `K, coherence, err_train, err_test, pseudo_ppl_test, pseudo_loglik_per_token, n_iter, fit_time, coherence_time`.
* Ячейка 22: `K_NMF = 10` **зафиксировано вручную** (не `idxmax`); комментарий: «по совокупности coherence c_v и ошибки реконструкции». Печатает значения при $K=10$, проверяет монотонность `err_test` и `pseudo_ppl_test` (обе монотонно убывают); три графика: coherence от $K$, ошибки train/test от $K$, pseudo-PPL от $K$; `nmf_metrics_vs_k.png`.
* Важно: максимум coherence на сетке у NMF — при $K=12$ (0.7947), а не при $K=10$; $K=10$ выбрано для сопоставимости с LDA/SVD и как компромисс (0.7761 близко к максимуму). Фраза в печати ячейки 22 про «вдвое меньшую ошибку реконструкции, чем $K=4$» — неточность (см. раздел 10).

### 7.10 Ячейки 23–25: темы NMF, тест, интерпретация

* `nmf_best, H_best = nmf_models[K_NMF]`; `W_test_best = nmf_best.transform(Xte_tfidf)`; для каждой темы `idx = np.argsort(H_best[k])[::-1][:15]`, `row_sum = H_best[k].sum()`, `nmf_topics[k] = [(vocab[i], H_best[k, i] / row_sum) ...]` — нормированные на сумму веса (доли веса слова в теме, сумма по всем 15000 словам = 1).
* `NMF_NAMES` — ручные названия; `topics_nmf.csv` (`topic`, `topic_name`, `rank`, `word`, `weight`), `top_words_nmf.png` (`kind="nmf"`, подпись «доля веса слова в теме (норм. H)»).
* Ячейка 24: `nmf_D = W_test_best / np.maximum(W_test_best.sum(axis=1, keepdims=True), 1e-12)` — доли тем в документе; `label_diagnostics`, `topic_label_composition_nmf.csv`, `examples_nmf.csv`.

### 7.11 Ячейки 26–28: SVD/LSA — сетка и выбор $K$

```python
for K in K_GRID:
    svd = TruncatedSVD(n_components=K, algorithm="randomized", n_iter=5, random_state=SEED)
    Z_train = svd.fit_transform(Xtr_tfidf)
    Z_test = svd.transform(Xte_tfidf)
    Vt = svd.components_.astype(np.float64)
    err_train = rel_recon_error(Xtr_tfidf, Z_train, Vt, norm_tr)
    err_test = rel_recon_error(Xte_tfidf, Z_test, Vt, norm_te)
    pp_test, ll_test = pseudo_perplexity(Xte_cnt, np.abs(Z_test), np.abs(Vt))
    topics_abs = [[vocab[i] for i in np.argsort(np.abs(Vt[k]))[::-1][:10]] for k in range(K)]
    topics_pos = [[vocab[i] for i in np.argsort(Vt[k])[::-1][:10]] for k in range(K)]
    coh_abs = coherence_from_topics(topics_abs, topn=10)
    coh_pos = coherence_from_topics(topics_pos, topn=10)
```

* В `metrics_svd.csv`: `K, coherence` (по $\lvert V\rvert$), `coherence_pos` (по $V>0$), `explained_var` (`svd.explained_variance_ratio_.sum()`), `err_train`, `err_test`, `pseudo_ppl_test`, `pseudo_loglik_per_token`, `fit_time`, `coherence_time` (время двух вызовов coherence).
* Ячейка 28: `K_SVD = 10` **зафиксировано вручную**; печатает значения, проверяет, что `explained_var` монотонно растёт, а `err_test` монотонно падает; графики 2×2: coherence по $\lvert V\rvert$ и $V>0$, explained variance (в %), ошибки train/test, pseudo-PPL; `svd_metrics_vs_k.png`.
* Максимум coherence на сетке у SVD — при $K=4$ (0.6560 по $\lvert V\rvert$, 0.7680 по $V>0$); $K=10$ выбрано для сопоставимости с LDA/NMF; там $c_v=0.5455$ (0.6489 по $V>0$).

### 7.12 Ячейки 29–31: компоненты SVD, тест, интерпретация

* `svd_best, Vt_best = svd_models[K_SVD]`; `Z_test_best = svd_best.transform(Xte_tfidf)`; `svd_topics[k]` — топ-15 слов по `np.abs(Vt_best[k])` с сохранением знака (`float(Vt_best[k, i])`).
* `SVD_NAMES` — ручные названия-интерпретации (часто в виде «полюс + против полюса −»); `topics_svd.csv` с колонками `topic, topic_name, rank, word, loading`; `top_words_svd.png` (`kind="svd"`, зелёный «+», красный «−»).
* Ячейка 30: `svd_D = np.abs(Z_test_best)`; нормировка строк на сумму; `label_diagnostics`; `topic_label_composition_svd.csv`; `examples_svd.csv`.
* Нюанс: `examples_table` для SVD берёт `argmax` по нормированному $\lvert Z\rvert$ и для компонент T5/T10 (у которых 0 документов с argmax-темой) всё равно находит «самый характерный» документ; поэтому в `examples_svd.csv` 10 строк, хотя в `topic_label_composition_svd.csv` у T5 и T10 по 0 документов.

### 7.13 Ячейки 32–37: сравнение и файлы

* Ячейка 33: из `lda_df`, `nmf_df`, `svd_df` выбираются строки с выбранными $K$; собирается `summary_df` с колонками «Модель, K_opt, Coherence c_v ↑, Perplexity test ↓ (честная), Pseudo-PPL test ↓, Rel. ошибка реконструкции test ↓, Explained variance, NMI, ARI, Purity, Время обучения, с»; неприменимые ячейки — `np.nan`, при показе заменяются на «—»; `model_summary.csv`.
* Ячейка 34: `model_comparison.png` — (a) coherence от $K$ для трёх моделей со звёздами выбранных $K$; (b) ошибка реконструкции test для NMF и SVD; (c) `semilogy` PPL LDA и pseudo-PPL NMF/SVD (логарифмическая ось, подпись «шкалы условно сопоставимы»).
* Ячейка 35: `topic_sizes_test.png` — размеры argmax-тем на test для LDA, NMF, SVD (`np.bincount(dom, minlength=K)`) и истинные рубрики test.
* Ячейка 36: `topic_label_composition.png` — три тепловые карты (LDA, NMF, SVD): строки — найденные темы, столбцы — истинные рубрики в порядке убывания частоты в test; в ячейке `100 * np.mean(true_arr[mask] == t)` — доля документов темы, приходящаяся на рубрику (строки суммируются в 100%, у пустых тем — нули); `vmin=0, vmax=100`.
* Ячейка 37: перечень файлов в `results/` с размерами (28 файлов на момент запуска).

### 7.14 Ячейка 38: выводы

Текст суммирует данные, предобработку, результаты при $K=10$, сильные/слабые стороны моделей и ограничения (воспроизведён в разделах 8 и 10).

---

## 8. Фактические результаты и интерпретация

### 8.1 Сводная таблица при $K=10$ (`model_summary.csv`)

| Модель | $c_v$ ↑ | Тестовая вероятностная метрика | Реконструкция / дисперсия | NMI | ARI | Purity | Время обучения |
|---|---:|---|---|---:|---:|---:|---:|
| LDA (gensim) | **0.6617** (максимум сетки) | честная PPL test = **7761.8** | — | 0.4496 | **0.3448** | 0.6420 | 29.2 с |
| NMF (sklearn) | **0.7761** | pseudo-PPL test = **4400.6** | rel. err test = **0.9589** | **0.4686** | 0.3303 | **0.6764** | **1.6 с** |
| SVD/LSA (sklearn) | 0.5455 | pseudo-PPL test = 6583.9 | rel. err test = 0.9578; EVR = 0.0422 | 0.1483 | 0.0292 | 0.3435 | **0.25 с** |

Напоминание: PPL LDA и pseudo-PPL NMF/SVD — разные по смыслу величины; сравнивать их напрямую нельзя. Ошибка реконструкции NMF и SVD сравнима (один вход — TF-IDF, одна норма), но её значения ~0.96 означают, что факторизация улавливает лишь несколько процентов энергии матрицы.

### 8.2 LDA по сетке $K=4\dots12$ (`metrics_lda.csv`)

| K | c_v | PPL test | PPL train | fit, с |
|---:|---:|---:|---:|---:|
| 4 | 0.5827 | 6580.1 | 5098.8 | 26.1 |
| 5 | 0.5190 | 6765.4 | 4961.5 | 26.8 |
| 6 | 0.5725 | 6882.8 | 4799.9 | 27.1 |
| 7 | 0.6375 | 6991.0 | 4651.6 | 27.6 |
| 8 | 0.6147 | 7313.8 | 4644.2 | 27.6 |
| 9 | 0.6305 | 7509.3 | 4583.5 | 28.5 |
| **10** | **0.6617** | 7761.8 | 4545.2 | 29.2 |
| 11 | 0.6193 | 7979.6 | 4537.0 | 29.4 |
| 12 | 0.6274 | 8239.1 | 4506.2 | 29.0 |

* Coherence немонотонна: провал при $K=5$ (0.5190), затем рост с колебаниями; максимум — $K=10$ (0.6617).
* PPL test монотонно растёт 6580.1 → 8239.1; PPL train монотонно падает 5098.8 → 4506.2. Минимум PPL test — при $K=4$.
* Выбор: $K_{LDA}=10$ по максимуму $c_v$; PPL используется как контроль переобучения, а не как критерий выбора. Обучение при $K=10$: 29.2 с, инференс/перплексия 8.2 с, coherence 18.7 с. Вся сетка LDA — 478.1 с.

### 8.3 NMF по сетке $K=4\dots12$ (`metrics_nmf.csv`)

| K | c_v | err_train | err_test | pseudo-PPL test | n_iter | fit, с |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.6766 | 0.9736 | 0.9686 | 5107.6 | 267 | 2.9 |
| 5 | 0.7373 | 0.9716 | 0.9664 | 4883.5 | 149 | 2.0 |
| 6 | 0.7552 | 0.9702 | 0.9643 | 4734.2 | 141 | 1.9 |
| 7 | 0.7567 | 0.9686 | 0.9626 | 4594.4 | 65 | 1.2 |
| 8 | 0.7441 | 0.9674 | 0.9614 | 4510.3 | 95 | 1.6 |
| 9 | 0.7553 | 0.9661 | 0.9601 | 4434.4 | 65 | 1.5 |
| **10** | 0.7761 | 0.9648 | 0.9589 | 4400.6 | 65 | 1.6 |
| 11 | 0.7840 | 0.9639 | 0.9583 | 4361.0 | 83 | 2.2 |
| 12 | **0.7947** | 0.9629 | 0.9574 | 4322.3 | 77 | 2.0 |

* Coherence в целом растёт, но с локальным провалом при $K=8$ (0.7441); формальный максимум — $K=12$ (0.7947).
* `err_train`, `err_test` и pseudo-PPL монотонно убывают (pseudo-PPL 5107.6 → 4322.3); это ожидаемо: больше тем — точнее приближение матрицы.
* $K_{NMF}=10$ зафиксировано для сопоставимости: $c_v=0.7761$ близко к максимуму 0.7947, ошибка 0.9589 почти не отличается от 0.9574 при $K=12$. Вся сетка NMF — 167.3 с, из которых почти всё — coherence (14.8–18.1 с на $K$).

### 8.4 SVD/LSA по сетке $K=4\dots12$ (`metrics_svd.csv`)

| K | c_v($\lvert V\rvert$) | c_v($V>0$) | EVR | err_test | pseudo-PPL test | fit, с |
|---:|---:|---:|---:|---:|---:|---:|
| **4** | **0.6560** | **0.7680** | 0.0227 | 0.9681 | 6494.4 | 0.17 |
| 5 | 0.5976 | 0.6834 | 0.0273 | 0.9656 | 6527.9 | 0.19 |
| 6 | 0.5773 | 0.6787 | 0.0307 | 0.9636 | 6512.9 | 0.19 |
| 7 | 0.5461 | 0.6789 | 0.0340 | 0.9620 | 6500.2 | 0.21 |
| 8 | 0.5335 | 0.6725 | 0.0371 | 0.9605 | 6532.2 | 0.23 |
| 9 | 0.5117 | 0.6402 | 0.0397 | 0.9591 | 6548.7 | 0.25 |
| **10** | 0.5455 | 0.6489 | 0.0422 | 0.9578 | 6583.9 | 0.25 |
| 11 | 0.5291 | 0.6382 | 0.0446 | 0.9566 | 6610.1 | 0.28 |
| 12 | 0.5181 | 0.6173 | 0.0467 | 0.9559 | 6629.0 | 0.29 |

* $c_v$ по $\lvert V\rvert$ максимальна при $K=4$ (0.6560), затем в целом падает (с локальным подъёмом при $K=10$). $c_v$ по $V>0$ также максимальна при $K=4$ (0.7680) и всюду выше основного варианта.
* EVR монотонно растёт 0.0227 → 0.0467; `err_test` монотонно падает 0.9681 → 0.9559; pseudo-PPL **немонотонна** (минимум 6494.4 при $K=4$, максимум 6629.0 при $K=12$): смесь по модулям $Z$ и $V$ не обязана улучшаться с ростом $K$.
* $K_{SVD}=10$ зафиксировано для сопоставимости; при $K=10$ $c_v=0.5455$ (0.6489 по $V>0$), EVR 0.0422, err 0.9578, pseudo-PPL 6583.9. Вся сетка SVD — 282.9 с (почти всё — два вызова coherence на $K$, 27–33 с на $K$; само обучение — доли секунды).

### 8.5 Темы LDA ($K=10$)

Названия даны вручную (`LDA_NAMES`), ключевые слова — из `topics_lda.csv`, размеры и рубрики — из `topic_label_composition_lda.csv`.

| Тема | Название | Топ-слова (P(слово\|тема)) | Документов test | Частые рубрики |
|---|---|---|---:|---|
| T1 | Городская среда и строительство | город (.010), дом, район, область, житель, московский, строительство, проект | 67 | mosobl 34%, moscow 33%, social 15% |
| T2 | Происшествия и криминальные сводки | машина (.006), ребенок, самолет, сотрудник, летний, полиция, дом, погибнуть | 60 | social 47%, incident 40% |
| T3 | Образование, наука и медицина | ребенок (.011), школа, врач, система, специалист, образование, наука, медицинский | 68 | social 54%, science 21% |
| T4 | Культура, театр и кино | театр (.009), фильм, музей, картина, история, культура, храм, церковь | 65 | culture 66%, social 12% |
| T5 | Спорт, матчи и чемпионаты | команда (.013), игра, чемпионат, матч, спорт, сборная, тренер, олимпийский | 79 | sport 96% |
| T6 | Музыка и шоу-бизнес | песня (.005), артист, сцена, любить, музыка, играть, концерт, казаться | 88 | culture 62%, social 32% |
| T7 | Суды, следствие и уголовные дела | суд (.024), адвокат, уголовный, судья, следствие, следователь, сотрудник, преступление | 39 | social 51%, incident 23%, politics 21% |
| T8 | Экономика, финансы и законы | рубль (.012), закон, деньга, цена, право, рынок, компания, млн | 61 | economics 61%, social 21% |
| T9 | Политика и власть | президент (.009), власть, путин, выборы, украина, партия, сша, глава | 155 | politics 78%, social 8%, moscow 8% |
| T10 | Семья, дети и домашний быт | ребенок (.012), дом, семья, мама, женщина, сын, рука, квартира | 75 | social 61%, incident 11%, mosobl 9% |

Наблюдения: LDA-темы в целом соответствуют рубрикам (спорт T5 — 96% sport; политика T9 — 78% politics; культура T4 — 66% culture; экономика T8 — 61% economics), но из-за мешка слов и вероятностной природы есть перекрытия: слово «ребенок» входит в T2, T3, T10; «суд» — в T7 и T8; T2 и T7 обе криминально-происшественные; T4 и T6 обе культурные (театр/кино vs музыка/шоу). В топ-15 T7 присутствует шумовое слово «сизый» (ранг 10, 0.0052) — пример того, что топ-слова не идеальны. У T1–T3, T7, T10 заметная доля документов приходится на `social` (крупная рубрика «МК»), т.е. тема дробит `social` на подтемы.

### 8.6 Темы NMF ($K=10$)

Ключевые слова — из `topics_nmf.csv` (нормированные доли веса в `H`), размеры/рубрики — из `topic_label_composition_nmf.csv`.

| Тема | Название | Топ-слова (доля веса в теме) | Документов test | Частые рубрики |
|---|---|---|---:|---|
| T1 | Семья, дети и родители | ребенок (.004), семья, мама, дом, сын, женщина, родитель, отец | 75 | social 67%, incident 20% |
| T2 | Футбол и клубные матчи | матч (.010), команда, игрок, сборная, игра, лига, футбол, чемпионат | 55 | sport 98% |
| T3 | Экономика, рынок и бюджет | рубль (.005), цена, рынок, экономика, рост, бюджет, млрд, млн | 60 | economics 62%, social 15%, politics 10% |
| T4 | Криминал, суд и следствие | суд (.007), уголовный, адвокат, следствие, сотрудник, преступление, судья, следователь | 94 | social 52%, incident 23%, politics 18% |
| T5 | Выборы, партии и Госдума | выборы (.007), партия, депутат, кандидат, власть, президент, госдума, путин | 69 | politics 70%, moscow 17%, social 9% |
| T6 | Город, стройка и транспорт | строительство (.004), город, район, житель, московский, объект, участок, дом | 79 | moscow 38%, mosobl 29%, social 19% |
| T7 | Военная тематика и внешняя политика | военный (.004), украина, сша, война, украинский, президент, американский, сирия | 93 | politics 86%, social 6%, incident 3% |
| T8 | Медицина, здоровье и наука | врач (.004), пациент, заболевание, медицинский, специалист, лечение, система, ребенок | 71 | social 61%, science 13%, moscow 8% |
| T9 | Кино, театр, музыка и шоу | фильм (.004), сцена, театр, артист, режиссер, песня, актер, музыка | 132 | culture 74%, social 17%, politics 3% |
| T10 | Спорт и Олимпиада | олимпийский (.008), спорт, спортсмен, соревнование, сборная, чемпионат, медаль, спортивный | 29 | sport 79%, mosobl 7%, moscow 7% |

Наблюдения: NMF даёт более компактные и «чистые» темы: T2 (футбол) — 98% sport, T7 (армия/внешняя политика) — 86% politics, T9 (культура) — 74% culture, T5 (выборы) — 70% politics, T1 (семья) — 67% social. Спорт разделён на две темы: T2 «футбол и клубные матчи» (матч, команда, игрок, лига, «Спартак», ЦСКА) и T10 «Спорт и Олимпиада» (олимпийский, спортсмен, медаль, соревнование); культура, театр, музыка и шоу объединены в одну T9. Как и у LDA, крупная рубрика `social` дробится на T1, T4, T8 и др.

### 8.7 Компоненты SVD/LSA ($K=10$)

Названия из `SVD_NAMES` — ручные и приблизительные; знаки и слова — из `topics_svd.csv`. В таблице для краткости указаны главные слова полюсов (в скобках — нагрузка, если приведена в CSV).

| Комп. | Название в коде | Полюс «+» (V>0) | Полюс «−» (V<0) | Документов test (argmax) | Комментарий |
|---|---|---|---|---:|---|
| C1 | Общий общественно-политический фон | ребенок (+.077), дом, президент, власть, деньга, город, рубль, решение, право, закон | в топ-15 нет | 688 | «фоновый» фактор: почти все документы; social 29%, politics 21%, culture 16% |
| C2 | Спорт vs финансы | команда (+.162), матч, сборная, чемпионат, игра, тренер | рубль (−.090) | 37 | sport 97%; в топ-15 только один минус |
| C3 | Спорт vs семья | команда (+.152), матч, сборная, чемпионат, игра, тренер | ребенок (−.103), мама, женщина, фильм | 9 | sport 78% |
| C4 | Криминал vs стройка | суд (+.172), адвокат, уголовный, преступление, судья, следствие | проект (−.088), строительство, программа, цена | 2 | moscow 1, social 1 |
| C5 | «Политика vs культура» (название неточное) | выборы (+.114), путин, президент, партия, **фильм (+.099), сцена (+.079), режиссер (+.077)** | район, рубль, квартира, сборная, матч | 0 | в плюсе смешаны политика и кино; в минусе — город/финансы/спорт |
| C6 | Город vs экономика | город (+.116), район, строительство, житель, участок, площадь, улица | рост (−.094), цена, экономика, рубль, ребенок, врач, нефть | 5 | moscow 2, mosobl 2, politics 1 |
| C7 | Армия vs Госдума | военный (+.154), сша, самолет, война, украина, сирия | депутат (−.122), закон, госдума, рубль, законопроект, суд | 14 | politics 86% |
| C8 | «Дети/школа/медицина vs цены/финансы» (название неточное) | ребенок (+.150), школа, **спорт (+.131), врач, спортсмен (+.108), олимпийский (+.099)** | рубль (−.121), цена, матч, рынок | 1 | спорт оказывается на «детском» полюсе, а «матч» — на минусе |
| C9 | Выборы/семья vs суд/культура | выборы (+.171), партия, ребенок, дом, семья, власть, кандидат | суд (−.110), уголовный, фильм, артист, театр | 1 | politics 1 |
| C10 | Олимпиада vs матчи/лиги | олимпийский (+.181), спортсмен, спорт, медаль, соревнование, олимпиада | матч (−.163), лига, игрок, спартак, пациент, врач | 0 | sport в примерах; mixed-полюса |

Почему SVD слаб как тематическая модель: первая компонента — общий фон с всякой частотной лексикой, она забирает 688 из 757 документов при argmax; остальные компоненты — контрасты, часто смешивающие несколько рубрик и даже знаки (C5, C8). Отсюда NMI 0.1483, ARI 0.0292, purity 0.3435. Полезность SVD — быстрое линейное сжатие и базис для поиска/кластеризации, но не интерпретируемые темы.

### 8.8 Почему NMF — лучший по интерпретируемости, а LDA и SVD — с оговорками

* **NMF:** $c_v=0.7761$ (выше LDA 0.6617 и SVD 0.5455), лучшие NMI 0.4686 и purity 0.6764, темы компактные и легко называемые (семья, футбол, экономика, криминал, выборы, город, армия, медицина, культура, Олимпиада), обучение 1.6 с. Причина: неотрицательное разложение TF-IDF с `sublinear_tf` даёт аддитивные «части» без взаимной компенсации. Оговорки: $c_v$ ещё растёт к $K=12$; pseudo-PPL условная и не сравнима с LDA; ARI чуть ниже LDA (0.3303 против 0.3448).
* **LDA:** единственная вероятностная модель, поэтому только у неё есть честная тестовая перплексия (7761.8); темы в целом осмысленны, лучший ARI 0.3448, но $c_v$ ниже NMF, темы смешиваются (ребенок в трёх темах, суд в двух), обучение 29.2 с. Полезна, когда важна вероятностная интерпретация и возможность оценить правдоподобие новых документов.
* **SVD/LSA:** самая быстрая в обучении (0.25 с) и самая компактная (линейное сжатие), но темы — знаковые контрасты, первая компонента — фон, согласие с рубриками низкое (NMI 0.148, purity 0.344); как тематическая модель уступает NMF и LDA.

**Примеры характерных документов** (логика `examples_table`: для каждой темы — документ с максимальным весом темы; из `examples_*.csv`):

| Модель, тема | Вес | Истинная рубрика | Заголовок |
|---|---:|---|---|
| LDA T5 (спорт) | 0.9884 | sport | Валерий Баринов: «Быстрый гол «Ювентуса» в чём-то даже помог «Локомотиву» |
| LDA T9 (политика) | 0.9832 | politics | Кремль разочаровался в Зеленском |
| NMF T1 (семья) | 0.9661 | social | Российско-африканские страсти в семье брошенной в кафе девочки: отец ушел |
| NMF T2 (футбол) | 1.0000 | sport | Дзюба обогнал Аршавина, а Смолов забил сотый гол в карьере |
| NMF T7 (армия/внешняя политика) | 0.9876 | politics | Помпео рассказал о готовности Трампа начать войну с Турцией |
| SVD C1 (фон) | 0.5436 | politics | Путин призвал помнить трагедию русской эмиграции |
| SVD C2 (спорт vs финансы) | 0.3264 | sport | «Кудерметова способна победить Возняцки» |
| SVD C10 (Олимпиада vs лиги) | 0.2140 | sport | День в истории: вспоминаем героев Олимпийских игр-1952 и Москвы-1980 |

### 8.9 Временной бюджет

| Этап | Время |
|---|---:|
| Сетка LDA ($K=4\dots12$) | 478.1 с |
| Сетка NMF ($K=4\dots12$) | 167.3 с |
| Сетка SVD ($K=4\dots12$) | 282.9 с |
| LDA при $K=10$: fit / perplexity / coherence | 29.2 / 8.2 / 18.7 с |
| NMF при $K=10$: fit / coherence | 1.6 / 17.5 с |
| SVD при $K=10$: fit / coherence (2 варианта) | 0.25 / 32.8 с |

Вывод: основное время в сетках NMF и SVD тратится не на обучение, а на `CoherenceModel` (пересчёт NPMI по 6000 документам на каждое $K$).

---

## 9. Возможные вопросы преподавателя и ответы

**1. Чем принципиально отличаются LDA, NMF и SVD/LSA?**
LDA — вероятностная генеративная модель: документ — смесь тем, тема — распределение слов, параметры — Dirichlet-приоры, обучение — вариационный байесовский вывод по счётчикам BoW. NMF — детерминированное неотрицательное матричное разложение TF-IDF $X\approx WH$ с ошибкой Фробениуса; темы — неотрицательные наборы слов, веса не вероятности. SVD/LSA — линейное разложение $X\approx ZV^\top$ без ограничения неотрицательности; компоненты знаковые и ортогональные, поэтому это направления контрастов, а не «чистые темы».

**2. Почему LDA обучается на BoW, а NMF и SVD — на TF-IDF?**
LDA моделирует вероятности слов как категориальное/мультиномиальное распределение, ему нужны частоты $n_{dw}$; TF-IDF с логарифмом и L2-нормой не является счётчиками и нарушает генеративную модель. NMF и SVD — алгебраические разложения матрицы признаков; TF-IDF с `sublinear_tf=True` снижает перекос от многократных повторов и повышает вес различающих слов, L2-норма выравнивает документы по длине.

**3. Что делает `sublinear_tf=True`?**
Заменяет линейную частоту $tf$ на $1+\ln(tf)$ при $tf>0$: слово, встретившееся 100 раз, даёт вклад ≈5.6 вместо 100; 10 раз — ≈3.3. После этого применяется idf и L2-нормировка строки. Это уменьшает доминирование часто повторяющихся слов в длинных статьях.

**4. Как считается TF-IDF в ноутбуке и почему $\lVert X\rVert_F=\sqrt n$?**
`TfidfVectorizer(sublinear_tf=True, norm="l2")` (по умолчанию `smooth_idf=True`): $idf_w=\ln\frac{1+n}{1+df_w}+1$, tf сублинейный, затем каждая строка делится на свою L2-норму. Пустых документов нет (0/0), поэтому каждая строка имеет норму 1, а квадрат нормы Фробениуса равен числу строк: 6000 для train, 757 для test; сами нормы — $\sqrt{6000}\approx77.46$ и $\sqrt{757}\approx27.51$ (`norm_tr`, `norm_te`).

**5. Зачем `filter_extremes` и что означают `no_below=10`, `no_above=0.3`, `keep_n=15000`?**
Это фильтрация словаря: убрать слова, встречающиеся менее чем в 10 документах (`no_below`, шум и редкие имена), и слова, встречающиеся более чем в 30% документов (`no_above`, ≈1800 из 6000: они есть почти везде и не различают темы), затем оставить не более 15 000 самых частых лемм (`keep_n`). Итог: 81 621 → 15 000 лемм; те же пороги соответствуют `min_df=10`, `max_df=0.3`, `max_features=15000` у sklearn.

**6. Почему все три модели используют один словарь и как гарантируется соответствие колонок?**
Единый словарь — условие честного сравнения тем и coherence. `Dictionary` после фильтрации упорядочивает id 0…14999; `vocab` строится сортировкой `token2id` по id, `vocab_idx` задаёт `lemma → j`; этот же `vocab_idx` передаётся в `vocabulary=` обоим векторизаторам, а `doc2bow` использует тот же `dictionary`. Поэтому колонка `j` матриц `Xtr_cnt`, `Xtr_tfidf` и `H[k, j]`/`Vt[k, j]` — одна и та же лемма `vocab[j]`.

**7. Зачем `analyzer=lambda doc: doc`, `lowercase=False` и `vocabulary=vocab_idx`?**
Документы уже токенизированы и лемматизированы в список строк; identity-анализатор говорит векторизатору «не режь строку заново, а считай элементы списка токенами». `lowercase=False` не тратит время и не меняет леммы. `vocabulary=vocab_idx` фиксирует и состав, и порядок колонок, исключает OOV и пересчёт словаря на тесте.

**8. Как считается coherence $c_v$ и что такое NPMI?**
Для топ-10 слов темы по референсному корпусу (`train_docs`) строятся контекстные векторы: скользящее окно (110 токенов по умолчанию в gensim) даёт вероятности $p(w_i)$, $p(w_i,w_j)$; NPMI $=\ln\frac{p(w_i,w_j)}{p(w_i)p(w_j)}/(-\ln p(w_i,w_j))$ — нормированная взаимная информация в $[-1,1]$. Для каждой пары слов темы берётся косинусная близость NPMI-контекстных векторов, затем среднее по парам и по темам. Больше — лучше; значения зависят от корпуса, токенизации и `topn`.

**9. Почему coherence можно сравнивать между LDA, NMF и SVD, а перплексию — нет?**
`coherence_from_topics`/`CoherenceModel` для всех моделей считает $c_v$ одним и тем же способом по одним и тем же `train_docs`, словарю и `topn=10`; различаются только списки топ-слов. Перплексия же у LDA — правдоподобие вероятностной модели по счётчикам, а «pseudo-PPL» NMF/SVD — эвристическая смесь нормированных TF-IDF/модулей сингулярных векторов; это разные величины.

**10. Почему LDA-перплексия на train падает с ростом $K$, а на test растёт?**
На train больше тем → гибче модель → выше lower bound правдоподобия (PPL 5098.8 → 4506.2). На отложенных документах избыточная гибкость ведёт к переобучению: темы слишком подстроены под train, и bound на test падает (PPL 6580.1 → 8239.1). Плюс сказывается приближённость вариационного вывода для новых документов.

**11. Что возвращает `lda.log_perplexity` и как из него получается PPL?**
Он возвращает среднюю на слово нижнюю оценку лог-правдоподобия (ELBO) корпуса под моделью (в натах). В коде `PPL = exp(-log_perplexity)`; для $K=10$: `logperp_test = -8.957`, `exp(8.957) ≈ 7761.8`; `logperp_train = -8.4218`, PPL train ≈ 4545.2. Меньше PPL — лучше.

**12. Почему перплексию LDA называют «честной» и в чём её ограничение?**
Она считается на 757 отложенных тестовых документах, которые не участвовали в обучении; модель вероятностная, параметры на тесте не подгоняются (только инференс $\theta_d$). Ограничение: `log_perplexity` — это lower bound на лог-правдоподобие (значит, PPL — верхняя оценка истинной перплексии), и вывод для тестовых документов вариационный, приближённый.

**13. Что такое pseudo-perplexity и почему она «условная»?**
Для NMF/SVD нет вероятностной модели, поэтому вводится эвристика: строки $H$ (или $\lvert V^\top\rvert$) нормируются в $p(w\mid k)$ со сглаживанием $\varepsilon=10^{-6}$, строки $W$ (или $\lvert Z\rvert$) — в $p(k\mid d)$, затем $p(w\mid d)=\sum_k p(k\mid d)p(w\mid k)$ и $\mathrm{PPL}_{ps}=\exp(-\sum n_{dw}\ln p(w\mid d)/\sum n_{dw})$ по счётчикам теста. Она «условная», потому что $p(k\mid d)$ берётся из того же тестового документа (без честного hold-out предсказания), а $p(w\mid k)$ — нормированные факторы разложения, а не вероятности; для SVD ещё и берутся модули, теряющие знак.

**14. Почему 4400.6 у NMF и 7761.8 у LDA нельзя трактовать как «NMF лучше LDA»?**
Потому что это разные функционалы: LDA PPL — правдоподобие мультиномиальной модели в пространстве счётчиков (ещё и нижняя оценка лог-правдоподобия), а 4400.6 — эвристическая смесь нормированных TF-IDF-факторов NMF, посчитанная по тем же тестовым документам, которые участвуют в $W_{test}$. У них разные предположения, нормировки и смысл; сравнивать можно только кривые внутри одного семейства по $K$.

**15. Как выбиралось $K_{LDA}$ и почему не по минимуму PPL?**
`K_LDA = int(lda_df.loc[lda_df["coherence"].idxmax(), "K"])` — максимум $c_v$ на сетке даёт $K=10$ (0.6617). Минимум PPL test — при $K=4$ (6580.1), но там $c_v=0.5827$, хуже интерпретируемость; PPL test монотонно растёт с $K$, т.е. её минимум всегда тянет к наименьшему $K$ и не годится как единственный критерий. Поэтому PPL используют как контроль переобучения, а выбирают по максимуму coherence.

**16. Почему $K_{NMF}=10$, если максимум coherence у NMF на $K=12$?**
В коде `K_NMF = 10` задано вручную: $c_v$ растёт до 0.7947 при $K=12$, но при $K=10$ уже 0.7761 (близко к максимуму), ошибка реконструкции 0.9589 практически не отличается от 0.9574 при $K=12$, а $K=10$ совпадает с $K_{LDA}$ и $K_{SVD}$, что упрощает сопоставление и интерпретацию десяти тем. Это осознанный компромисс, а не формальный максимум $c_v$.

**17. Почему $K_{SVD}=10$, если максимум coherence при $K=4$? Что такое $c_v(V>0)$?**
`K_SVD = 10` зафиксировано для сопоставимости с LDA/NMF; максимум $c_v$ по $\lvert V\rvert$ на сетке — при $K=4$ (0.6560), но при $K=10$ $c_v=0.5455$, а EVR и ошибка реконструкции монотонно улучшаются с ростом $K$. $c_v(V>0)$ — проверочный вариант coherence только по словам с положительной нагрузкой (один полюс компоненты), он выше основного (0.6489 против 0.5455 при $K=10$), но описывает лишь половину знаковой компоненты, поэтому основным выбран $c_v(\lvert V\rvert)$.

**18. Что такое explained variance у `TruncatedSVD` и почему при $K=10$ всего 4.22%?**
Это доля суммарной дисперсии столбцов TF-IDF, приходящаяся на первые $K$ компонент: $\mathrm{Var}(Z_{\cdot k})/\sum_j\mathrm{Var}(X_{\cdot j})$ (sklearn считает по `Z = X V`, дисперсия с ddof=0). Матрица 6000×15000 сильно разреженная и шумная, 10 линейных направлений объясняют лишь 4.22% дисперсии (при $K=4$ — 2.27%, при $K=12$ — 4.67%). Низкий EVR — ещё один аргумент, что SVD плохо сжимает именно тематическую структуру.

**19. Почему EVR не равен $1-(\text{относительная ошибка})^2$?**
EVR нормирован на сумму дисперсий столбцов (центрированных, `Var(X_j)`), а ошибка реконструкции — на $\lVert X\rVert_F^2=\sum X_{ij}^2$ (нецентрированный второй момент). Из-за ненулевых средних столбцов эти знаменатели разные: при $K=10$ на train EVR 0.0422, $\text{err}^2\approx0.928$, их сумма ≈0.970, а не 1. Для точного SVD без центрирования доля объяснённой энергии была бы $1-\lVert X-X_K\rVert_F^2/\lVert X\rVert_F^2$; здесь ещё и SVD рандомизированный.

**20. Как определяется тема тестового документа в каждой из трёх моделей?**
LDA: `get_document_topics(bow, minimum_probability=0.0)` → вектор вероятностей тем, argmax. NMF: `W_test = nmf.transform(Xte_tfidf)` → нормировка строки на сумму → argmax доли. SVD: `Z_test = svd.transform(Xte_tfidf)` → $\lvert Z_{test}\rvert$ → нормировка строки → argmax. Далее для всех — `label_diagnostics`: NMI, ARI, purity и состав тем по рубрикам.

**21. Почему SVD отнёс 688 из 757 документов к T1 и что это значит?**
Первая компонента SVD на нецентрированной TF-IDF имеет все основные нагрузки положительными (ребенок, дом, президент, власть, деньга, город, рубль…) — это общий «фоновый» фактор, присутствующий почти в каждом документе. При argmax по $\lvert Z\rvert$ он доминирует у 688 документов (90.9%), поэтому purity падает до 0.3435, а NMI — до 0.1483. Это показывает, что argmax по компонентам LSA — плохой способ назначения тем; нужна была бы кластеризация в пространстве $Z$ или исключение первой компоненты.

**22. Что такое NMI, ARI и purity? Почему purity нельзя использовать для выбора $K$?**
NMI — нормированная взаимная информация между истинными рубриками и argmax-темами, $\mathrm{NMI}=I(Y;\hat Y)/\text{mean}(H(Y),H(\hat Y))$, в $[0,1]$. ARI — скорректированный индекс Ранда по парам документов (поправка на случайное совпадение), 0 — случайный уровень, 1 — идеал. Purity — доля документов, попавших в «свою» самую частую рубрику своей темы. Purity не штрафует за случайность и растёт с числом тем (при $K$, близком к числу документов, легко получить 1), поэтому для выбора $K$ она не годится; здесь она только описательная.

**23. Почему NMF обучается за 1.6 с, а LDA за 29.2 с? Почему тогда перебор $K$ у NMF/SVD занял минуты?**
NMF при фиксированном $H$ делает 65 итераций координатного спуска над разреженной матрицей 6000×15000 — это быстрые умножения; LDA делает 8 проходов по 6000 документам, для каждого документа вариационный E-шаг (до 50 итераций) и обновление тем, всё в Python-циклах gensim — 29 с. Но в сетке основное время у NMF (167 с) и SVD (283 с) уходит на `CoherenceModel` (NPMI по 6000 документам) — 15–18 с и 27–33 с на каждое $K$ соответственно.

**24. Как интерпретировать знаковые компоненты SVD и почему coherence считается по $\lvert V\rvert$ и по $V>0$?**
Компонента $V_k$ — ортонормированный вектор в пространстве слов с произвольным знаком: слова с $+$ и $-$ образуют противоположные полюса контраста (например, C2: спорт vs рубль; C7: армия/США vs депутаты/законы). Это не вероятностное распределение слов; нагрузки — координаты единичного вектора ($\lVert V_k\rVert_2=1$). Основная coherence берёт топ-10 слов по максимальному модулю нагрузки (оба полюса вместе); проверочная $c_v(V>0)$ — только положительный полюс, поэтому она завышена (0.6489 против 0.5455 при $K=10$) и не отражает компоненту целиком.

**25. Почему относительная ошибка реконструкции на test ниже, чем на train, у NMF и SVD?**
Потому что строки TF-IDF L2-нормированы, и относительная ошибка фактически равна среднеквадратичному по документам относительному отклонению. Тестовые документы длиннее и плотнее (413 против 319 токенов в словаре; 274 против 223 уникальных слов), их TF-IDF-профили более «усреднённые» и типичные, поэтому приближаются немного точнее (0.9589 против 0.9648 у NMF; 0.9578 против 0.9634 у SVD). Это не утечка: $H$ и $V$ обучены только на train, а на test решается только задача подбора $W$ (NMF) или проекции $Z=XV$ (SVD).

**26. В чём разница `fit_transform` и `transform` у NMF/SVD? Почему $H$/$V$ не переобучаются на тесте?**
`fit_transform(Xtr)` обучает факторы на train: у NMF возвращает $W_{tr}$ и сохраняет $H$ в `components_`; у SVD возвращает $Z_{tr}=X_{tr}V$ и сохраняет $V^\top$ в `components_`. `transform(Xte)` использует **уже зафиксированные** $H$ или $V$: у NMF решает неотрицательную задачу наименьших квадратов для $W_{test}$ при фиксированном $H$; у SVD просто проецирует $Z_{test}=X_{te}V$. Поэтому словарь тем не подгоняется под тест.

**27. Зачем `lru_cache`, `pymorphy3`, POS-фильтр, длина ≥3 и фильтр отчеств? Какие побочные эффекты?**
`pymorphy3` приводит словоформы к леммам (снижает разреженность, «машины/машина/машиной» → «машина») и даёт POS; `lru_cache(maxsize=500_000)` кэширует дорогой разбор по словоформе. POS-фильтр убирает предлоги, союзы, частицы, местоимения-существительные, числительные и т.п., длина <3 отсекает короткий шум, фильтр отчеств убирает «ович/евич/овна/…» (частые в интервью «МК»). Побочные эффекты: используется только первый (самый вероятный) разбор, возможны ошибки POS/лемматизации у омонимов; теряются порядок слов и отрицания; фильтр отчеств может задеть обычные слова на «-ович»; расширенный стоп-лист субъективен; кэш parquet не обновляется автоматически при смене кода/версии `pymorphy3`.

**28. Почему подвыборка 6000 строится только из train, а тест используется целиком? Зачем `MIN_TOPIC_DOCS=50` и как работает метод наибольших остатков?**
Тест — hold-out: на нём оценивают качество и перплексию, поэтому словарь/idf/модели строятся только по train. 6000 — компромисс по времени (полная коллекция 25 556 длинных статей: лемматизация и LDA заняли бы десятки минут). `MIN_TOPIC_DOCS=50` исключает 4 малые рубрики (84 статьи), чтобы в каждой рубрике было достаточно документов. Квоты: `raw_alloc = cnt * 6000 / sum(cnt)`, `floor`, затем по +1 рубрикам с наибольшими дробными остатками; внутри рубрики `sample(n=quota, random_state=42)`, затем общее перемешивание.

**29. Почему словарь 15 000 лемм, а покрытие теста 87.3%? Что происходит с OOV?**
После `filter_extremes` осталось ровно 15 000 лемм (`keep_n`). В тесте 358 041 токен после предобработки, из них в словарь входят 312 716 (87.34%): это и есть `token_cov_test = Xte_cnt.sum()/pp_stats["test"]["tokens"]`. OOV-слова (12.7%) отбрасываются при `doc2bow` и при `transform` векторизаторов с фиксированным `vocabulary`; частично это редкие/длинные/новые слова позднего периода, часть — следствие `no_below=10` и `max_df=0.3`.

**30. Что значат параметры `LdaModel`: `passes`, `chunksize`, `alpha`, `eta`, `iterations`, `random_state`, `eval_every`? Почему `LdaModel`, а не `LdaMulticore`?**
`passes=8` — 8 проходов по корпусу; `chunksize=2000` — 2000 документов в мини-батче онлайн-вывода (3 чанка на проход); `alpha="symmetric"` — одинаковый документ-тематический приор ($1/K$ на тему); `eta="auto"` — приор тема-слово обучается; `iterations=50` — максимум итераций E-шага на документ; `random_state=42` — воспроизводимость; `eval_every=None` — не оценивать перплексию в процессе. `LdaModel` выбран как однопоточный и стабильный: `LdaMulticore` на Windows может зависать из-за spawn-воркеров.

**31. Что делает `nmf.reconstruction_err_` и зачем функция `frob_sq_sparse`?**
`reconstruction_err_` — норма Фробениуса $\lVert X_{tr}-W_{tr}H\rVert_F$ после обучения; делением на `norm_tr` получаем относительную ошибку train. Для теста sklearn не хранит ошибку, поэтому `frob_sq_sparse` считает $\lVert X-WH\rVert_F^2$ через факторы: $\lVert X\rVert_F^2-2\langle X,WH\rangle+\lVert WH\rVert_F^2$, где $\langle X,WH\rangle=\sum((X^\top W)*H^\top)$, $\lVert WH\rVert_F^2=\sum((W^\top W)*(HH^\top))$; это позволяет не строить плотную матрицу 6000×15000.

**32. Почему у NMF две спортивные темы и объединённая тема «кино, театр, музыка и шоу», а у LDA спорт одной темой, зато культура и музыка разделены?**
Это эмпирический результат конкретных разложений при $K=10$. NMF на TF-IDF делит спорт на «футбол/клубные матчи» (T2: матч, команда, игрок, лига, «Спартак», ЦСКА) и «Олимпиаду/соревнования» (T10: олимпийский, спортсмен, медаль, соревнование), а культуру/шоу-бизнес объединяет в T9. LDA на BoW, наоборот, держит спорт единой темой T5 (команда, игра, чемпионат, матч, сборная), а культуру/театр/кино (T4) и музыку/шоу-бизнес (T6) разделяет. Почему именно так — следствие разных целевых функций, входных матриц и числа тем; жёстко гарантировать структуру тем нельзя.

**33. Почему NMF-темы «чище» LDA, хотя LDA — вероятностная модель?**
Вероятностность не гарантирует интерпретируемость: LDA с симметричным Dirichlet-приором и мультиномиальной смесью «размазывает» вероятность по многим словам (топ-слово темы имеет $P\approx0.01$), а общие слова вроде «ребенок», «суд», «дом» попадают в несколько тем. NMF работает на TF-IDF с `sublinear_tf` и неотрицательными факторами: тема — аддитивный компактный набор слов с большими относительными весами, редкие/различающие слова не подавляются; поэтому $c_v$ и NMI/purity выше. Это не значит, что NMF «вероятностно правильнее» — у него просто другая, более удобная для интерпретации геометрия.

**34. Какие главные ограничения работы и что бы вы улучшили?**
Обучение только на подвыборке 6000 из train; эвристическая pseudo-PPL для NMF/SVD не эквивалентна вероятностной перплексии; кэш предобработки и ручные стоп-списки/названия тем; лемматизация теряет порядок слов и омонимию; рубрики MLSUM крупные и неоднородные (особенно `social`), а тест — более поздний период, длиннее и с другими долями рубрик (нет `editions`/`auto`, 1 `specprojects`); `argmax` игнорирует смешанные документы; у SVD первая компонента — фон; `K_GRID` узкая (4–12), NMF/SVD фиксированы на 10 без формального максимума $c_v$. Улучшения: обучать на полном train или большем объёме, подбирать $K$ по $c_v$ для каждой модели (или использовать silhouette/кластеризацию $Z$ для SVD), считать доверительные интервалы по нескольким seed/бутстрэпу, использовать биграммы/эмбеддинги (BERTopic, топовые n-граммы) и вероятностную тему-модель с лучшей сходимостью (например, обученный LDA с большим числом проходов), а для NMF/SVD — честную held-out оценку (например, маскирование слов).

**35. Верна ли фраза из вывода ячейки 22 про «вдвое меньшую ошибку реконструкции, чем $K=4$»?**
Нет, это неточность формулировки. Фактические значения: `err_test` при $K=4$ — 0.9686, при $K=10$ — 0.9589 (уменьшение примерно на 1 процентный пункт); квадрат ошибки (доля необъяснённой энергии) — 0.9382 против 0.9194, т.е. уменьшение примерно на 2%. «Вдвое» не получается; корректно говорить, что ошибка реконструкции при $K=10$ немного ниже, чем при $K=4$, и почти совпадает с $K=12$ (0.9574).

---

## 10. Подводные камни, ограничения и неточности формулировок

1. **Разные критерии выбора $K$.** У LDA $K=10$ — формальный максимум $c_v$ на сетке; у NMF и SVD $K=10$ зафиксировано вручную для сопоставимости. У NMF максимум $c_v$ на сетке — $K=12$ (0.7947), у SVD — $K=4$ (0.6560). Нельзя говорить «оптимальное $K=10$ для всех моделей» без этой оговорки.
2. **Неточность в печати ячейки 22.** «Вдвое меньшая ошибка реконструкции, чем $K=4$» — неверно: 0.9686 → 0.9589 (см. вопрос 35).
3. **Неточность в выводах (ячейка 38).** Фраза «спорт и культура пересекаются по лексике» не подкрепляется результатами: LDA T5 (спорт) — 96% `sport`; реальные пересечения — T4/T6 (культура и шоу-бизнес) и T2/T7 (происшествия и суд/криминал).
4. **Ручные названия тем субъективны**, а у SVD часть названий не соответствует знакам: в C5 «культура/кино» (фильм, сцена, режиссер) стоит на полюсе «+» вместе с политикой, а на «−» — район, рубль, квартира, сборная, матч; в C8 «спорт» (спорт, спортсмен, олимпийский) также на «+», а «матч» на «−». Названия — интерпретация, проверять по `topics_svd.csv`.
5. **Pseudo-perplexity условна и не сравнима с LDA-PPL.** Числа 4400.6 / 6583.9 / 7761.8 — из разных функционалов; использовать их для ранжирования «NMF лучше LDA» нельзя.
6. **LDA-PPL — нижняя оценка лог-правдоподобия** (значит, PPL — верхняя оценка истинной); вывод вариационный и приближённый.
7. **Coherence $c_v$ зависит от референсного корпуса, токенизации, словаря и `topn`**; значения не являются универсальной мерой «качества тем». $c_v(V>0)$ для SVD завышена, т.к. учитывает только один полюс.
8. **SVD и argmax.** Первая компонента — общий фон; 688 из 757 документов получают T1, поэтому NMI/ARI/purity SVD низкие. Для LSA корректнее была бы кластеризация в $Z$ (например, KMeans) или удаление первой компоненты.
9. **Purity не поправлена на случайность** и растёт с $K$; для выбора $K$ использована coherence, NMI/ARI/purity — только для интерпретации.
10. **Смешанные документы.** Argmax по темам LDA/NMF/SVD теряет информацию о многотомности: в LDA документ может иметь, например, 0.6/0.4 по двум темам, но в NMI/ARI/purity попадёт только в одну.
11. **Сдвиг распределений train/test.** Test — июнь–октябрь 2019 против 2010–2018 в train; статьи длиннее (6783 против 5321 символа; 473 против 363 токена после предобработки), доли рубрик другие (`culture` 14.3% против 10.5%, `editions` 0% против 2.4%, `auto` 0% против 0.3%), есть 1 статья `specprojects`. Это может влиять на PPL, ошибки и метрики.
12. **Предобработка — эвристика:** первый разбор `pymorphy3` (возможны ошибки POS), большой ручной `EXTRA_WORDS`, удаление отчеств, потеря порядка слов/отрицаний; кэш parquet/json загружается без проверки версии кода (при изменении `preprocess_text` нужно удалить кэш).
13. **OOV 12.7%** тестовых токенов не участвуют в моделях; покрытие 87.3% достаточно высокое, но не полное.
14. **Сравнение моделей идёт на разных признаках:** LDA — BoW/TF, NMF и SVD — TF-IDF. Это нормально для демонстрации, но различия в coherence отражают и представление данных, а не только семейство модели.
15. **EVR и ошибка реконструкции:** EVR 4.22% и err 0.958 означают, что 10-мерное линейное приближение объясняет лишь малую долю TF-IDF; это ожидаемо для разреженной 15 000-мерной матрицы и не делает SVD «плохим» как сжатие, но делает его слабым как тематическую модель. EVR ≠ $1-\text{err}^2$ (разные знаменатели).
16. **NMF hyperparameters:** `max_iter=300` не достигался (максимум `n_iter_` 267 при $K=4$; 65 при $K=10$), так что это не проблема; однако результат зависит от `init`, `solver`, `tol`, `random_state` — при других настройках темы/числа могут немного измениться.
17. **Границы сетки $K=4\dots12$:** нижняя и верхняя границы — выбор автора (верхняя совпадает с числом рубрик после фильтра), большее $K$ может дать выше $c_v$ (видно по NMF), но интерпретировать 15–20 тем сложнее.
18. **Время измерено на конкретной машине** и зависит от версий библиотек/числа потоков; `CoherenceModel` доминирует в сетках NMF/SVD.
19. **Случайность:** `SEED=42` фиксирует seed, но `randomized_svd` и онлайн-обучение gensim могут давать небольшие различия между версиями/платформами; числа — из конкретного запуска ноутбука.
20. **Слово «сизый» в топе LDA T7** и другие шумовые слова — иллюстрация ограничений мешка слов и лемматизации; при защите не стоит утверждать, что все топ-слова идеально осмысленны.

---

## 11. Краткая шпаргалка (для ответа у доски)

1. **Данные:** MLSUM ru, train 25 556 (2010–2018), test 757 (июнь–октябрь 2019); подвыборка train 6000 из 12 рубрик (исключены 4 рубрики <50 статей, 84 статьи); тест целиком.
2. **Предобработка:** lowercase, `ё→е`, regex `[а-яa-z]+`, NLTK 151 стоп-слово + `EXTRA_WORDS`, `pymorphy3` + `lru_cache`, POS-фильтр, длина токена/леммы ≥3, удаление отчеств, заголовок + текст; кэш в parquet/json.
3. **Итог предобработки:** train 2 180 414 токенов (363.4/док, медиана 270, 81 621 уникальная лемма), test 358 041 (473.0/док).
4. **Словарь:** `Dictionary` + `filter_extremes(10, 0.3, 15000)` → **15 000 лемм**; покрытие test **87.3%**; токенов train в словаре 1 915 342, test 312 716; BoW train / test без пустых документов.
5. **Признаки:** LDA — BoW; NMF/SVD — TF-IDF (`sublinear_tf=True`, idf сглаженный, L2-норма); `CountVectorizer`/`TfidfVectorizer` с `analyzer=lambda doc: doc` и `vocabulary=vocab_idx`; один порядок колонок = `vocab`.
6. **LDA:** `LdaModel` online VB, `passes=8`, `chunksize=2000`, `alpha='symmetric'`, `eta='auto'`, `iterations=50`; честная PPL = `exp(-log_perplexity)` на test; $c_v$ max при **$K=10$** (0.6617); PPL test растёт 6580→8239 (переобучение), train падает 5099→4506.
7. **NMF:** $\min\lVert X-WH\rVert_F^2$, `solver='cd'`, `init='nndsvda'`, `max_iter=300`; `reconstruction_err_` — норма Фробениуса; $c_v$ растёт до $K=12$ (0.7947), но зафиксировано **$K=10$** (0.7761) для сопоставимости; fit 1.6 с.
8. **SVD/LSA:** `TruncatedSVD(randomized, n_iter=5)`, $X\approx ZV^\top$; EVR 2.27%→4.67% (при $K=10$ 4.22%); $c_v$ max при $K=4$ (0.6560), зафиксировано **$K=10$** (0.5455); знаковые компоненты — контрасты; fit 0.25 с.
9. **Coherence $c_v$:** NPMI-контекстные векторы слов по скользящему окну (110 токенов) на `train_docs`, косинус между парами топ-10 слов, среднее по парам и темам; единая метрика для трёх моделей; больше — лучше.
10. **PPL vs pseudo-PPL:** LDA — вероятность по счётчикам (честно, test, lower bound); NMF/SVD — условная смесь $p(w\mid d)=\sum_k p(k\mid d)p(w\mid k)$ по нормированным $W,H$ (или $\lvert Z\rvert,\lvert V\rvert$) со сглаживанием $\varepsilon=10^{-6}$; **напрямую не сравнивать**.
11. **Ошибка реконструкции:** $\lVert X-WH\rVert_F/\lVert X\rVert_F$, для SVD $W=Z,H=V^\top$; $\lVert X_{tr}\rVert_F=\sqrt{6000}$, $\lVert X_{te}\rVert_F=\sqrt{757}$; `frob_sq_sparse` считает без плотной матрицы; NMF test err 0.9686→0.9574, SVD 0.9681→0.9559.
12. **Итог $K=10$:** NMF — $c_v$ 0.7761, NMI 0.4686, purity 0.6764, 1.6 с (лучшая интерпретируемость); LDA — $c_v$ 0.6617, PPL 7761.8, ARI 0.3448, 29.2 с (вероятностная с честной PPL); SVD — $c_v$ 0.5455, NMI 0.1483, purity 0.3435, 0.25 с (слабая как тематическая модель, но быстрое сжатие).
13. **NMI/ARI/purity:** сравнение argmax-тем с рубриками MLSUM на 757 тестовых документах; NMI/ARI нормированы/скорректированы, purity — доля majority-рубрики, растёт с $K$ → для выбора $K$ не используется.
14. **Ключевые оговорки:** NMF/SVD $K=10$ — фиксированное, не максимум $c_v$; pseudo-PPL условна; у SVD первая компонента — фон (688/757); ручные названия SVD приблизительны; ошибка на test чуть ниже train из-за единичных норм и большей длины тестовых статей; фраза «вдвое меньшая ошибка» в ячейке 22 неверна.

---

## 12. Файлы результатов (`results/`)

На момент запуска ноутбука в `results/` 28 файлов (`CODE_EXPLANATION.md` лежит уровнем выше, в папке практики):

* **Метрики:** `metrics_lda.csv` (K, coherence, ppl_test, logperp_test, ppl_train, logperp_train, fit_time, infer_time, coherence_time), `metrics_nmf.csv` (K, coherence, err_train, err_test, pseudo_ppl_test, pseudo_loglik_per_token, n_iter, fit_time, coherence_time), `metrics_svd.csv` (K, coherence, coherence_pos, explained_var, err_train, err_test, pseudo_ppl_test, pseudo_loglik_per_token, fit_time, coherence_time), `model_summary.csv` (итог при $K=10$).
* **Темы:** `topics_lda.csv`, `topics_nmf.csv` (`topic, topic_name, rank, word, weight`), `topics_svd.csv` (`topic, topic_name, rank, word, loading` — со знаком); `vocab.csv` (`dict_id, lemma, train_count, train_df`).
* **Согласие с рубриками:** `topic_label_composition_lda.csv`, `topic_label_composition_nmf.csv`, `topic_label_composition_svd.csv`; примеры документов: `examples_lda.csv`, `examples_nmf.csv`, `examples_svd.csv`.
* **Кэш предобработки:** `preprocessed_train_v1.parquet` (6000×6), `preprocessed_test_v1.parquet` (757×6), `preprocessing_stats_v1.json`.
* **Рисунки:** `dataset_topics.png`, `preprocessing_overview.png`, `lda_metrics_vs_k.png`, `top_words_lda.png`, `nmf_metrics_vs_k.png`, `top_words_nmf.png`, `svd_metrics_vs_k.png`, `top_words_svd.png`, `model_comparison.png`, `topic_sizes_test.png`, `topic_label_composition.png`.

**Что показывать при защите:** сначала `model_summary.csv` (итоговая таблица), затем графики `model_comparison.png`, `nmf_metrics_vs_k.png`, `lda_metrics_vs_k.png`, `svd_metrics_vs_k.png`, `topic_label_composition.png` и `top_words_nmf.png`/`top_words_lda.png`; для деталей — `topics_*.csv` и `examples_*.csv`. Все числа в этом документе соответствуют этим файлам и выводам ноутбука.
