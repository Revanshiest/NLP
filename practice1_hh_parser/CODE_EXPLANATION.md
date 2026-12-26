# Подробное объяснение кода `practice1_hh_parser.ipynb`

## 0. Цель работы и что защищаем

Практическая задача №1 курса NLP: **собрать датасет вакансий hh.ru с помощью параллельных технологий**, извлечь из описаний текст, очистить его, токенизировать и лемматизировать, сохранить датасет и проанализировать зарплаты, навыки и частотные слова.

Ноутбук решает задачу в два слоя:

1. **Сбор данных** — асинхронные HTTP-запросы (`asyncio` + `aiohttp`), разбор HTML в пуле потоков (`ThreadPoolExecutor` + `BeautifulSoup`), официальное API hh.ru как альтернативный источник при наличии токена.
2. **Обработка и анализ** — извлечение зарплат регулярками, очистка HTML, токенизация, стоп-слова, лемматизация `pymorphy3` с кешем, сохранение CSV/JSON, метрики и графики.

Важно: классов в ноутбуке нет. Вся логика оформлена функциями и вложенными корутинами; ключевой тяжёлый глобальный объект — анализатор `morph = pymorphy3.MorphAnalyzer()`.

## 1. Краткая карта ноутбука

В ноутбуке 36 ячеек (21 исполняемая, остальные — Markdown).

| Ячейки | Содержание |
|---|---|
| 0 | Markdown: цель, что реализовано, источники и ограничения |
| 1 | Импорты, настройки путей, константы, `run_async`, проверка окружения |
| 2–3 | `normalize_space`, `parse_salary`, демонстрационная таблица зарплат |
| 4–6 | Константы предобработки, `html_to_text`, `normalize_text`, `is_valid_token`, `lemmatize_token`, `lemmatize_text`, `preprocess_dataframe`, `_to_nullable_bool`, `finalize_dataframe`, демо-проверка |
| 7–8 | Идея HTML-сбора, `pause_sync`, `fetch_html_async`, `parse_search_html`, `parse_vacancy_html` |
| 9 | `fetch_search_pages_async`, `collect_dataset_async` — основной HTML-сбор |
| 10–11 | Официальное API: `collect_via_official_api_async`, `official_api_to_dataframe` |
| 12–13 | Бенчмарк: `_fetch_sync`, `fetch_sequential`, `_fetch_thread_task`, `fetch_threaded`, `_fetch_async_bench`, `run_benchmark` |
| 14–16 | Запуск сбора или загрузка CSV; сохранение датасетов и метаданных; бенчмарк |
| 17–18 | Журнал сбора `collection_meta.json` и первые строки датасета |
| 19–21 | Обзор датасета, проверка обязательных колонок, зарплатные метрики; `rub_month_mask`, `fmt_money` |
| 22–23 | Пример «до/после» для одной вакансии |
| 24–26 | Топ навыков и лемм; `prefer_case`, `save_figure`, графики `top_skills.png`, `top_lemmas.png` |
| 27–29 | Охват и распределение зарплат; графики `salary_coverage.png`, `salary_distribution.png` |
| 30–31 | Работодатели; график `top_employers.png` |
| 32–33 | Повторное чтение CSV и проверки целостности |
| 34–35 | Автоматически собранные выводы в Markdown |

## 2. Ключевые идеи

### 2.1. Официальное API hh.ru и почему без токена 403

В коде адрес API — `HH_API = 'https://api.hh.ru'`, поиск идёт по `https://api.hh.ru/vacancies`, карточка — `https://api.hh.ru/vacancies/{vacancy_id}`. Официальное API hh.ru требует авторизацию приложения: OAuth-токен передаётся заголовком `Authorization: Bearer <token>`, а `User-Agent` должен быть осмысленным (в проекте — `NLP-Practice1-HH-Parser/1.0 (Omsk State Technical University student project)`). Без токена API отвечает **`403 forbidden`**; поэтому `collect_via_official_api_async` сразу проверяет наличие токена и выбрасывает `RuntimeError` с понятным текстом, а в `get_json` отдельно обрабатывает статус 403.

Токен берётся из `token or os.environ.get('HH_API_TOKEN')`. В финальном запуске переменная окружения не задана (`HH_API_TOKEN задана: False`), поэтому API-ветка не запускалась, а использовался HTML-фолбэк. API-функции при этом полностью написаны и готовы к вызову вручную.

### 2.2. HTML-фолбэк

Публичные HTML-страницы hh.ru (`https://hh.ru/search/vacancy` и `https://hh.ru/vacancy/{id}`) доступны без OAuth-токена, если отправлять браузерные заголовки:

- `User-Agent` Chrome 131 под Windows;
- `Accept-Language: ru-RU,ru;q=0.9`;
- `Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8`.

Это и есть фолбэк: он не требует токена, но зависит от вёрстки, капчи и лимитов сайта. При запросе с `area=1` hh.ru может перенаправить на региональный поддомен `omsk.hh.ru`, сохраняя параметры; в `collection_meta.json` так и записано: `final_url` вида `https://omsk.hh.ru/search/vacancy?...`.

### 2.3. Синхронный, многопоточный и асинхронный сбор

- **Синхронный** (`requests.get` в цикле): запрос блокирует поток, пока идёт сеть; 10 страниц обрабатываются последовательно.
- **Многопоточный** (`ThreadPoolExecutor` + `requests`): несколько потоков одновременно ждут сеть. Это выгодно для **I/O-bound** задач, потому что во время сетевого ожидания `requests`/сокет отпускает GIL. Но GIL не даёт потокам истинно параллельно выполнять Python-код (например, тяжёлый разбор HTML), а каждый поток требует памяти и переключений контекста. Процессы дали бы параллельный CPU, но здесь узкое место — сеть, а межпроцессное взаимодействие и передача данных только усложнили бы код.
- **Асинхронный** (`asyncio` + `aiohttp`): один поток и **event loop**. Когда корутина доходит до `await` (ожидание сокета, `asyncio.sleep`), управление возвращается циклу, и он запускает другие корутины. Накладные расходы на переключение меньше, чем у потоков.

В реальном сборе комбинация такая: **сеть — асинхронно**, **разбор HTML — в `ThreadPoolExecutor(6)`** через `loop.run_in_executor` / `pool.submit`. Так синхронный `BeautifulSoup` не блокирует event loop.

### 2.4. `Semaphore`, лимиты и вежливость

`asyncio.Semaphore(n)` — счётчик разрешений: одновременно внутри `async with sem:` может находиться не больше `n` корутин. Это ограничивает не только CPU, но и число одновременных HTTP-соединений и скорость запросов:

- поиск: `SEARCH_CONCURRENCY = 3`;
- карточки вакансий: `DETAIL_CONCURRENCY = 2`;
- бенчмарк: `BENCH_ASYNC_CONCURRENCY = 5`.

Дополнительно перед каждым запросом стоит `await asyncio.sleep(random.uniform(*POLITE_DELAY))`, где `POLITE_DELAY = (0.6, 1.0)` с. Это снижает риск капчи. В бенчмарке пауза одинаковая для всех режимов — `BENCH_DELAY = 0.05` с.

### 2.5. Повторы, backoff, смена сессий и капча

- `fetch_html_async(..., tries=3)` делает до 3 попыток. При статусах 400/401/403/404/410 ошибка фатальная (без повтора); при остальных не-200, таймаутах и обрывах — повтор с паузой `1.0 * attempt` секунд.
- Карточки вакансий собираются **партиями по 25** (`DETAIL_BATCH_SIZE = 25`), каждая партия — в **новой анонимной сессии** (`aiohttp.ClientSession` с новым `CookieJar(unsafe=True)`). Между партиями пауза `BATCH_PAUSE = (1.5, 2.5)` с.
- Признак капчи: в `final_url` есть `/captcha` **или** в первых 5000 символах HTML есть фраза `«Подтвердите, что вы не робот»`. Скрипт капчу **не обходит**: он ждёт `random.uniform(30, 40) * attempt` секунд и повторяет вакансию в новой сессии, всего до `MAX_DETAIL_ATTEMPTS = 4` попыток. Случаи капчи считаются в `captcha_encounters`.
- В финальном запуске капчи не было (`captcha_encounters: 0`, `detail_attempts: 1`), но механизм предусмотрен.

### 2.6. Парсинг HTML: `data-qa` и BeautifulSoup

hh.ru размечает ключевые элементы атрибутом `data-qa`, поэтому селекторы привязаны к нему, а не к CSS-классам:

- карточка выдачи: `[data-qa="vacancy-serp__vacancy"]`;
- ссылка: `a[data-qa="serp-item__title"]`;
- работодатель в выдаче: `[data-qa="vacancy-serp__vacancy-employer-text"]`;
- город: `[data-qa="vacancy-serp__vacancy-address"]`;
- опыт: `[data-qa^="vacancy-serp__vacancy-work-experience"]` (префикс);
- заголовок карточки: `[data-qa="vacancy-title"]`;
- название компании: `[data-qa="vacancy-company-name"]`;
- зарплата: `[data-qa="vacancy-salary"]`;
- опыт: `[data-qa="vacancy-experience"]`;
- описание: `[data-qa="vacancy-description"]`;
- адрес: `[data-qa="vacancy-view-raw-address"]` или запасной `[data-qa="vacancy-address-with-map"]`;
- навыки: все элементы с `data-qa="skills-element"`.

`BeautifulSoup(html, 'lxml')` строит дерево, `.select` / `.select_one` ищут по CSS-селекторам, `.get_text(' ', strip=True)` достаёт текст, `normalize_space` убирает лишние пробелы.

### 2.7. Извлечение зарплаты

`parse_salary(salary_text)` возвращает словарь из пяти полей: `salary_from`, `salary_to`, `currency`, `salary_gross`, `salary_period`. Логика:

1. `normalize_space(salary_text)` + `.lower()`; пустая строка/`None` → все поля `None`.
2. Валюта по подстрокам в фиксированном порядке: `бел` + (`руб`/`byn`) → `BYN`; `₽`/`руб`/`rub` → `RUB`; `$`/`usd` → `USD`; `€`/`eur` → `EUR`; `₸`/`тенге`/`kzt` → `KZT`; `грн`/`uah` → `UAH`; `uzs`/`\bсум\b` → `UZS`.
3. Период: `за месяц`/`в месяц` → `month`, `за год`/`в год` → `year`, `за час`/`в час` → `hour`, `за смену` → `shift`, `за день` → `day`.
4. `на руки` → `salary_gross = False` (net); `до вычета` → `True` (gross). Проверка `на руки` идёт первой.
5. Числа ищутся регуляркой `r'\d[\d\s]*\d|\d'` (пробелы внутри числа допускаются), из совпадения удаляются нецифровые символы, значение приводится к `int`.
6. Если числа одно: перед ним ищется `от` или `до` в последних 8 символах префикса. `от X` → только `salary_from`, `до X` → только `salary_to`, иначе фиксированная зарплата: `from = to = X`.
7. Если чисел два и больше: берутся **первые два** — `salary_from` и `salary_to`.

Примеры из демо-ячейки: `от 400 000 до 600 000 ₽ за месяц на руки` → `400000/600000/RUB/False/month`; `до 90 000 ₽ за месяц` → `None/90000`; `120 000 ₽` → `120000/120000`; `$ 2 000` → `USD`, фиксированная; `от 2 000 до 3 000 бел. руб.` → `BYN`.

### 2.8. Предобработка текста

Пайплайн `lemmatize_text(raw_html) -> (description_clean, lemmas)`:

1. `html_to_text` — `BeautifulSoup(..., 'lxml')`, удаление `script/style/noscript`, вставка `\n` после блочных тегов, `get_text(' ')`, `html.unescape`, замена неразрывных пробелов.
2. `normalize_text` — `normalize_space`, нижний регистр, `ё → е`.
3. `TOKEN_RE.findall` — токены `[a-zа-я0-9]+` с суффиксами `++`/`#`, отдельно `.net`.
4. Фильтр `is_valid_token`: protected-токены пропускаются всегда; pure numbers отбрасываются; длина ≥ 2 (одиночные `c`, `r` выживают только потому, что они в `PROTECTED_TOKENS`).
5. Стоп-слова проверяются **до** лемматизации (`token in STOPWORDS`) и **после** (`lemma in STOPWORDS`), чтобы отсечь и исходные формы, и леммы вроде `данный`.
6. `lemmatize_token`: словарные исключения → protected/латиница без изменений → `pymorphy3` (первый разбор) → `normal_form`, `ё → е` → повторное применение исключений к лемме.
7. `@lru_cache(maxsize=200_000)` кеширует результат по токену: один и тот же токен из разных вакансий анализируется один раз.
8. `LEMMA_OVERRIDES` исправляет омонимию: pymorphy3 разбирает «данные» как причастие от «дать», поэтому формы со значением «данные» (`данные`, `данных`, `данным`, `данными`) принудительно ведут к `данные`, а адъективные формы (`данная`, `данной`, `данное`, …) — к `данный`, которое уже в стоп-словах.

### 2.9. Сохранение, повторный запуск, анализ

- Сырой CSV: `data/hh_vacancies_raw.csv` (140×18), обработанный: `data/hh_vacancies.csv` (140×22), оба в `utf-8-sig` (BOM для Excel).
- Метаданные: `data/collection_meta.json` (UTF-8, `ensure_ascii=False`, `indent=2`); бенчмарк: `data/benchmark_results.csv`; графики: `figures/*.png`.
- `FORCE_RECOLLECT = False`. Если оба CSV существуют и флаг не включён, ноутбук читает CSV и JSON и **не обращается к hh.ru**. Если хотя бы одного CSV нет или флаг `True` — идёт сбор.
- Анализ: зарплатные метрики по запросам и по датасету, топ-20 навыков и лемм, 5 графиков, таблица работодателей, проверка повторного чтения CSV.

## 3. Подробный разбор кода по ячейкам

### 3.1. Ячейка 1: окружение, константы, `run_async`

Что задано:

- `BROWSER_HEADERS`, `API_USER_AGENT`, `HH_WEB = 'https://hh.ru'`, `HH_API = 'https://api.hh.ru'`.
- Поиск: `SEARCH_QUERIES = ['python', 'data scientist', 'аналитик данных', 'machine learning', 'nlp', 'тестировщик']`, `PAGES_PER_QUERY = 2`, `AREA = 1` (Москва), `MAX_DETAILS = 140`.
- Сеть: `SEARCH_CONCURRENCY = 3`, `DETAIL_CONCURRENCY = 2`, `POLITE_DELAY = (0.6, 1.0)`, `DETAIL_BATCH_SIZE = 25`, `BATCH_PAUSE = (1.5, 2.5)`, `CAPTCHA_COOLDOWN = (30, 40)`, `MAX_DETAIL_ATTEMPTS = 4`.
- Разбор: `PARSER_WORKERS = 6`.
- Бенчмарк: `BENCH_N = 10`, `BENCH_DELAY = 0.05`, `BENCH_THREADS = 4`, `BENCH_ASYNC_CONCURRENCY = 5`.
- Списки колонок: `RAW_COLUMNS` (18), `PROCESSED_COLUMNS` (22), `REQUIRED_COLUMNS` (17 обязательных для проверки).
- Пути: `BASE_DIR` определяется по текущей папке; если запуск из корня `NLP`, добавляется `practice1_hh_parser`. Далее `DATA_DIR`, `FIG_DIR`, `RAW_CSV`, `PROCESSED_CSV`, `META_JSON`, `BENCH_CSV`; папки создаются через `mkdir(parents=True, exist_ok=True)`.

`run_async(coro)` — синхронная обёртка над корутиной. Аргумент `coro` — объект корутины. Возвращает её результат или пробрасывает исключение.

- Пытается вызвать `asyncio.get_running_loop()`. Если `RuntimeError` (цикла в текущем потоке нет) — `asyncio.run(coro)`.
- Если цикл уже запущен (например, в Jupyter/ipykernel 7), вложенный `asyncio.run` запрещён. Тогда создаётся демонический `threading.Thread` с вложенной функцией `runner()`, внутри которой вызывается `asyncio.run(coro)`; результат или `BaseException` складываются в словарь `box`, поток присоединяется через `join()`, ошибка пробрасывается в основной поток.
- В основной логике `run_async` используется при вызове `collect_dataset_async()` и в бенчмарке для `_fetch_async_bench`.

В ячейке также выводятся версии Python/pandas/aiohttp/pymorphy3 и проверка существования CSV.

### 3.2. Ячейки 2–3: зарплата

**`normalize_space(text)`** — аргумент `text` (может быть `None` или числом). Возвращает строку: `None → ''`, иначе `str(text)`, замена четырёх видов неразрывных/узких пробелов (`\xa0`, `\u202f`, `\u2009`, `\u2007`) на обычный пробел, `re.sub(r'\s+', ' ', text).strip()`.

**`parse_salary(salary_text)`** — аргумент `salary_text` (строка или `None`). Возвращает `dict` с ключами `salary_from`, `salary_to`, `currency`, `salary_gross`, `salary_period`; значения — `int`, `str`, `bool` или `None`. Алгоритм разобран в п. 2.7. В ячейке строится `salary_demo` из 11 примеров, `salary_from`/`salary_to` приводятся к nullable `Int64`, таблица выводится через `display`.

### 3.3. Ячейка 5: предобработка и типы данных

**Константы.** `STOPWORDS_RU`, `STOPWORDS_EN` — большие строки, разбиваемые `.split()`; `STOPWORDS = set(STOPWORDS_RU) | set(STOPWORDS_EN)`. В русском списке есть местоимения, предлоги, союзы, частицы, а также `данный`, `является`, `позволяет`, `необходимо`, `должен` и т.п. В английском — артикли, предлоги, вспомогательные глаголы, `this`, `that`, `please` и др.

`PROTECTED_TOKENS` — множество технических токенов, которые нельзя выбрасывать или лемматизировать: `c++`, `c#`, `f#`, `.net`, `1c`, `1с`, `ml`, `ai`, `bi`, `go`, `js`, `ts`, `qa`, `ui`, `ux`, `r`, `c`, `b2`, `c1`, `a1`, `a2`, `b1`.

`LEMMA_OVERRIDES` — словарь из 11 форм (см. п. 2.8). `TOKEN_RE = re.compile(r'\.net(?![a-zа-я0-9])|[a-zа-я0-9]+(?:\+\+|#)?')` — альтернатива для `.net` идёт первой, иначе точка не входит в токен; суффиксы `++` и `#` разрешены только после буквенно-цифровой части. `BLOCK_TAGS` — список тегов, после которых вставляется перенос строки.

**`html_to_text(raw_html)`** — аргумент `raw_html` (HTML-строка или `None`). Возвращает `str`: пустую строку для `None`/пробельного входа; иначе `BeautifulSoup(str(raw_html), 'lxml')`, удаление `script`/`style`/`noscript` через `decompose()`, вставка `'\n'` после блочных тегов, `get_text(' ')`, `html.unescape`, замена неразрывных пробелов.

**`normalize_text(text)`** — аргумент `text`. Возвращает `normalize_space(text).lower().replace('ё', 'е')`.

**`is_valid_token(token)`** — аргумент `token` (строка). Возвращает `bool`: пустой → `False`; в `PROTECTED_TOKENS` → `True`; нет ни одной буквы `[a-zа-я]` (чистые числа, знаки) → `False`; длина ≥ 2.

**`morph = pymorphy3.MorphAnalyzer()`** — создаётся один раз при импорте ячейки; это тяжёлый словарь, поэтому его не пересоздают на каждый токен.

**`@lru_cache(maxsize=200_000) lemmatize_token(token)`** — аргумент `token` (строка). Возвращает строку-лемму. Порядок: `token in LEMMA_OVERRIDES` → значение словаря; `token in PROTECTED_TOKENS` или нет кириллицы `[а-я]` → токен без изменений; иначе `morph.parse(token)[0].normal_form.replace('ё', 'е')`, затем `LEMMA_OVERRIDES.get(lemma, lemma)`. Декоратор хранит до 200 000 пар «токен → результат»; в выводе ячейки 23 видно `CacheInfo(hits=27246, misses=8827, maxsize=200000, currsize=8827)`.

**`lemmatize_text(raw_html)`** — аргумент `raw_html`. Возвращает кортеж `(clean: str, lemmas: list[str])`. `clean = normalize_text(html_to_text(raw_html))`; для каждого `token` из `TOKEN_RE.findall(clean)`: отбрасываются невалидные и стоп-слова, затем лемматизируются, затем снова проверяются на стоп-слово/валидность. Повторы сохраняются (нужны для частот), порядок сохраняется.

**`preprocess_dataframe(raw_df, verbose=True)`** — аргумент `raw_df` (DataFrame), `verbose=True` (печатать прогресс каждые 25 строк). Возвращает копию DataFrame с `reset_index(drop=True)` и новыми колонками: `description_clean`, `tokens` (леммы через пробел), `n_tokens` (число лемм), `salary_avg`. Для `salary_avg`: `pd.to_numeric` к `salary_from`/`salary_to`, `errors='coerce'`, затем `pd.concat([frm, to], axis=1).mean(axis=1, skipna=True)`: обе границы → среднее, одна граница → она сама, обе пусты → `NaN`. Описания берутся из `df['description_raw'].fillna('')`. Исходные колонки не удаляются.

**`_to_nullable_bool(value)`** — аргумент `value` (bool, `None`, `pd.NA`, `float('nan')`, строка `'true'/'false'`). Возвращает `True`, `False` или `pd.NA`: булевы значения и строки `true`/`false` (без учёта регистра и пробелов) распознаются, `NaN`/`None`/`pd.NA` и прочее → `pd.NA`.

**`finalize_dataframe(df)`** — аргумент `df` (DataFrame). Возвращает копию с приведёнными типами: `vacancy_id → str`; `salary_from`, `salary_to → Int64`; `salary_gross → boolean` через `.map(_to_nullable_bool)`; `salary_avg → float`; `n_tokens → int` (пустые → 0); текстовые колонки (`description_raw`, `description_clean`, `tokens`, `key_skills`, `salary_text`, `address`, `experience`, `area`, `search_area`, `title`, `employer`) → строки, `fillna('')`. Нужна, потому что после `read_csv` nullable-типы теряются.

### 3.4. Ячейка 6: демонстрация предобработки

`demo_raw` — специально собранный HTML с `Python`, `C++`, `C#`, `SQL`, `1С`, `данными`, `ёмкими`. Вызывается `lemmatize_text(demo_raw)`, печатаются `clean` и леммы. Проверки `assert` подтверждают, что в леммах есть `python`, `c++`, `c#`, `sql`, `1с`, `docker`, `postgresql`, `данные` и нигде не осталось `ё`. Отдельно показано: `lemmatize_token('данными') == 'данные'`, `lemmatize_token('данной') == 'данный'`. В `clean` видно, что HTML-сущность `&laquo;` раскрыта, а теги удалены.

### 3.5. Ячейка 8: HTTP-загрузка и парсинг одной страницы

**`pause_sync()`** — без аргументов, ничего не возвращает: `time.sleep(random.uniform(*POLITE_DELAY))`. Это синхронная вспомогательная функция; в основном асинхронном конвейере она не вызывается (там `await asyncio.sleep(...)`).

**`async def fetch_html_async(session, url, params=None, delay_range=POLITE_DELAY, tries=3, timeout=40)`**

- `session` — `aiohttp.ClientSession`;
- `url` — строка;
- `params=None` — словарь query-параметров;
- `delay_range=POLITE_DELAY` — кортеж `(min, max)` для `random.uniform`; если пустой/ложный, пауза пропускается;
- `tries=3` — число попыток;
- `timeout=40` — секунды для `aiohttp.ClientTimeout(total=timeout)`.

Возвращает кортеж `(str(resp.url), body)` — итоговый URL после редиректов и HTML-текст. На каждой попытке: пауза, `session.get(..., headers=BROWSER_HEADERS, allow_redirects=True, timeout=...)`, `body = await resp.text()`. При `status == 200` — возврат. При 400/401/403/404/410 — `RuntimeError` немедленно, без повторов. При остальных статусах и исключениях (таймаут, обрыв) сохраняется `last_err`, затем `await asyncio.sleep(1.0 * attempt)` и следующая попытка. Если попытки кончились — `RuntimeError(f'Не удалось загрузить {url}: {last_err}')`. Замечание: тело читается до проверки статуса.

**`parse_search_html(html, query, page)`** — аргументы: HTML-строка, поисковый запрос, номер страницы (0-based). Возвращает `list[dict]` — карточки выдачи. Для каждой карточки `[data-qa="vacancy-serp__vacancy"]`: ссылка `a[data-qa="serp-item__title"]` (без неё карточка пропускается), из `href` регуляркой `/vacancy/(\d+)` извлекается `vacancy_id` (без него пропуск); работодатель, адрес, опыт — из соответствующих `data-qa`-селекторов; у опыта убирается префикс `Опыт `. Поля строки: `vacancy_id`, `search_title`, `url` (`https://hh.ru/vacancy/{id}`), `search_employer`, `search_area`, `search_experience`, `query`, `page`. Отсутствующие текстовые элементы дают `''`.

**`parse_vacancy_html(html, meta)`** — аргументы: HTML страницы вакансии и `meta` (словарь с `vacancy_id`, `url`, `query`, `search_area`, `search_employer`, `search_experience`, `collected_at`). Возвращает `(row, None)` при успехе или `(None, reason)` при пропуске.

- Если нет `[data-qa="vacancy-title"]` → `(None, 'нет заголовка (вакансия удалена/недоступна)')`.
- Если нет `[data-qa="vacancy-description"]` или её текст пуст → `(None, 'нет описания вакансии')`.
- Зарплата: `[data-qa="vacancy-salary"]` может отсутствовать; текст нормализуется и передаётся в `parse_salary`; при отсутствии блока `salary_text=''`, все зарплатные поля `None`.
- Адрес: `vacancy-view-raw-address` или `vacancy-address-with-map`; `area = meta.get('search_area') or address.split(',')[0].strip()` — приоритет у города из поисковой выдачи, адрес — фолбэк.
- Навыки: все `data-qa="skills-element"`, нормализация, дедупликация с сохранением порядка, склейка `'; '`.
- `description_raw`: `''.join(str(child) for child in desc_el.children).strip()` — внутренний HTML описания (без внешнего тега контейнера).
- `employer` берётся со страницы, если элемента нет — `meta['search_employer']`; `experience` аналогично с фолбэком на `search_experience`; `url` и `query` — из `meta`.
- Возвращаемый словарь содержит 18 полей `RAW_COLUMNS`; `collected_at` — из `meta`.

### 3.6. Ячейка 9: поиск, отбор и полный HTML-сбор

**`async def fetch_search_pages_async(queries=SEARCH_QUERIES, pages=PAGES_PER_QUERY, area=AREA)`**

- `queries` — список поисковых фраз;
- `pages` — число страниц на запрос (0..pages-1);
- `area` — регион hh.ru (`1` — Москва).

Создаёт `sem = asyncio.Semaphore(SEARCH_CONCURRENCY)`, `CookieJar(unsafe=True)` и `aiohttp.ClientSession(cookie_jar=jar, headers=BROWSER_HEADERS)`. Вложенная корутина `one(query, page)` под семафором вызывает `fetch_html_async(session, f'{HH_WEB}/search/vacancy', params={'text': query, 'area': area, 'page': page})` и возвращает `{'query', 'page', 'final_url', 'html'}`. Все задачи `[one(q, p) for q in queries for p in range(pages)]` запускаются через `asyncio.gather(..., return_exceptions=True)`, поэтому результат — список словарей **или** исключений (ошибка одной страницы не роняет остальные).

**`async def collect_dataset_async(queries=SEARCH_QUERIES, pages=PAGES_PER_QUERY, area=AREA, max_details=MAX_DETAILS)`**

Аргументы: запросы, число страниц на запрос, регион, максимум карточек. Возвращает `(raw_df, log)` — DataFrame с колонками `RAW_COLUMNS` и словарь журнала. Шаги:

1. `t_start = time.perf_counter()`, `collected_at = datetime.now().astimezone().isoformat(timespec='seconds')` — единая метка времени для всех строк.
2. **Поиск:** `search_results = await fetch_search_pages_async(...)`, замер `search_seconds`.
3. **Разбор выдачи:** `ThreadPoolExecutor(max_workers=PARSER_WORKERS)`; исключения из `search_results` попадают в `search_errors`; для каждой страницы `pool.submit(parse_search_html, item['html'], item['query'], item['page'])`, затем `future.result()`. Формируется `parsed_pages` — список словарей `{'query', 'page', 'final_url', 'cards', 'rows'}`.
4. **Дедупликация и round-robin.** `per_query = {q: [] for q in queries}`; для каждой страницы в пределах одного запроса `seen_q` хранит уже добавленные `vacancy_id`, дубли внутри запроса отбрасываются. Затем `selected = []`, `globally_seen = set()`, `pointer = {q: 0}`. Пока `len(selected) < max_details`, цикл по запросам в исходном порядке: указатель пропускает `vacancy_id`, уже выбранные другим запросом; первый подходящий добавляется в `selected` и `globally_seen`, указатель сдвигается. Если за полный круг ничего не добавлено — `break`. Это даёт равномерное представительство запросов (разница не больше одной вакансии, если у запроса не кончились ссылки).
5. **Карточки вакансий.** `sem = asyncio.Semaphore(DETAIL_CONCURRENCY)`, `loop = asyncio.get_running_loop()`, `pending = [dict(meta, collected_at=collected_at) for meta in selected]`. Открывается `ThreadPoolExecutor(max_workers=PARSER_WORKERS)`. Вложенная корутина **`fetch_in_session(session, meta)`** (именно она выполняет роль «загрузчика одной вакансии»):
   - под `sem` вызывает `fetch_html_async(session, meta['url'])`;
   - ошибка загрузки → `('fetch_error', meta, 'ТипИсключения: текст')`;
   - капча (URL содержит `/captcha` или фраза в первых 5000 символах) → `('captcha', meta, сообщение)`;
   - иначе `row, reason = await loop.run_in_executor(pool, parse_vacancy_html, html, meta)`; `row is None` → `('skip', meta, reason)`; успех → `('ok', row, None)`.
6. **Повторы и партии.** Цикл `for attempt in range(1, MAX_DETAIL_ATTEMPTS + 1)`: если `pending` пуст — выход; `attempts_used = attempt`. `pending` режется на батчи по `DETAIL_BATCH_SIZE`; перед каждым батчем, кроме первого (`sessions_used > 0`), `await asyncio.sleep(random.uniform(*BATCH_PAUSE))`. Для батча создаются новый `CookieJar(unsafe=True)` и новая `ClientSession`, `sessions_used += 1`, затем `asyncio.gather(*(fetch_in_session(session, meta) for meta in batch))`. Результаты: `ok` → в `rows`; `captcha` → `captcha_encounters += 1` и мета возвращается в `still_pending`; остальное (`fetch_error`, `skip`) → в `failures` с причиной. После батчей `pending = still_pending`; если что-то осталось, печатается сообщение и выполняется `cooldown = random.uniform(*CAPTCHA_COOLDOWN) * attempt`, `await asyncio.sleep(cooldown)`. После цикла оставшиеся `pending` добавляются в `failures` с причиной «капча hh.ru не снята после повтора в новой сессии».
7. `details_seconds = time.perf_counter() - t0`; `raw_df = pd.DataFrame(rows).reindex(columns=RAW_COLUMNS)`; если не пуст — сортировка по `['query', 'vacancy_id']` и `reset_index(drop=True)`.
8. Формируется `log`: `collected_at`, `source`, `queries`, `pages_per_query`, `area`, `search_pages_requested`, `search_pages_ok`, `search_errors`, `cards_parsed`, `pages` (только `query`, `page`, `cards`, `final_url`), `links_per_query`, `unique_links`, `details_requested`, `details_ok`, `details_failed`, `failures` (первые 20), `search_concurrency`, `detail_concurrency`, `detail_batch_size`, `detail_batches`, `detail_attempts`, `captcha_encounters`, `thread_pool_workers`, `polite_delay_sec`, `timings_sec` (`search`, `details`, `total`). Возврат `(raw_df, log)`.

**Про имя `fetch_vacancy`.** В ноутбуке функции `fetch_vacancy` нет. Если преподаватель спрашивает про неё, корректный ответ: загрузка одной карточки реализована вложенной корутиной `fetch_in_session` внутри `collect_dataset_async`, которая объединяет `fetch_html_async`, проверку капчи и запуск `parse_vacancy_html` в пуле потоков. Отдельной верхнеуровневой функции с таким именем в коде нет, и выдумывать её не нужно.

### 3.7. Ячейки 10–11: официальное API

**`async def collect_via_official_api_async(token=None, queries=SEARCH_QUERIES, pages=PAGES_PER_QUERY, area=AREA, per_page=20, concurrency=4)`**

- `token=None` — OAuth-токен; если `None`, берётся `os.environ.get('HH_API_TOKEN')`;
- `queries=SEARCH_QUERIES` — фразы;
- `pages=PAGES_PER_QUERY` — число страниц выдачи на запрос;
- `area=AREA` — регион;
- `per_page=20` — размер страницы API;
- `concurrency=4` — размер семафора.

Возвращает `list[dict]` — ответы `/vacancies/{id}` с добавленным ключом `_query`. Логика: без токена — `RuntimeError` с текстом про `HH_API_TOKEN` и 403. Заголовки `Authorization: Bearer {token}`, `User-Agent: API_USER_AGENT`, `Accept: application/json`. Внутри сессии:

- `get_json(url, params=None)` — под `sem`, пауза `POLITE_DELAY`, GET с таймаутом 40 с; при 403 — `RuntimeError('HTTP 403: официальное API отклонило запрос (проверьте токен и User-Agent)')`; иначе `resp.raise_for_status()` и `await resp.json()`. Повторов, в отличие от HTML-загрузчика, нет.
- `search_page(query, page)` — запрос к `{HH_API}/vacancies` с `text`, `area`, `page`, `per_page`; возвращает `(query, data.get('items', []))`.
- Все поисковые страницы запускаются `asyncio.gather(..., return_exceptions=True)`. Ошибки складываются в `errors`; элементы `items` попадают в словарь `found` по `item['id']`, причём сохраняется **первый** встретившийся запрос (`if item['id'] not in found`).
- `get_detail(vacancy_id)` ловит исключения и возвращает сам объект исключения; детали грузятся через `asyncio.gather(*(get_detail(vid) for vid in found))`.
- При сборке результата `zip(found.items(), details)`: исключения добавляются в `errors` и пропускаются, успешные словари получают `_query` и попадают в список. Переменная `errors` в итоге не возвращается и не логируется — это особенность кода, которую стоит знать.

**`official_api_to_dataframe(vacancies)`** — аргумент `vacancies` (список ответов API). Возвращает DataFrame с колонками `RAW_COLUMNS`. Для каждого ответа: `salary = v.get('salary') or {}`, поля `from`, `to`, `currency`, `gross`. Текст зарплаты собирается из `от {from:,}` / `до {to:,}` с заменой запятой на пробел, добавлением валюты и фразы `до вычета налогов` (при `gross is True`) или `на руки` (при `gross is False`). Остальные поля: `vacancy_id = str(v.get('id'))`, `title = v['name']`, `employer = v['employer']['name']`, `salary_period = 'month' if cur else None` (API hh.ru отдаёт зарплату за месяц), `area = v['area']['name']`, `address = v['address']['raw']`, `experience = v['experience']['name']`, `url = v['alternate_url']`, `description_raw = v.get('description', '')` (это HTML), `key_skills = '; '.join(...)`, `query = v.get('_query', '')`, `search_area = area`, `collected_at` — текущее локальное время ISO. Пустой список даёт пустой DataFrame с нужными колонками.

### 3.8. Ячейки 12–13: бенчмарк

- **`_fetch_sync(url, delay)`** — аргументы `url` (строка) и `delay` (секунды). `time.sleep(delay)`, `requests.get(url, headers=BROWSER_HEADERS, timeout=40)`, `raise_for_status()`, возврат `resp.text`. Один запрос — одно новое соединение (без общей `requests.Session`).
- **`fetch_sequential(urls, delay=BENCH_DELAY)`** — `urls` список URL, `delay=0.05`. Возвращает список HTML-текстов: `[_fetch_sync(url, delay) for url in urls]`.
- **`_fetch_thread_task(url, delay)`** — обёртка с теми же аргументами, возвращает `_fetch_sync(url, delay)`; нужна для единообразия вызова.
- **`fetch_threaded(urls, delay=BENCH_DELAY, workers=BENCH_THREADS)`** — `urls`, `delay=0.05`, `workers=4`. `ThreadPoolExecutor(max_workers=workers)` и `list(pool.map(lambda u: _fetch_thread_task(u, delay), urls))`; возвращает список текстов.
- **`async def _fetch_async_bench(urls, delay=BENCH_DELAY, concurrency=BENCH_ASYNC_CONCURRENCY)`** — `urls`, `delay=0.05`, `concurrency=5`. Создаёт `asyncio.Semaphore(concurrency)`, `CookieJar(unsafe=True)`, `ClientSession` с браузерными заголовками. Вложенная `one(url)` под семафором спит `delay`, делает `session.get(url, timeout=ClientTimeout(total=40))`, `raise_for_status()`, возвращает `await resp.text()`. `asyncio.gather` по всем URL; результат — список текстов.
- **`run_benchmark(urls, delay=BENCH_DELAY)`** — `urls` и `delay=0.05`. Возвращает DataFrame с колонками `mode`, `workers`, `n_urls`, `delay_s`, `seconds`, `pages_ok`, `status`, `error`, `speedup_vs_sequential`. Внутренняя `measure(mode, workers, func)` замеряет `time.perf_counter()` до/после `func()`, ловит исключения (тогда `status='error'`, `pages_ok=0`, `error` обрезается до 200 символов), пишет строку и секунды в `seconds_map[mode]`. Последовательно измеряются: `sequential` (`workers=1`), `threads` (`workers=BENCH_THREADS=4`), `asyncio` (`workers=BENCH_ASYNC_CONCURRENCY=5`, вызов через `run_async(_fetch_async_bench(urls, delay))`). База ускорения: `seconds_map.get('sequential') or min(seconds_map.values()) or 1.0`; `speedup_vs_sequential = round(base / seconds, 2)` при `seconds > 0`.

### 3.9. Ячейки 14–16: запуск, сохранение и загрузка кэша

`need_collect = FORCE_RECOLLECT or not (RAW_CSV.exists() and PROCESSED_CSV.exists())`.

**Ветка `need_collect == True`:**

1. Печать параметров, `raw_df, collection_log = run_async(collect_dataset_async())`.
2. `raw_df = finalize_dataframe(raw_df)`, `raw_df.reindex(columns=RAW_COLUMNS).to_csv(RAW_CSV, index=False, encoding='utf-8-sig')`.
3. `processed_df = preprocess_dataframe(raw_df, verbose=True)`; время предобработки дописывается в `collection_log['timings_sec']['preprocess'] = round(preprocess_seconds, 2)`.
4. `processed_df = finalize_dataframe(processed_df)`, сохранение в `PROCESSED_CSV` с `reindex(columns=PROCESSED_COLUMNS)` и `index=False`, `encoding='utf-8-sig'`.
5. `json.dump(collection_log, f, ensure_ascii=False, indent=2)` в `META_JSON` (UTF-8).

**Ветка `else` (кэш):** `raw_df = pd.read_csv(RAW_CSV, dtype={'vacancy_id': str}, encoding='utf-8-sig')`; `processed_df = finalize_dataframe(pd.read_csv(PROCESSED_CSV, dtype={'vacancy_id': str}, encoding='utf-8-sig'))`; `collection_log = json.loads(META_JSON.read_text(encoding='utf-8'))`, если файл есть, иначе `{}`. Сеть не используется; выводится источник данных.

**Ячейка 16 (бенчмарк):** `if need_collect or not BENCH_CSV.exists()` — берутся `raw_df['url'].drop_duplicates().head(BENCH_N).tolist()` (10 URL), `run_benchmark(bench_urls, delay=BENCH_DELAY)`, сохранение в `BENCH_CSV` (`utf-8-sig`). Иначе `bench_df = pd.read_csv(BENCH_CSV, encoding='utf-8-sig')`. Выводятся таблица и ускорения: `seq/thr`, `seq/asy`, если все 3 строки успешны.

### 3.10. Ячейки 18–21: обзор датасета и зарплатные метрики

- Ячейка 18 печатает журнал без тяжёлых ключей `failures` и `pages`; при наличии ошибок показывает DataFrame ошибок; выводит первые 8 строк обработанного датасета по выбранным колонкам.
- Ячейка 20: `query_order = [q for q in SEARCH_QUERIES if q in set(processed_df['query'])]`; печать числа строк, уникальных `vacancy_id`, работодателей, запросов, даты сбора, числа описаний с токенами, статистик `n_tokens`, числа непустых `key_skills`. Проверка `assert not missing_cols` по `REQUIRED_COLUMNS`. Таблица пропусков: для `object`/`string`/`boolean` пустая строка и `NaN` считаются пропуском; для остальных — только `isna()`.
- **`rub_month_mask(df)`** — аргумент DataFrame. Возвращает булев Series: `currency == 'RUB'` **и** `salary_period.fillna('month') == 'month'` **и** `salary_avg.notna()`. Если период не указан, считается месяцем — это допущение hh.ru.
- **`fmt_money(value)`** — число или `NaN`. Возвращает `'—'` для пропуска, иначе строку с пробелами между разрядами и `' ₽'` (`130 000 ₽`).
- Ячейка 21 строит таблицу по запросам: число вакансий, число/доля с зарплатой, `RUB/мес, n`, медиана и среднее. Затем по датасету: `salary_rub_avg` добавляется в `processed_df` как `np.where(rub_month_mask(...), all_avg, np.nan)` (только в памяти, в сохранённый CSV эта колонка не попадает), печатаются валюты, периоды, медиана/среднее/Q1/Q3/минимум/максимум, медианы границ, число диапазонов/«только от»/«только до»/фиксированных, `describe()` по трём зарплатным колонкам и распределение `salary_gross` (net/gross/не указано).

### 3.11. Ячейки 23–26: пример, навыки, леммы, графики

- **Ячейка 23:** маска `processed_df['title'].str.lower().str.contains('python|nlp|machine learning|data scientist|аналитик|тестировщик', regex=True)`; выбирается вакансия с максимальным `n_tokens` (`idxmax`). Для неё печатаются фрагменты HTML, `description_clean`, первые 45 лемм, общее число токенов и уникальных лемм; строится таблица первых 18 уникальных валидных токенов с леммами и флагом «изменён». В выводе — вакансия `140246365` («Python-разработчик (Middle+ / Senior)», ООО Дексиас): 474 токена, 316 уникальных лемм; `парсинга` осталось без изменений (pymorphy3 разобрал как форму существительного), `внутренней → внутренний`, `автоматизации → автоматизация` и т.д. В конце — `lemmatize_token.cache_info()`.
- **`LANG_SKILL_RE = re.compile(r'английск|немецк|французск|китайск|испанск|уровень|—\s*[abc][12]|язык', re.IGNORECASE)`** — отсекает записи о владении языком/уровне.
- **`prefer_case(old, new)`** — аргументы `old` (текущее написание или `None`) и `new` (новое написание). Возвращает `new`, если `score(new) > score(old)`, иначе `old`; `score = (число заглавных, -число строчных)`. Так при подсчёте без учёта регистра выбирается `NLP` вместо `nlp`.
- **Ячейка 25:** `skill_counts` и `skill_display` — `Counter` и словарь. `key_skills` режется по `';'`, нормализуется, фильтруется `LANG_SKILL_RE`; `vac_with_skills` считает вакансии, где после фильтра остались навыки; ключ — `skill.lower()`. `top_skills` — 20 самых частых, колонки `навык`, `упоминаний`, `доля от вакансий с навыками, %`. `all_lemmas` — все токены из `tokens`; `lemma_counts = Counter(all_lemmas)`; `top_lemmas` — 20 самых частых с колонками `лемма`, `частота`, `в скольких вакансиях` (через `token_sets = [set(...)]`).
- **`save_figure(fig, filename)`** — аргументы: объект `matplotlib.figure.Figure` и имя файла (строка). Сохраняет `FIG_DIR / filename` с `dpi=150`, `bbox_inches='tight'`, `facecolor='white'`, закрывает фигуру `plt.close(fig)`, печатает относительный путь и возвращает `Path`.
- **Ячейка 26:** для `top_skills` и `top_lemmas` строятся горизонтальные `seaborn.barplot` (сортировка по возрастанию, чтобы максимум был сверху), подписи столбцов `ax.bar_label(..., fmt='%d')`, заголовки, `xlim` с запасом 15%, сохранение `top_skills.png` и `top_lemmas.png`, вывод через `IPython.display.Image`.

### 3.12. Ячейки 28–29: зарплатные графики

- **Ячейка 28:** `has_salary = pd.to_numeric(processed_df['salary_avg'], errors='coerce').notna()`; `coverage` — `groupby('query')['has_salary'].agg(['sum','count','mean'])`, переиндексация по `query_order`, доля в процентах; печать общего охвата. График: `barplot` по запросам, подписи `доля% (sum/count)`, горизонтальная линия общего среднего, `ylim(0, 108)`, поворот подписей; сохраняется `salary_coverage.png`.
- **Ячейка 29:** два подграфика.
  - гистограмма `rub_month['salary_avg']`: `upper = quantile(0.99)`, значения обрезаются `clip(upper=upper)`, `bins=25`; вертикальные линии медианы (пунктир) и среднего (точки), рассчитанные по полной выборке; формат оси с пробелами; подпись, что показаны значения до 99-го перцентиля;
  - боксплот по запросам: порядок — по убыванию медианы (`groupby('query')['salary_avg'].median().sort_values(ascending=False)`), подписи оси форматированы;
  - сохранение `salary_distribution.png`; печать таблицы медиан и `n` по запросам.

### 3.13. Ячейки 31, 33, 35: работодатели, самопроверка, выводы

- **Ячейка 31:** `employer_table = processed_df.groupby('employer').agg(вакансий=('vacancy_id','count'), с_зарплатой=('salary_avg', ...), медиана_RUB_мес=('salary_rub_avg','median'))`, сортировка по числу вакансий и числу с зарплатой, доля от 140 в процентах. Печатается доля топ-10, выводится топ-15. Для графика берётся топ-12, сортировка по возрастанию, `barplot` + подписи, сохранение `top_employers.png`.
- **Ячейка 33:** `loaded = pd.read_csv(PROCESSED_CSV, dtype={'vacancy_id': str}, encoding='utf-8-sig')`, `finalize_dataframe`; `assert` на отсутствие обязательных колонок, совпадение длины, уникальность `vacancy_id`, непустые `description_clean`, `tokens`, `n_tokens > 0`. Печатаются форма, колонки, число уникальных id, средняя длина `tokens`, число вакансий с зарплатой, пример записи `row0`.
- **Ячейка 35:** собирает итоговый Markdown из фактических переменных: `valid_bench` (если `bench_df` есть в глобальных именах), `speedup_text`, топ-8 навыков, топ-10 лемм, топ-5 работодателей, доля gross, медиана/среднее/квартили RUB-месяц. Это не жёстко вписанный текст, а шаблон с подстановками; при пересборе цифры изменятся.

## 4. Фактические результаты финального запуска

Дата сбора: `2026-12-23T17:47:40+06:00`. Источник — HTML hh.ru; API-токен не задан.

### 4.1. Поиск и загрузка

- Запрошено поисковых страниц: **12** (6 запросов × 2), успешно: **12**, ошибок поиска: **0**.
- Спарсено карточек выдачи: **229** (у `python`, `data scientist`, `аналитик данных`, `nlp`, `тестировщик` — по 40 ссылок; у `machine learning` — 29, потому что на второй странице 9 карточек).
- `unique_links` в журнале = **229** — это сумма уникальных внутри каждого запроса (глобальная дедупликация происходит уже на этапе `selected`).
- Запрошено карточек вакансий: **140**, успешно разобрано: **140**, ошибок/пропусков: **0**.
- Партий (сессий): **6** (`detail_batches`), попыток: **1** (`detail_attempts`), встреч капчи: **0**.
- Тайминги: поиск **7.08 с**, карточки **125.09 с**, всего **145.83 с**, предобработка **1.66 с** (в выводе округлено до 1.7 с).

Итоговый датасет: **140 уникальных вакансий**, **6 запросов**, **100 работодателей**. Распределение: `data scientist` — 24, `python` — 24, `machine learning` — 23, `nlp` — 23, `аналитик данных` — 23, `тестировщик` — 23. Все 140 описаний непустые; `n_tokens`: среднее **255.3**, медиана **240**, минимум **81**, максимум **577**. Всего **35 749** токенов (лемм), уникальных лемм — **4 984**. Ключевые навыки указаны у **82 из 140** вакансий (58.6%).

### 4.2. Зарплаты

- Зарплата распознана у **25 из 140** вакансий (**17.9%**); пропусков по зарплатным полям — 115.
- Все 25 — валюта **RUB**, период **month**.
- `salary_gross`: **17** «на руки» (net, `False`), **8** «до вычета налогов» (gross, `True`), 115 не указано.
- Границы: обе заполнены у **15** (из них 1 фиксированная `from == to`), только `salary_from` — у **8**, только `salary_to` — у **2**.
- `salary_avg` по 25 RUB/мес: медиана **130 000 ₽**, среднее **178 093 ₽**, Q1–Q3 **100 000–200 000 ₽**, минимум **57 275 ₽**, максимум **500 000 ₽**, стандартное отклонение ≈123 713 ₽.
- Медиана нижней границы «от» — **110 000 ₽** (n=23), верхней «до» — **155 000 ₽** (n=17).
- По запросам (RUB/мес): `python` — 4 из 24 (16.7%), медиана 135 000, среднее 208 750; `data scientist` — 2 из 24 (8.3%), медиана/среднее 369 000; `аналитик данных` — 1 из 23 (4.3%), 140 000; `machine learning` — 1 из 23 (4.3%), 400 000; `nlp` — 3 из 23 (13.0%), медиана 300 000, среднее 270 000; `тестировщик` — 14 из 23 (60.9%), медиана 115 000, среднее 109 238. У `тестировщик` зарплата указана заметно чаще, поэтому общая медиана ниже, чем у Data Science/ML.

### 4.3. Топ-20 ключевых навыков (из 82 вакансий с навыками)

Python — 43 (52.4%), SQL — 25 (30.5%), NLP — 12 (14.6%), LLM — 12 (14.6%), PyTorch — 11 (13.4%), Docker — 11 (13.4%), ML — 10 (12.2%), Анализ данных — 8 (9.8%), Data Science — 8 (9.8%), FastAPI — 7 (8.5%), Git — 7, PostgreSQL — 7, Machine Learning — 6 (7.3%), Linux — 6, Аналитическое мышление — 5, Работа с большим объемом информации — 5, Ответственность — 5, IT — 4, Numpy — 4, RAG — 4.

### 4.4. Топ-20 лемм описаний (частота / число вакансий)

работа — 762 / 138; опыт — 682 / 136; данные — 376 / 111; модель — 341 / 80; команда — 278 / 110; разработка — 253 / 100; ml — 235 / 67; система — 229 / 91; задача — 222 / 100; решение — 215 / 88; компания — 198 / 91; тестирование — 182 / 48; бизнес — 179 / 78; llm — 174 / 49; понимание — 174 / 84; знание — 172 / 89; развитие — 161 / 85; работать — 157 / 78; корпоративный — 153 / 79; обучение — 148 / 74.

### 4.5. Топ работодателей

Сбер. IT — 12, Ozon Банк — 7, Сбер. Data Science — 5, QSOFT — 4, Ингосстрах — 4. Всего 100 уникальных работодателей; на топ-10 приходится 46 вакансий (32.9%).

### 4.6. Бенчмарк

На 10 URL, пауза 0.05 с, все 10 страниц успешно загружены в каждом режиме:

| mode | workers | seconds | speedup_vs_sequential |
|---|---:|---:|---:|
| sequential | 1 | 10.860 | 1.00 |
| threads | 4 | 2.990 (в CSV 2.99) | 3.63 |
| asyncio | 5 | 1.965 (в выводе 1.97) | 5.53 |

### 4.7. Поля CSV

**Сырой `hh_vacancies_raw.csv` — 18 колонок:** `vacancy_id`, `title`, `employer`, `salary_text`, `salary_from`, `salary_to`, `currency`, `salary_gross`, `salary_period`, `area`, `address`, `experience`, `url`, `description_raw`, `key_skills`, `query`, `search_area`, `collected_at`.

**Обработанный `hh_vacancies.csv` — 22 колонки:** те же 18 плюс `salary_avg` (после `salary_to`), `description_clean`, `tokens`, `n_tokens` (после `description_raw`). Полный порядок: `vacancy_id, title, employer, salary_text, salary_from, salary_to, salary_avg, currency, salary_gross, salary_period, area, address, experience, url, description_raw, description_clean, tokens, n_tokens, key_skills, query, search_area, collected_at`.

Пропуски в обработанном CSV: зарплатные поля (`salary_text`, `salary_from`, `salary_to`, `salary_avg`, `currency`, `salary_gross`, `salary_period`) — 115 строк (82.1%; у `salary_from` 117, у `salary_to` 123), `address` — 1 (0.7%), `key_skills` — 58 (41.4%). Остальные колонки заполнены у всех 140 строк; `description_clean`, `tokens`, `n_tokens` непустые у всех.

### 4.8. Графики в `figures/`

- `top_skills.png` — горизонтальный барчарт топ-20 ключевых навыков (максимум Python — 43).
- `top_lemmas.png` — топ-20 лемм по суммарной частоте (максимум «работа» — 762).
- `salary_coverage.png` — доля вакансий с зарплатой по запросам и линия общего среднего 17.9%; видно, что `тестировщик` даёт 60.9%, а аналитик данных и ML — по 4.3%.
- `salary_distribution.png` — слева гистограмма `salary_avg` (RUB/мес, n=25), обрезанная по 99-му перцентилю, с линиями медианы 130 000 ₽ и среднего 178 093 ₽; справа боксплот по запросам, упорядоченный по медиане (ML 400k, DS 369k, NLP 300k, аналитик 140k, python 135k, тестировщик 115k); у групп из 1–3 наблюдений «ящик» вырождается в линию/точку.
- `top_employers.png` — топ-12 работодателей по числу вакансий (Сбер. IT — 12).

## 5. Возможные вопросы преподавателя и ответы

1. **Чем поток отличается от процесса?** Потоки одного процесса разделяют адресное пространство и память, но в CPython ограничены GIL при выполнении Python-байткода; процессы имеют отдельную память, общаются через IPC/сериализацию и дают истинный параллелизм CPU, но дороже создаются. Здесь задача сетевая (I/O-bound), поэтому достаточно потоков и `asyncio`; процессы не нужны.
2. **Почему GIL не мешает сетевым запросам?** GIL освобождается на время блокирующих системных вызовов (`requests`/сокет) и ввода-вывода, поэтому несколько потоков могут одновременно ждать ответа сервера. GIL мешал бы параллельному счёту на Python, но не сетевому ожиданию.
3. **Зачем `ThreadPoolExecutor`, если есть GIL?** Во-первых, `requests` в бенчмарке освобождает GIL на время сети, и потоки реально перекрывают ожидание. Во-вторых, в основном сборе пул потоков выносит синхронный `BeautifulSoup` из event loop: пока один поток парсит HTML, event loop продолжает обслуживать сетевые корутины. Параллельного ускорения самого Python-парсинга GIL не даст, но перекрытие с сетью полезно.
4. **В чём преимущество `asyncio` перед потоками в этой задаче?** Один поток и event loop, меньше накладных расходов на переключение и память, проще управлять тысячами одновременных ожиданий; в бенчмарке 5 асинхронных задач дали 1.965 с против 2.990 с у 4 потоков. При этом код асинхронного сбора сложнее: нужны `async with`, `await`, семафоры.
5. **Зачем `asyncio.Semaphore`?** Ограничивает число одновременно выполняемых корутин и, следовательно, одновременных HTTP-соединений: поиск — 3, карточки — 2, бенчмарк — 5. Без него `asyncio.gather` запустил бы все 140 запросов разом, что увеличивает нагрузку, риск капчи и потребление ресурсов.
6. **Почему `DETAIL_CONCURRENCY = 2`, а не 10?** Это осознанно щадящий темп: при паузе 0.6–1.0 с и двух одновременных запросах получается примерно 1.2–1.7 запроса/с; карточки разбиты на партии по 25 в новых сессиях, чтобы не провоцировать капчу hh.ru.
7. **Зачем `run_async`, почему не вызвать `asyncio.run` напрямую?** В Jupyter/ipykernel 7 event loop уже может работать в текущем потоке, а вложенный `asyncio.run` запрещён. `run_async` проверяет `get_running_loop`: если цикла нет — вызывает `asyncio.run(coro)`; если есть — запускает `asyncio.run(coro)` в отдельном потоке и ждёт его, пробрасывая исключения через `box`.
8. **Почему официальное API без токена отвечает 403?** hh.ru требует авторизацию приложения через OAuth-токен в заголовке `Authorization: Bearer`; без него доступ к API запрещён (403 forbidden). Поэтому в коде есть явная проверка `HH_API_TOKEN` и отдельная обработка 403 в `get_json`.
9. **Где хранится токен и как переключиться на API?** Токен — в переменной окружения `HH_API_TOKEN` (или аргументе `token` функции `collect_via_official_api_async`). В ноутбуке токен не хранится. Чтобы получить датасет через API, нужно задать переменную окружения и вручную выполнить `vacancies = run_async(collect_via_official_api_async())`, `raw_df = official_api_to_dataframe(vacancies)`, затем `preprocess_dataframe(raw_df)` и сохранение. Автоматическая ветка `if need_collect` в ноутбуке API не вызывает.
10. **Почему фактический сбор сделан через HTML-фолбэк?** Токена в окружении не было, а API без него отдаёт 403. Публичные HTML-страницы с браузерным `User-Agent` позволили собрать датасет без OAuth; минус — зависимость от вёрстки, капчи и лимитов.
11. **Как работает `fetch_html_async`?** Это асинхронный GET с браузерными заголовками, редиректами и таймаутом 40 с: перед каждой попыткой случайная пауза `POLITE_DELAY`, при 200 возвращаются итоговый URL и текст; фатальные 400/401/403/404/410 сразу дают `RuntimeError`, остальные не-200/исключения повторяются до `tries=3` с backoff `1.0 * attempt`.
12. **Почему не все ошибки HTTP повторяются?** Коды 400, 401, 403, 404, 410 означают неверный запрос, отсутствие авторизации/доступа или удалённую страницу — повтор не изменит результат. А 429/5xx/таймауты/обрывы соединения могут быть временными, поэтому они ретраятся.
13. **Как избежать капчи и что делает код при её появлении?** Помогают браузерные заголовки, паузы 0.6–1.0 с, не более 2 одновременных запросов карточек, партии по 25 и новая анонимная сессия на партию с паузой 1.5–2.5 с. При капче код не обходит её, а ждёт 30–40 с × номер попытки и повторяет вакансию в новой сессии (до 4 попыток); встречи считаются в `captcha_encounters`, нерешённые попадают в `failures`.
14. **Как определяется капча?** По итоговому URL: в нём есть `/captcha` (после редиректов), или в первых 5000 символах HTML есть текст «Подтвердите, что вы не робот».
15. **Что делает `fetch_in_session` и есть ли в коде `fetch_vacancy`?** Отдельной функции `fetch_vacancy` нет; её роль выполняет вложенная корутина `fetch_in_session(session, meta)` внутри `collect_dataset_async`: под семафором вызывает `fetch_html_async`, проверяет капчу, отдаёт HTML в `run_in_executor(pool, parse_vacancy_html, ...)` и возвращает кортеж статуса (`ok`/`captcha`/`fetch_error`/`skip`), метаданных и результата/причины.
16. **Как собираются ссылки и зачем round-robin?** `parse_search_html` вытаскивает `vacancy_id` из ссылки, `per_query` дедуплицирует их внутри каждого запроса. Затем `pointer` по очереди берёт по одной ссылке из каждого запроса, пропуская уже выбранные глобально. Это обеспечивает представительство всех 6 запросов в лимите 140, а не «съедание» лимита первым запросом.
17. **Почему получилось 140 из 229 ссылок?** `MAX_DETAILS = 140` — осознанный лимит, чтобы не создавать нагрузку; 229 — суммарное число уникальных ссылок внутри запросов. Из-за round-robin распределение почти равное: 24, 24, 23, 23, 23, 23.
18. **Что именно делает `parse_vacancy_html`?** Ищет `data-qa`-элементы заголовка, компании, зарплаты, опыта, адреса, описания, навыков; если нет заголовка или непустого описания — возвращает причину пропуска; иначе собирает словарь из 18 полей, включая HTML описания и разобранную зарплату. Отсутствие блока зарплаты допустимо.
19. **Как извлекается зарплата из текста?** `parse_salary` ищет валюту по символам/словам, период по фразам «за месяц/год/час/смену/день», gross/net по «до вычета»/«на руки», затем числа регуляркой; одно число классифицируется по «от»/«до» перед ним (иначе фиксированная), из нескольких берутся первые два как from/to.
20. **Что такое `salary_avg`?** Это среднее `salary_from` и `salary_to` (`mean(axis=1, skipna=True)`): при двух границах — середина вилки, при одной — она сама, при отсутствии обеих — `NaN`. Для 25 вакансий медиана `salary_avg` — 130 000 ₽.
21. **Почему в данных 17 net и 8 gross, корректно ли их сравнивать?** Код сохраняет признак `salary_gross`, но не пересчитывает net в gross (и наоборот), поэтому `salary_avg` смешивает базы. Для честного сравнения нужно либо фильтровать по `salary_gross`, либо применять налоговую корректировку; в отчёте это стоит оговаривать.
22. **Как очищается HTML и почему две функции?** `html_to_text` удаляет `script/style/noscript`, добавляет переносы после блочных тегов, извлекает текст, раскрывает сущности и меняет неразрывные пробелы; `normalize_text` приводит к нижнему регистру, заменяет `ё → е` и схлопывает пробелы. Первая отвечает за извлечение текста, вторая — за нормализацию для токенизации.
23. **Как токенизируются `c++`, `c#`, `.net`, `1с`?** Регулярка `TOKEN_RE = r'\.net(?![a-zа-я0-9])|[a-zа-я0-9]+(?:\+\+|#)?'`: `.net` выделяется отдельной альтернативой, а к буквенно-цифровому токену разрешено приклеить `++` или `#`. После нижнего регистра `C++ → c++`, `C# → c#`, `1С → 1с`. Эти токены в `PROTECTED_TOKENS` и `is_valid_token` пропускает их без проверки длины.
24. **Почему стоп-слова проверяются дважды?** До лемматизации отсекаются исходные служебные слова, после — леммы, которые могли получиться из других форм (например, `данной → данный`, а `данный` в стоп-словах). Это уменьшает шум в частотном словаре.
25. **Что делает `@lru_cache` и что означает `cache_info()`?** Кеширует результаты `lemmatize_token` по ключу-токену: повторные токены не прогоняются через pymorphy3 заново. `cache_info()` показывает `hits` (попадания), `misses` (промахи), `maxsize=200000`, `currsize`; в выводе — 27 246 попаданий и 8 827 промахов, то есть большая часть обращений обслужена кешем.
26. **Зачем `LEMMA_OVERRIDES`?** pymorphy3 для «данные» выбирает разбор как причастие от «дать», что портит частотную лемму. Словарь принудительно возвращает `данные` для форм со значением данных, а адъективные формы (`данная`, `данной`, …) переводит в `данный` — оно в стоп-словах. Это точечное исправление омонимии.
27. **Почему латиница и технические токены не лемматизируются?** pymorphy3 ориентирован на русскую морфологию; для латиницы и protected-токенов (`python`, `sql`, `docker`, `ml`, `c++`) лемма равна самому токену. Это сохраняет технические названия в исходном виде, а `ml`/`llm` не смешиваются с русскими словами.
28. **Как устроен бенчмарк и почему 5.53x при 5 корутинах?** На 10 URL замеряются три режима с одинаковой паузой 0.05 с; `run_benchmark` считает `base / seconds`, где `base` — время последовательного режима. При 5 одновременных запросах теоретический предел около 5x; 5.53x получается из-за разной доли накладных расходов и сетевого разброса (одно измерение, без прогрева). Это не нарушение: последовательный режим платит latency 10 раз подряд, асинхронный — почти один раз.
29. **Почему потоки дали 3.63x, а не 4x?** 4 потока конкурируют за GIL при обработке ответов, создают соединения и переключаются; плюс сетевая дисперсия. 3.63x из 4 — нормальный практический результат.
30. **Как сохраняется датасет и почему `utf-8-sig`?** `to_csv(..., index=False, encoding='utf-8-sig')` пишет UTF-8 с BOM, чтобы Excel корректно открыл кириллицу; `pd.read_csv(..., encoding='utf-8-sig')` читает обратно. JSON пишется через `json.dump(..., ensure_ascii=False, indent=2)`, чтобы кириллица была читаемой, а структура — форматированной.
31. **Как работает повторный запуск без hh.ru?** При `FORCE_RECOLLECT=False` и наличии обоих CSV `need_collect=False`: CSV читаются с `dtype={'vacancy_id': str}`, обработанный проходит `finalize_dataframe`, JSON загружается, бенчмарк читается из `benchmark_results.csv`. Для принудительного пересбора ставят `FORCE_RECOLLECT=True` (или удаляют CSV). Если нет только бенчмарка, он пересчитывается на URL из `raw_df`.
32. **Почему `vacancy_id` читают как строку?** Это идентификатор, а не число для арифметики; строковый тип исключает потерю ведущих нулей, нежелательное преобразование в float и проблемы при сравнении/склейке с другими источниками.
33. **Зачем `finalize_dataframe`?** CSV не хранит nullable-типы pandas: после чтения `True`/`False` становятся строками/объектами, целые с пропусками — float. `finalize_dataframe` возвращает `Int64`, `boolean` (через `_to_nullable_bool`), `float` для `salary_avg`, `int` для `n_tokens` и строки для текстовых колонок, чтобы анализ и сравнения работали одинаково после сбора и после загрузки.
34. **Как считаются топ-навыки и почему `NLP`, а не `nlp`?** `key_skills` режутся по `;`, фильтруются регуляркой языковых уровней, ключ подсчёта — нижний регистр, а для отображения `prefer_case` выбирает вариант с большим числом заглавных букв. Доля считается от 82 вакансий с непустыми навыками, а не от всех 140.
35. **Что показывает `salary_coverage.png` и почему у тестировщика высокий охват?** Долю вакансий с распознанной зарплатой по каждому запросу; у `тестировщик` 14/23 (60.9%), у `python` 4/24 (16.7%), у `аналитик данных` и `machine learning` — по 1/23 (4.3%). Это свойство конкретной выборки, а не вывод по рынку.
36. **Почему на гистограмме обрезаны значения?** Чтобы выбросы (до 500 000 ₽) не сжимали основную массу: `clip(upper=quantile(0.99))`; медиана и среднее при этом считаются по полной выборке, о чём есть подпись на графике.
37. **Что проверяет ячейка 33?** Что сохранённый CSV читается стандартным `read_csv`, содержит все `REQUIRED_COLUMNS`, совпадает по числу строк, `vacancy_id` уникальны, а `description_clean`, `tokens`, `n_tokens` непустые; это защита от битого сохранения и расхождения кэша.
38. **Почему `area` у вакансий в основном «Москва», хотя поиск шёл с `area=1`?** `parse_vacancy_html` берёт `search_area` из выдачи (город, указанный в поисковой карточке) и только при его отсутствии — первую часть адреса. Поэтому в `area` попадает «Москва» или район из поисковой выдачи; фактический адрес лежит отдельно в `address`.

## 6. Подводные камни и ограничения

- **Нестабильность hh.ru и капча.** HTML-сбор зависит от доступности сайта, редиректов (`omsk.hh.ru`), лимитов и капчи. В финальном запуске капчи не было, но при повторном запуске возможны 429/капча/пустые карточки; параметры `DETAIL_CONCURRENCY`, `POLITE_DELAY`, `DETAIL_BATCH_SIZE`, `CAPTCHA_COOLDOWN` подобраны эмпирически. Код капчу не решает, а ждёт и повторяет.
- **Токен API.** Без `HH_API_TOKEN` официальное API недоступно (403). API-ветка не подключена к автоматическому `if need_collect` и не имеет ретраев, в отличие от HTML-загрузчика; собранный `errors` в `collect_via_official_api_async` не возвращается и не логируется. Токен нельзя коммитить в ноутбук — только переменная окружения.
- **Хрупкость HTML-парсинга.** Селекторы `data-qa` могут измениться при редизайне hh.ru; карточки без ссылки/заголовка/описания молча пропускаются (для карточек причина пишется в `failures`, для выдачи — просто пропуск). Ошибка внутри `parse_vacancy_html` не обёрнута в `try` в `fetch_in_session`: неожиданное исключение парсера может прервать сбор, в отличие от сетевой ошибки.
- **`unique_links` — не глобально уникальные ссылки.** Это сумма дедуплицированных внутри запросов ссылок; одна и та же вакансия может встречаться в разных запросах. Глобальная дедупликация идёт только при round-robin отборе. `cards_parsed` тоже считает карточки выдачи, а не уникальные вакансии.
- **Смещение выборки.** Только 6 запросов, по 2 страницы, `area=1`, лимит 140 вакансий, round-robin. Топ работодателей, зарплаты и навыки относятся к этому срезу, а не ко всему hh.ru; в частности, у `тестировщик` зарплата указана в 60.9% вакансий, что сильно влияет на общую медиану.
- **Мало зарплат.** Зарплата указана только у 25 из 140 (17.9%); все — RUB/мес, поэтому парсер валют (`USD`, `EUR`, `KZT`, `BYN`, `UAH`, `UZS`) и периодов (`year`, `hour`, `shift`, `day`) на реальных данных не проверен, кроме демо-примеров. Нет конвертации валют и пересчёта gross/net: 17 net и 8 gross смешаны в одной статистике `salary_avg`.
- **Эвристики `parse_salary`.** Берутся первые два числа; если в тексте есть лишние числа (премии, проценты, «1 000» в другом контексте), возможна ошибка. Не поддерживаются сокращения вроде «мес.», сложные форматы without explicit «за месяц»; порядок проверки валют и фраз фиксирован (например, «бел. руб.» специально обрабатывается до `руб`). Если период не указан, `rub_month_mask` считает его месяцем.
- **Особенности лемматизации.** `pymorphy3` берёт первый вариант разбора (`parse(token)[0]`), поэтому возможны ошибки на омонимии; `LEMMA_OVERRIDES` закрывает только случаи с «данные». Латиница и protected-токены не лемматизируются; технические токены с цифрами/дефисами (`c++17`, `node.js`, `ML-модель`) могут делиться на части. Стоп-листы статические и неполные; токены длиной 1 отбрасываются, кроме protected.
- **Число токенов и частоты.** `n_tokens` — число лемм с повторами (не уникальных); `tokens` — строка через пробел, поэтому для точной работы нужен `split()`. `salary_rub_avg` и `has_salary` — временные колонки анализа в памяти, в `hh_vacancies.csv` их нет (в CSV 22 колонки).
- **Повторяемость.** Данные hh.ru меняются, поэтому повторный сбор даст другие цифры; финальные результаты зафиксированы в CSV/JSON и в ноутбуке. Бенчмарк — одно измерение без прогрева на 10 URL, поэтому ускорения приблизительны и зависят от сети; `asyncio` может дать чуть больше теоретического `concurrency` из-за дисперсии.
- **Мелкие особенности кода.** `pause_sync` и импорт `httpx` не используются в основном конвейере; после последней попытки при оставшихся `pending` формально выполняется ещё один `cooldown`, а затем они попадают в `failures`; `attempts_used` — номер последнего начатого прохода, а не число попыток на каждую вакансию; `captcha_encounters` считает каждую встречу капчи, а не уникальные вакансии; `finalize_dataframe` не заполняет пустые `salary_period`/`currency` строками (они остаются `NaN`/`None`).

## 7. Краткая шпаргалка (10–15 тезисов)

1. Цель — собрать, очистить, лемматизировать и проанализировать вакансии hh.ru, сохранив воспроизводимые CSV/JSON.
2. API hh.ru (`https://api.hh.ru/vacancies`) требует OAuth-токен `HH_API_TOKEN` и `Authorization: Bearer`; без токена — 403, поэтому основной сбор сделан через HTML-фолбэк.
3. Сеть в HTML-сборе — `asyncio` + `aiohttp`; разбор HTML — `BeautifulSoup` в `ThreadPoolExecutor(6)` через `run_in_executor` / `pool.submit`.
4. `Semaphore`: поиск — 3, карточки — 2, бенчмарк — 5; пауза 0.6–1.0 с перед запросом; карточки — партии по 25 в новых сессиях с паузой 1.5–2.5 с.
5. Капча: обнаружение по `/captcha` или тексту «Подтвердите, что вы не робот»; не обход, а ожидание `30–40 с × attempt` и повтор в новой сессии (до 4 попыток).
6. `fetch_html_async`: до 3 попыток, backoff `1.0 × attempt`, фатальные коды 400/401/403/404/410 не повторяются.
7. Ссылки: `parse_search_html` по `data-qa`-селекторам; `vacancy_id` из `/vacancy/(\d+)`; дедупликация внутри запроса и round-robin между 6 запросами до 140 вакансий.
8. Карточка: `parse_vacancy_html` берёт `vacancy-title`, `vacancy-company-name`, `vacancy-salary`, `vacancy-experience`, `vacancy-description`, адрес и `skills-element`; зарплата может отсутствовать.
9. Зарплата: `parse_salary` → `salary_from`, `salary_to`, `currency`, `salary_gross` (`True` gross / `False` net), `salary_period`; одно число без «от/до» — фиксированная; `salary_avg` — среднее границ (или одна граница).
10. Текст: `html_to_text` → `normalize_text` (lower, `ё→е`) → `TOKEN_RE` (сохраняет `c++`, `c#`, `.net`, `1с`) → `is_valid_token` → стоп-слова до и после → `lemmatize_token` (`pymorphy3`, `@lru_cache(200_000)`, `LEMMA_OVERRIDES`).
11. `LEMMA_OVERRIDES` исправляет омонимию: «данные» → `данные`, «данной» → `данный` (стоп-слово); protected-токены и латиница не лемматизируются.
12. Бенчмарк на 10 URL: последовательно 10.86 с, 4 потока — 2.99 с (×3.63), asyncio (5) — 1.97 с (×5.53); причина — I/O-bound задача и перекрытие сетевого ожидания.
13. Результат: 140 уникальных вакансий (6 запросов, 100 работодателей), 25/140 (17.9%) с зарплатой (все RUB/мес; 17 net, 8 gross), медиана 130 000 ₽, Q1–Q3 100–200 тыс. ₽, среднее 178 093 ₽.
14. Топ: навыки — Python 43, SQL 25, NLP/LLM по 12; леммы — работа 762, опыт 682, данные 376; работодатели — Сбер. IT 12, Ozon Банк 7, Сбер. Data Science 5.
15. Сохранение: `hh_vacancies_raw.csv` (140×18), `hh_vacancies.csv` (140×22), `collection_meta.json`, `benchmark_results.csv`, 5 PNG в `figures/`; при повторном запуске с `FORCE_RECOLLECT=False` и наличии CSV сеть не используется, для пересбора — `FORCE_RECOLLECT=True`.
