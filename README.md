# FinalML: запуск и хранение результатов

Пайплайн: прогноз заказов готовой моделью → потребность в курьерах → почасовой спрос и смены. Между этапами передаются DataFrame. CSV продолжают сохраняться для отладки.

## Локальные настройки

Скопируйте `.env.example` в `.env`, задайте пароль и соответствующий `RESULTS_DB_URL`. Уже существующий `.env` перезаписывать не нужно. Настройки читает окружение процесса; CLI Python **не загружает `.env` автоматически**.

```bash
set -a
. ./.env
set +a
```

- `SOURCE_DB_URL` — исходная PostgreSQL с заказами и расписанием; `DB_URL` поддерживается как старое имя. Общий пайплайн открывает транзакции источника в режиме read-only.
- `RESULTS_DB_URL` — отдельная PostgreSQL результатов. Подключение к той же БД, что и источник, отклоняется настройками.
- Если `RESULTS_DB_URL` не задан, сохраняется прежний режим: расчёт и CSV без записи в БД. CLI явно сообщает об этом.
- `FORECAST_HISTORY_DAYS` задаёт окно истории заказов до начала прогноза, по умолчанию 60 дней. Отдельный фильтр активности проверяет наличие заказов за последние 30 дней.
- В `.env.example` также указаны входные файлы, выходной каталог, таймауты и размер пакета записи. Относительные пути настроек отсчитываются от корня проекта.
- Для новой БД в Compose пароль задаётся через `.env`. При изменении пароля уже инициализированной PostgreSQL одного редактирования `.env` недостаточно: существующий пользователь БД сохраняет прежний пароль.

## PostgreSQL результатов

```bash
docker compose up -d --wait results-db
.venv/bin/python main.py --init-results-db
```

Локальный порт по умолчанию — **1339**. Исходная `coffee` остаётся на **1338**. Данные результатов находятся в постоянном томе `finalml_results-postgres-data`.

Инициализация схемы явная и повторяемая; обычный расчёт не выполняет DDL. Схема имеет версию `1`; дальнейшие изменения требуют отдельной миграции версии. `docker compose down` оставляет данные в томе; удаление тома удалит результаты.

## Расчёт

```bash
# Следующая календарная неделя, пн–вс, Europe/Moscow:
.venv/bin/python main.py

# Явный период; finish не включается:
.venv/bin/python main.py --start 2026-11-09 --finish 2026-11-16
```

CLI выводит UUID запуска и каталог CSV. По умолчанию используется отдельная папка `pipeline_runs/<period>/run_<timestamp>/`; доступны `--output-dir` и `--model-artifact`.

Из Python:

```python
from main import run_pipeline
from pipeline_service.settings import Settings

result = run_pipeline("2026-11-09", "2026-11-16", settings=Settings.from_env())
print(result.run_id)
print(result.reports["business_shift_plan"])
```

`Settings` — неизменяемый объект. Подключение к источнику общее для одного запуска и закрывается по завершении. Пути модели, группировки партнёров, оплаты и длительности передаются этапам явно. Формулы и существующие настройки алгоритма сохраняются; временное переключение глобального флага при сборке baseline заменено параметром функции.

## HTTP API

### Docker Compose

Задайте в `.env` переменные `API_SOURCE_DB_URL` и `API_RESULTS_DB_URL`. Для локальной `coffee`, опубликованной на порту `1338`, в первой строке подключения замените `localhost` на `host.docker.internal`. Для PostgreSQL результатов из Compose во второй строке используйте `results-db:5432`. Базы, пользователи и пароли в URL остаются теми же. Пример есть в `.env.example`.

```bash
mkdir -p pipeline_runs
docker compose up -d --build --wait
```

При первом запуске с новым томом PostgreSQL создайте схему результатов перед запросом.

```bash
docker compose run --rm api python main.py --init-results-db
```

API публикуется на `127.0.0.1:8000`. В `API_PORT` можно указать другой порт на хосте. CSV сохраняются в `pipeline_runs/` на хосте. Если владельцу каталога нужны UID или GID, отличные от `1000`, задайте `API_UID` и `API_GID` в `.env`. Образ включает модель и справочники по путям из `.env.example`. Для обновления этих файлов пересоберите образ.

### Запуск напрямую

Загрузите `.env` в окружение и запустите сервер из корня проекта.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn pipeline_service.api:app --host 127.0.0.1 --port 8000
```

### Запрос

```bash
curl --compressed --fail-with-body --max-time 120 http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"start":"2026-11-16","finish":"2026-11-23"}'
```

`POST /generate` принимает даты в формате `YYYY-MM-DD`. `finish` — первый день вне периода. Запрос ждёт завершения расчёта. Сохранение CSV и запись в PostgreSQL при заданном `RESULTS_DB_URL` работают как при запуске через CLI. Успешный ответ — JSON-массив, который можно декодировать в Go как `[]SlotDemand`.

- Один элемент соответствует ресторану, группе транспорта и интервалу смены. Одинаковые интервалы объединяются.
- `id` равен `0`. `movement_type` принимает `car` для `auto` и `foot_bicycle_motorbike` для `bike`.
- Все три поля времени — Unix timestamp в миллисекундах. `day_start_time` соответствует полуночи в `Europe/Moscow`. Конец смены в `24:00` соответствует полуночи следующего дня.
- `courier_demand` — число курьеров на интервал. `order_demand` — прогноз заказов, распределённых на эти смены, округлённый до целого после объединения.

Для локальной проверки через Unix-сокет укажите `--uds /tmp/finalml.sock` вместо `--host` и `--port`. В команде `curl` добавьте `--unix-socket /tmp/finalml.sock` и используйте `http://localhost/generate`.

## Что сохраняется

- `pipeline_runs`: период, статус `running/completed/failed`, текущий этап, UTC-время, длительность, параметры и сводка. Сохраняются SHA-256 модели и входных справочников, а также снимок действующих параметров алгоритма. Строки подключения и пароли в параметры не записываются.
- `pipeline_stages`: `orders`, `couriers`, `shifts`, их состояние и время выполнения; при пустом прогнозе последующие этапы получают `skipped`.
- `pipeline_frames`: имена DataFrame, этап, число строк, порядок колонок и исходные pandas-типы.
- `pipeline_frame_rows`: строки каждого DataFrame в JSONB, номер строки и поля для поиска по ресторану, московской дате, часу и транспорту.
- `pipeline_schema_versions`: установленная версия схемы.

Имена таблиц результатов внутри запуска имеют пространство этапа: `orders/orders_forecast`, `couriers/courier_forecast`, `shifts/hourly_demand_after_adjustments`, `shifts/business_shift_plan`. Все курьерские debug-таблицы и бизнес-отчёты сохраняются из памяти, без перечитывания CSV.

Данные одного этапа записываются пакетами в **одной транзакции** вместе с отметкой завершения. Если запись не удалась, откатывается весь этап; ранее завершённые этапы сохраняются. Запуск становится `completed` только после завершения/пропуска всех трёх этапов. При исключении сохраняется `failed` и краткая ошибка без паролей, затем исходное исключение передаётся вызывающему коду. Если сама БД недоступна, сохранить статус ошибки невозможно: это отражается в логе.

Для JSON NaN, NaT и бесконечности превращаются в `null`, timestamp — в ISO UTC. Поисковая `business_date` остаётся московской датой. `get_frame()` возвращает DataFrame с сохранённым порядком колонок; временные значения в payload остаются ISO-строками. Описание исходных типов хранится отдельно.

```python
from pipeline_service.settings import Settings
from pipeline_service.storage import ResultStore

engine = Settings.from_env().engine(results=True)
try:
    store = ResultStore(engine)
    run = store.get_run("<run_id>")
    shifts = store.get_frame("<run_id>", "shifts/business_shift_plan")
finally:
    engine.dispose()
```

Если имя отчёта уникально, можно передать его без префикса; при одинаковых именах на разных этапах нужен префикс или `stage=`.

Расчёт выполняется в рамках HTTP-запроса. После аварийного завершения процесса запись может остаться `running`.

## Проверки

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -q
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s week_model/tests -q
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s courier_model/tests -q
```

Тесты слоя хранения используют изолированную SQLite для проверки транзакций и состояний; реальная PostgreSQL проверяется интеграционным прогоном. Модель и входные CSV в git не входят; перед запуском они должны быть доступны по путям настроек.
