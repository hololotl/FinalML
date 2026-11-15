# FinalML — полный контекст проекта (handoff для другой модели)

Документ описывает задачу, архитектуру, принятые решения, пайплайн, файлы, БД, бизнес-фидбек и что **не** делать. Актуально на **2026-11-05** (ветка/рабочая копия пользователя niyaz).

---

## 1. Задача бизнеса

**Цель:** по прогнозу заказов на неделю строить **план курьерских слотов/смен** по ресторанам (KFM и non-KFM): сколько **auto** и **bike** в каждый час, затем **business shift plan** для операционки.

**Ключевые ограничения:**

- Данные из PostgreSQL (локально `coffee`, прод — дампы).
- Группировка партнёров: часть `location_id` «вливается» в KFM-donor (`partner_donor_map.csv`).
- План должен учитывать **work_hours**, историю смен, transport тип локации, не рисовать auto на bike-only ресторанах.
- Бизнес смотрит **`business_shift_plan_simple.csv`** (русские заголовки) и полный `business_shift_plan.csv`.

**Метрики успеха (внутренние):**

- Сравнение плана с фактом из `courier_schedule` (почасово): скрипт `hourly_coverage_compare.py`.
- На holdout-неделе 28.09–04.10 ранее: productivity + static corridor улучшали plan vs fact; dynamic corridor / bias / weekday features отклоняли.

---

## 2. Архитектура пайплайна (production)

Только **`week_model/`** + **`courier_model/`**. Папки `z_rossia_sila*`, `week_model_poka norm/`, `my_model/` — **архив экспериментов**, в пайплайне **не используются**.

```
PostgreSQL (coffee)
       │
       ▼
week_model/main.py          → обучение CatBoost, artifact.pkl, predictions_full.csv, метрики
week_model/forecast.py      → прогноз заказов на будущую неделю → future_predictions_*.csv
       │
       ▼
courier_model/main.py       → segment-слоты auto/bike, courier_forecast.csv (+ backtest vs schedule)
       │
       ▼
courier_model/business_reports.py
       → hourly demand → productivity → corridor → gates → business_shift_plan + CSV отчёты
       │
       ▼ (опционально, ручной запуск)
courier_model/hourly_coverage_compare.py
       → plan vs fact по часам из БД
```

### 2.1. Типичный запуск недели (пример 9–15.11.2026)

```bash
cd /home/niyaz/PycharmProjects/FinalML
source .venv/bin/activate

# 1) Прогноз заказов (finish exclusive)
FORECAST_START='2026-11-09 00:00:00+03:00' \
FORECAST_FINISH='2026-11-16 00:00:00+03:00' \
WEEK_FORECAST_OUTPUT_PATH='week_model/res/future_predictions_2026_11_09_2026_11_15.csv' \
python week_model/forecast.py

# 2) Courier segment forecast
ORDERS_PREDICTIONS_PATH='week_model/res/future_predictions_2026_11_09_2026_11_15.csv' \
COURIER_OUTPUT_DIR='courier_model/res/future_2026_11_09_2026_11_15' \
python courier_model/main.py

# 3) Business reports (для будущей недели без факта)
COURIER_FORECAST_PATH='courier_model/res/future_2026_11_09_2026_11_15/courier_forecast.csv' \
BUSINESS_REPORT_OUTPUT_DIR='courier_model/res/business_reports_2026_11_09_2026_11_15' \
CALIBRATION_USE_ACTUAL_HOLDOUT=0 \
python courier_model/business_reports.py

# 4) Сравнение с фактом (только если неделя уже прошла)
HOURLY_COMPARE_SHIFT_PLAN_PATH='.../business_shift_plan.csv' \
HOURLY_COMPARE_OUTPUT_DIR='courier_model/res/hourly_coverage_compare_...' \
python courier_model/hourly_coverage_compare.py
```

**Переменные окружения по умолчанию:**

- `DB_URL=postgresql://courier:1337@localhost:1338/coffee`
- `ORDERS_TIMESTAMP_COLUMN=delivering_at`
- Courier predictions default: `week_model/res/predictions_full.csv` (если не задан `ORDERS_PREDICTIONS_PATH`)

---

## 3. База данных

### 3.1. Локальная

- Docker PostgreSQL **17**, порт **1338**, БД **`coffee`**, user **`courier`**, password **`1337`** (у пользователя).
- Контейнер часто называется `test-postgres-data`.

### 3.2. Полный дамп с прода (рекомендуется для актуальных transport/work_hours)

Таблицы: `orders`, `couriers`, `courier_schedule`, `courier_shifts`, `courier_schedule_locations`, `work_hours`, `locations`.

```bash
# На проде (пример)
pg_dump ... -Fc -t orders -t couriers ... > ~/coffee_tables_DD_MM_YYYY.dump

# Локально: DROP/CREATE coffee, создать ext_status_enum если нет в дампе, затем
pg_restore -h 127.0.0.1 -p 1338 -U courier -d coffee --no-owner --no-acl --clean --if-exists ~/dump.dump
```

**Не использовать `missing.py` для полной замены данных** — он только **добавляет новые id** (`ON CONFLICT DO NOTHING`), **не обновляет** существующие строки (устаревший `locations.transport` — типичная проблема).

### 3.3. `missing.py` (инкремент)

- Staging: `coffee_import` → target: `coffee`.
- Инкремент по `max(id)` для orders и др.
- Для jsonb в orders нужен `psycopg2.extras.Json` adapter.
- **По договорённости с пользователем: не менять `missing.py` без явной просьбы.**

---

## 4. Модуль `week_model/` — прогноз заказов

### 4.1. `week_model/main.py`

- Загрузка orders из БД, hourly grid, `is_open`, time segments (high/mega/low/medium + time_segment).
- **Partner grouping** через `courier_model.partner_grouping` (те же planning location_id).
- CatBoost регрессия, лог-трансформ, zero rule, калибровка сегментов.
- Выход: `week_model/res/predictions_full.csv`, метрики, `week_model_artifact.pkl`.
- **Transport / тип курьера в модель заказов не входит** — переобучение из-за fix transport **не обязательно**.

### 4.2. `week_model/forecast.py`

- Читает **artifact.pkl**, строит фичи **только до `FORECAST_START`** (симуляция «планируем перед неделей»).
- Пишет CSV: `location_id`, `segment_datetime`, `segment`, `time_segment`, `prediction`, ...
- Env: `FORECAST_START`, `FORECAST_FINISH` (finish **exclusive**), `WEEK_FORECAST_OUTPUT_PATH`.

---

## 5. Модуль `courier_model/main.py` — segment-слоты

### 5.1. Вход

- CSV предсказаний (`ORDERS_PREDICTIONS_PATH`) — обычно одна будущая неделя или `predictions_full.csv`.
- История orders + schedule за `HISTORY_LOOKBACK_DAYS` (14) **до** min(`segment_datetime`) в pred файле.

### 5.2. Логика слотов (упрощённо)

- Доля auto/bike по истории заказов (location / segment / global).
- Productivity: orders per slot из `courier_equivalent` + orders.
- Cycle time tables из `res/delivery_duration/` (p80).
- `SAFETY_BUFFER`, joint daily rounding, `SUPPRESS_SLOTS_WITHOUT_RECENT_SCHEDULE`.
- **`load_location_transport` + `enforce_transport_on_forecast`**: обнуляет/перераспределяет auto/bike по `locations.transport`.

### 5.3. Transport enum (prod → planning)

| DB `transport` | Enum (смысл)        | Planning vehicles |
|----------------|---------------------|-------------------|
| 0              | AutoBike            | auto + bike       |
| 1              | Auto                | auto only         |
| 2              | Bike                | bike only         |
| 3              | Moto                | **bike only**     |
| 4              | AutoMoto            | auto only         |
| 5              | BikeMoto            | bike only         |
| 6              | AutoBikeMoto        | auto + bike       |

Функции: `transport_allowed_vehicles()`, `transport_uses_vehicle_mix()`, `resolve_location_transport()` для групп.

**Тесты:** `courier_model/tests/test_transport.py`.

### 5.4. Выход в `COURIER_OUTPUT_DIR`

| Файл | Назначение |
|------|------------|
| `courier_forecast.csv` | Segment-level: predicted orders, auto/bike slots |
| `courier_forecast_summary.csv` | Агрегаты |
| `actual_slots_by_window.csv` | Факт слотов из schedule (для backtest) |
| `courier_slot_backtest.csv`, `courier_slot_metrics.csv` | Plan vs fact на segment grid |
| `partner_grouping_order_audit.csv` | Куда ушли заказы absorb-партнёров |
| productivity / cycle_time / vehicle_share CSV | Диагностика |

---

## 6. `courier_model/business_reports.py` — бизнес-план

Главный orchestrator (~3200 строк).

### 6.1. Порядок обработки (важно)

1. Load `courier_forecast.csv`, locations, `work_hours`, partner grouping.
2. `enforce_transport_on_forecast`.
3. Expand to **hourly** demand (`expand_to_hourly_demand`).
4. Payment rates, delivery p70, cycle time → explanation columns.
5. **`apply_recent_productivity_slots`** (`recent_productivity.py`) — orders/hour → slots по недавней productivity.
6. **`apply_recent_staffing_corridor`** (`staffing_corridor.py`) — clamp slots к коридору исторического staffing.
7. **`apply_recent_hour_staffing_gate`** — если за 7 дней не было курьера в (loc, hour) → slots=0.
8. **`apply_feedback_closing_hour_clamp`** — костыль закрытия для 3 loc (см. ниже).
9. `build_business_shift_plan` — слои смен, шаблоны, earnings.
10. Optional calibration gate (`CALIBRATION_USE_ACTUAL_HOLDOUT`); для **будущих** недель ставить **0**.
11. `build_reports` → много CSV + kfm/non_kfm подпапки.

### 6.2. Work hours и окна

- `load_work_hours()` из БД.
- `_window_to_intervals`: `finish_hour=0` → до **24:00** (частая причина «лишних» вечерних часов в UI).
- **`EXTEND_WINDOW_BY_COURIER_PRESENCE=1`**: расширяет declared window, если в ≥25% дней за 28d в час были курьеры (может давать 7:00 или поздний вечер).
- Колонка **`open_intervals`** в shift plan может быть **шире**, чем фактические слоты после gate/clamp.

### 6.3. Активная связка «лучший вариант» (на момент handoff)

- **Recent productivity** (28d) + **static staffing corridor** (quantile 0.25–0.6).
- **Отклонено / хуже на тестах:** dynamic corridor, soft corridor, weekday features в order model, bias correction holdout tricks.

Env defaults (business_reports / staffing_corridor):

- `STAFFING_CORRIDOR=1`, `CORRIDOR_LOOKBACK_DAYS=28`
- `RECENT_PRODUCTIVITY_SLOTS=1`, `PRODUCTIVITY_LOOKBACK_DAYS=28`
- `RECENT_HOUR_STAFFING_GATE=1`, `RECENT_HOUR_STAFFING_LOOKBACK_DAYS=7`
- `FEEDBACK_CLOSING_HOUR_CLAMP=1`
- `EXTEND_WINDOW_BY_COURIER_PRESENCE=1` (источник расхождений с «реальным» закрытием)

---

## 7. `courier_model/staffing_corridor.py`

- `load_recent_staffing_counts` — couriers per (planning loc, date, hour, vehicle) из schedule.
- `build_staffing_corridor` — corridor_lo/hi по day_type + hour + vehicle.
- `apply_staffing_corridor` — clamp `slots_needed`, audit raised/lowered.

### 7.1. Hour staffing gate (2026-11)

- `build_recent_active_hours` — пары (location_id, hour) где был ≥1 staffed hour за lookback.
- `apply_recent_hour_staffing_gate` — иначе slots=0 (все vehicle в этом hour).
- Локации **без истории** в lookback **не режутся** (новые точки).

### 7.2. Feedback closing clamp — **TODO(REMOVE)**

Временный ops feedback (неверные `work_hours` в БД):

```python
FEEDBACK_LOCATION_FIRST_ZERO_HOUR = {
    "115": 22,  # Опен Символ — closes 22:00
    "126": 22,  # Опен Покровка
    "39": 21,   # Гребной
}
```

`hour` = start часа слота; с этого часа inclusive `slots_needed=0`.

---

## 8. `courier_model/recent_productivity.py`

- Загрузка orders + schedule за lookback, productivity = orders / courier-hours.
- Shrinkage к segment average, min courier-hours для доверия ячейке.
- `apply_recent_productivity` перезаписывает `slots_needed`, суффикс в `slot_demand_source`: `+recent_productivity`.

---

## 9. `courier_model/partner_grouping.py`

- **`partner_donor_map.csv`**: `partner_location_id`, `kfm_donor_id`, `mode` ∈ {`absorb`, `skip`}.
- Absorb: заказы партнёра идут в planning location donor **до** slot calc.
- **`load_partner_grouping()`** → `PartnerGrouping` dataclass.
- Forecast **не должен** содержать `grp_*` legacy ids или «сырые» absorb partners — иначе `ValueError`.

---

## 10. `courier_model/hourly_coverage_compare.py`

Standalone: **не** меняет main/business_reports.

- Вход: `business_shift_plan.csv` (`HOURLY_COMPARE_SHIFT_PLAN_PATH`).
- План: разворот смен в (loc, date, hour) × `slots_to_create`.
- Факт: `courier_schedule` через `load_schedule_history` + `build_actual_hourly`.
- Выход: `location_summary.csv`, `mismatches.csv`, `readable_report.md`, `by_period/`.

**Это главный инструмент «plan vs fact по слотам из БД».**

---

## 11. Прочие скрипты courier_model

| Файл | Назначение |
|------|------------|
| `delivery_duration_report.py` | Построение таблиц delivery duration → `res/delivery_duration/` |
| `orders_payment_report.py` | Ставки оплаты для shift earnings; `orders_payment_report.csv` |
| `hourly_coverage_compare.py` | См. §10 |

---

## 12. Бизнес-фидбек (пункты 3 и 4) — статус на отчёте **9–15.11.2026**

Папка: `courier_model/res/business_reports_2026_11_09_2026_11_15/`.

### П.4 — bike-only рестораны

- **Тверская (26), Якиманка (10):** auto slots=0, auto shifts=0 — **исправлено** (transport mapping).

### П.3 — часы работы (как в тикете)

| Кейс | Статус в slots/shifts |
|------|------------------------|
| Опен Покровка (126), bike не с 7, с 8 | **Исправлено** |
| Аврора (4), bike не в 7 (в т.ч. пн) | **Исправлено** |
| Черёмушки (30), bike не в 7 в пн | **Исправлено** |
| Символ/Опен Покровка до 22, Гребной до 21 — не до 23 | **Исправлено** для 115/126/39 в `slots_needed` |

**Не входило в тикет, но остаётся:** auto 7:00 на Символе; вечер bike на Авроре / auto поздно на Черёмушках; широкие `open_intervals` в CSV.

**Рекомендация бизнесу:** отправлять **`business_shift_plan_simple.csv`** из dated-папки; не перезаписывать `courier_model/res/business_reports/` без согласия.

---

## 13. Holdout 26.10–01.11 (regen текущим кодом)

- Regen: `business_reports_2026_10_26_2026_11_01_regen/`, compare: `hourly_coverage_compare_2026_10_26_regen/`.
- Vs факт: MAE чуть лучше, но **сумма plan > fact ~+8%** (больше over); старый план той же недели был ближе по объёму (+0.9%).
- Причины: другой forecast CSV, corridor/gate, больше смен в builder, новые loc в плане; gate **снижает** hourly slots, но **не гарантирует** снижение shift hours.

---

## 14. Сгенерированные отчёты (примеры путей)

| Неделя | Business reports | Courier run |
|--------|------------------|-------------|
| 02–08.11 | `business_reports_2026_11_02_2026_11_08/` | `future_2026_11_02_2026_11_08/` |
| 09–15.11 | `business_reports_2026_11_09_2026_11_15/` | `future_2026_11_09_2026_11_15/` |
| 26.10–01.11 regen | `business_reports_2026_10_26_2026_11_01_regen/` | `future_2026_10_26_2026_11_01_regen/` |

### Ключевые файлы внутри business_reports_*

| Файл | Содержание |
|------|------------|
| `business_shift_plan.csv` | Полный план смен (техн.) |
| `business_shift_plan_simple.csv` | **Для бизнеса** (RU) |
| `hourly_demand_after_adjustments.csv` | slots после productivity/corridor/gate/clamp |
| `hourly_courier_need_explanation.csv` | Почему N курьеров в час |
| `staffing_corridor_audit.csv` | raised/lowered по corridor |
| `recent_hour_staffing_gate_audit.csv` | Что обнулил gate |
| `feedback_closing_hour_clamp_audit.csv` | Обрезка 115/126/39 (может быть пустым если до clamp уже 0) |
| `work_window_report.csv` / `work_window_extension_audit.csv` | Окна работы + extension |
| `control_week_validation.csv` | required vs planned hours, shortfall |
| `weekly_business_summary.csv`, `daily_*`, `kfm/`, `non_kfm/` | Сводки |

**Git:** `.gitignore` исключает `courier_model/res/business_reports*`, `future_*`, `hourly_coverage_compare*`, `week_model/res/*.csv|pkl`. С диска файлы **не удаляются**.

---

## 15. Тесты

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s courier_model/tests -q
```

| Файл | Что проверяет |
|------|----------------|
| `test_transport.py` | Transport enum → allowed vehicles |
| `test_staffing_corridor.py` | corridor, hour gate, feedback clamp |
| `test_recent_productivity.py` | productivity table/apply |
| `test_business_reports.py` | shift split, validation, intervals |
| `test_partner_grouping.py` | absorb/skip map |
| `test_delivery_capacity.py` | capacity / cycle edge cases |

---

## 16. Корень репозитория — прочие пути

| Путь | Описание |
|------|----------|
| `diplom/` | Тексты диплoma/thesis (перенесены из корня), не runtime |
| `main.py` | Общий запуск `run_pipeline()`: заказы → курьеры → бизнес-смены, передача DataFrame в памяти |
| `my_model/main.py` | Старый эксперiment orders/courier, не production |
| `z_rossia_sila/`, `z_rossia_sila2/`, `z_rossia_sila3/` | Снимки week_model-подобных экспериментов + вложенные res |
| `week_model_poka norm/` | Черновик «week_model пока» (июнь 2024), не использовать |
| `.gitignore` | Python, IDE, dumps, catboost_info, generated res (см. §14) |
| `courier_model/partner_donor_map.csv` | **Конфиг**, держать в git |
| `courier_model/orders_payment_report.csv` | Вход для earnings (может быть локальным) |

---

## 17. Решения и анти-пatterns (не повторять без причины)

1. **Не** использовать `missing.py` для полного refresh transport/work_hours.
2. **Не** перезаписывать `courier_model/res/business_reports/` без OK пользователя (использовать `business_reports_YYYY_MM_DD_...`).
3. **Dynamic corridor** (`CORRIDOR_DYNAMIC=1`) — пробовали, хуже на тестах; default **0**.
4. **CALIBRATION_USE_ACTUAL_HOLDOUT=0** для реальных forward weeks.
5. Костыли **FEEDBACK_*** и **hour gate** — временные; целевое решение: правка **`work_hours`** в prod + clip к declared window, ослабить/настроить **EXTEND_WINDOW**.
6. Переобучение **week_model** только если нужны свежие orders/features — **не** из-за transport fix.

---

## 18. Location IDs (часто в переписке)

| id | Имя |
|----|-----|
| 115 | Опен Символ |
| 126 | Опен Покровка |
| 39 | Гребной |
| 4 | Аврора (kfm) |
| 30 | Черёмушки |
| 26 | Тверская |
| 10 | Якиманка |

---

## 19. Что может попросить пользователь дальше

- Новая неделя: тот же bash-пайплайн §2.1 с новыми датами.
- Fair A/B gate on/off на одной неделе.
- Добить `work_hours` / clip `open_intervals` для Символ auto@7, Аврора/Черёмушки вечер.
- `slot_floors.csv` или ручные caps для отдельных loc (обсуждалось, не обязательно в коде).
- Commit только по явной просьбе.

---

## 20. Краткий glossary

- **Planning location** — id после partner absorb (donor KFM).
- **Slot** — один курьер один час (в compare) или slot-equivalent на segment window (в main backtest).
- **Long shift slots** — метрика в weekly summary (business layer slots).
- **Corridor** — исторический min/max staffing для clamp модели.
- **Gate** — «never staffed in last 7d → 0 slots».

## 21. Changelog — 2026-11-05: seasonal mean и активность ресторанов

- В `week_model/main.py` добавлен один признак `seasonal_mean_2_5_weeks`: среднее заказов той же planning location и time_segment за 14, 21, 28 и 35 календарных дней до целевой даты. Используется и при обучении, и при будущем прогнозе; доступные нулевые наблюдения учитываются, закрытые/неизвестные периоды пропускаются. При отсутствии всей истории — 0. Старые артефакты не используют новый признак до переобучения.
- `week_model/forecast.py` прогнозирует только planning locations с хотя бы одним заказом в интервале `[FORECAST_START - 30 дней, FORECAST_START)`. Активность партнёра считается активностью донора. Данные начиная с `FORECAST_START` не участвуют в проверке. Классификация сегментов и статистики вычисляются на прежней совокупности ресторанов, затем неактивные исключаются из прогноза. При отсутствии подходящих строк сохраняется пустой CSV с обычными заголовками.
- Исходные артефакт, метрики и CSV скопированы в `week_model/res/baseline_before_seasonal_mean_2026_11_05/`. Новый эксперимент сохраняется отдельно в `week_model/res/seasonal_mean_2026_11_05/` с прежней победившей конфигурацией `exp06_tweedie15_no_location_and_seg`; остальные настройки обучения не меняются.
- Тесты нового признака, календарного выравнивания, границ окна активности и учёта партнёров: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s week_model/tests -q`.
- Фильтр активности применяется к будущему прогнозу. Метрики `week_model/main.py` по историческому test не следует считать оценкой эффекта фильтра: для этого нужен отдельный недельный прогноз с датой отсечения истории.
- Переобученная модель с новым признаком установлена в стандартный `week_model/res/week_model_artifact.pkl`; метрики обучения в стандартной папке также обновлены. На идентичных 43 781 test-строках: WAPE **32.8944% → 29.1284%**, MAE **2.63669 → 2.33482**, RMSE **3.84093 → 3.40358**, signed volume bias **+5.3638% → +3.7451%**. Сравнение: `seasonal_mean_2026_11_05/before_after_test_metrics.csv`.
- Контрольный forward-пересчёт 26.10–01.11 на одинаковой сетке оценки (исключённым точкам присвоен прогноз 0): WAPE baseline **37.1366%**, только фильтр **33.0864%**, только новый признак **31.6758%**, оба изменения **28.9109%**; bias baseline **+16.3930%**, оба изменения **+11.6788%**. Это ретроспективная диагностика, а не новая нетронутая holdout-неделя. Файлы: `forward_comparison_2026_10_26.csv`, `experiment_manifest.json` в папке эксперимента.
- Проверочные прогнозы с новой моделью и фильтром сохранены отдельно: `seasonal_mean_2026_11_05/future_predictions_2026-10-26.csv` и `future_predictions_2026-11-09.csv`. Старые dated-прогнозы и курьерские отчёты не пересчитаны.

## 22. Общий запуск пайплайна — 2026-11-05

Из корня проекта:

```bash
# Следующая календарная неделя, пн–вс, Europe/Moscow:
.venv/bin/python main.py

# Явный период, finish exclusive:
.venv/bin/python main.py --start 2026-11-09 --finish 2026-11-16
```

- `main.run_pipeline(forecast_start=None, forecast_finish=None, output_dir=None, model_artifact_path=None, use_actual_holdout=False)` возвращает `PipelineResult`: `.orders` (DataFrame), `.couriers` (CourierRunResult), `.reports` (dict отчётов), `.output_dir`. Параметры после дат — keyword-only.
- Даты без timezone считаются московскими. Без дат берётся следующий понедельник и семь суток до finish exclusive; `FORECAST_START`/`FORECAST_FINISH` могут задать период через env. CLI также принимает `--output-dir` и `--model-artifact`.
- По умолчанию каждый запуск пишет в отдельную папку `pipeline_runs/<start>_<finish>/run_<timestamp>/`: `orders.csv`, `courier/*.csv`, `business/*.csv` и `business/kfm|non_kfm/`. Существующие dated-отчёты не перезаписываются.
- Этапы: `week_model.forecast.run_forecast()` → `courier_model.main.run_courier_forecast()` → `courier_model.business_reports.run_business_reports()`. Между этапами передаются DataFrame, включая аудит партнёров и actual slots. Промежуточные CSV не перечитываются; CSV справочников оплаты/длительности и модель читаются как раньше.
- Каждый этап по-прежнему сохраняет свои отладочные CSV. Отдельные прежние команды скриптов сохранены: их `main()` вызывают новые функции с настройками из env.
- Новый общий запуск по умолчанию отключает выбор плана по факту holdout, как требуется для будущих недель. Для исследовательского backtest можно явно передать `use_actual_holdout=True` в Python; actual slots тогда также передаются в памяти.
- При пустом прогнозе заказов общий запуск сохраняет пустой `orders.csv` и пропускает два оставшихся этапа, возвращая `.couriers=None`, `.reports={}`.
- В общем запуске путь к таблице cycle time не зависит от выходной папки: общий вход `courier_model/res/delivery_duration/delivery_duration_by_planning_time_segment.csv` либо `DELIVERY_DURATION_PATH` из env.
- Новые проверки общего запуска: `.venv/bin/python -m unittest discover -s tests -q`.
- Полный контрольный запуск 09–15.11 прошёл с запретом чтения промежуточных CSV. Заказы, courier forecast, hourly demand, validation совпали с прежним трёхкомандным запуском с точностью float; фактические интервалы и количество смен совпали точно (1 242 слота). В 10 строках различаются названия равнозначных шаблонов из-за float-ties после устранения CSV-roundtrip; после агрегации по реальным интервалам совпадают также суммарные назначения заказов и заработок. Проверка: `/tmp/finalml_in_memory_pipeline_hr_mf4co/verification.json`.

## 23. Подготовка сервиса: настройки и PostgreSQL результатов — 2026-11-05

- `pipeline_service/settings.py`: неизменяемый `Settings`, читаемый при запуске. `SOURCE_DB_URL` (fallback `DB_URL`) отделён от `RESULTS_DB_URL`. Совпадение источника и БД результатов отклоняется. Пути входов, лимиты и таймауты задаются явно. Все слои общего запуска используют один source engine с `postgresql_readonly=True`; engine закрывается после расчёта.
- `pipeline_service/storage.py`: schema v1, явная установка `.venv/bin/python main.py --init-results-db`. `pipeline_runs`, `pipeline_stages`, `pipeline_frames`, `pipeline_frame_rows`, `pipeline_schema_versions`. Строки DataFrame сохраняются пакетами JSONB, метаданные включают порядок колонок и pandas-типы. Имена результатов содержат этап, например `couriers/courier_forecast`, `shifts/business_shift_plan`.
- Каждый запуск получает UUID (`PipelineResult.run_id`). Метаданные включают период, UTC-время, действующие параметры алгоритма, SHA-256 модели и входных файлов; строки подключений и пароли не сохраняются. После этапов записываются все курьерские debug-таблицы и бизнес-отчёты из памяти. Статус этапа и его результаты коммитятся вместе; предыдущие этапы переживают ошибку следующего. `completed` возможен только после завершения/пропуска всех трёх этапов.
- При наличии `RESULTS_DB_URL` недоступность результатов — ошибка, без молчаливого перехода к CSV. При отсутствии URL остаётся старый CSV-only режим с явным сообщением. Настройки берутся из окружения; `.env` Python автоматически не читает. Перед локальным запуском: `set -a`, `. ./.env`, `set +a`.
- `compose.yml` описывает API и отдельную PostgreSQL 17 для результатов. Весь стек поднимается через `docker compose up -d --build --wait`, отдельно база — через `docker compose up -d --wait results-db`. Контейнер `finalml-results-db-1`, loopback-порт 1339, БД `finalml_results`, постоянный том `finalml_results-postgres-data`. Существующая coffee на 1338 не меняется. Локальный `.env` создан с генерированным паролем, исключён из git. `.env.example` и `README.md` описывают настройку.
- Сборка baseline теперь получает `minimize_overcoverage=False` явно, без временного изменения глобального `MINIMIZE_SHIFT_OVERCOVERAGE`. Формулы и ограничения не менялись.
- Интеграционный запуск: `cd491a5c-820a-4c6c-b571-2eadc1213a76`, все три этапа `completed`, 51 сохранённый DataFrame, 37 979 строк, 1 242 слота, ~21.3 сек. Проверены чтение результатов из PostgreSQL, численные суммы и совпадение фактических интервалов/числа смен с прежним расчётом. Отчёт `/tmp/finalml_results_storage__b2dqccq/verification.json`.
- Это ещё не API/очередь: после жёсткого завершения процесса статус может остаться `running`. Автовосстановление, retry, pending-задания и endpoint-ы — следующий этап.

Конец документа. При изменении пайплайна **обновляйте этот файл** или добавляйте секцию «Changelog».
