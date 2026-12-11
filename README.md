# NlpSemantics

Веб-приложение для семантического анализа поисковых запросов, генерации черновиков объявлений и автоматического аудита рекламных текстов.

## Возможности

- **Семантика и генерация:** лемматизация (`pymorphy3`), удаление семантических клонов, агломеративная кластеризация с автоподбором порога по Silhouette, поиск конфликтов минус-слов, фильтрация нецелевых запросов по описанию бизнеса (NLI), генерация черновиков объявлений (`<= 56` / `<= 81` символ), экспорт CSV и графиков (PCA, подбор порога).
- **Аудит объявлений:** проверка орфографии с белым списком терминов бизнеса, контроль соответствия регионов и выявление просроченных акций, экспорт отчёта и графика ошибок.

## Стек и модели

- **Backend:** FastAPI, SQLAlchemy, PostgreSQL 16, PyTorch (CPU), Transformers, Sentence-Transformers, Natasha, pymorphy3.
- **Frontend:** Vue 3, TypeScript, Tailwind CSS, Chart.js, Nginx.
- **Модели:**
  - `cointegrated/rubert-tiny2` (дообучается на кластерах) — эмбеддинги и реранкинг;
  - `ai-forever/rugpt3small_based_on_gpt2` (дообучается на объявлениях) — генерация объявлений;
  - `cointegrated/rubert-base-cased-nli-threeway` — NLI-фильтрация нецелевых запросов;
  - `ai-forever/sage-fredt5-distilled-95m` — нейросетевая проверка орфографии.

## Быстрый запуск

Требуется установленный **Docker** и **Docker Compose**.

1. Создайте файл переменных окружения из шаблона и задайте в нём `POSTGRES_PASSWORD` и случайный `JWT_SECRET` (от 16 символов):
```bash
cp .env.example .env
```
2. Запустите сервисы:
```bash
docker compose up -d --build
```
3. Откройте в браузере:
   - Веб-интерфейс: http://localhost:5173
   - Swagger API: http://localhost:8000/docs

При первом запуске веса базовых моделей автоматически загрузятся из Hugging Face в Docker-том `hf_cache`.

**Авторизация:** создайте учётную запись на вкладке «Регистрация» (для автосоздания тестовых аккаунтов при старте можно выставить `SEED_DEMO_USERS=true` в `.env`).

## Дообучение моделей (опционально)

Поместите таблицы `.xlsx`/`.xls`/`.csv` в `raw_data/embedder/` (кластеры) и `raw_data/generator/` (объявления), затем выполните:

# Дообучение эмбеддера rubert-tiny2
```bash
docker compose run --rm backend python -m app.train_embedder
```
# Дообучение генератора RuGPT-3
```bash
docker compose run --rm backend python -m app.train_generator
```
# Экспорт графиков метрик и Loss в models_artifacts/plots/
```bash
docker compose run --rm backend python -m app.export_training_plots
```
# Подхват новых весов бэкендом
```bash
docker compose restart backend
```

Если локальные веса в `models_artifacts/` отсутствуют, система автоматически использует предобученные базовые модели.

## Структура проекта

```text
├── backend/            # FastAPI, NLP-пайплайн, скрипты обучения и экспорта графиков
├── frontend/           # Vue 3 SPA + Nginx-прокси
├── models_artifacts/   # Графики обучения и локальные веса моделей
├── raw_data/           # Датасеты для обучения (embedder/, generator/) и тестовые файлы (samples/)
├── docker-compose.yml
└── .env.example
```