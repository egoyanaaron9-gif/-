# RPSVision — распознавание жестов «камень, ножницы, бумага»

Учебный ML-проект: CNN на Keras классифицирует изображение как `paper`, `rock` или `scissors`. Модель доступна через FastAPI, а пользовательский интерфейс Streamlit обращается к модели только через HTTP API.

## 1. Данные и задача

- **Источник:** [Rock Paper Scissors — Kaggle](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors).
- **Объём из фактического отчёта ноутбука:** 2 188 изображений.
- **Распределение:** `paper` — 712, `rock` — 726, `scissors` — 750.
- **Разделение:** 70% train, 15% validation, 15% test; тестовая выборка — 329 изображений.
- **Тип задачи:** многоклассовая классификация изображений.

В исходном ТЗ для изображений требуется не менее 300 объектов и не менее 3 классов. Данный набор удовлетворяет количественному минимуму. Индивидуальность предметной области относительно работ одногруппников необходимо подтвердить у преподавателя.

## 2. Модель и результаты

Использована свёрточная нейронная сеть Keras: три блока Conv2D/MaxPooling2D (32, 64 и 128 фильтров), GlobalAveragePooling2D, Dropout и выходной Dense на 3 класса с softmax. При обучении используются RandomFlip, RandomRotation, RandomZoom, Adam, EarlyStopping и сохранение лучшей модели по validation accuracy.

**Фактические метрики сохранённой модели на test:**

| Метрика | Значение |
|---|---:|
| Accuracy | 96.96% |
| Precision macro | 96.96% |
| Recall macro | 96.92% |
| F1-score macro | 96.92% |
| Количество test-изображений | 329 |

Результаты по классам:

| Класс | Precision | Recall | F1 | Test |
|---|---:|---:|---:|---:|
| paper | 97.09% | 93.46% | 95.24% | 107 |
| rock | 96.43% | 99.08% | 97.74% | 109 |
| scissors | 97.37% | 98.23% | 97.80% | 113 |

Файлы отчётов находятся в `models/`, графики и матрица ошибок — в `docs/results/`. Исходный ноутбук обучения — `notebooks/rps_classification.ipynb`.

## 3. API

FastAPI загружает модель один раз при запуске. Доступ к `/predict` и `/predict/batch` защищён Basic Auth. Предобработка вынесена в `app/preprocessing.py` и соответствует обучению: EXIF orientation, RGB, bilinear resize до 128×128, `float32`. Деление на 255 не выполняется в API, потому что сохранённая Keras-модель уже содержит слой `Rescaling(1/255)`.

Документация Swagger: `http://localhost:8000/docs`.

### `GET /info`

Возвращает классы, версию и форму входа модели.

Пример ответа:

```json
{
  "name": "RPSVision",
  "version": "1.0.0",
  "classes": ["paper", "rock", "scissors"],
  "input_size": [128, 128, 3],
  "color_mode": "RGB",
  "model_loaded": true
}
```

### `POST /predict`

Принимает multipart/form-data: поле `file` (JPEG/PNG), необязательный параметр `top_k` от 1 до 3. Требуется Basic Auth.

PowerShell пример:

```powershell
curl.exe -u student:YOUR_PASSWORD -X POST "http://localhost:8000/predict?top_k=3" -F "file=@C:\images\hand.png"
```

Пример ответа:

```json
{
  "filename": "hand.png",
  "predicted_class": "rock",
  "confidence": 0.98,
  "top_k": [
    {"class": "rock", "confidence": 0.98},
    {"class": "scissors", "confidence": 0.01},
    {"class": "paper", "confidence": 0.01}
  ]
}
```

Значения в примере ответа иллюстративные; реальная уверенность зависит от переданного изображения.

### `POST /predict/batch`

Дополнительная функция: поле `files` может содержать до 20 изображений. Возвращает предсказания по каждому файлу.

### Коды ошибок

| HTTP | Код | Условие |
|---:|---|---|
| 400 | `INVALID_IMAGE` | Пустой, неподдерживаемый или повреждённый файл |
| 401 | `UNAUTHORIZED` | Нет или неверная Basic Auth авторизация |
| 413 | `FILE_TOO_LARGE` / `BATCH_TOO_LARGE` | Превышен лимит размера или числа файлов |
| 422 | `INVALID_PARAMETERS` | Некорректный `top_k` или параметры запроса |
| 503 | `MODEL_NOT_READY` | Модель не загружена |
| 500 | `INTERNAL_ERROR` | Внутренняя ошибка; traceback клиенту не передаётся |

Ошибки имеют единый JSON-вид:

```json
{"error": {"code": "INVALID_IMAGE", "message": "Файл не является корректным изображением."}}
```

## 4. Запуск через Docker Compose (Windows)

Нужны Docker Desktop и Docker Compose.

1. Открой папку проекта `RPSVision` в PowerShell.
2. Создай `.env` из шаблона:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

3. Измени `API_PASSWORD` на собственный пароль. Не публикуй `.env` в GitHub.
4. Убедись, что файлы модели находятся в `models/`:
   - `rps_classifier.keras`
   - `class_names.json`
5. Собери и запусти приложение:

   ```powershell
   docker compose up --build -d
   ```

6. Проверь контейнеры:

   ```powershell
   docker compose ps
   docker compose logs api
   ```

Открой:

- Streamlit: `http://localhost:8501`
- Swagger: `http://localhost:8000/docs`
- Информация о модели: `http://localhost:8000/info`
- Состояние API: `http://localhost:8000/health`

Остановка:

```powershell
docker compose down
```

Модель подключается в API-контейнер read-only volume `./models:/app/models:ro`, а не копируется в Docker image.

## 5. Настройки

Параметры задаются в `.env`:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `API_USER` | `student` | Имя Basic Auth пользователя |
| `API_PASSWORD` | `change_this_password` | Пароль API; обязательно заменить |
| `PORT` | `8000` | Порт API на компьютере |
| `MAX_FILE_SIZE_MB` | `5` | Максимальный размер одного изображения |
| `MAX_BATCH_FILES` | `20` | Максимум изображений в пакете |
| `APP_VERSION` | `1.0.0` | Версия приложения |

Пути в контейнере заданы через `MODEL_PATH` и `CLASS_NAMES_PATH` в `docker-compose.yml`.

## 6. Тестирование

Тесты не загружают TensorFlow checkpoint: успешный ответ API проверяется с mock-моделью. Поэтому они быстро проверяют контракт API, авторизацию, валидацию, предобработку, пакетную обработку и формат ошибок. Это не заменяет ручной запуск с реальным checkpoint.

Локально:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest -q
```

GitHub Actions запускает тот же набор тестов при push и pull request.

## 7. Ограничения

В датасете — отдельные жесты на относительно однородном фоне. Поэтому высокая тестовая метрика не гарантирует такое же качество на фотографиях телефона, при плохом освещении, сложном фоне, нескольких руках в кадре или необычном ракурсе. Для практического использования нужна дополнительная проверка на собственных фотографиях и, возможно, дообучение.

## 8. Структура проекта

```text
RPSVision/
├── app/                 # FastAPI, загрузка модели, preprocessing
├── ui/                  # Streamlit интерфейс; модель напрямую не загружает
├── models/              # Keras checkpoint и JSON-отчёты
├── notebooks/           # исходный ноутбук обучения
├── docs/                # Model Card, чек-лист, защита, графики
├── tests/               # автоматические API-тесты
├── .github/workflows/   # CI для тестов
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
└── README.md
```
