# Wikontic Lite

Wikontic Lite преобразует текст в граф знаний: сущности и отношения между ними,
связанные с исходными фрагментами. Результат можно проверить, исправить и сохранить
в JSON для дальнейшей работы с базой знаний.

Проект разрабатывается в рамках курса ML System Design. В ДЗ №1 подготовлены
постановка и окружение разработки, в ДЗ №2 — сопоставление данных, EDA и подробный
план обучения и оценки. Модель и сервис пока не реализованы.

## Сценарий использования

Например, исследователь готовит обзор технологий по англоязычным аннотациям
и фрагментам статей. Ему нужно собрать связи между методами, задачами и компонентами
для предметной базы знаний. Wikontic Lite предлагает факты с исходными фрагментами;
исследователь проверяет их, исправляет ошибки, добавляет пропуски и экспортирует JSON.
Другой возможный сценарий — структурирование открытых описаний библиотек:
поддерживаемые форматы и зависимости компонентов.

Небольшой корпус подходит для обзора узкой темы или очередного пополнения базы:
время уходит не только на чтение, но и на выписывание и проверку отдельных связей.
Для одного короткого текста ручная работа может оказаться проще. Пользу этих
сценариев ещё предстоит проверить в пилоте.

Модель будет генерировать JSON с триплетами и evidence. Приложение проверит структуру
и координаты источников, покажет факты для редактирования и сформирует итоговую
выгрузку. В первой версии достаточно одного приложения с интерфейсом, API и модулем
инференса, без отдельной графовой СУБД. Учитель используется только офлайн для обучения.

### Пример формата результата

Для текста `Marie Curie was born in Warsaw.` с идентификатором `demo-001`
предусмотрен следующий формат ответа. Это пример контракта будущего сервиса.

```json
{
  "document_id": "demo-001",
  "triples": [
    {
      "subject": "Marie Curie",
      "predicate": "was born in",
      "object": "Warsaw",
      "evidence": {
        "text": "Marie Curie was born in Warsaw.",
        "start": 0,
        "end": 31
      }
    }
  ]
}
```

`start` и `end` задают границы фрагмента в символах исходной Python-строки:
начало включается, конец — нет. В этом примере `text[0:31]` совпадает с
`evidence.text`. Соответствие координат проверяется отдельно от того, действительно
ли фрагмент подтверждает отношение.

## Основа проекта

Проект продолжает работу над [Wikontic](https://github.com/screemix/Wikontic) —
системой построения графов знаний с привязкой к онтологии Wikidata.
В [ветке distillation](https://github.com/screemix/Wikontic/tree/distillation)
собраны предыдущие эксперименты с SmolLM2-1.7B-Instruct, QLoRA и Focal Loss.

В Wikontic Lite основное внимание уделяется компактной модели извлечения фактов,
независимой оценке качества и удобству проверки результата. Дистилляция касается
извлечения: онтологическое выравнивание и глобальное разрешение сущностей остаются
за пределами первой версии.

В отличие от прежних экспериментов, качество student будет оцениваться по независимой
разметке, а не по совпадению с ответами учителя. Кандидат публичного OpenIE-бенчмарка —
[CaRB](https://github.com/dair-iitd/CaRB); для проверки документных фактов и источников
также планируется ручной эталон. Выбор модели, метода обучения и окончательного
набора бенчмарков относится к ДЗ №2.

Требования, архитектура и протокол оценки описаны в
[дизайн-документе](docs/ml_system_design_doc.md).

## Структура проекта

```text
README.md
pyproject.toml
requirements-dev.txt
requirements-data.txt
requirements-eda.txt
.pre-commit-config.yaml
.gitignore
.github/workflows/checks.yml
docs/
  ml_system_design_doc.md
scripts/
  download_qa_sources.py
  match_teacher_sources.py
  eda.py
reports/
  source_matching.md
  source_matching.json
  eda/
    README.md
    diagnostic_review.md
    figures/
    tables/
tests/
  test_eda.py
src/
  wikontic_lite/
    __init__.py
```

## Установка

Для разработки используется Python 3.12 и `venv + pip`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps --no-build-isolation -e .
```

Если `.venv` уже существует, достаточно активировать его и установить зависимости.
Пока пакет содержит только каркас: GPU, ключи API, базы данных и ML-библиотеки для
его установки не требуются. Прямые версии инструментов закреплены в
`requirements-dev.txt`; транзитивный lock-файл пока не добавлен.

## Данные для ДЗ №2

Учительские дампы HotpotQA и MuSiQue размещаются локально в `data/teacher/`.
Они не входят в GitHub-репозиторий. Набор размещается на Hugging Face Datasets:
[bl4ckse4m/wikontic-lite-teacher-data](https://huggingface.co/datasets/bl4ckse4m/wikontic-lite-teacher-data).
Для воспроизведения закреплена ревизия `48caaeef5a103a775392a4b7fa14c90fa94e259f`.
14 ноября 2026 года все три файла проверены анонимным скачиванием этой версии:
SHA-256 совпадают с локальными дампами. Набор опубликован под CC BY-SA 4.0;
лицензия данных не определяет лицензию кода проекта.

```bash
python -m pip install huggingface_hub

HF_DATASET_ID="bl4ckse4m/wikontic-lite-teacher-data"
HF_DATASET_REVISION="48caaeef5a103a775392a4b7fa14c90fa94e259f"
hf download "$HF_DATASET_ID" \
  --repo-type dataset \
  --revision "$HF_DATASET_REVISION" \
  --include "kg_dump*.json" \
  --local-dir data/teacher
```

Команда предполагает, что три JSON лежат в корне Dataset. Для публичного
негейтированного набора авторизация обычно не требуется; для private/gated
сначала потребуется `hf auth login` и разрешение на доступ. Токены не должны
попадать в README или конфигурации проекта.

Ожидаемые локальные имена:

```text
data/teacher/
  kg_dump_hotpot_gpt4_1_onto_triplets.json
  kg_dump_musique_gpt4_1_onto_triplets.json
  kg_dump_triplets_musique_train_split_occ_openai_gpt_oss_120b_onto.json
```

Имя HotpotQA-файла на HF должно совпадать с указанным выше. Переименование не
должно менять содержимое: контрольные суммы дампов сохранены в
`reports/source_matching.json`. Закреплённая ревизия позволяет повторить анализ
даже после обновления Dataset.

Загрузка исходных QA-текстов и сопоставление с дампами выполняются отдельно
от dev-проверок:

```bash
python -m pip install -r requirements-data.txt
python scripts/download_qa_sources.py
python scripts/match_teacher_sources.py
```

Исходные файлы сохраняются в `data/raw/`, восстановленные контексты —
в `data/processed/`. Эти каталоги исключены через `.gitignore`.
Источники, лицензии, результаты и ограничения описаны в
[отчёте сопоставления данных](reports/source_matching.md).

### EDA

```bash
python -m pip install -r requirements-eda.txt
python scripts/eda.py --seed 42
python -m unittest discover -s tests -v
```

EDA использует файлы предыдущего шага и выполняется на CPU. Результаты:
[отчёт с семью графиками](reports/eda/README.md),
[диагностический разбор 30 примеров](reports/eda/diagnostic_review.md)
и агрегированные таблицы в `reports/eda/tables/`. Локальные тексты выбранных
примеров, подробные длины и кандидат группового разбиения находятся
в `data/processed/eda/`, не в публичных артефактах.

Восстановлено 38 839 контекстных записей и обнаружены повторы между источниками,
37 структурно невалидных SPO, 4 пустых ответа и отсутствие evidence. Пробная
train/validation не имеет общих нормализованных текстов и заголовков, но не
является независимым тестом. Полный план очистки и моделей — в §2.3 дизайн-документа.

## ДЗ №3: подготовка, обучение и оценка

Подготовлены две версии целей на одних текстах: B1 использует исходные учительские
триплеты, student — обработанные. После токенизации обе модели используют по
248 train и 30 teacher-validation контекстов. [Отчёт](reports/hw3/README.md)
содержит протокол независимой оценки, ограничения разметки и команды инференса.
В [проверке масштаба](reports/hw3/README.md#масштаб-корпуса-и-контроль-без-адаптера)
собран отдельный набор из 1 011 train-контекстов после токенизации и описана
переразметка с дословными цитатами.

Из корня репозитория после подготовки данных ДЗ №2:

```bash
.venv/bin/python -m scripts.prepare_sft
python3.12 -m venv .venv-training
.venv-training/bin/python -m pip install 'torch==2.8.0' -r requirements-training.txt
.venv-training/bin/python -m scripts.train_hw3
```

Для Linux/RTX 5070 Ti проверен PyTorch 2.8.0 с CUDA 12.8 из PyPI. Последняя
команда только токенизирует пары, показывает потери по лимиту и прогнозирует
время. На RTX 5070 Ti два запуска заняли **2 мин 34 с обучения** и **5 мин 41 с
с загрузкой модели и сохранением** (фактический стек PyTorch 2.15.0 / CUDA 13.2).
Планировщик использует диапазон 3 500–5 000 токенов/с с запасом 25%; для другой
GPU или конфигурации задайте свой диапазон `--assumed-tps`.

Команды, которые **запускают обучение**:

```bash
# Необязательно: проверить полный цикл и пиковую VRAM на 10 шагах в отдельном каталоге.
.venv-training/bin/python -m scripts.train_hw3 --variant b1 --out runs/hw3/smoke --max-steps 10

.venv-training/bin/python -m scripts.train_hw3 --variant b1 --out runs/hw3/b1
.venv-training/bin/python -m scripts.train_hw3 --variant student --out runs/hw3/student
```

В терминале отображаются шаги, скорость, ETA и loss. `progress.jsonl` сохраняет
логи по шагам и пиковую VRAM, `training_metrics.json` — время завершённого запуска.
Две эпохи означают 62 шага оптимизации на вариант; checkpoint сохраняется после
каждой эпохи. Для прогноза по пробному запуску можно умножить фактический
`train_runtime` на `62/10` для полного B1 и добавить время валидации/сохранения.
Для повторной попытки выбирайте новый выходной каталог.

## ДЗ №4: локальный сервис и нагрузочный тест

Для демонстратора используется Qwen3-1.7B с адаптером `student/checkpoint-127`
из основного прогона на 1 011 контекстах. Если адаптера нет, воспроизведите
[обучение из ДЗ №3](reports/hw3/README.md#масштаб-корпуса-и-контроль-без-адаптера)
с выводом в `runs/hw3/scale-1k/student`, либо передайте путь к этому чекпойнту с
`--adapter`. Нужны `adapter_config.json`, `adapter_model.safetensors` и
`run_config.json` уровнем выше. Веса основы загружаются по зафиксированной
ревизии Hugging Face или из локального кеша. Для запуска нужен GPU с CUDA и BF16.

```bash
# Для нового окружения на проверенной Linux-конфигурации:
python3.12 -m venv .venv-training
.venv-training/bin/python -m pip install 'torch==2.8.0' \
  -r requirements-training.txt -r requirements-serving.txt

.venv-training/bin/python -m scripts.serve_hw4
```

Откройте <http://127.0.0.1:8000/> для проверки и ручного редактирования фактов,
или отправьте запрос напрямую:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/extract \
  -H 'Content-Type: application/json' \
  --data '{"document_id":"demo-001","text":"Kite Extractor contains a span verifier."}'
```

Чтобы указать цитату вручную, выделите фрагмент в исходном тексте и нажмите
«Взять выделение из текста» у нужного факта. Отметьте проверенные факты и скачайте
JSON; сервер повторно проверит структуру и координаты. Пустой валидный результат
и ошибка — разные ответы. Подробности API — на <http://127.0.0.1:8000/docs>.

Для замеров остановите интерактивный сервис, чтобы освободить GPU. Скрипт сам
запускает и останавливает отдельный процесс на порту 8001. Для повторного
запуска укажите новый файл в `--out`:

```bash
# Синхронные волны: 1, 2 и 4 клиента.
.venv-training/bin/python -m scripts.benchmark_hw4 \
  --adapter runs/hw3/scale-1k/student/checkpoint-127 \
  --out runs/hw4/benchmark.json

# Поток с заданной частотой запросов в минуту, по 2 минуты на режим.
.venv-training/bin/python -m scripts.benchmark_hw4 \
  --adapter runs/hw3/scale-1k/student/checkpoint-127 \
  --rates 20 40 60 --duration-seconds 120 \
  --out runs/hw4/benchmark-fixed-rate.json
```

Результаты, архитектура и ограничения — в
[§4 дизайн-документа](docs/ml_system_design_doc.md#4-внедрение).

## Проверки

```bash
ruff check .
ruff format --check .
pre-commit validate-config
```

Ruff проверяет весь Python-код проекта. Отображение Mermaid-схем в дизайн-документе
и корректность примеров проверяются отдельно.

Для автоматического исправления и форматирования:

```bash
ruff check --fix .
ruff format .
```

### pre-commit

```bash
pre-commit install
pre-commit run --all-files
```

Хуки запускают Ruff, проверяют YAML и TOML, убирают лишние пробелы, нормализуют
конец файла и проверяют маркеры конфликтов и большие файлы. Ruff lint с исправлениями
выполняется перед форматированием. Новые неотслеживаемые файлы могут не попасть в
`--all-files`, поэтому их нужно предварительно добавить в index.

### CI

GitHub Actions запускает проверки на push в `main`, `hw_1` и `hw_2`, а также на PR
в эти ветки. Отдельная CPU-задача проверяет EDA, контракты инференса и HTTP-сервис
с подставной моделью. Полный EDA и нагрузочный тест в CI не выполняются:
для них нужны локальные данные или GPU. Статус запуска доступен во вкладке Actions.

```bash
python -m pip install -r requirements-eda.txt -r requirements-serving.txt httpx==0.28.1
python -m unittest discover -s tests -v
```

## Этапы работы

| Этап | Результат |
|---|---|
| ДЗ №1 | Постановка задачи, дизайн-документ и инструменты разработки |
| ДЗ №2 | Анализ данных, разбиение выборок, бенчмарки, выбор модели и бюджета |
| ДЗ №3 | Учительская разметка, обучение базового и основного student, независимая оценка |
| ДЗ №4 | Инференс, интерфейс проверки и экспорта, измерения производительности |

## Материалы и лицензии

- [Wikontic: предыдущие эксперименты по дистилляции](https://github.com/screemix/Wikontic/tree/distillation)
  и [отчёт](https://github.com/screemix/Wikontic/blob/distillation/distillation/project_report.md).
  Автор работы — Чернышев Алексей Андреевич, научный руководитель — Чепурова Алла
  Алексеевна. Прежние метрики совпадения с учителем не заменяют независимую оценку.
- [MuSiQue](https://github.com/stonybrooknlp/musique) — источник английских текстов;
  датасет распространяется под CC BY 4.0. QA-ответы не являются полной разметкой фактов.
- [CaRB](https://github.com/dair-iitd/CaRB) — бенчмарк для открытого извлечения отношений.
- [Шаблон Reliable ML](https://github.com/IrinaGoloshchapova/ml_system_design_doc_ru/blob/main/ML_System_Design_Doc_Template.md),
  [материалы по организации ML-проектов](https://mlops.ml-devs.com/).
- [Ruff](https://docs.astral.sh/ruff/configuration/) и [pre-commit](https://pre-commit.com/).

Код Wikontic пока не включён в этот пакет. При его переносе необходимо сохранить
[лицензию и notices исходного проекта](https://github.com/screemix/Wikontic/blob/distillation/LICENSE).
Лицензия Wikontic Lite пока не выбрана.

Для пилота используются открытые или согласованные тексты. Ключи и закрытые документы
нельзя хранить в репозитории; `.gitignore` не заменяет проверку его содержимого.
