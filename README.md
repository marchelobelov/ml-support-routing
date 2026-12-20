# Маршрутизация обращений магазина

Когда в магазин приходит сообщение «С карты дважды списали деньги», оператору нужно решить, кому его передать. Сервис предлагает одну из трёх очередей: доставка, оплата или возврат. Постановка задачи и правила разметки описаны в [SPEC.md](SPEC.md). Все тексты вымышлены. [Паспорт проекта](project_passport.md) содержит результаты проверок.

Меня интересовал случай «Курьер доставил вчера заказ, но я увидел что деньги списались дважды!». Первая модель отправляла его в доставку, хотя жалоба про деньги. В [model.py](model.py) сравниваются два входа для одного и того же классификатора: сообщение целиком и часть после «но» или «однако». На смешанных обращениях получилось 7 из 9 против 8 из 9, на обычных обе версии дали 9 из 9. У правила есть обратная сторона: если после «но» идёт уточнение, модель может пропустить жалобу в начале.

## Подготовка

Нужны Git и Python 3.12. Обучение идёт на CPU. Для проверки контейнера нужен Docker, для DAG используйте отдельное окружение Airflow с локальной SQLite.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Сравнение и MLflow

```bash
python pipeline.py run --variant candidate --track
python pipeline.py run --variant complaint --track
python pipeline.py run --variant rejected
```

Последняя команда должна завершиться с кодом 1. Контрольная модель всегда выбирает доставку. Полный текст и выделение жалобы сравниваются на одних и тех же входах из `eval/mixed_cases.jsonl`. При успешной проверке `publish` сохраняет модель и манифест в `.state/releases/<version>`. При `--track` MLflow записывает параметры, метрики, отчёт, модель и связывает выпуск с версией в Registry. Повторная оценка может создать новый экспериментальный run и новый каталог выпуска. Предыдущие выпуски остаются доступны.

Отчёты и матрицы ошибок: `.state/work/<variant>/evaluation.json`. Для MLflow UI запустите из корня:

```bash
mlflow ui --backend-store-uri "sqlite:///$PWD/.state/mlflow.db" --host 127.0.0.1 --port 5000
```

Для проверки модели из Registry используйте `mlflow.sklearn.load_model("models:/support-router/<номер версии>")` после настройки адреса локальной базы. Примеры ID и версий от контрольных запусков сохранены в `artifacts/`. На чистой копии новые запуски получат собственные ID.

## Airflow

Создайте отдельное окружение. Оно запускает шаги через Python из `.venv`, поэтому версия Airflow не влияет на библиотеки модели.

```bash
python3.12 -m venv .venv-airflow
.venv-airflow/bin/python -m pip install apache-airflow==2.10.5 \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt
export AIRFLOW_HOME="$PWD/.state/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PROJECT_PYTHON="$PWD/.venv/bin/python"
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow tasks list support_routing --tree
.venv-airflow/bin/airflow dags test support_routing 2025-02-01T00:00:00Z --conf '{"variant":"complaint"}'
.venv-airflow/bin/airflow dags test support_routing 2025-02-02T00:00:00Z --conf '{"variant":"rejected"}'
.venv-airflow/bin/airflow dags test support_routing 2025-02-03T00:00:00Z --conf '{"variant":"complaint"}'
```

Первый и третий запуски должны завершиться успешно. Во втором `validate` завершится с ошибкой, `publish` не выполнится. Разные запуски сохраняются в собственные рабочие каталоги.

## Сервис и откат

Возьмите имя версии из вывода `publish` или списка каталогов `.state/releases/`. Активируйте её и запустите API.

```bash
python pipeline.py activate --release '<версия complaint>'
uvicorn app:app --host 127.0.0.1 --port 8000 --no-access-log
```

В другом терминале:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"text":"Курьер доставил вчера заказ, но я увидел что деньги списались дважды!"}'
```

Ожидаемая категория — `payment`. Ответ содержит `version` и `request_id`. Пустой текст и строка длиннее 500 символов возвращают 422 до вызова модели. Схема доступна по `/docs`.

Для отката остановите API, активируйте сохранённую версию `candidate` и перезапустите API. Повторите три запроса. `/version` и `/predict` должны показать прежнюю версию. На полном тексте из примера прежняя версия возвращает `delivery`. Если сервис не стартует, проверьте наличие манифеста, путь `MODEL_PATH` и совпадение контрольной суммы.

## Контейнер и CI

Контейнер загружает готовый выпуск из read-only каталога. Укажите то же имя выпуска и повторите smoke-test из предыдущего раздела.

```bash
docker build -t support-routing:local .
RELEASE='<версия complaint>'
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/.state/releases/$RELEASE,target=/model,readonly" \
  support-routing:local
```

GitHub Actions запускает тесты, quality gate и smoke-test контейнера на push и pull request. CI работает с локальными данными и моделями.

Если Docker запущен через профиль Colima `ml-routing`, укажите его сокет перед командами Docker: `export DOCKER_HOST="unix://$HOME/.colima/ml-routing/docker.sock"`.

## Эксплуатация

Логи содержат ID, версию, маршрут, статус, задержку, предсказанную категорию и длину валидного ввода. Тексты и значения невалидных полей исключены. Для учебного сервиса сверяем с оператором 20 последовательных валидных обращений и считаем совпадение очереди. При результате ниже 70% разбираем ошибки и возвращаем предыдущий выпуск. При росте 5xx в первую очередь проверяем готовность модели и соответствие манифеста. Известные ошибки добавляем в следующий eval-набор, сохраняя исходный набор и результаты сравнения.

Сервис рассчитан на локальную работу и короткий текст. Для эксплуатации под внешней нагрузкой дополнительно нужны ограничение HTTP-тела и частоты запросов на входе. Загружайте только выпуски, собранные в этом проекте: формат joblib предназначен для доверенных артефактов. Сетевой inference и платные ресурсы не используются.
