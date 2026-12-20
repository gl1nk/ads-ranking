# Ранжирование объявлений в поиске

Тестовое задание Avito DS Bootcamp, трек Classic ML + LLM. Для каждого показа нужно предсказать скор, по которому объявления сортируются внутри `search_id`. Открытие карточки имеет вес 1, контакт с продавцом — вес 3. Качество измеряется средним NDCG@10.

Локальный NDCG@10 сортировки по `pctr` на дне 3 равен 0.26206070.

Первая отправка принята Stepik с NDCG@10 **0.29020726** по 10 466 выдачам. Конфигурация — CatBoost с YetiRank на 17 признаках.

Вторая отправка ансамбля из пяти CatBoostRanker с наборами из 44, 58 и 67 признаков дала NDCG@10 **0.30155559** на тех же 10 466 выдачах.

## Документация

- [Задача, метрика и формат сдачи](docs/task.md)
- [Архитектура и источники подхода](docs/architecture.md)
- [План работ и состояние проекта](docs/plan.md)
- [Журнал экспериментов](docs/experiments.md)

## Данные

Распакуй в `data/` файлы задания `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `packed_sample_submission.csv` и `pack_submission.py`.
Исходные данные, веса моделей и файлы отправок хранятся локально.

## Локальная оценка

Установи `numpy`, `pandas`, а для полного набора тестов также `snowballstemmer==3.0.1`, `rapidfuzz==3.14.3` и `gensim==4.4.0`. Команды запускаются из корня репозитория.

```bash
python run.py --day 3
python -m unittest discover -s tests -v
```

Первая команда читает `data/train.csv.gz` и выводит NDCG@10 и число выдач с действиями. Путь к файлу можно передать через `--train`. Вторая команда проверяет расчёт метрики на небольших примерах.

## Сравнение CatBoost

Установи версию CatBoost из эксперимента и запусти сравнение.

```bash
python -m pip install catboost==1.2.10
python -m ranking.compare --output artifacts/catboost-day3.json
```

Скрипт обучает регрессор и ранкер на днях 0–1 и оценивает обе модели и `pctr` на дне 3. В JSON сохраняются метрики, прирост к `pctr`, признаки, параметры и размеры выборок. Для повторного запуска укажи новый путь в `--output`. Результаты экспериментов также записываются в [журнале](docs/experiments.md).

Для проверки контекста выдачи запускай тот же ранкер с одним дополнительным признаком.

```bash
python -m ranking.compare --context pctr_rank
python -m ranking.compare --context price_to_search_median
```

Отчёт каждого запуска сохраняется в `artifacts/catboost-day3-<признак>.json`.

Для проверки совпадения слов запроса и заголовка запусти отдельный эксперимент.

```bash
python -m ranking.compare --text query_title_overlap
```

Он сохраняет отчёт в `artifacts/catboost-day3-query_title_overlap.json`.

Для проверки добавочной пользы триграмм сохрани совпадение слов в наборе признаков и запусти следующий вариант.

```bash
python -m ranking.compare --text query_title_trigram_overlap
```

Он сохраняет отчёт в `artifacts/catboost-day3-query_title_trigram_overlap.json`.

Для сравнения YetiRank и LambdaMart на наборе с обоими текстовыми признаками используй тот же запуск с флагом сравнения целей.

```bash
python -m ranking.compare --text query_title_trigram_overlap --compare-objectives
```

В `artifacts/catboost-day3-query_title_trigram_overlap-objectives.json` сохраняются оценки обеих моделей и разница между ними.

Чтобы измерить вклад блока истории просмотров, переобучи YetiRank дважды с обоими текстовыми признаками.

```bash
python -m ranking.compare --text query_title_trigram_overlap --output artifacts/catboost-day3-query_title_trigram_overlap-history-control.json
python -m ranking.compare --text query_title_trigram_overlap --without-history
```

Для второго запуска отчёт сохраняется в `artifacts/catboost-day3-query_title_trigram_overlap-without-history.json`. Сравни в обоих отчётах `results.CatBoostRanker.ndcg_at_10`. При повторном запуске укажи новые пути в `--output`.

Для сравнения YetiRank и LightGBM на выбранных 17 признаках установи LightGBM и запусти сравнение библиотек.

```bash
python -m pip install lightgbm==4.7.0
python -m ranking.compare --text query_title_trigram_overlap --compare-libraries
```

Файл `artifacts/catboost-day3-query_title_trigram_overlap-lightgbm.json` содержит результаты обеих моделей, разницу между ними и параметры обучения.

Для изучения числа деревьев можно измерять NDCG@10 на промежуточных срезах одного обучения.

```bash
python -m ranking.compare --text query_title_trigram_overlap --iterations 400 --checkpoints 150 250 300 400 --output artifacts/yetirank-learning-curve-day3.json
```

Расширенный набор из 26 признаков включает BM25, взвешенное совпадение слов, совпадение чисел и дополнительные характеристики текста.

```bash
python -m ranking.compare --extended-text --output artifacts/yetirank-lexical-day3.json
```

Для эксперимента с нормализацией русских слов, TF-IDF и нечётким совпадением установи дополнительные зависимости и запусти ранкер на 37 признаках.

```bash
python -m pip install snowballstemmer==3.0.1 rapidfuzz==3.14.3
python -m ranking.compare --morphology --output artifacts/yetirank-morphology-day3.json
```

Для проверки семантического сходства запускай обучение Word2Vec на обучающих днях и YetiRank на 34 признаках. В PowerShell фиксируем зерно хеширования перед запуском Python.

```powershell
python -m pip install gensim==4.4.0
$env:PYTHONHASHSEED = '42'
python -m ranking.compare --semantic --output artifacts/yetirank-semantic-day3.json
```

Для сравнения расширенного контекста выдачи запусти YetiRank на 39 признаках.

```bash
python -m ranking.compare --search-context --output artifacts/yetirank-search-context-day3.json
```

Для проверки добавочной пользы предобученных многоязычных векторов на этом наборе установи Model2Vec. Веса зафиксированной версии будут скачаны при первом запуске в локальный `artifacts/pretrained-models/`.

```powershell
python -m pip install model2vec==0.13.0
$env:HF_HOME = Join-Path (Get-Location) 'artifacts/hf-cache'
$env:HF_HUB_DISABLE_XET = '1'
python -m ranking.compare --search-context --pretrained --output artifacts/yetirank-pretrained-context-day3.json
```

Для сравнения второй предобученной модели Blink на 49 признаках используй следующий запуск (те же зависимости и настройки кеша).

```powershell
python -m ranking.compare --search-context --pretrained --blink --output artifacts/yetirank-blink-day3.json
```

Для сравнения глубины 8 и скорости обучения 0.05 на лучшем наборе из 44 признаков используй отдельный режим. Он рассчитывает признаки один раз и обучает две модели последовательно, сохраняя параметры и оценки каждой.

```powershell
python -m ranking.compare --search-context --pretrained --tune-catboost --output artifacts/yetirank-tuning-day3.json
```

Для подбора числа деревьев при скорости обучения 0.05 измеряем несколько срезов одной модели на 44 признаках.

```powershell
python -m ranking.compare --search-context --pretrained --learning-rate 0.05 --iterations 400 --checkpoints 75 100 150 200 250 300 350 400 --output artifacts/yetirank-44-rate005-curve-day3.json
```

Проверенная лучшая конфигурация на дне 3 использует 250 деревьев и даёт 0.29698740.

```powershell
python -m ranking.compare --search-context --pretrained --learning-rate 0.05 --iterations 250 --output artifacts/yetirank-44-rate005-250-day3.json
```

Для проверки добавочной статистики строго предыдущих показов запусти ранкер с 58 признаками при тех же настройках.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --learning-rate 0.05 --iterations 250 --output artifacts/yetirank-past-impressions-day3.json
```

Для сравнения ансамблей переобучи три модели и измерь десять взвешенных комбинаций их нормализованных прогнозов.

```powershell
python -m ranking.compare --compare-ensemble --learning-rate 0.05 --iterations 250 --output artifacts/ensemble-day3.json
```

Для дополнительного реранкинга сохраните прогноз выбранной смеси на всех кандидатах дня 3, а затем запустите квантизированный MiniLM. Первый запуск скачивает веса в `artifacts/pretrained-models/`, логиты сохраняются локально и повторно используются при совпадении ключей.

```powershell
python -m pip install onnxruntime==1.32.0
python -m ranking.compare --score-ensemble --learning-rate 0.05 --iterations 250 --ensemble-scores-output artifacts/ensemble-fixed-day3-scores.csv --output artifacts/ensemble-fixed-day3.json
python -m ranking.cross_encoder --scores artifacts/ensemble-fixed-day3-scores.csv --logits artifacts/crossencoder-top20-day3-logits.csv --output artifacts/crossencoder-day3.json
```

Для сравнения QuerySoftMax на 44 и 58 признаках с прежним бюджетом деревьев используй следующий режим на GPU. Скрипт также сохраняет индивидуальные скоры моделей. При отсутствии подходящей видеокарты доступен `--task-type CPU`, но обучение будет дольше.

```powershell
python -m ranking.compare --compare-query-softmax --learning-rate 0.05 --iterations 250 --task-type GPU --model-scores-output artifacts/query-softmax-gpu-day3-scores.csv --output artifacts/query-softmax-gpu-day3.json
```

Из сохранённых прогнозов можно выбрать смесь с QuerySoftMax58 и повторно проверить MiniLM с фиксированным весом 0.1, вычисляя логиты только для новых кандидатов.

```powershell
python -m ranking.blend_saved
python -m ranking.cross_encoder --scores artifacts/yeti-querysoftmax-blend-day3-scores.csv --reuse-logits artifacts/crossencoder-top20-day3-logits.csv --logits artifacts/crossencoder-querysoftmax-top20-day3-logits.csv --output artifacts/crossencoder-querysoftmax-day3.json --weights 0.1
```

Для диагностики сдвига пользовательской истории сравни её распределения по дням без меток. Затем проверь QuerySoftMax на GPU, исключив только два поля давности просмотра.

```powershell
python -m ranking.history_drift
python -m ranking.compare --search-context --pretrained --past-impressions --without-view-recency --query-softmax --task-type GPU --learning-rate 0.05 --iterations 250 --model-scores-output artifacts/query-softmax-no-view-recency-day3-scores.csv --output artifacts/query-softmax-no-view-recency-day3.json
```

Чтобы проверить признаки ожидаемого `pctr`, добавь `--expected-pctr` к контрольному QuerySoftMax58. Два вспомогательных регрессора и ранкер обучаются на GPU, скоры проверочного дня и диагностика прогнозов сохраняются отдельно.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --expected-pctr --query-softmax --task-type GPU --learning-rate 0.05 --iterations 250 --model-scores-output artifacts/query-softmax-expected-pctr-day3-scores.csv --output artifacts/query-softmax-expected-pctr-day3.json
```

Чтобы проверить контекст похожих объявлений, добавь `--neighbors` к QuerySoftMax58 с замороженной Potion. Ранкер получает 67 признаков и обучается на GPU.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --query-softmax --task-type GPU --learning-rate 0.05 --iterations 250 --model-scores-output artifacts/query-softmax-neighbors-day3-scores.csv --output artifacts/query-softmax-neighbors-day3.json
```

Чтобы проверить замену и добавление QuerySoftMax67 к сохранённому ансамблю, выполни два запуска. Второй использует кеш логитов прежнего топ-20 и фиксированный вес MiniLM 0.1.

```powershell
python -m ranking.blend_saved --neighbor-scores artifacts/query-softmax-neighbors-day3-scores.csv
python -m ranking.cross_encoder --scores artifacts/yeti-querysoftmax-neighbors-blend-day3-scores.csv --reuse-logits artifacts/crossencoder-querysoftmax-top20-day3-logits.csv --logits artifacts/crossencoder-neighbors-top20-day3-logits.csv --output artifacts/crossencoder-neighbors-day3.json --weights 0.1
```

Чтобы уточнить вес QuerySoftMax67 и отдельно сравнить малые веса MiniLM на лучшей смеси, запусти следующие команды. Веса прежнего ансамбля внутри его сохранённого скора фиксированы.

```powershell
python -m ranking.blend_saved --neighbor-scores artifacts/query-softmax-neighbors-day3-scores.csv --neighbor-weights 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75
python -m ranking.cross_encoder --scores artifacts/yeti-querysoftmax-neighbors-tuned-day3-scores.csv --reuse-logits artifacts/crossencoder-neighbors-top20-day3-logits.csv --logits artifacts/crossencoder-neighbors-tuned-top20-day3-logits.csv --output artifacts/crossencoder-neighbors-tuned-day3.json --weights 0 0.025 0.05 0.075 0.1
```

Чтобы проверить число деревьев QuerySoftMax67 на GPU, обучи модель до 500 деревьев и измерь восемь срезов. Скоры полной модели используются для проверки прежнего фиксированного веса 0.55 в ансамбле.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --query-softmax --task-type GPU --learning-rate 0.05 --iterations 500 --checkpoints 150 200 250 300 350 400 450 500 --model-scores-output artifacts/query-softmax-neighbors-500-day3-scores.csv --output artifacts/query-softmax-neighbors-curve-day3.json
python -m ranking.blend_saved --neighbor-scores artifacts/query-softmax-neighbors-500-day3-scores.csv --neighbor-weights 0.55 --scores-output artifacts/yeti-querysoftmax-neighbors-500-blend-day3-scores.csv --output artifacts/yeti-querysoftmax-neighbors-500-blend-day3.json
```

Чтобы проверить более длинное обучение, сохрани прогнозы полной модели и лучшего указанного среза в отдельных файлах.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --query-softmax --task-type GPU --learning-rate 0.05 --iterations 1000 --checkpoints 500 600 700 800 900 1000 --model-scores-output artifacts/query-softmax-neighbors-1000-day3-scores.csv --best-checkpoint-scores-output artifacts/query-softmax-neighbors-1000-best-day3-scores.csv --output artifacts/query-softmax-neighbors-1000-curve-day3.json
```

Чтобы сравнить глубину и скорость обучения QuerySoftMax67 за один расчёт признаков, используй `--tune-query-softmax`. Во второй команде выбирается лучшая из двух альтернатив по её столбцу скоров и проверяется фиксированный вес 0.55.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --tune-query-softmax --task-type GPU --learning-rate 0.05 --iterations 500 --model-scores-output artifacts/query-softmax-neighbors-hyperparams-day3-scores.csv --output artifacts/query-softmax-neighbors-hyperparams-day3.json
python -m ranking.blend_saved --neighbor-scores artifacts/query-softmax-neighbors-hyperparams-day3-scores.csv --neighbor-score-column QuerySoftMax-rate0025 --neighbor-weights 0.55 --scores-output artifacts/yeti-querysoftmax-neighbors-rate0025-blend-day3-scores.csv --output artifacts/yeti-querysoftmax-neighbors-rate0025-blend-day3.json
```

Чтобы проверить попарное ранжирование PairLogit на тех же 67 признаках и его вклад в действующий ансамбль, выполни следующие команды. Веса 0.10, 0.25 и 0.50 относятся к доле PairLogit в новой смеси.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --pair-logit --task-type GPU --learning-rate 0.05 --iterations 500 --model-scores-output artifacts/pairlogit-neighbors-500-day3-scores.csv --output artifacts/pairlogit-neighbors-500-day3.json
python -m ranking.blend_saved --previous-blend artifacts/yeti-querysoftmax-neighbors-500-blend-day3-scores.csv --neighbor-scores artifacts/pairlogit-neighbors-500-day3-scores.csv --neighbor-score-column PairLogit --neighbor-score-name PairLogit67 --neighbor-weights 0.10 0.25 0.50 --scores-output artifacts/pairlogit-current-blend-day3-scores.csv --output artifacts/pairlogit-current-blend-day3.json
```

Чтобы уточнить вес PairLogit по сохранённым прогнозам, используй тот же исходный ансамбль и более мелкую сетку весов.

```powershell
python -m ranking.blend_saved --previous-blend artifacts/yeti-querysoftmax-neighbors-500-blend-day3-scores.csv --neighbor-scores artifacts/pairlogit-neighbors-500-day3-scores.csv --neighbor-score-column PairLogit --neighbor-score-name PairLogit67 --neighbor-weights 0.15 0.20 0.225 0.25 0.275 0.30 0.35 --scores-output artifacts/pairlogit-weight-tuned-day3-scores.csv --output artifacts/pairlogit-weight-tuned-day3.json
```

Чтобы проверить число деревьев PairLogit, сохрани все шесть срезов одной модели и оцени каждый в прежнем ансамбле при весе 0.275.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --pair-logit --task-type GPU --learning-rate 0.05 --iterations 1000 --checkpoints 250 350 500 650 750 1000 --checkpoint-scores-output artifacts/pairlogit-neighbors-checkpoints-day3-scores.csv --output artifacts/pairlogit-neighbors-curve-day3.json
python -m ranking.blend_saved --previous-blend artifacts/yeti-querysoftmax-neighbors-500-blend-day3-scores.csv --checkpoint-scores artifacts/pairlogit-neighbors-checkpoints-day3-scores.csv --checkpoint-weight 0.275 --scores-output artifacts/pairlogit-checkpoint-blend-day3-scores.csv --output artifacts/pairlogit-checkpoint-blend-day3.json
```

Чтобы проверить классический YetiRank на GPU и его добавление к действующему ансамблю, запусти следующие команды.

```powershell
python -m ranking.compare --search-context --pretrained --past-impressions --neighbors --yeti-classic --task-type GPU --learning-rate 0.05 --iterations 500 --model-scores-output artifacts/yeti-classic-neighbors-500-day3-scores.csv --output artifacts/yeti-classic-neighbors-500-day3.json
python -m ranking.blend_saved --previous-blend artifacts/pairlogit-checkpoint-blend-day3-scores.csv --neighbor-scores artifacts/yeti-classic-neighbors-500-day3-scores.csv --neighbor-score-column YetiRankClassic --neighbor-score-name YetiRankClassic67 --neighbor-weights 0.10 0.25 0.50 --scores-output artifacts/yeti-classic-current-blend-day3-scores.csv --output artifacts/yeti-classic-current-blend-day3.json
```

Для сравнения альтернативных моделей на двух расширенных наборах признаков используй LightGBM 4.7.0 и следующие запуски. Каждый обучает три модели на общей таблице признаков; контрольный YetiRank на каждой конфигурации уже измерен.

```powershell
python -m pip install lightgbm==4.7.0
python -m ranking.compare --extended-text --compare-alternatives --output artifacts/alternatives-26-day3.json
python -m ranking.compare --search-context --pretrained --compare-alternatives --output artifacts/alternatives-44-day3.json
```

Для воспроизведения эксперимента с обучением на выдачах с действиями используй следующий флаг.

```bash
python -m ranking.compare --extended-text --active-searches-only --output artifacts/yetirank-lexical-active-day3.json
```

## Финальная локальная проверка

```bash
python -m ranking.compare --final-check
```

YetiRank на 17 признаках обучается на днях 0–2 и оценивается на отложенном дне 4. День 3 служит зазором. На дне 4 NDCG@10 равен 0.29143650 у YetiRank и 0.26356362 у `pctr`. Отчёт с параметрами и размерами выборок сохраняется в `artifacts/catboost-day4-final-check.json`.

## Прогноз для теста

```bash
python -m ranking.score_test
```

Скрипт переобучает выбранный YetiRank на всех днях 0–4 и сохраняет 979 632 скора для дней 8–12 в `artifacts/yetirank-test-scores.csv`. Для повторного запуска укажи новый путь через `--output`.

Для расширенного ансамбля из пяти ранкеров используй отдельный рабочий каталог. Таблицы всех дней и индивидуальные прогнозы сохраняются локально, поэтому повторный запуск с тем же манифестом переиспользует завершённые этапы. Два YetiRank в режиме NDCG обучаются на CPU, остальные три модели — на GPU.

```powershell
python -m ranking.score_ensemble --work-dir artifacts/ensemble-submission-v2 --models QuerySoftMax58 QuerySoftMax67 PairLogit67
python -m ranking.score_ensemble --work-dir artifacts/ensemble-submission-v2 --models YetiRank44 YetiRank58
python -m ranking.score_ensemble --work-dir artifacts/ensemble-submission-v2 --assemble-output artifacts/ensemble-submission-v2/ensemble-test-scores.csv
python -m ranking.submission --scores artifacts/ensemble-submission-v2/ensemble-test-scores.csv --output artifacts/ensemble-submission-v2/submission.csv
python data/pack_submission.py artifacts/ensemble-submission-v2/submission.csv --candidates data/test.csv.gz --output artifacts/ensemble-submission-v2/submission-top10.txt
```

## Сдача в Stepik

```bash
python -m ranking.submission
python data/pack_submission.py artifacts/submission.csv --candidates data/test.csv.gz --output artifacts/submission-top10.txt
```

Первая команда собирает `submission.csv` по всем парам из шаблона, сохраняя исходные скоры. Вторая использует упаковщик из задания и записывает текст для проверочного шага Stepik. Скопируй весь `artifacts/submission-top10.txt` и приложи ссылку на репозиторий в предусмотренном для неё поле.
