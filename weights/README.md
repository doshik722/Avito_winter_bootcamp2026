# Веса моделей

`early/` содержит CatBoost на кандидатах парсера, общий ранжер и два классификатора наличия цены. В `stack/` находятся общий CatBoost без Qwen и модели Goods, Transport, Realty и Services из сокращённой конфигурации. Финальный запуск использует общий CatBoost и отдельные модели Transport и Realty. Остальные сохранённые CatBoost и чекпойнт QA первой эпохи относятся к истории и лежат в `history/`.

| Каталог для финального запуска | Нужный чекпойнт | Источник исторических весов |
|---|---|---|
| `qa6/` | RuBERT QA, эпоха 6 | `rubert_artifacts_7epochs/validation/` |
| `u3/` | Utterance, эпоха 3 | `rubert_runs/series_02/utterance/` |
| `p6/` | Presence Only, эпоха 6 | `rubert_runs/series_02/presence_only/` |
| `k5/` | Contrastive, эпоха 5 | `rubert_runs/series_02/contrastive/` |
| `r2/` | RECONSIDER, эпоха 2 из серии 02 | `rubert_runs/series_02/reranker_parser_top5/` |
| `b5/` | Both, эпоха 5 из C | `rubert_runs/experiment_C_01/weights/both.5/` |
| `r3/` | RECONSIDER, эпоха 3 из C | `rubert_runs/experiment_C_01/weights/rr3.3/` |
| `r6/` | RECONSIDER, эпоха 2 при расписании на шесть эпох | `rubert_runs/experiment_C_01/weights/rr6.2/` |

Для QA используются `model.safetensors` или `pytorch_model.bin`, `run.json`, конфигурация и файлы токенизатора. Для остальных RuBERT нужны `best.pt`, `settings.json`, `config.json` и файлы токенизатора. Метаданные эпохи берутся из `best.json`. Для C также поддерживаются исходные имена каталогов `weights/both.5/`, `weights/rr3.3/` и `weights/rr6.2/`, где эпоха указана в имени. Если сохранилась отдельная эпоха `epoch_XX.pt`, она совместима с `best.pt` при том же способе построения модели.

Qwen3-4B-Instruct-2507 использует исходный чекпойнт зафиксированной ревизии. Для локальной копии предусмотрены `weights/qwen/` и параметр `--qwen-dir`.
