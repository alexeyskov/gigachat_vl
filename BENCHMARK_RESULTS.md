# Открытые VLM-бенчмарки: финальные R1–R6

Обновлено: 2026-11-30 00:04:47 UTC. Полных оценок: **90/90**, моделей:30. Статус: `completed`.
Сохранено ответов: 97950/97950. Активная конфигурация: `None`.

`giga31` — GigaChat3.1 **10B-A1.8B**: исходная LLM содержит **10.672534 B параметров всего, 1.825174 B активных на токен** (B = 10⁹), без vision encoder, MLP и добавлений R1–R6. Размеры каждого обученного варианта и правила подсчёта: [RESEARCH_METHODS.md](RESEARCH_METHODS.md).

Полные RealWorldQA (765), MMStar (1500) и OCRBench (1000), без случайного сокращения. Наборы выбраны по таблицам [Qwen2.5-VL](https://arxiv.org/html/2502.13923v1); MMStar/OCRBench также используются в [InternVL3](https://arxiv.org/html/2504.10479v1).
Использованы исходные prompts и scorers pinned VLMEvalKit, MCQ `exact_matching`, без внешнего LLM-судьи. Greedy, до64 новых токенов, context4096, до729 визуальных токенов; NF4+QLoRA для R1/R3/R4/R5/R6 и full weights для R2. Это самостоятельный прогон с зафиксированным бюджетом, не воспроизведение чисел статьи.

| Модель | Энкодер | Метод | RealWorldQA, % | MMStar, % | OCRBench, /1000 |
| --- | --- | --- | ---: | ---: | ---: |
| smallthinker4 | siglip2 | R6 | 45.75 | 25.93 | 13.00 |
| smallthinker4 | siglip2 | R1 | 40.39 | 28.33 | 12.00 |
| smallthinker4 | qwen25 | R4 | 16.21 | 23.47 | 0.00 |
| smallthinker4 | siglip2 | R2 | 40.00 | 27.80 | 13.00 |
| smallthinker4 | siglip2 | R3 | 42.22 | 29.00 | 12.00 |
| smallthinker4 | qwen25 | R6 | 48.63 | 25.53 | 19.00 |
| smallthinker4 | qwen25 | R5 | 16.47 | 18.80 | 0.00 |
| smallthinker4 | qwen25 | R1 | 27.58 | 26.73 | 9.00 |
| smallthinker4 | qwen25 | R2 | 41.18 | 25.93 | 17.00 |
| smallthinker4 | qwen25 | R3 | 16.73 | 26.20 | 9.00 |
| lfm25 | siglip2 | R6 | 44.18 | 27.27 | 21.00 |
| lfm25 | siglip2 | R1 | 23.66 | 27.33 | 0.00 |
| lfm25 | qwen25 | R4 | 30.46 | 25.80 | 8.00 |
| lfm25 | siglip2 | R2 | 39.61 | 25.13 | 18.00 |
| lfm25 | siglip2 | R3 | 30.07 | 27.60 | 0.00 |
| lfm25 | qwen25 | R6 | 40.39 | 27.33 | 22.00 |
| lfm25 | qwen25 | R5 | 28.63 | 26.40 | 6.00 |
| lfm25 | qwen25 | R1 | 25.36 | 17.07 | 2.00 |
| lfm25 | qwen25 | R2 | 39.48 | 25.13 | 21.00 |
| lfm25 | qwen25 | R3 | 24.97 | 22.40 | 4.00 |
| giga31 | siglip2 | R6 | 43.14 | 28.40 | 24.00 |
| giga31 | siglip2 | R1 | 40.78 | 26.80 | 21.00 |
| giga31 | qwen25 | R4 | 34.77 | 25.87 | 1.00 |
| giga31 | siglip2 | R2 | 49.54 | 26.80 | 25.00 |
| giga31 | siglip2 | R3 | 39.35 | 25.73 | 19.00 |
| giga31 | qwen25 | R6 | 45.10 | 25.53 | 27.00 |
| giga31 | qwen25 | R5 | 47.84 | 26.13 | 26.00 |
| giga31 | qwen25 | R1 | 15.56 | 26.87 | 20.00 |
| giga31 | qwen25 | R2 | 17.25 | 24.73 | 23.00 |
| giga31 | qwen25 | R3 | 16.21 | 26.47 | 24.00 |

«—» означает, что полный результат ещё не получен. Дробь с числом ответов — прогресс, не accuracy. Для OCRBench процент = raw/10; общей средней по разным бенчмаркам нет.
Проверяется exact decoded-RGB overlap со всеми локальными alignment/A1/SFT/DET train images; число совпадений находится в JSON каждого набора. Стандартные наборы не изменяются и совпавшие примеры не удаляются.
Перед оценкой каждого варианта заново проверены SHA checkpoint, все learned tensors и один прежний native VQA ответ с точным совпадением token IDs. Training weights и checkpoint selection не меняются.
Генерация группируется по одинаковой точной длине prefill, максимум8 запросов, без padding. Группировка зафиксирована в протоколе; позиции добавочных Transformer-блоков R1/R3 сохраняются.

[Протокол](PUBLIC_BENCHMARK_PROTOCOL.md) · [JSON](research_results/public_benchmarks_v1/current_metrics.json) · [CSV](research_results/public_benchmarks_v1/comparison.csv).
Отчёт, завершённые predictions, scorer tables и протоколы включены в `sync.sh`; новые веса не создаются. Для продолжающейся серии повторите синхронизацию после появления новых результатов.
