# Публичная оценка финальных R1–R6

Серия `public_full_three_v1`, 29 ноября 2026 года: **30 сохранённых финальных моделей ×3 полных набора =90 оценок, 97950 ответов**. Дополнительного обучения и новых checkpoint нет. Публичные scores не используются для выбора весов: для всех вариантов заранее взят прежний финальный `best`, который разделяет один физический файл с `last`.

## Почему выбраны эти наборы

В таблицах [Qwen2.5-VL Technical Report](https://arxiv.org/html/2502.13923v1), раздел3.3, представлены MMStar, RealWorldQA и OCRBench. [InternVL3](https://arxiv.org/html/2504.10479v1), разделы3.3 и3.6, также оценивает OCRBench и MMStar. Выбраны три разных аспекта работы VLM, с открытыми данными/ответами и оценкой без платного LLM-судьи.

| Набор | Размер | Область | Реальная итоговая метрика |
| --- | ---: | --- | --- |
| RealWorldQA | 765 | Понимание реальных сцен и пространственных отношений | MCQ accuracy, % |
| MMStar | 1500 | Общее мультимодальное восприятие и reasoning | MCQ accuracy, %; категории сохраняются |
| OCRBench | 1000 | OCR, scene/document VQA, извлечение информации, handwritten math | Исходный sum score0..1000; normalized percent=raw/10 |

Все строки каждого набора используются: `limit=None`. Не смешиваем этот прогон с внутренней VQA116, старой512 screening-диагностикой или тестом object detection64. Не рассчитываем среднюю из разных шкал. Совпадение названия бенчмарка не означает воспроизведение чисел исходной статьи: у нас свои trained weights, NF4, preprocessing и generation limits.

## Неизменные данные, prompts и scorers

Используется [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) commit `ed3e918edf4a62e0bf42a2768655e02d45312fef`. Tracked upstream source не меняется. Тексты вопросов, варианты ответа и инструкции предоставляет исходный `dataset.build_prompt`; scoring выполняют исходные `ImageMCQDataset.evaluate` и `OCRBench.evaluate`. MCQ extractor — `exact_matching`, без GPT/другого внешнего judge. Ошибка scorer не подменяется собственной метрикой.

| Набор | Канонический MD5 исходного TSV | SHA256 скачанных данных |
| --- | --- | --- |
| RealWorldQA | `4de008f55dc4fd008ca9e15321dc44b7` | `77ed7d5adff8522a3b6c28d3a3df5830473901c9c2c0768ad5b0b26151813816` |
| MMStar | `e1ecd2140806c1b1bbf54b43372efb9e` | `5b581d485fcfbb0f4c8fc0440fc4ecea17fb4ba1750c6446fd20833070552e95` |
| OCRBench | `e953d98a987cc6e26ef717b61260b778` | `39458e4d42b1107f6646b8e0445769958466a1cb6301528ddb31ad3c5530aa4d` |

Канонический OpenCompass endpoint при подготовке имел истёкший TLS-сертификат. Проверка TLS не отключалась. Использованы побитно совпадающие HTTPS-копии: [RealWorldQA](https://huggingface.co/datasets/uclanlp/OpenVLHarness-Evaluation-Datasets/tree/112b13bb35ae8c792b4252395a569711573ff09c), [MMStar/OCRBench](https://huggingface.co/datasets/mm-eval/VLMEvalKit/tree/8de7b5b9238cdc5384f4ca602a20feae990f44b5). Все MD5 совпали с исходным pinned harness. Delivery URL, original URL, SHA и TLS-профиль записаны в `research_results/public_benchmarks_v1/*.download.json`, полный release — в `data_release.json`.

Изображения сравниваются по decoded RGB SHA со **всеми локальными train-источниками**: A0, A1, основная MM SFT и detection TRAIN. Текстовый SmolTalk не содержит изображений. Совпавшие записи не выбрасываются из стандартного набора; для каждой оценки публикуется число records/unique images с совпадением. Эта проверка не устанавливает отсутствие пересечений с неизвестным предобучением исходных моделей.

## Какие веса загружаются

План [configs/eval/public_benchmark_plan_v1.json](configs/eval/public_benchmark_plan_v1.json) заранее фиксирует все30 run IDs и checkpoint SHA. R1–R3 восстанавливает исходный final detection constructor, R4/R5 — собственный common-pool constructor, R6 — собственный private baseline engine. Это предотвращает случайную загрузку старого recipe вместо финального варианта.

Перед каждым вариантом проверяются прежний passed native proof, совпадение checkpoint SHA, точное восстановление всех сохранённых learned tensors и один прежний VQA116 ответ с совпадением prediction, token IDs и prompt SHA. Проверка загрузки записывается отдельно в `native_loading_and_replay.json`. Она не выдаётся за новую полную внутреннюю оценку. Все параметры затем frozen, gradients отключены, dropout выключен, weight values не меняются.

R1/R3/R4/R5/R6 используют исходную frozen NF4 double-quant LLM и сохранённые FP32 LoRA/новые модули, R2 — полные FP32 master weights с BF16 autocast. Архитектура и число параметров описаны в [RESEARCH_METHODS.md](RESEARCH_METHODS.md).

## Генерация и пакетная обработка

- Seed42, greedy `do_sample=False`, `num_beams=1`, до64 новых токенов, context4096. Переполнение контекста — ошибка; текст, изображения и ответы молча не обрезаются.
- SigLIP2 и Qwen vision+merger остаются frozen. SigLIP2 даёт729 patch tokens; Qwen использует native bounded729 с переменным числом токенов. Alignment MLP frozen. BF16 features до P кэшируются и переиспользуются между языковыми моделями.
- Чтобы сохранить абсолютные sinusoidal позиции добавочных блоков R1/R3, запросы группируются по **одинаковой точной длине prefill**, максимум8. Никакой padding к визуальным Transformer-ветвям не добавляется. Те же правила группировки применены к остальным методам.
- Порядок внутри length bucket стабилен относительно исходных ordinal. Общий journal и scorer table сохраняют исходный порядок dataset. Plan hash, группы ordinal, число токенов и фактический состав каждой generation batch записаны в artifacts; resume повторяет те же группы. Между batch sizes могут существовать обычные численные отличия GPU, поэтому не заявляется битовая эквивалентность произвольному B1-исполнению.
- До финальной серии сделан отдельный частичный B4 pilot для скорости. Его результаты сохранены в `pilot_batch4_v1/`, помечены диагностическими и исключены из итоговой таблицы и выгрузки.

## Выполнение, длительность и хранение

Одна GPU используется Supervisor-очередью, без конкуренции с завершённым обучением. Допускаются **два независимых QLoRA inference workers**; R2 с полными весами получает GPU эксклюзивно. Второй worker запускается только при свободных минимум36GiB GPU и32GiB фактического cgroup host headroom. Это ограничение памяти и числа процессов, а не дополнительное обучение. При перезапуске контроллер распознаёт оставшийся worker по PID/cmdline и не дублирует его.

Код inference зафиксирован SHA в plan, source snapshots сохраняются отдельно. Небольшой cold vision pass на новых изображениях идёт перед текстовой генерацией; для следующих вариантов того же энкодера признаки уже готовы. Первый worker — SmallThinker/SigLIP2/R6, затем остальные малые модели, LFM и GigaChat. По первым полным оценкам уточняется прогноз времени; основной расход —97950 генераций, а не дополнительное обучение.

Каждый ответ сохраняется в durable JSONL с protocol hash. Повторный запуск использует сохранённые ответы. Один вариант остаётся загруженным на все три набора. Все completed cells требуют полного размера набора и успешного исходного scorer. Пустые клетки отчёта — ожидающие/незавершённые оценки, прогресс не превращается в финальную accuracy. При ошибке worker повторяется до трёх раз с теми же weights/protocol, затем ошибка остаётся видимой, очередь продолжает другие варианты.

Перед downloads и генерациями остаётся не менее32GiB свободного диска. Исходные TSV всех трёх наборов занимают около341MiB; extracted images и feature cache хранятся отдельно. Старые30 финальных checkpoint не удаляются и не переписываются.

Таблица [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md), JSON/CSV и progress обновляются CPU-контроллером. В [sync.sh](sync.sh) включены таблица, протокол, configs и metadata, а после завершения отдельного набора — predictions и официальный scorer table. Активный дописываемый JSONL не экспортируется до завершения набора. Benchmark images/feature cache и пилот не копируются; новых весов нет.

Скрипты:

- Данные: `scripts/prepare_public_benchmarks_v1.py`.
- Frozen weight loading и группировка: `src/eval/research_final_benchmark_v1.py`.
- Один вариант: `scripts/run_public_benchmark_model_v1.py`.
- Очередь: `scripts/research_public_benchmark_queue_v1.py`.
- Отчёт: `scripts/report_public_benchmarks_v1.py`.
- После завершения GPU-очереди отдельный CPU-процесс `scripts/finalize_public_benchmarks_v1.py` независимо пересчитает все завершённые scores и обновит оба пакета синхронизации. Ошибка пересчёта не запускает повторную генерацию или обучение.

Основное training-окружение не обновляется: дополнительные зависимости harness живут в `/tmp/research_benchmark_venv`. Проверены исходные MCQ/OCR scorers, восстановление journal, CPU-эквивалентность batched causal visual bank для равных длин, decode cache и отсутствие padding-сдвига в length plan. Unit fixtures не являются benchmark-результатами моделей.

Пересчитать уже завершённые публичные оценки из скачанного пакета, без GPU, весов и изображений, можно из Git-копии проекта с настроенными benchmark-зависимостями:

```bash
python scripts/recompute_public_benchmark_metrics_v1.py --bundle /путь/к/скачанному/пакету
```

Используются сохранённые JSONL и `predictions.xlsx` с вопросами/options/references, исходные классы scorer без constructor-download и новая временная папка, чтобы не переиспользовать старый score cache. Проверяются hashes ответов, полные denominators и все category metrics. Незавершённые клетки пропускаются и не называются пересчитанными.
