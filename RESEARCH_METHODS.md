# Как выполнены эксперименты R1–R6

Описание фактической итоговой матрицы от 28 ноября 2026 года. Источники — код, pinned plans, `resolved_config.json`, trainability audits и размеры тензоров локальных моделей. Ранние диагностические запуски с двумя блоками и старые варианты роутинга не подменяют приведённые здесь методы. Результаты публикуются отдельно в [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md); порядок запуска и история изменений — в [RESEARCH_PIPELINE.md](RESEARCH_PIPELINE.md).

## 1. Матрица моделей и визуальный вход

Языковые базы: `Tiiny/SmallThinker-4BA0.6B-Instruct`, `LiquidAI/LFM2.5-8B-A1B`, `ai-sage/GigaChat3.1-10B-A1.8B-bf16`. Все — исходные текстовые MoE. GPT-OSS исключён по решению пользователя.

**Размер GigaChat 3.1.** Обозначение базы — **10B-A1.8B**. По аудиту фактически загруженной языковой модели: **10.672534 B параметров всего** (10 672 534 016) и **1.825174 B активных параметров на токен** (1 825 174 016), где B = 10⁹. Активный размер включает общие языковые параметры и top-k=4 выбранных эксперта на каждом из 25 MoE-слоёв с 64 routed-экспертами; shared expert сохраняется. Это исходная LLM без vision encoder, MLP-проектора, LoRA и добавленных визуальных блоков; неиспользуемая MTP-ветвь исключена. Размеры после R1–R6 и полная VLM приведены отдельно в разделе 6, точные числа — в [RESEARCH_PARAMETER_COUNTS.json](RESEARCH_PARAMETER_COUNTS.json).

| Метод | Языковая база | Добавленная архитектура | Роутер исходной MoE | Энкодеры / число вариантов |
| --- | --- | --- | --- | --- |
| R1 | Frozen NF4 + языковые LoRA | 4 фиксированных компактных Transformer-блока на каждом MoE-слое | Исходный, frozen | SigLIP2 и Qwen, 6 |
| R2 | Full fine-tuning | Новых блоков и экспертов нет | Исходный, обучается вместе с LLM | SigLIP2 и Qwen, 6 |
| R3 | Frozen NF4 + языковые LoRA | Как R1, плюс индивидуальные text/visual sigmoid gates | Исходный, frozen | SigLIP2 и Qwen, 6 |
| R4 | Frozen NF4 + языковые LoRA | 8 новых FFN-экспертов нативного размера на MoE-слой | Новый `Linear(H,E+8)`, обучается с нуля | Только Qwen, 3 |
| R5 | Frozen NF4 + языковые LoRA | Как R4 | Исходный frozen router + обучаемая LoRA-коррекция logits | Только Qwen, 3 |
| R6 | Frozen NF4 + языковые LoRA | Новых блоков и экспертов нет | Исходный, frozen | SigLIP2 и Qwen, 6 |

Всего **30 конфигураций**: 18 R1/R2/R3, 6 R4/R5 и 6 R6. Это размер матрицы, а не утверждение о завершении всех запусков: текущая готовность отражена в отчёте результатов. Один основной seed=42, повторов на других seeds нет.

Используются frozen vision-only `google/siglip2-so400m-patch14-384` и визуальная часть `Qwen/Qwen2.5-VL-7B-Instruct` вместе с native spatial merger. Языковые веса донора Qwen не входят в нашу VLM. SigLIP2 даёт последовательность 729 patch-токенов размерности 1152. Qwen даёт токены размерности 3584; профиль `qwen_native_bounded_729` ограничивает их число сверху 729, сохраняя native resize/aspect ratio. Число токенов, геометрия и вычислительная стоимость двух энкодеров не объявляются одинаковыми.

Наш alignment-адаптер во всех методах одинаков по типу:

`P: Linear(Dvision,H, bias=True) → GELU → Linear(H,H, bias=True)`.

Проектор имеет FP32 master weights. Он обучен на caption alignment, затем заморожен. Визуальные embeddings после P вставляются в последовательность языковой модели вместе с обычными текстовыми embeddings; исходная LLM обрабатывает оба вида токенов. MLP-проектор, LoRA в LLM и добавленные Transformer/FFN-блоки — три разных компонента.

Feature cache хранит BF16 признаки **до нашего MLP**. На первом обращении к изображению признаки вычисляются frozen энкодером; последующие этапы и методы используют тот же кэш при совпадении preprocessing, pinned revision и fingerprint. Поэтому замена LLM или LoRA не требует заново прогонять изображения через тот же энкодер. При cache hit vision forward не выполняется.

## 2. LoRA: rank, alpha, dropout и охват

Во всех QLoRA-методах R1/R3/R4/R5/R6 используются:

| Настройка | Значение |
| --- | --- |
| LoRA rank `r` | **16** |
| LoRA alpha `α` | **32** |
| Масштаб `α/r` | **2** |
| Dropout языковых LoRA | **0.05** |
| Обучение bias исходных linear | Нет, `bias='none'` |
| База | Frozen 4-bit **NF4**, double quantization |
| Вычисления linear | BF16 |
| Обучаемые LoRA masters | FP32 |
| Формула | `W x + 2 · B(A(dropout(x)))` |

Rank относится к каждой адаптируемой проекции; это не один общий rank на модель. Квантуются поддерживаемые языковые linear/FFN, но не весь граф без исключений: embeddings, output head, routers, vision, MLP и новые обучаемые блоки имеют собственные dtype. NF4 уменьшает число байтов хранения, но не логическое число параметров W.

| База | Фактический охват языковых LoRA |
| --- | --- |
| SmallThinker | Attention `q_proj/k_proj/v_proj/o_proj`; отдельные `up/gate/down` каждого исходного routed FFN. Router `primary_router` исключён. |
| LFM2.5 | Обычные linear вне routed experts, кроме `lm_head` и routers: attention, linear-проекции convolution-блоков и dense FFN. В каждом исходном routed FFN — собственные rank16 факторы для **объединённой `gate_up_proj`** и для `down_proj`. |
| GigaChat3.1 | Обычные attention/MLA, dense и shared-expert linear, кроме output head и router. В каждом исходном routed FFN — rank16 для объединённой `gate_up_proj` и `down_proj`; ordinary targets устанавливаются через scoped PEFT. |

Для LFM/Giga исходный FFN хранится packed, поэтому rank16 над объединённой gate/up проекцией отличается по числу параметров от двух отдельных rank16 адаптеров gate и up. Это учтено в подсчёте. Нативный `kv_lora_rank=512` GigaChat описывает MLA в исходной архитектуре и не является rank обучаемых здесь PEFT-адаптеров.

В **R5** дополнительно обучается router LoRA с **r=16, α=32, scale=2**, **без dropout**, без bias: `A: H→16`, `B: 16→E+8`. Начальное B=0. Это отдельный адаптер к logits router; его параметры не входят в колонку «языковые LoRA». В R4 router — обычный полностью обучаемый linear, LoRA на router нет. R2 вообще не использует LoRA.

Новые FFN R4/R5 и Transformer-ветви R1/R3 обучаются полностью; QLoRA относится к исходной языковой базе. LoRA на вновь добавленные FFN не ставятся.

## 3. Архитектура каждого метода

### R1: четыре фиксированных добавочных Transformer-блока

На **каждом существующем MoE-слое**, а не один раз на всю модель:

`y = NativeMoE(x) + Up(mean_j T_j(Down(x))), j=1..4`.

Исходный MoE вызывается со своим исходным набором экспертов, logits, top-k=4 и weighting; его base weights/router frozen, языковые LoRA обучаются на SFT. Shared expert GigaChat сохраняется. Новая ветвь не занимает ни одного из четырёх исходных слотов.

Общие для четырёх блоков проекции — `Down: H→256`, `Up: 256→H`, обе без bias. Каждый T содержит два affine LayerNorm, causal self-attention с четырьмя heads и Q/K/V/O без bias, FFN `256→1024→256` с bias и GELU. Применяются sinusoidal позиции; ответы при teacher forcing не могут видеть будущие токены. Четыре блока **параллельные**, их вклады усредняются. Это не четыре новых decoder layers на всю LLM и не четыре FFN нативной ширины.

Up инициализирована нулями: новая ветвь первоначально не меняет исходную функцию; первый update обучает выходную проекцию, затем градиенты достигают внутренних блоков. Каждый валидный визуальный токен и текстовый токен после первого изображения проходит все четыре блока. Текст до изображения и полностью текстовые запросы не получают добавочного вклада, T-блоки для таких queries не вызываются. При этом текущая реализация всё равно вычисляет общие Down/Up; это функциональный bypass, без полного пропуска вычислений ветви. Активные queries могут обращаться ко всему валидному причинно доступному контексту.

### R2: полное мультимодальное дообучение исходной LLM

После caption alignment P замораживается, размораживаются все языковые параметры: embeddings, attention/conv, исходные routed/shared FFN, router, нормы и output head с учётом tied weights. Новых экспертов/блоков нет. Это full fine-tuning исходной pretrained LLM, а не обучение случайно инициализированной LLM с нуля. Master weights FP32, BF16 autocast; NF4/языковых LoRA нет.

Выполнен один исходный SFT-проход 3529/56 и финальный DET-проход 3529/56. Дополнительного B4 A1 или второго исходного SFT-прохода в R2 нет. Поэтому бюджет R2 отличается от R1/R3/R4/R5/R6.

### R3: R1 с изучаемыми modality gates

Архитектура как у R1. У **каждого из четырёх блоков на каждом MoE-слое** две обучаемые скалярные sigmoid gates: для текстовых и визуальных токенов. Инициализация обеих вероятностей — 0.9 (`logit(0.9)` как параметр). Source gate масштабирует values контекста по модальности; query gate масштабирует результат для принимающего токена.

Это мягкие постоянные после обучения коэффициенты, а не бинарная top-k маска и не дополнительный router. Они не являются отдельной сетью, зависящей от текущего запроса. Все четыре блока по-прежнему исполняются; маленький gate сам по себе не убирает block weights из активного вычислительного пути. Gates не меняют маршрутизацию исходных экспертов.

### R4: восемь новых FFN в общем top-k, router с нуля

На каждом MoE-слое добавляются восемь новых случайно инициализированных FFN того же размера, что исходный routed expert. SmallThinker: три ReGLU-проекции `up/gate/down`; LFM/Giga: packed gate/up и down с нативной activation. Параметры нового FFN — `3·H·I`, без bias. Новые weights обучаются полностью, FP32 masters.

Исходный router заменён на `Linear(H,E+8,bias=False)` со случайной инициализацией. Исходные correction bias для выбора экспертов обнуляются. Старые и новые эксперты конкурируют за **те же четыре места**: Small/LFM 32→40 кандидатов, Giga 64→72. Нет отдельного visual top-k и нет обязательного добавочного исполнения новых FFN поверх старых четырёх. Любые валидные текстовые и визуальные токены могут выбирать любые FFN; modality masks отсутствуют. Dense layers и shared expert не расширяются.

Frozen исходные FFN и остальные языковые linear дообучаются через языковые LoRA. В A1 языковые LoRA frozen; обучаются новые FFN и router. На SFT/DET обучаются все три группы: новые FFN, router и языковые LoRA.

### R5: восемь новых FFN в общем top-k, router через LoRA

FFN, native top-k и отсутствие масок совпадают с R4. Исходные router weights и native correction bias сохраняются и замораживаются. Расширенные logits:

`logits = concat(W_native x, zeros(8)) + 2 · B(Ax)`.

Поскольку B первоначально нулевая, старые logits сохраняются, а восемь новых начинаются с нуля. Добавление новых кандидатов всё равно может менять top-k и нормировку с самого начала. Native scoring/normalization backbone сохраняются; router вычисляется в FP32. Router residual линейный, GELU/MLP в нём нет. Замороженный исходный router физически остаётся в модели, в отличие от R4.

Только на caption A1 R4/R5 применяется exploration: один из четырёх кандидатов принудительно циклически берётся из восьми новых FFN, чтобы за четыре updates новые эксперты получили обучение. Logits для weighting не подменяются. На SFT, DET и оценке работает чистый общий top-k без forcing. Дополнительного routing/load-balancing loss нет. Диагностика dispatch в артефактах относится к последнему training forward/recompute и не является средним распределением за эпоху.

### R6: QLoRA baseline без добавочных экспертов и router adapters

Native MoE, исходные router и число FFN не меняются. Используется backend `recipe=4q`, который не устанавливает research MoE wrappers. Обучаются только языковые LoRA; vision и P frozen. Визуальные токены проходят обычную последовательность исходной LLM. Проверка trainability запрещает trainable base/router tensors и любые добавленные экспертные wrappers.

В R6 четыре caption A1 updates обучают языковые LoRA, потому что отдельных новых блоков нет. Инициализация — fresh исходная NF4 LLM и fresh LoRA; из предыдущих исследований переносятся только доказанно caption-aligned P. Веса LoRA/FFN/SFT из R1–R5 не переносятся. Оба энкодера исследуются отдельно.

## 4. Данные, этапы и оптимизация

Фиксированная случайная train-подвыборка с seed42, общая между методами. Идентичность источников, RGB/hash dedup, исключения evaluation images и полные targets проверены в dataset releases. Один пример — запись обучения/диалоговый ответ, а не обязательно уникальное изображение.

| Этап | Фактические данные | Updates при effective batch64 | Обучаемые параметры |
| --- | --- | ---: | --- |
| A0, для пары LLM/encoder и профиля NF4 или BF16 | 4096 PixMo caption pairs | 64 | Только P; LLM и vision frozen |
| A1 R1/R3 | Другие 256 captions | 4 | Свежая визуальная ветвь; в R3 также gates; языковые LoRA frozen |
| A1 R4/R5 | Те же 256 captions | 4 | Новые FFN и соответствующий router; языковые LoRA frozen |
| A1 R6 | Те же 256 captions | 4 | Языковые LoRA |
| SFT1 | 1050 VQAv2 +900 TextVQA +600 ChartQA +450 ScienceQA +529 SmolTalk | 56 | Согласно методу |
| SFT2 R1/R3/R4/R5/R6 | Те же 3529 записей, новый shuffle43 | 56 | Те же группы, половина LR |
| Финальный DET, все методы | 450 prompted detection +2550 MM replay +529 SmolTalk | 56 | Согласно методу; P/vision frozen |

В фактически выполненной малой смеси OCR представлен TextVQA, графики — ChartQA, reasoning — ScienceQA. Все перечисленные в раннем большом плане GQA/DocVQA/InfographicVQA/AI2D/A-OKVQA и т. п. не следует объявлять обучающими источниками этих запусков. Alignment alternative LLaVA-558K также не использован вместо PixMo в этой матрице.

A0 ранее выполнен для каждого сочетания LLM/encoder **отдельно с NF4-базой и с BF16-базой**. R1/R3/R4/R5/R6 переиспользуют NF4-aligned P, а R2 — свой BF16-aligned P. У этих двух профилей одинаковы размеры, но различаются значения весов: сравнение SHA всех четырёх P tensors подтвердило различие для всех шести пар. Нельзя утверждать, что R2 и QLoRA-методы начинали с побитно одинакового P. Профили и hashes сохранены в `projector_alignment_profiles` JSON-отчёта.

Переиспользование P проверяется по hashes четырёх tensors, pinned model/vision revisions и cache fingerprint. Извлечение уже обученного P не считается повторным alignment-обучением. R4/R5/R6 стартуют с fresh LLM/LoRA/new branches. R1/R3 финальный DET стартует с лучшего из предыдущих SFT/P1 и P2 по исходной внутренней116, что отражено в `detection_mix_plan_v1.json`; не обязательно с последнего P2. R4/R5/R6 переходят SFT1→SFT2→DET последовательно.

| Параметр оптимизации | R1/R3 | R2 | R4/R5/R6 |
| --- | --- | --- | --- |
| Основной SFT LR | 1e-4 LoRA/блоки; gates R3 1e-3 | 1e-5 full LLM | 1e-4 все trainable группы |
| SFT2 LR | 5e-5 LoRA/блоки; gates 5e-4 | Второго прохода нет | 5e-5 |
| DET LR | 5e-5 LoRA/блоки; gates 5e-4 | 5e-6 | 5e-5 |
| Optimizer | AdamW, FP32 states | `cpu_grad_bnb_paged_adamw8`: FP32 masters, CPU gradient offload, 8-bit paged moments | AdamW FP32, `foreach=False` |
| Weight decay | .01; 0 для bias/norm/gates | .01; 0 для bias/norm | .01 для единой группы trainables |
| Gradient clip | Global norm1.0 | Global norm1.0 с offload-aware clipping | Global norm1.0 |

A0 использует AdamW с LR=1e-3 для P. Caption A1 R1/R3 использует LR=1e-4 для ветви и 1e-3 для gates R3; A1 R4/R5 — 1e-4 для новых FFN/router; A1 R6 — 1e-4 для языковых LoRA. Vision encoder и уже выровненный P в A1/SFT/DET не обучаются.

Общий LR schedule — штатная LambdaLR warmup/cosine: warmup denominator `max(1,int(steps·0.03))`, затем косинус, как в коде. AdamW defaults betas=(0.9,0.999), eps=1e-8. Каждый этап — один проход с fresh optimizer/scheduler; SFT2 представляет warm restart из сохранённых весов, без переноса Adam moments. Контекст max_length=4096; effective batch64 включает последние девять записей в 56-м update. При activation OOM откатываются вся accumulation group, gradients и RNG, microbatch уменьшается; эффективный batch сохраняется. Запуски используют одну доступную GPU, дополнительные seeds/эпохи не добавлялись.

A1 использует caption supervised-token CE. Основной SFT: `0.85·MM_CE +0.15·text_CE`. DET: `0.15·detection_CE +0.70·MM_replay_CE +0.15·text_CE`. У каждого потока свой denominator supervised tokens на целый effective batch. Отсутствующий поток даёт ноль без перенормировки весов.

Detection — генерация JSON с `label` и `bbox_2d`, xyxy integer coordinates в 0..1000 по запросу категории, на небольшой выборке COCO2017. Loss — тот же autoregressive token CE; отдельного IoU/GIoU/DETR matching loss в этих экспериментах нет. Точные разметка и splits описаны в [DETECTION_PIPELINE.md](DETECTION_PIPELINE.md).

## 5. Что означает число общих и активных параметров

**B = 10⁹ логических скалярных параметров**, не гигабайты на диске. `Всего` включает frozen и trainable параметры. `Обучаемых` — только `requires_grad=True` на SFT/DET, без frozen vision/P. LoRA считается в несвёрнутом виде A+B; она добавляет параметры даже при неизменном числе исходных FFN. После folding в dense base параметризация была бы другой, но такой folding в представленных checkpoint не выполнялся.

Для воспроизводимого подсчёта **активных языковых параметров на один токен** используются все non-routed language weights плюс ровно k выбранных routed FFN на каждом MoE-слое. Нормы, routers, dense/shared FFN и уникальные embeddings/output head включены. Tied input/output matrix учитывается один раз. Это архитектурный parameter footprint, а не измеренные FLOPs, объём активаций или число прочитанных строк embedding lookup. Отдельная колонка без embedding/head позволяет видеть отличие от округлённых A0.6B/A1B/A1.8B в названиях моделей; эти рекламные обозначения не заменяют единое правило подсчёта.

Исходная формула, где M — число MoE-слоёв, E — исходное число экспертов, I — ширина одного FFN:

`N_active_base = N_base − M·E·(3HI) + M·k·(3HI)`.

Для R1/R3 к активному размеру на визуальном токене/тексте после изображения добавляются все четыре блока каждого MoE-слоя и активные языковые LoRA. Для text-only запросов результат ветви нулевой, четыре T-блока не вызываются, но общие Down/Up в текущем коде всё равно исполняются: `N_active_text_only = N_active_base + N_active_language_LoRA + M·2Hw`. Эти отдельные значения есть в JSON-полях `text_only_active_min/max`. Параллельная ветвь включается на всех существующих MoE-слоях: 32×4=128 блоков у SmallThinker, 22×4=88 у LFM и 25×4=100 у Giga. Это поясняет, почему добавление «четырёх блоков» заметно в общем размере.

При w=256 один компактный T имеет `12w²+9w = 788736` параметров; вся R1-ветвь — `M·(2Hw +4·788736)`. R3 добавляет ещё `8M` gate logits. Даже gate около нуля не уменьшает активный parameter count, поскольку hard skipping блоков нет.

Для R4/R5 восемь FFN дают общий прирост `M·8·3HI`. **Активных FFN по-прежнему четыре**; новый выбранный FFN заменяет старый слот. Все FFN одного backbone равного размера, поэтому само расширение их банка не добавляет активную FFN-ёмкость на токен. Router R4 заменяет старый, его чистый прирост — `8HM`; trainable router при этом целиком имеет `MH(E+8)` параметров. Router R5 сохраняет исходный W и добавляет `16M(H+E+8)` параметров.

Языковые LoRA есть только у старых routed FFN. В R4/R5 число выбранных старых экспертов зависит от токена. Поэтому ниже приведён **диапазон** активных параметров: от нуля до четырёх старых экспертов на каждом слое; это допустимые архитектурные границы, не измеренное среднее routing. Активные ordinary LoRA и весь dense router участвуют в обеих границах. Padding исключён.

В полной VLM `N_total = N_language_method + N_vision + N_projector`. Vision forward выполняется один раз на изображение при отсутствии cached features, MLP — на визуальных позициях; их нельзя без пояснения прибавлять к активному размеру **каждого генерируемого текстового токена**. Поэтому общая VLM-ёмкость дана отдельно, а активная — для языковой части. SigLIP учитывает загруженную vision-only tower вместе с её head, без donor text tower; Qwen — vision+merger без donor LLM.

Размер баз проверен по реально материализованным full-train audits. SmallThinker safetensors содержат alias `lm_head.weight` для tied embedding — повторный счёт исключён. LFM `expert_bias` и Giga correction bias — buffers, а не параметры. Неиспользуемый auxiliary MTP `model.layers.26.*` GigaChat не входит в native 26-layer causal LM и исключён: исходный checkpoint содержит 0.807215168 B элементов этого дополнительного раздела. Результаты относятся к реально загруженной языковой базе, не ко всему сырому donor файлу.

## 6. Проверенные таблицы размеров

Таблицы вычисляет [scripts/report_research_method_parameters_v1.py](scripts/report_research_method_parameters_v1.py). Он читает только safetensors headers и небольшие JSON-audits, без Torch, GPU, весовых payloads и сетевых запросов. Целые числа и источники находятся в [RESEARCH_PARAMETER_COUNTS.json](RESEARCH_PARAMETER_COUNTS.json). Округление до шести знаков B может скрывать несколько сотен gate-параметров — их точное число дано отдельно.

<!-- BEGIN GENERATED PARAMETER TABLES -->

### Исходные языковые базы

| База | H / FFN width | MoE-слоёв | E / k | Всего, B | Активных, B | Активных без embedding/head, B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmallThinker | 1536 / 768 | 32 | 32 / 4 | 4.035086 | 0.864192 | 0.630818 |
| LFM2.5 | 2048 / 1792 | 22 | 32 / 4 | 8.467856 | 1.685667 | 1.423523 |
| GigaChat3.1 | 1536 / 1280 | 25 | 64 / 4 | 10.672534 | 1.825174 | 1.431172 |

### Добавленные компоненты: точное число параметров

| База | 4 блока + H↔256, R1 | Gates дополнительно, R3 | 8 FFN, R4/R5 | Router: чистый прирост R4 | Router LoRA R5 | Языковые LoRA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmallThinker | 126 124 032 | 256 | 905 969 664 | 393 216 | 806 912 | 118 226 944 |
| LFM2.5 | 92 477 440 | 176 | 1 937 768 448 | 360 448 | 734 976 | 112 394 240 |
| GigaChat3.1 | 98 534 400 | 200 | 1 179 648 000 | 307 200 | 643 200 | 192 571 392 |

### Размер языковой части после каждого метода

Vision encoder и alignment MLP здесь исключены. LoRA учитывается отдельными, несвёрнутыми матрицами. Активность R1/R3 дана для визуального запроса; диапазон R4/R5 — теоретические границы, не наблюдаемое среднее.

| База | Метод | Всего, B | Прирост к исходной LLM, B | Активных на токен, B | Обучаемых на SFT/DET, B |
| --- | --- | ---: | ---: | ---: | ---: |
| SmallThinker | R1 | 4.279437 | 0.244351 | 1.009453 | 0.244351 |
| SmallThinker | R2 | 4.035086 | 0.000000 | 0.864192 | 4.035086 |
| SmallThinker | R3 | 4.279437 | 0.244351 | 1.009453 | 0.244351 |
| SmallThinker | R4 | 5.059676 | 1.024590 | 0.869566–0.883722 | 1.026163 |
| SmallThinker | R5 | 5.060089 | 1.025004 | 0.869980–0.884135 | 1.025004 |
| SmallThinker | R6 | 4.153313 | 0.118227 | 0.883329 | 0.118227 |
| LFM2.5 | R1 | 8.672728 | 0.204872 | 1.797182 | 0.204872 |
| LFM2.5 | R2 | 8.467856 | 0.000000 | 1.685667 | 8.467856 |
| LFM2.5 | R3 | 8.672728 | 0.204872 | 1.797182 | 0.204872 |
| LFM2.5 | R4 | 10.518379 | 2.050523 | 1.691729–1.705065 | 2.051965 |
| LFM2.5 | R5 | 10.518754 | 2.050898 | 1.692103–1.705440 | 2.050898 |
| LFM2.5 | R6 | 8.580250 | 0.112394 | 1.704705 | 0.112394 |
| GigaChat3.1 | R1 | 10.963640 | 0.291106 | 1.950392 | 0.291106 |
| GigaChat3.1 | R2 | 10.672534 | 0.000000 | 1.825174 | 10.672534 |
| GigaChat3.1 | R3 | 10.963640 | 0.291106 | 1.950392 | 0.291106 |
| GigaChat3.1 | R4 | 12.045061 | 1.372527 | 1.841105–1.852165 | 1.374984 |
| GigaChat3.1 | R5 | 12.045397 | 1.372863 | 1.841441–1.852501 | 1.372863 |
| GigaChat3.1 | R6 | 10.865105 | 0.192571 | 1.851857 | 0.192571 |

### Полная VLM: LLM + frozen vision encoder + frozen MLP

SigLIP2 vision-only: **428 225 600** параметров; Qwen vision+merger: **676 550 144** параметров. Текстовая часть донора исключена.

| База | Метод | Всего с SigLIP2, B | Всего с Qwen encoder, B |
| --- | --- | ---: | ---: |
| SmallThinker | R1 | 4.711794 | 4.963854 |
| SmallThinker | R2 | 4.467443 | 4.719503 |
| SmallThinker | R3 | 4.711794 | 4.963855 |
| SmallThinker | R4 | — | 5.744093 |
| SmallThinker | R5 | — | 5.744507 |
| SmallThinker | R6 | 4.585670 | 4.837730 |
| LFM2.5 | R1 | 9.107511 | 9.360816 |
| LFM2.5 | R2 | 8.902639 | 9.155945 |
| LFM2.5 | R3 | 9.107511 | 9.360817 |
| LFM2.5 | R4 | — | 11.206468 |
| LFM2.5 | R5 | — | 11.206842 |
| LFM2.5 | R6 | 9.015034 | 9.268339 |
| GigaChat3.1 | R1 | 11.395997 | 11.648057 |
| GigaChat3.1 | R2 | 11.104891 | 11.356952 |
| GigaChat3.1 | R3 | 11.395997 | 11.648058 |
| GigaChat3.1 | R4 | — | 12.729478 |
| GigaChat3.1 | R5 | — | 12.729814 |
| GigaChat3.1 | R6 | 11.297463 | 11.549523 |

«—»: R4/R5 с SigLIP2 не входили в выполненную матрицу.

| База | MLP для SigLIP2 | MLP для Qwen |
| --- | ---: | ---: |
| SmallThinker | 4 131 840 | 7 867 392 |
| LFM2.5 | 6 557 696 | 11 538 432 |
| GigaChat3.1 | 4 131 840 | 7 867 392 |

<!-- END GENERATED PARAMETER TABLES -->

Пересчитать таблицы на этом сервере или проверить неизменность:

```bash
/venv/main/bin/python -S scripts/report_research_method_parameters_v1.py
/venv/main/bin/python -S scripts/report_research_method_parameters_v1.py --check
```

## 7. Оценка, сравнимость и воспроизведение

После SFT используется внутренняя **VQA116**, single-teacher-reference macro со штатной нормализацией. Она также использовалась для выбора исходного checkpoint R1/R3 перед DET, поэтому не является независимым тестом для такого выбора. Это не официальный VQAv2 consensus score. Detection validation64 используется в финальной оценке, отдельный test64 оценивается после reload: positive-query macro F1@IoU0.5, отдельно negative-query accuracy. Это не COCO AP/mAP.

Дополнительная публичная оценка завершена 29 ноября 2026 года: все 30 финальных конфигураций оценены на полных RealWorldQA (765 примеров), MMStar (1500) и OCRBench (1000), всего 90 оценок и 97 950 ответов. Генерация выполнена на GPU; все 90 результатов независимо пересчитаны исходными scorers по сохранённым ответам и совпали. Данные, splits, SHA, prompts, ограничения генерации и проверка пересечений с локальным train описаны в [PUBLIC_BENCHMARK_PROTOCOL.md](PUBLIC_BENCHMARK_PROTOCOL.md); итоговая таблица — в [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md). Публичные scores не использовались для выбора checkpoint. Квитанция завершения: `research_results/public_benchmarks_v1/finalization.json`.

Финальные checkpoint проходят reload в отдельном GPU-процессе: все learned tensors сравниваются точно, воспроизводятся 8 VQA и 8 detection validation генераций, оценивается detection test64. Эти восемь replay probes не следует называть полным независимым повтором VQA116. Все 116 исходных ответов и scores сохранены для пересчёта метрики.

Сравнение методов должно учитывать разные число/тип параметров и training budget. R2 имеет один основной SFT-проход; у остальных есть короткий A1 и два прохода. R1/R3 DET инициализирован по лучшей внутренней оценке предыдущих проходов, R4/R5/R6 — последовательно из SFT2. A0 использует одинаковую caption-выборку, но NF4-aligned P у QLoRA-методов отличается от BF16-aligned P у R2. R6 в A1 обучает LoRA, тогда как R1/R3/R4/R5 — новые модули. Это реальные различия протокола, а не одинаковые условия во всём, кроме одного переключателя.

Сохраняются model-only best/last с одним физическим final state; consumed промежуточные веса удаляются только после независимого proof преемника. Optimizer states и архив каждой эпохи не сохраняются. Для воспроизведения нужны исходная pinned LLM, соответствующий frozen encoder, MLP и method weights из checkpoint, указанные configs и evaluation assets. Размер сохранённого adapter checkpoint не равен общему размеру получившейся VLM.

Основные источники:

- R1/R3: [research_additive_visual_v1.py](src/model/research_additive_visual_v1.py), [research_additive_runner_v1.py](src/utils/research_additive_runner_v1.py), [fixed_capacity_eval_plan_v5.json](configs/research/fixed_capacity_eval_plan_v5.json).
- R2 и native loading/LoRA scopes: [run_research_stage.py](scripts/run_research_stage.py), [research_quantization.py](src/model/research_quantization.py), [research_giga_peft.py](src/model/research_giga_peft.py), [research_optim.py](src/utils/research_optim.py).
- Общий финальный DET R1–R3: [detection_mix_plan_v1.json](configs/research/detection_mix_plan_v1.json), [research_detection_training_v1.py](src/utils/research_detection_training_v1.py).
- R4/R5: [research_common_pool_v1.py](src/model/research_common_pool_v1.py), [research_common_pool_training_v1.py](src/utils/research_common_pool_training_v1.py), [common_pool_plan_v1.json](configs/research/common_pool_plan_v1.json).
- R6: [research_qlora_baseline_v1.py](src/utils/research_qlora_baseline_v1.py), [qlora_baseline_plan_v1.json](configs/research/qlora_baseline_plan_v1.json).

Pinned revisions: SmallThinker `a24932bb880c85c04c794283202a9194b1b42709`; LFM `dd83f5cb02aa2938b66bba9a9998d38d0517c1f3`; Giga `189fff27a1dee68473960c3d5bca53e0e07a3191`; SigLIP2 `e8e487298228002f3d8a82e0cd5c8ea9c567f57f`; Qwen donor `cc594898137f460bfe9f0759e9844b3ce807cfb5`. Plan/config source hashes определяют конкретную реализацию; этот документ не меняет обучающие настройки или численные исходники работающей очереди.

## Проверка маршрутизации GigaChat3.1 + Qwen2.5-VL для R3 и R5

Для сравнения оставили прежние идентификаторы R3 и R5. Каждая строка результатов имеет дополнительное поле ревизии и SHA родителя. У R3 испытываем обучаемый модальный prior до softmax в каждом из четырёх визуальных блоков и мягкое перераспределение вклада нативной и визуальной ветвей после появления картинки. У R5 калибруем scores восьми добавленных экспертов относительно четвёртого нативного эксперта на тренировочных запросах. Сравниваем единый порог со смещением, которое зависит от скрытого вектора токена. Метки модальности нужны для оценки последнего на восьми обучающих парах. При инференсе оба типа токенов проходят общий top-4. Обновляем последние четыре MoE-слоя и сравниваем с исходными весами и с тем же бюджетом дообучения по старой формуле. По воспроизводимому решению для каждого R выбирается ревизия для инференса. [Протокол](research_results/route_refinement_v1/protocol.json) · [Результаты и контрольные прогоны](research_results/ROUTE_REFINEMENT_RESULTS.md)
