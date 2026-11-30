"""Re-score direct image interventions, compare to both parents and publish a verified report."""

import argparse
import csv
from collections import Counter
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import read, atomic, rows, sha
from scripts.report_image_grounding_v1 import paired_effect, detection_diagnostics, frame_rule
from scripts.report_grounded_continuation import write_csv, pair_row
from src.eval.research_detection_v1 import aggregate, score_record

RESULTS = ROOT / "research_results"
OUT = RESULTS / "direct_grounding_v1"
TEACH = RESULTS / "grounded_continuation_v1"
OLD = RESULTS / "image_grounding_v1"
RUN = ROOT / "runs/research/direct_grounding_v1"
REPORT = RESULTS / "DIRECT_GROUNDING_RESULTS.md"
METHODS = ("R2", "R5", "R6")
MODES = ("correct", "shuffled", "text_only")


def accuracy(values, det=False):
    return (
        aggregate([r["detection_score"] for r in values])["primary_score"]
        if det
        else 100 * np.mean([r["score"] for r in values])
    )


def ordered(path):
    return sorted(rows(path), key=lambda r: r["ordinal"])


def build():
    from scripts.prepare_public_benchmarks_v1 import setup_data
    from scripts.run_image_grounding_v1 import score_public

    build_data, _ = setup_data()
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

    datasets = {n: build_data(n) for n in ("RealWorldQA", "MMStar")}
    protocol=read(OUT/"protocol.json")
    assert sha(OUT/"fresh_test.json")==protocol["hashes"]["fresh_test.json"]
    fresh_manifest=read(OUT/"fresh_test.json")
    assert len(fresh_manifest)==protocol["new_test_pairs"]==200
    assert len({image for pair in fresh_manifest for image in pair["images"]})==400
    summary = []
    dets = []
    examples = []
    details = {}
    proofs = {}
    realworld_gains = {}
    categories = []
    choices = []
    channels = []
    for method in METHODS:
        directory = OUT / method
        selected = read(directory / "selection.json")
        weight = RUN / method / "best.pt"
        if sha(weight) != selected["sha256"]:
            raise ValueError("Best weights changed")
        proofs[str(weight.relative_to(ROOT))] = dict(
            sha256=selected["sha256"], bytes=weight.stat().st_size, parent=selected["parent"]
        )
        checks = read(directory / "input_check.json")
        assert [v["visual_tokens"] for v in checks] == [66, 66, 0]
        assert all(
            v["question_suffix_exact"] and v["image_derived_text_tokens"] == 0 for v in checks
        )
        assert len({v["prompt_sha256"] for v in checks}) == 1
        assert (
            len({v["visual_input_sha256"] for v in checks}) == 3
            and checks[2]["visual_input_sha256"] is None
        )
        for test, manifest in [
            ("internal_pairs", TEACH / "test.json"),
            ("fresh_pairs", OUT / "fresh_test.json"),
        ]:
            raw = read(directory / (test + ".json"))["rows"]
            pairs = read(manifest)
            assert [(v["id"], v["image"]) for v in raw] == [
                (i, h) for p in pairs for i, h in zip(p["ids"], p["images"])
            ]
            assert len({r["image"] for r in raw}) == len(raw)
            for r in raw:
                assert r["correct"] == int(r["prediction"].strip() == r["target"]) and r[
                    "shuffled"
                ] == int(r["foreign_prediction"].strip() == r["target"])
            summary.append(
                pair_row(
                    method,
                    test,
                    *[[r[k] for r in raw] for k in ("correct", "shuffled")],
                    [r["pair"] for r in raw],
                )
            )
        mixed = read(directory / "fresh_channel_ablation.json")["rows"]
        fresh_answers = read(directory / "fresh_pairs.json")["rows"]
        assert [(a["id"], a["target"], a["image"]) for a in mixed] == [
            (a["id"], a["target"], a["image"]) for a in fresh_answers
        ]
        projected = [int(a["prediction"].strip() == a["target"]) for a in mixed]
        semantic = [int(a["foreign_prediction"].strip() == a["target"]) for a in mixed]
        channels.append(
            dict(
                method=method,
                projector_only_right=100 * np.mean(projected),
                semantic_only_right=100 * np.mean(semantic),
                **paired_effect(semantic, projected, [a["pair"] for a in mixed]),
            )
        )
        for name in ("RealWorldQA", "MMStar", "detection_test64"):
            refs = read(OLD / "data" / (name + ".json"))["records"]
            perm = read(OLD / "permutations" / (name + ".json"))["rows"]
            detection = name == "detection_test64"
            if not detection:
                assert list(map(str, datasets[name].data["index"])) == [
                    str(r["index"]) for r in refs
                ]
            conditions = {}
            for mode in MODES:
                sub = directory / "public" / name / mode
                pp = sub / "predictions.jsonl"
                raw = ordered(pp)
                proto = read(sub / "protocol.json")
                protocol_sha = sha(sub / "protocol.json")
                assert proto["weights"] == selected["sha256"] and proto["data_sha256"] == sha(
                    OLD / "data" / (name + ".json")
                )
                assert (
                    proto["permutation_sha256"] == sha(OLD / "permutations" / (name + ".json"))
                    and sha(pp) == read(sub / "summary.json")["sha256"]
                )
                assert len(raw) == len(refs)
                for i, (a, r) in enumerate(zip(raw, refs, strict=True)):
                    h = (
                        refs[perm[i]["target_ordinal"]]["image"]["rgb_sha256"]
                        if mode == "shuffled"
                        else r["image"]["rgb_sha256"]
                        if mode == "correct"
                        else None
                    )
                    assert (a["ordinal"], a["index"], a["text_sha256"], a["input_image"]) == (
                        i,
                        r["index"],
                        r["text_sha256"],
                        h,
                    )
                    assert a["source_image"] == r["image"]["rgb_sha256"] and (
                        mode != "shuffled" or h != a["source_image"]
                    )
                    assert (
                        a["visual_tokens"] == (0 if mode == "text_only" else 66)
                        and not a["image_derived_text_tokens"]
                    )
                    assert a["protocol_sha256"] == protocol_sha and a[
                        "native_text_only_verified"
                    ] == (mode == "text_only")
                    if detection:
                        assert a["detection_score"] == score_record(r["record"], a["prediction"])
                    else:
                        opt = extract_answer_from_item(
                            None,
                            dict(
                                question=r["question"], prediction=a["prediction"], **r["options"]
                            ),
                            dataset_name=name,
                        )["opt"]
                        assert opt == a["choice"] and a["score"] == int(opt == r["answer"])
                if not detection:
                    with tempfile.TemporaryDirectory() as tmp:
                        official = score_public(
                            datasets[name], refs, dict(enumerate(raw)), Path(tmp), name
                        )
                    atomic(sub / "official_score.json", official)
                conditions[mode] = raw
            c, s, t = (conditions[m] for m in MODES)
            if detection:
                idx = [i for i, r in enumerate(c) if r["detection_score"]["target_count"]]
                scores = [[r[i]["detection_score"]["iou50"]["f1"] for i in idx] for r in (c, s)]
                row = pair_row(method, name, *scores, [c[i]["source_image"] for i in idx])
                a = aggregate([v["detection_score"] for v in c])
                b = aggregate([v["detection_score"] for v in s])
                rule_scores = [score_record(r["record"], frame_rule(r["question"])) for r in refs]
                rule = aggregate(rule_scores)
                vs_rule = paired_effect(
                    scores[0],
                    [rule_scores[i]["iou50"]["f1"] for i in idx],
                    [c[i]["source_image"] for i in idx],
                )
                dets.append(
                    dict(
                        **row,
                        text_only=accuracy(t, True),
                        json_valid=a["JSON_and_coordinate_valid_rate"],
                        negatives_correct=sum(x["detection_score"]["negative_correct"] for x in c),
                        shuffled_json_valid=b["JSON_and_coordinate_valid_rate"],
                        full_frame_F1=rule["primary_score"],
                        vs_full_frame_pp=vs_rule["difference_pp"],
                        vs_full_frame_lo=vs_rule["ci95_low"],
                        vs_full_frame_hi=vs_rule["ci95_high"],
                    )
                )
                details[method] = {m: detection_diagnostics(refs, conditions[m]) for m in MODES}
                continue
            cs, ss, ts = [np.array([r["score"] for r in mode]) for mode in (c, s, t)]
            constant_b = 100 * np.mean([r["answer"] == "B" for r in refs])
            for mode, answers in conditions.items():
                counts = Counter(a["choice"] for a in answers)
                valid = sum(a["choice"] in r["options"] for a, r in zip(answers, refs, strict=True))
                choices.append(
                    dict(
                        method=method,
                        dataset=name,
                        condition=mode,
                        n=len(answers),
                        valid_percent=100 * valid / len(answers),
                        constant_B_percent=constant_b,
                        **{letter: counts[letter] for letter in ("A", "B", "C", "D", "Z")},
                    )
                )
            cluster = [a["source_image"] for a in c]
            row = pair_row(method, name, cs, ss, cluster)
            if name == "MMStar":
                labels = np.asarray(datasets[name].data["category"])
                for category in sorted(set(labels)):
                    group = np.flatnonzero(labels == category)
                    categories.append(
                        dict(
                            category=category,
                            **pair_row(
                                method, name, cs[group], ss[group], [cluster[i] for i in group]
                            ),
                        )
                    )
            text_effect = paired_effect(cs, ts, cluster)
            row.update(
                text_only=accuracy(t),
                vs_text_pp=text_effect["difference_pp"],
                vs_text_lo=text_effect["ci95_low"],
                vs_text_hi=text_effect["ci95_high"],
            )
            for tag, root in [
                ("original", OLD / "models" / method),
                ("lexical", TEACH / method / "public"),
            ]:
                ac, ass = [
                    ordered(root / name / m / "predictions.jsonl") for m in ("correct", "shuffled")
                ]
                assert (
                    [r["index"] for r in ac] == [r["index"] for r in c] == [r["index"] for r in ass]
                )
                oldc, olds = [np.array([v["score"] for v in r]) for r in (ac, ass)]
                change = paired_effect(cs - ss, oldc - olds, cluster)
                row.update(
                    {
                        tag + "_correct": 100 * oldc.mean(),
                        tag + "_shuffled": 100 * olds.mean(),
                        tag + "_gain_change": change["difference_pp"],
                        tag + "_gain_change_lo": change["ci95_low"],
                        tag + "_gain_change_hi": change["ci95_high"],
                    }
                )
            row.update(
                changed_choice=100 * np.mean([a["choice"] != b["choice"] for a, b in zip(c, s)]),
                right_to_wrong=int(np.sum((cs == 1) & (ss == 0))),
                wrong_to_right=int(np.sum((cs == 0) & (ss == 1))),
            )
            summary.append(row)
            if name == "RealWorldQA":
                realworld_gains[method] = (cs - ss, cluster)
                for a, b in ((1, 0), (0, 1)):
                    indices = np.flatnonzero((cs == a) & (ss == b))
                    if len(indices):
                        i = int(indices[0])
                        question = " ".join(refs[i]["question"].split()).replace("|", r"\|")
                        examples.append(
                            f"| {method} | {refs[i]['index']} | {question} | {refs[i]['answer']} | {c[i]['choice']} | {s[i]['choice']} |"
                        )
    assert realworld_gains["R5"][1] == realworld_gains["R6"][1]
    contrast = paired_effect(
        realworld_gains["R5"][0], realworld_gains["R6"][0], realworld_gains["R5"][1]
    )
    write_csv(OUT / "r5_minus_r6.csv", [dict(dataset="RealWorldQA", **contrast)])
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "mmstar_categories.csv", categories)
    write_csv(OUT / "answer_choices.csv", choices)
    write_csv(OUT / "channel_ablation.csv", channels)
    write_csv(OUT / "detection.csv", dets)
    atomic(OUT / "detection_errors.json", details)
    atomic(OUT / "weights.json", proofs)
    public = [r for r in summary if r["dataset"] in datasets]
    proven = [r for r in public if r["ci95_low"] > 0]
    fresh = [r for r in summary if r["dataset"] == "fresh_pairs"]
    with (RESULTS / "qwen_image_grounding_v1/paired_effects.csv").open() as source:
        native = {
            r["dataset"]: float(r["difference_pp"])
            for r in csv.DictReader(source)
            if r["comparison"] == "correct_minus_shuffled"
        }
    lines = [
        "# Использует ли GigaChat непрерывные признаки изображения?",
        "",
        "На свежей выборке GQA выигрыш правильного изображения над чужим составил "
        + ", ".join(f"{r['method']} {r['difference_pp']:+.2f}" for r in fresh)
        + " п.п. "
        + f"На двух полных публичных наборах правильное изображение повысило точность в {len(proven)} из шести сравнений с номинальным 95%-м интервалом выше нуля. "
        + " ".join(
            f"{r['method']} на {r['dataset']} даёт {r['difference_pp']:+.2f} п.п." for r in proven
        ) + " Интервал включает ноль у " + ", ".join(f"{r['method']} на {r['dataset']}" for r in public if r['ci95_low'] <= 0 <= r['ci95_high']) + ".",
        "",
        "В прямой версии все зависимые от фотографии входы — вещественные векторы адаптера. Языковая часть получает тот же текст вопроса и вариантов при смене картинки. На реальном входе измерены 66 визуальных позиций и ноль словесных подсказок от изображения. В режиме только с текстом число визуальных позиций равно нулю.",
        "",
        "| Модель | Набор | N | Своя, % | Чужая, % | Разность, п.п. [95% интервал] | Только текст, % |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        txt = f"{r['text_only']:.2f}" if "text_only" in r else "—"
        lines.append(
            f"| {r['method']} | {r['dataset']} | {r['n']} | {r['correct']:.2f} | {r['shuffled']:.2f} | {r['difference_pp']:+.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] | {txt} |"
        )
    lines += [
        "",
        "На fresh_pairs взяты 200 непересекающихся пар из официального GQA validation. В каждой паре одинаковы вопрос и порядок двух вариантов, а эталоны противоположны. Постоянный допустимый ответ даёт 50%. Оценена буква первого свободно сгенерированного токена. internal_pairs — прежние 96 диагностических пар из GQA train. Это специально парные срезы, официальная полная точность GQA здесь не оценивается.",
        "",
        "На RealWorldQA и MMStar оценены все вопросы по закреплённому VLMEvalKit. Публичные наборы и их прежние агрегаты использовались в предыдущих исследованиях. Свежие пары были зафиксированы до подбора весов. Их RGB исключены из нового обучения. Веса выбирались только по GQA dev. Парный bootstrap использует 20 000 выборок по исходным изображениям или целым парам GQA. Интервалы относятся к фиксированным весам и одной перестановке, без поправки на множественность.",
        "",
        "В MMStar каждая из шести официальных категорий включает 250 вопросов. Для разбора переноса на виды задач сохранены все шесть категорий для каждого метода. [Результаты по категориям](direct_grounding_v1/mmstar_categories.csv).",
        "",
        "Постоянный ответ B по реальным эталонам даёт "
        + ", ".join(
            f"{next(r['constant_B_percent'] for r in choices if r['dataset'] == name):.2f}% на {name}"
            for name in ("RealWorldQA", "MMStar")
        )
        + ". Это ориентир для абсолютной точности. Выигрыш от соответствия фотографии вопросу измерен отдельно. [Доля допустимых вариантов и частоты букв](direct_grounding_v1/answer_choices.csv).",
        "",
        "## Сравнение трёх стадий",
        "",
        "| Модель | Набор | Точность на правильном изображении, исходная / с подсказками / прямая | Выигрыш от изображения, исходная / с подсказками / прямая, п.п. | Изменение выигрыша прямой относительно исходной, п.п. [95% интервал] |",
        "|---|---|---:|---:|---:|",
    ]
    for r in public:
        lines.append(
            f"| {r['method']} | {r['dataset']} | {r['original_correct']:.2f} / {r['lexical_correct']:.2f} / {r['correct']:.2f} | {r['original_correct'] - r['original_shuffled']:+.2f} / {r['lexical_correct'] - r['lexical_shuffled']:+.2f} / {r['difference_pp']:+.2f} | {r['original_gain_change']:+.2f} [{r['original_gain_change_lo']:.2f}, {r['original_gain_change_hi']:.2f}] |"
        )
    lines += [
        "",
        "| Модель | Набор | Правильное изображение минус только текст, п.п. [95% интервал] | Изменился выбор, % | Верно → неверно при подмене | Неверно → верно |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in public:
        lines.append(
            f"| {r['method']} | {r['dataset']} | {r['vs_text_pp']:+.2f} [{r['vs_text_lo']:.2f}, {r['vs_text_hi']:.2f}] | {r['changed_choice']:.2f} | {r['right_to_wrong']} | {r['wrong_to_right']} |"
        )
    validation = []
    for method in METHODS:
        selected_step = read(OUT / method / "selection.json")["step"]
        first, best = [read(OUT / method / f"dev_{step}.json") for step in (0, selected_step)]
        validation.append(
            f"{method} {100 * (first['correct'] - first['shuffled']):.2f} → {100 * (best['correct'] - best['shuffled']):.2f} п.п. (шаг {selected_step})"
        )
    lines += [
        "",
        f"На одних и тех же вопросах RealWorldQA разность выигрышей R5 минус R6 составила {contrast['difference_pp']:+.2f} п.п. "
        f"[{contrast['ci95_low']:.2f}, {contrast['ci95_high']:.2f}]. [Парное сравнение](direct_grounding_v1/r5_minus_r6.csv).",
        "",
        f"На тех же подменах готовая Qwen2.5-VL-7B-Instruct с языковой частью в NF4 показала выигрыш {native['RealWorldQA']:.2f} п.п. на RealWorldQA и {native['MMStar']:.2f} п.п. на MMStar. [Контроль исходной Qwen](QWEN_IMAGE_GROUNDING_RESULTS.md).",
        "",
        "## Какие зрительные признаки влияют на ответ",
        "",
        "На тех же 400 отложенных изображениях отдельно подменяли два типа численных векторов. Один тип выдаёт MLP от исходных признаков Qwen. Другой кодирует мягкие распределения по зрительным объектам и атрибутам. В каждой строке одна ветвь получает правильную картинку, вторая — парную чужую. Шестнадцать позиционных векторов одинаковы для обеих картинок.",
        "",
        "| Модель | Правильный кадр только у MLP, % | Только у семантической ветви, % | Разность в пользу семантической ветви, п.п. [95% интервал] |",
        "|---|---:|---:|---:|",
        *[
            f"| {r['method']} | {r['projector_only_right']:.2f} | {r['semantic_only_right']:.2f} | {r['difference_pp']:+.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] |"
            for r in channels
        ],
        "",
        "Этот диагностический контроль подаёт противоречащие друг другу признаки уже обученной модели. Он показывает вклад канала при таком конфликте. [Парные результаты](direct_grounding_v1/channel_ablation.csv).",
        "",
        "## Метод",
        "",
        "На GQA dev выигрыш от правильной картинки сразу после инициализации численного адаптера и у выбранных весов составил "
        + ", ".join(validation)
        + ". Эту выборку использовали для выбора шага. Независимая проверка дана выше на 400 новых изображениях.",
        "",
        "Основа всех трёх вариантов — исходная GigaChat3.1 10B-A1.8B, 10,673 млрд параметров всего и 1,825 млрд активных на токен, и зрительная башня Qwen2.5-VL. Первоначальный MLP усиливал общий компонент разных изображений. Нормализация и дополнительное обучение одного MLP дали небольшой или нулевой выигрыш на парных вопросах. В промежуточной модели наиболее действенным оказался канал словесных описаний содержимого. [Аудит моста и контроль каналов](GROUNDING_REPAIR_RESULTS.md).",
        "",
        "Новый адаптер получает сетку 4×4 замороженных признаков Qwen. В каждой клетке центрированный MLP даёт один вектор, а обученная на объектах и атрибутах зрительная сеть даёт непрерывное распределение по 1 181 признаку. Плотная матрица переводит это распределение в два вектора. Добавлены обучаемые позиции 16 клеток и два глобальных вектора. Веса матрицы при инициализации получили информацию из словарных эмбеддингов названий объектов. При применении чекпойнта используется только численная сеть, без генерации названий или вызова текстового донора.",
        "",
        "Каждый вариант прошёл 256 обновлений AdamW с одним seed. На шаг брали восемь пар с противоположными ответами и три открытых примера, в том числе прежние VQA и детекцию. Дополнительные пары проверяли взаимное положение объектов по координатам GQA train. Обучались проектор, семантическая матрица, позиции и LoRA q/o восьми верхних слоёв, ранг 16, alpha 32. Всего обновлялось 13 486 080 параметров. Учитель передавал мягкие распределения по буквам только для обучающих примеров, на которых он выбрал верный ответ. Обучение также учитывало ошибку по эталонам и парную ошибку по изображениям. Веса исходной языковой модели, её роутеров, экспертов и зрительного энкодера были зафиксированы.",
        "",
        "## Детекция",
        "",
        "| Модель | F1 своя / чужая / только текст | Разность, п.п. [95% интервал] | Валидные JSON и координаты, % | Пустые ответы на отрицательных, из 8 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in dets:
        lines.append(
            f"| {r['method']} | {r['correct']:.2f} / {r['shuffled']:.2f} / {r['text_only']:.2f} | {r['difference_pp']:+.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] | {r['json_valid']:.2f} | {r['negatives_correct']} |"
        )
    lines += [
        "",
        "| Модель | Ошибка формата или диапазона, из 64 | Пусто на положительном запросе | Нет нужного класса | Класс есть, все рамки ниже IoU 0,5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        counts = details[method]["correct"]["counts"]
        invalid = sum(
            counts[k]
            for k in ("invalid_JSON_syntax", "invalid_schema", "invalid_coordinate_range_or_order")
        )
        lines.append(
            f"| {method} | {invalid} | {counts['empty_on_positive']} | {counts['wrong_class_no_target_label']} | {counts['correct_class_wrong_coordinates']} |"
        )
    lines += [
        "",
        f"На test64 штатный macro F1@IoU0.5 рассчитан по 56 положительным запросам. Правило одной рамки на весь кадр набирает {dets[0]['full_frame_F1']:.2f}. [Сравнение с правилом и интервалы](direct_grounding_v1/detection.csv). [Ошибки формата, класса и геометрии](direct_grounding_v1/detection_errors.json).",
        "",
        "## Примеры RealWorldQA",
        "",
        "| Модель | ID | Вопрос | Эталон | Со своей | С чужой |",
        "|---|---|---|---|---|---|",
        *examples,
        "",
        "Для каждого направления приведён первый пример в исходном порядке. Частота смены варианта показывает чувствительность ответа. Выигрыш в точности зависит от разности между числом переходов двух направлений. [Итоговый CSV](direct_grounding_v1/summary.csv).",
        "",
        "Для воспроизведения доступны [команды](direct_grounding_v1/commands.sh), [протокол](direct_grounding_v1/protocol.json), [выбранные веса](direct_grounding_v1/weights.json) и [пример журнала GPU для R6](direct_grounding_v1/R6/public/RealWorldQA/correct/predictions.jsonl).",
        "",
        "~~~bash",
        'python scripts/infer_grounded_continuation.py --continuous --method R6 --image photo.jpg --question "What is visible in the photo?"',
        "~~~",
        "",
        "## Формулировки для статьи",
        "",
        "1. При одинаковом вопросе и противоположных эталонах для двух изображений выигрыш от правильного кадра "
        f"на новом срезе GQA составил от {min(r['difference_pp'] for r in fresh):+.2f} до {max(r['difference_pp'] for r in fresh):+.2f} п.п. "
        "Все три адаптации использовали непрерывный визуальный вход.",
        f"2. На RealWorldQA и MMStar номинальный парный интервал полностью лежал выше нуля для {len(proven)} из шести сочетаний модели и набора. "
        "Оценки относятся к трём конфигурациям одной языковой базы с одним зрительным энкодером и одним обучающим seed.",
        f"3. На 56 положительных запросах локализации лучший из трёх адаптеров достиг {max(r['correct'] for r in dets):.2f} macro F1@IoU0.5. "
        f"Правило одной рамки на весь кадр получило {dets[0]['full_frame_F1']:.2f} на тех же запросах.",
    ]
    smoke = OUT / "single_image_smoke.json"
    if smoke.is_file():
        entry = read(smoke)
        assert entry["selected_sha256"] == read(OUT / entry["method"] / "selection.json")["sha256"]
        assert (
            not entry["pooled_cache_hit"]
            and entry["visual_tokens"] == 66
            and entry["image_derived_text_tokens"] == 0
        )
        where = lines.index("## Формулировки для статьи")
        review = ""
        if (
            entry["RGB_sha256"]
            == "a25d075d1e8d3cc522c81f00b46042d0ce2749175176dcf8405c89f5f16dd9c2"
        ):
            review = f"На проверенном скриншоте показаны три результата поиска триммера для бороды. На общий вопрос о содержимом R6 ответил «{entry['answer']}». "
        lines[where:where] = [
            "Отдельный запуск CLI кодировал изображение, для которого в кэше ещё не было признаков, и получил ответ на открытый вопрос. "
            + review
            + "Качество открытых ответов в этой серии количественно не оценивалось. "
            "[Вход и дословный ответ](direct_grounding_v1/single_image_smoke.json).",
            "",
        ]
    REPORT.write_text("\n".join(lines) + "\n")
    receipt = verify(ROOT, check_receipt=False)
    atomic(OUT / "report_validation.json", dict(status="passed", **receipt))


def verify(root, check_receipt=True):
    out = root / "research_results" / OUT.name
    md = out.parent / REPORT.name
    with (out / "summary.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 12 and len({(r["method"], r["dataset"]) for r in table}) == 12
    for r in table:
        base = out / r["method"]
        name = r["dataset"]
        n = int(r["n"])
        if name in ("internal_pairs", "fresh_pairs"):
            data = read(base / (name + ".json"))["rows"]
            assert len(data) == n
            scores = [
                [int(x[field].strip() == x["target"]) for x in data]
                for field in ("prediction", "foreign_prediction")
            ]
            values = [100 * np.mean(v) for v in scores]
            clusters = [x["pair"] for x in data]
        else:
            values = []
            scores = []
            for k in MODES:
                folder = base / "public" / name / k
                path = folder / "predictions.jsonl"
                data = ordered(path)
                assert len(data) == n and sha(path) == read(folder / "summary.json")["sha256"]
                assert [a["ordinal"] for a in data] == list(range(n))
                if k == "correct":
                    clusters = [a["source_image"] for a in data]
                else:
                    assert clusters == [a["source_image"] for a in data]
                scores.append([int(a["choice"] == a["target"]) for a in data])
                value = 100 * np.mean(scores[-1])
                assert abs(read(folder / "official_score.json")["accuracy_percent"] - value) < 1e-8
                assert abs(float(r[k]) - value) < 1e-8
                values.append(value)
        effect = paired_effect(scores[0], scores[1], clusters)
        assert all(
            abs(float(r[key]) - effect[key]) < 1e-8
            for key in ("difference_pp", "ci95_low", "ci95_high")
        )
        if len(scores) == 3:
            text_effect = paired_effect(scores[0], scores[2], clusters)
            assert all(
                abs(float(r[column]) - text_effect[key]) < 1e-8
                for column, key in (
                    ("vs_text_pp", "difference_pp"),
                    ("vs_text_lo", "ci95_low"),
                    ("vs_text_hi", "ci95_high"),
                )
            )
        assert all(abs(a - float(r[k])) < 1e-8 for a, k in zip(values, ("correct", "shuffled")))
        snippet = f"| {r['method']} | {name} | {n} | {values[0]:.2f} | {values[1]:.2f} | {float(r['difference_pp']):+.2f} [{float(r['ci95_low']):.2f}, {float(r['ci95_high']):.2f}] |"
        assert snippet in md.read_text()
    with (out / "detection.csv").open() as f:
        det_table = list(csv.DictReader(f))
    assert sorted(r["method"] for r in det_table) == sorted(METHODS)
    references = read(root / "research_results/image_grounding_v1/data/detection_test64.json")[
        "records"
    ]
    for r in det_table:
        for mode in MODES:
            folder = out / r["method"] / "public/detection_test64" / mode
            path = folder / "predictions.jsonl"
            assert sha(path) == read(folder / "summary.json")["sha256"]
            raw = ordered(path)
            scores = [
                score_record(ref["record"], a["prediction"])
                for ref, a in zip(references, raw, strict=True)
            ]
            assert len(scores) == 64 and all(s == a["detection_score"] for s, a in zip(scores, raw))
            assert abs(aggregate(scores)["primary_score"] - float(r[mode])) < 1e-8
        assert (
            f"| {r['method']} | {float(r['correct']):.2f} / {float(r['shuffled']):.2f} / {float(r['text_only']):.2f} |"
            in md.read_text()
        )
    result = dict(
        report_sha256=sha(md),
        summary_sha256=sha(out / "summary.csv"),
        detection_sha256=sha(out / "detection.csv"),
        primary_rows=len(table),
        rescored_public_rows=3 * 3 * (765 + 1500 + 64),
        fresh_GQA_images=400,
    )
    if check_receipt:
        proof = read(out / "report_validation.json")
        assert proof["status"] == "passed" and all(proof[k] == v for k, v in result.items())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify-bundle", type=Path)
    a = p.parse_args()
    if a.verify_bundle:
        print(verify(a.verify_bundle))
    else:
        build()
