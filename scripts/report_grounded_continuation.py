"""Recompute per-image paired effects and publish the Russian continuation report."""

import argparse
import csv
from collections import defaultdict
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import read, sha, rows, atomic
from scripts.report_image_grounding_v1 import paired_effect, detection_diagnostics, frame_rule
from src.eval.research_detection_v1 import score_record, aggregate

OUT = ROOT / "research_results/grounded_continuation_v1"
OLD = ROOT / "research_results/image_grounding_v1"
RUN = ROOT / "runs/research/grounded_continuation_v1"
REPORT = OUT.parent / "GROUNDING_REPAIR_RESULTS.md"
METHODS = ("R2", "R5", "R6")


def write_csv(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows(data)
    temp.replace(path)


def condition(method, name, cond, records, perm, extract):
    folder = OUT / method / "public" / name / cond
    predictions = folder / "predictions.jsonl"
    assert sha(predictions) == read(folder / "summary.json")["sha256"]
    protocol = read(folder / "protocol.json")
    digest = sha(folder / "protocol.json")
    assert sha(RUN / method / "selected.pt") == protocol["weights"]
    assert protocol["data_sha256"] == sha(OLD / "data" / (name + ".json"))
    assert protocol["permutation_sha256"] == sha(OLD / "permutations" / (name + ".json"))
    answers = sorted(rows(predictions), key=lambda r: r["ordinal"])
    assert len(answers) == len(records)
    for i, (a, r) in enumerate(zip(answers, records)):
        assert a["ordinal"] == i and a["index"] == r["index"] and a["protocol_sha256"] == digest
        assert (
            a["source_image"] == r["image"]["rgb_sha256"] and a["text_sha256"] == r["text_sha256"]
        )
        if cond == "text_only":
            assert a["input_image"] is None and a["native_text_only_verified"]
            assert a["visual_tokens"] == 0 and a["image_derived_text_tokens"] == 0
        else:
            idx = i if cond == "correct" else perm[i]["target_ordinal"]
            assert a["input_image"] == records[idx]["image"]["rgb_sha256"]
            assert (a["source_image"] == a["input_image"]) == (cond == "correct")
            assert a["visual_tokens"] == 16 and a["image_derived_text_tokens"] > 0
        if name == "detection_test64":
            assert a["detection_score"] == score_record(r["record"], a["prediction"])
        else:
            opt = extract(
                None,
                dict(question=r["question"], prediction=a["prediction"], **r["options"]),
                dataset_name=name,
            )["opt"]
            assert a["choice"] == opt and a["score"] == int(opt == r["answer"])
    return answers


def pair_row(method, name, correct, shuffled, labels):
    effect = paired_effect(correct, shuffled, labels)
    return dict(
        method=method,
        dataset=name,
        n=len(correct),
        correct=100 * np.mean(correct),
        shuffled=100 * np.mean(shuffled),
        **effect,
    )


def status():
    lines = [
        "# Дообучение GigaChat с визуальным контролем",
        "",
        "| Модель | Этап | Шаг | Последняя валидация со своей картинкой | С чужой |",
        "|---|---|---:|---:|---:|",
    ]
    for m in METHODS:
        d = OUT / m
        sem = d / "semantic/progress.jsonl"
        file = sem if sem.exists() else d / "progress.jsonl"
        if not file.exists():
            continue
        entries = rows(file)
        step = max((r.get("step", 0) for r in entries), default=0)
        dev = next((r for r in reversed(entries) if r["event"] == "validation"), None)
        val = lambda key: f"{100 * dev[key]:.2f}%" if dev else "—"
        lines.append(
            f"| {m} | {'Признаки и LoRA' if file == sem else 'MLP'} | {step} | {val('correct')} | {val('shuffled')} |"
        )
    lines += [
        "",
        "Валидация служит для выбора весов. Итоговые эффекты проверяются на независимых изображениях.",
    ]
    finished = sorted(OUT.glob("R*/public/*/*/summary.json"))
    lines += ["", f"Полностью рассчитано условий внешней проверки и test64: {len(finished)} из 27."]
    if finished:
        lines += [
            "",
            "| Модель | Набор | Условие | N | Accuracy или F1, % |",
            "|---|---|---|---:|---:|",
        ]
        for path in finished:
            method, _, dataset, intervention, _ = path.relative_to(OUT).parts
            result = read(path)
            value = (
                result["primary_score"] if "primary_score" in result else 100 * result["accuracy"]
            )
            lines.append(f"| {method} | {dataset} | {intervention} | {result['n']} | {value:.2f} |")
    temporary = OUT / "STATUS.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(OUT / "STATUS.md")


def audit_old_supervision():
    from scripts.run_research_stage import training_prompt_messages
    result={}
    for dataset in ("alignment_train", "sft_multimodal_train"):
        source=ROOT / "datasets/research/budget18-en-v1" / (dataset+".jsonl")
        groups=defaultdict(list)
        data=rows(source)
        for record in data:
            messages=training_prompt_messages(record,len(record["image_paths"]),2)
            key=tuple((m["role"],m["content"]) for m in messages)
            groups[key].append((tuple(record["image_hashes"]),record["answer"].casefold().strip()))
        contrasting=[group for group in groups.values()
                     if len({h for h,_ in group})>1 and len({answer for _,answer in group})>1]
        result[dataset]=dict(source_sha256=sha(source),rows=len(data),distinct_prompts=len(groups),
                              rows_with_unique_prompt=sum(len(g)==1 for g in groups.values()),
                              prompts_with_different_images_and_answers=len(contrasting),
                              rows_in_these_prompts=sum(map(len,contrasting)))
    atomic(OUT/"original_supervision.json",result)
    return result


def report():
    from scripts.prepare_public_benchmarks_v1 import setup_data
    from scripts.run_image_grounding_v1 import score_public
    from tempfile import TemporaryDirectory

    build_dataset, _ = setup_data()
    datasets = {name: build_dataset(name) for name in ("RealWorldQA", "MMStar")}
    from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

    status()
    summary = []
    ablations = []
    detection = []
    detection_details = {}
    examples = []
    categories = []
    public_effects = {}
    for m in METHODS:
        tests = read(OUT / m / "semantic/test.json")["rows"]
        assert len(tests) == 192 and len({r["image"] for r in tests}) == 192
        clusters = [r["pair"] for r in tests]
        final = pair_row(
            m, "GQA", *[[r[k] for r in tests] for k in ("correct", "shuffled")], clusters
        )
        summary.append(final)
        warm = read(OUT / m / "test.json")["rows"]
        assert [r["id"] for r in warm] == [r["id"] for r in tests]
        ab = read(OUT / m / "semantic/branch_ablation.json")
        for k in ("opposed", "without_concepts"):
            assert [r["id"] for r in ab[k]["rows"]] == [r["id"] for r in tests]
        ablations.append(
            dict(
                method=m,
                warm_correct=100 * np.mean([r["correct"] for r in warm]),
                warm_shuffled=100 * np.mean([r["shuffled"] for r in warm]),
                both_right=final["correct"],
                both_wrong=final["shuffled"],
                only_mlp_right=100 * ab["opposed"]["correct"],
                only_concepts_right=100 * ab["opposed"]["shuffled"],
                no_words_right=100 * ab["without_concepts"]["correct"],
                no_words_shuffled=100 * ab["without_concepts"]["shuffled"],
            )
        )
        for name in ("RealWorldQA", "MMStar", "detection_test64"):
            records = read(OLD / "data" / (name + ".json"))["records"]
            perm = read(OLD / "permutations" / (name + ".json"))["rows"]
            c, s, t = [
                condition(m, name, k, records, perm, extract_answer_from_item)
                for k in ("correct", "shuffled", "text_only")
            ]
            if name == "detection_test64":
                detection_details[m] = {
                    label: detection_diagnostics(records, answers)
                    for label, answers in zip(
                        ("correct", "shuffled", "text_only"), (c, s, t), strict=True
                    )
                }
                rule = aggregate(
                    [score_record(r["record"], frame_rule(r["question"])) for r in records]
                )
                a, b, txt = [aggregate([r["detection_score"] for r in pred]) for pred in (c, s, t)]
                idx = [i for i, r in enumerate(c) if r["detection_score"]["target_count"]]
                scores = [[v[i]["detection_score"]["iou50"]["f1"] for i in idx] for v in (c, s)]
                row = pair_row(m, name, *scores, [c[i]["source_image"] for i in idx])
                detection.append(
                    dict(
                        **row,
                        n_all=len(c),
                        full_frame_F1=rule["primary_score"],
                        text_only=txt["primary_score"],
                        json_correct=a["JSON_and_coordinate_valid_rate"],
                        json_shuffled=b["JSON_and_coordinate_valid_rate"],
                        negative_correct=a["negative_query_accuracy"],
                        negative_shuffled=b["negative_query_accuracy"],
                    )
                )
                continue
            dataset = datasets[name]
            if [str(value) for value in dataset.data["index"]] != [
                str(record["index"]) for record in records
            ]:
                raise ValueError(f"Original row order of {name} differs from the GPU evaluation")
            for label, predictions in zip(
                ("correct", "shuffled", "text_only"), (c, s, t), strict=True
            ):
                with TemporaryDirectory() as tmp:
                    result = score_public(
                        dataset, records, dict(enumerate(predictions)), Path(tmp), name
                    )
                atomic(OUT / m / "public" / name / label / "official_score.json", result)
            aa, bb = [[r["score"] for r in v] for v in (c, s)]
            labels = [r["source_image"] for r in c]
            if name == "MMStar":
                official_categories = list(dataset.data["category"])
                for category in sorted(set(official_categories)):
                    indices = [i for i, x in enumerate(official_categories) if x == category]
                    categories.append(
                        dict(
                            category=category,
                            **pair_row(
                                m,
                                name,
                                [aa[i] for i in indices],
                                [bb[i] for i in indices],
                                [labels[i] for i in indices],
                            ),
                        )
                    )
            public_effects[m, name] = (np.subtract(aa, bb), labels)
            row = pair_row(m, name, aa, bb, labels)
            tt = [r["score"] for r in t]
            against_text = paired_effect(aa, tt, labels)
            row.update(
                text_only=100 * np.mean(tt),
                vs_text_pp=against_text["difference_pp"],
                vs_text_lo=against_text["ci95_low"],
                vs_text_hi=against_text["ci95_high"],
            )
            prev = []
            for k in ("correct", "shuffled"):
                old = sorted(
                    rows(OLD / "models" / m / name / k / "predictions.jsonl"),
                    key=lambda v: v["ordinal"],
                )
                assert all(o["index"] == r["index"] for o, r in zip(old, records, strict=True))
                prev.append(np.array([r["score"] for r in old]))
            pre_c, pre_s = prev
            delta = paired_effect(np.array(aa) - bb, pre_c - pre_s, labels)
            row.update(
                old_correct=100 * pre_c.mean(),
                old_shuffled=100 * pre_s.mean(),
                gain_change=delta["difference_pp"],
                gain_change_lo=delta["ci95_low"],
                gain_change_hi=delta["ci95_high"],
                lost=sum(a and not b for a, b in zip(aa, bb)),
                gained=sum(b and not a for a, b in zip(aa, bb)),
                changed_choice_percent=100
                * np.mean([a["choice"] != b["choice"] for a, b in zip(c, s)]),
                constant_B_percent=100 * np.mean([q["answer"] == "B" for q in records]),
                mean_absolute_cue_length_change=np.mean(
                    [
                        abs(a["image_derived_text_tokens"] - b["image_derived_text_tokens"])
                        for a, b in zip(c, s, strict=True)
                    ]
                ),
                choice_valid_correct=100
                * np.mean([r["choice"] in q["options"] for r, q in zip(c, records)]),
                choice_valid_shuffled=100
                * np.mean([r["choice"] in q["options"] for r, q in zip(s, records)]),
            )
            summary.append(row)
            if name == "RealWorldQA":
                for direction in ((1, 0), (0, 1)):
                    i = next((i for i, pair in enumerate(zip(aa, bb)) if pair == direction), None)
                    if i is not None:
                        q = records[i]
                        gold = q["answer"]
                        examples.append(
                            f"| {m} | {c[i]['index']} | {q['question'].replace('|', '/')} | "
                            f"{gold}. {q['options'][gold]} | {c[i]['choice']} | {s[i]['choice']} |"
                        )
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "branch_ablation.csv", ablations)
    write_csv(OUT / "detection.csv", detection)
    atomic(OUT / "detection_errors.json", detection_details)
    write_csv(OUT / "mmstar_categories.csv", categories)
    contrasts = []
    for name in datasets:
        r5, labels = public_effects["R5", name]
        r6, labels6 = public_effects["R6", name]
        assert labels == labels6
        contrasts.append(dict(dataset=name, **paired_effect(r5, r6, labels)))
    write_csv(OUT / "r5_minus_r6.csv", contrasts)
    files = [RUN / "concepts/best.pt", *(RUN / m / "selected.pt" for m in METHODS)]
    weights = {str(p.relative_to(ROOT)): dict(sha256=sha(p), bytes=p.stat().st_size) for p in files}
    atomic(OUT / "weights.json", weights)
    concepts = read(OUT / "concept_data.json")
    training_rgb = set(concepts["train"] + concepts["captions"])
    heldout_rgb = {
        h
        for split in ("dev", "test")
        for pair in read(OUT / (split + ".json"))
        for h in pair["images"]
    }
    assert not training_rgb & heldout_rgb
    overlap = {}
    for dataset in ("RealWorldQA", "MMStar", "detection_test64"):
        rgb = {
            r["image"]["rgb_sha256"] for r in read(OLD / "data" / (dataset + ".json"))["records"]
        }
        overlap[dataset] = dict(
            distinct_public_images=len(rgb),
            training_overlap=len(rgb & training_rgb),
            internal_dev_test_overlap=len(rgb & heldout_rgb),
        )
        assert not rgb & (training_rgb | heldout_rgb)
    source_files = [
        *ROOT.glob("scripts/*grounded_continuation.py"),
        *(
            ROOT / "scripts" / name
            for name in (
                "fit_visual_concepts.py",
                "prepare_visual_concepts.py",
                "train_semantic_continuation.py",
                "run_grounded_continuation_queue.sh",
                "run_grounded_continuation.sh",
            )
        ),
        ROOT / "src/model/grounded_continuation.py",
    ]
    atomic(
        OUT / "provenance.json",
        dict(
            reproduction_source_sha256={
                str(p.relative_to(ROOT)): sha(p) for p in sorted(source_files)
            },
            original_protocol_sha256=sha(OLD / "protocol.json"),
            data=read(OUT / "data_manifest.json"),
            exact_rgb_checks=overlap,
            semantic_head_training=read(OUT / "semantic_training.json"),
            training_selection={m: read(OUT / m / "selection.json") for m in METHODS},
            public_interventions=["correct", "shuffled", "text_only"],
            public_conditions_evaluated_after_all_checkpoints_selected=True,
            immutable_parent_weights={m: read(OUT / m / "config.json")["parent"] for m in METHODS},
            selected_deltas_and_head=weights,
        ),
    )
    tests = [r for r in summary if r["dataset"] != "GQA"]
    positive = [r for r in tests if r["ci95_low"] > 0]
    improved = sum(r["correct"] > r["old_correct"] for r in tests)
    audit = read(OUT / "old_projector_audit.json")
    head = read(OUT / "semantic_training.json")
    old_sft=audit_old_supervision()["sft_multimodal_train"]
    probes = [p for path in sorted(OUT.glob("R*/public/*/*/batch_replay.json")) for p in read(path)]
    if len(probes) != 54:
        raise ValueError("Expected two single-example probes for every evaluation condition")
    matches = sum(p["same_tokens"] for p in probes)
    lines = [
        "# Помогает ли правильное изображение после дообучения GigaChat",
        "",
        f"На двух публичных тестах положительный эффект правильной фотографии с нижней границей 95%-го интервала выше нуля получен в {len(positive)} из 6 сочетаний модели и набора. "
        + " ".join(
            f"{r['method']} на {r['dataset']} даёт {r['difference_pp']:+.2f} п.п." for r in positive
        ),
        "",
        f"Абсолютная точность на правильном кадре выросла относительно родителя в {improved} из 6 сравнений. "
        + " ".join(
            f"На {name} лучший результат после дообучения — {best['method']}, {best['correct']:.2f}%."
            for name in datasets
            for best in [
                max((r for r in tests if r["dataset"] == name), key=lambda r: r["correct"])
            ]
        ),
        "",
        "## Парный тест ответов",
        "",
        "| Модель | Набор | Вопросов | Верное фото, % | Чужое фото, % | Выигрыш, п.п. | 95% интервал |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['method']} | {r['dataset']} | {r['n']} | {r['correct']:.2f} | {r['shuffled']:.2f} | {r['difference_pp']:+.2f} | [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] |"
        )
    lines += [
        "",
        "GQA здесь означает 96 пар отложенных изображений из GQA train. В каждой паре вопрос и два варианта совпадают, а эталонные ответы различаются. Локальный показатель учитывает точное совпадение первого свободно сгенерированного токена с буквой. "
        "Результаты первого, пробного этапа на этих парах были известны при разработке следующего этапа. GQA служит внутренней диагностикой. "
        "Постоянный допустимый ответ даёт ровно 50% на этих сбалансированных парах. Чужая картинка здесь специально соответствует противоположному ответу. Такая разность обычно больше выигрыша над ответом по одному вопросу. "
        "На RealWorldQA и MMStar использованы полные публичные наборы, свободная greedy-генерация до 64 токенов и прежний scorer VLMEvalKit. Условия делят один порядок вариантов и прежнюю перестановку без совпадающих RGB-хешей. Веса всех трёх дообученных моделей были зафиксированы до начала их публичной оценки.",
        "",
        "Интервалы рассчитаны по 20 000 парным bootstrap-выборкам. Единица ресемплирования на публичных тестах — исходный RGB-кадр, на GQA — целая пара. Веса, seed обучения и карта подмен фиксированы. Интервалы номинальные, без поправки на множественность.",
        "",
        f"Для воспроизведения важна численная реализация. В первичной оценке использованы фиксированные группы по 20 вопросов с одинаковыми ID при всех вмешательствах. Для двух заранее заданных позиций первого батча в каждом условии повторили генерацию по одному примеру. В {matches} из {len(probes)} проверок последовательность токенов совпала полностью. Интервалы не учитывают изменение размера батча.",
        "",
        "## Изменение относительно исходного чекпойнта",
        "",
        "| Модель | Набор | Точность на своей картинке до → после, % | Выигрыш от своей картинки до → после, п.п. | Изменение выигрыша и 95% интервал, п.п. | Верно → неверно / обратно после подмены |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in tests:
        lines.append(
            f"| {r['method']} | {r['dataset']} | {r['old_correct']:.2f} → {r['correct']:.2f} | {r['old_correct'] - r['old_shuffled']:+.2f} → {r['difference_pp']:+.2f} | {r['gain_change']:+.2f} [{r['gain_change_lo']:.2f}, {r['gain_change_hi']:.2f}] | {r['lost']} / {r['gained']} |"
        )
    lines += [
        "",
        "После дообучения разность выигрышей R5 минус R6 при сравнении на одних вопросах составила "
        + ", ".join(
            f"{r['difference_pp']:+.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] п.п. на {r['dataset']}"
            for r in contrasts
        )
        + ". [Парный расчёт](grounded_continuation_v1/r5_minus_r6.csv).",
        "",
        "В приложении приведены все официальные категории MMStar с числом вопросов и номинальными интервалами. Разбиение служит для разбора ошибок. [Результаты по категориям](grounded_continuation_v1/mmstar_categories.csv).",
        "",
        "Для масштаба, готовая Qwen2.5-VL-7B-Instruct NF4 при той же перестановке получает выигрыш 39,48 п.п. на RealWorldQA и 40,27 п.п. на MMStar. [Контроль исходной Qwen](QWEN_IMAGE_GROUNDING_RESULTS.md).",
    ]
    lines += [
        "",
        "Разность выигрышей учитывает ответы родителя и дообученной модели на одних вопросах. При интерпретации важны и выигрыш, и абсолютная точность на правильном кадре. [Исходные результаты](IMAGE_GROUNDING_RESULTS.md).",
        "",
        "## Сравнение с ответом только по тексту",
        "",
        "| Модель | Набор | Только вопрос и варианты, % | Выигрыш своей картинки над текстом, п.п. [95% интервал] |",
        "|---|---|---:|---:|",
    ]
    for r in tests:
        lines.append(
            f"| {r['method']} | {r['dataset']} | {r['text_only']:.2f} | {r['vs_text_pp']:+.2f} [{r['vs_text_lo']:.2f}, {r['vs_text_hi']:.2f}] |"
        )
    lines += [
        "",
        "Для каждой строки text_only проверены фактические входные эмбеддинги и токены исходного текстового шаблона. На вход подано ноль токенов изображения и ноль токенов зрительных описаний.",
        "",
        "## Как нашли проблему",
        "",
        f"На 64 случайных зрительных примерах прежнего SFT среднее попарное косинусное сходство средних векторов разных картинок составило {audit['features']['cosine_between_image_means']:.3f} до MLP, "
        + ", ".join(
            f"{audit['methods'][m]['cosine_between_image_means']:.3f} после MLP {m}"
            for m in METHODS
        )
        + ". "
        + "Медианный RMS выходных визуальных токенов составлял 6,57–6,83 при RMS словарных эмбеддингов около 0,0244. Старый мост усиливал общий для изображений компонент. В исходном протоколе MLP проходил 64 обновления на подписях и оставался замороженным при обучении ответам. "
        + "У исходных R5 и R6 совпали побайтно все четыре тензора проектора, у R2 веса проектора другие. Отдельный причинный вклад масштаба, датасета и бюджета исходного обучения эксперимент не оценивает. [Измерения](grounded_continuation_v1/old_projector_audit.json).",
        "",
        f"В исходном мультимодальном SFT из {old_sft['rows']} примеров у {old_sft['rows_with_unique_prompt']} полный текст диалога встретился один раз. "
        f"Только {old_sft['rows_in_these_prompts']} примеров вошли в {old_sft['prompts_with_different_images_and_answers']} групп с дословно одинаковой инструкцией, разными RGB и разными эталонными ответами. "
        "Обычная ошибка предсказания следующего токена учитывала ответ по правильной паре, но не требовала изменить ответ при подмене кадра. Уникальный вопрос сам по себе тоже может требовать зрения. [Аудит исходной выборки](grounded_continuation_v1/original_supervision.json).",
        "",
        "Повторное измерение на тех же 64 изображениях с одинаковым пространственным усреднением до 4×4 для обоих столбцов.",
        "",
        "| Модель | Косинус между средними картинок до → после | Медианный RMS визуальных токенов до → после |",
        "|---|---:|---:|",
    ]
    for method in METHODS:
        bridge = read(OUT / method / "semantic/bridge_audit.json")
        before, after = bridge["pooled_parent"], bridge["pooled_retrained"]
        lines.append(
            f"| {method} | {before['cosine_between_image_means']:.3f} → {after['cosine_between_image_means']:.3f} | {before['rms_median']:.4f} → {after['rms_median']:.4f} |"
        )
    lines += [
        "",
        "## Что именно обучалось",
        "",
        "У трёх вариантов одна исходная языковая база GigaChat 3.1 10B-A1.8B. В ней 10,673 млрд параметров всего и 1,825 млрд активных на токен. Размеры экспертных добавок R5 приведены отдельно. [Методика подсчёта](../RESEARCH_METHODS.md).",
        "R2 исходно обучался с полной разморозкой языковой базы. В R5 восемь дополнительных экспертов участвовали в общем top-k, а роутер дообучался адаптером. R6 исходно использовал QLoRA без новых экспертов. Теперь на все три конфигурации наложен один протокол дообучения.",
        "",
        "1. Взяты финальные R2, R5 и R6 с прежним донором Qwen2.5-VL. Начальные SHA проверены исходными загрузчиками. Frozen-энкодер выдаёт признаки после spatial merger. Перед MLP его пространственная сетка усредняется до 4×4. Это экономит вычисления и ограничивает разрешение, доступное адаптеру.",
        "2. Сначала для каждого варианта дообучены 7 867 392 параметра старого MLP. За 256 шагов на шаг подавали шесть пар GQA и четыре открытых вопроса. Цель сочетает обычную вероятность эталона и относительный отрыв правильного варианта на паре. RMS визуального токена приведён к RMS словарных эмбеддингов. Веса выбраны по валидационной разности. Результат этого этапа вынесен в таблицу ниже.",
        f"3. Общая для трёх моделей зрительная MLP-голова училась предсказывать {head['classes']} названий объектов, признаков и типов сцен по 16 клеткам изображения. Использованы {head['train_images']} обучающих изображений GQA и PixMo, текст подписей, семантическая разметка и координаты GQA train. Лучший precision@8 на {head['dev_images']} валидационных кадрах — {100 * max(r['dev_precision_at_8'] for r in head['epochs']):.2f}%, для постоянного списка — {100 * head['dev_constant_precision_at_8']:.2f}%. [Источник разметки GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html).",
        "4. В финальном проходе донорские признаки центрируются и масштабируются по обучающим данным. Из выхода MLP вычитается отклик на нулевой вход. Визуальный ввод содержит непрерывные токены и эмбеддинги автоматически предсказанного списка из семи понятий с грубым положением. Названия выбираются только по пикселям. На инференсе для построения списка не используются вопрос, эталон, граф сцены или донорская языковая модель.",
        "5. Для каждого родителя выполнены ещё 384 обновления AdamW. На шаг брали четыре естественные пары GQA, три пары пространственных вопросов/атрибутов/счёта по разметке, две пары наличия объектов и два открытых вопроса. Обучались MLP и новые LoRA на q_proj и o_proj восьми верхних слоёв. Ранг 16, alpha 32, dropout 0, всего 9 833 472 параметра. Начальные learning rate 4e−4 и 1,5e−4, cosine до 20%, clip 1. Старые языковые веса, экспертные ветви и роутеры фиксированы. Новые LoRA действуют после фиксированного системного префикса. R2/R5/R6 обозначают исходные чекпойнты, поверх которых проведён этот общий этап.",
        "6. Разбиение GQA сделано по RGB до формирования пар. Из нового пула GQA исключены точные RGB-совпадения с прежним обучением, внутренней оценкой и публичными тестами. Учебная часть содержит 2 741 изображение GQA, плюс повторно использованные обучающие подписи PixMo для общей головы. Чекпойнты выбирались только по валидации GQA. Публичные эталоны использованы для оценки. Для ускорения NF4-эксперты развёрнуты в BF16 один раз, старые LoRA вычисляются отдельно. Проверены выходы всех 25 банков. Сохранённые ответы получены этим вариантом вычислений.",
        "",
        "## Откуда приходит сигнал изображения",
        "",
        "| Модель | Только первый этап, своя / чужая | Оба входа верны | MLP верен, понятия чужие | MLP чужой, понятия верны | Оба входа чужие | Без понятий, своя / чужая |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablations:
        lines.append(
            f"| {r['method']} | {r['warm_correct']:.2f} / {r['warm_shuffled']:.2f} | {r['both_right']:.2f} | {r['only_mlp_right']:.2f} | {r['only_concepts_right']:.2f} | {r['both_wrong']:.2f} | {r['no_words_right']:.2f} / {r['no_words_shuffled']:.2f} |"
        )
    lines += [
        "",
        "Здесь одна и та же модель получает непрерывные признаки и предсказанные понятия от двух независимо указанных кадров. Показаны проценты правильных ответов на отложенных парах GQA. Удаление понятий меняет состав входа.",
        "",
        "## Сохранение детекции",
        "",
        "| Модель | F1 своя / чужая | Разность, п.п. [95% интервал] | Валидный JSON, своя / чужая, % | Пустой ответ на отрицательных, своя / чужая, % |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in detection:
        lines.append(
            f"| {r['method']} | {r['correct']:.2f} / {r['shuffled']:.2f} | {r['difference_pp']:+.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] | {r['json_correct']:.2f} / {r['json_shuffled']:.2f} | {r['negative_correct']:.0f} / {r['negative_shuffled']:.0f} |"
        )
    lines += [
        "",
        "Тот же test64, 56 положительных и 8 отрицательных запросов, генерация до 256 токенов. Первичная мера — positive-query macro F1 при IoU ≥ 0,5. Прежнее правило одной рамки на весь кадр набирает 17,56. Заключительный проход оптимизировал ответы на вопросы. Для задач детекции следует учитывать строки этой отдельной проверки.",
        "",
        "При правильной картинке число пустых ответов на положительных запросах, ответов без нужного класса и ответов с нужным классом, но без пересечения IoU ≥ 0,5 соответственно составило "
        + ", ".join(
            f"{m} — "
            + "/".join(
                str(detection_details[m]["correct"]["counts"].get(k, 0))
                for k in (
                    "empty_on_positive",
                    "wrong_class_no_target_label",
                    "correct_class_wrong_coordinates",
                )
            )
            for m in METHODS
        )
        + ". Ошибки синтаксиса JSON, схемы и диапазона координат посчитаны отдельно. [Построчный разбор](grounded_continuation_v1/detection_errors.json).",
        "",
        "## Примеры RealWorldQA",
        "",
        "| Модель | ID | Вопрос | Эталон | Своя картинка | Чужая |",
        "|---|---|---|---|---|---|",
        *examples,
        "",
        "Для каждой модели показан первый вопрос каждого направления перехода в исходном порядке набора.",
        "",
        "## Файлы и воспроизведение",
        "",
        "Сводные числа и интервалы доступны в [CSV](grounded_continuation_v1/summary.csv). Сохранены [контроли двух каналов](grounded_continuation_v1/branch_ablation.csv), [детекция](grounded_continuation_v1/detection.csv), [команды](grounded_continuation_v1/commands.sh) и [SHA выбранных весов](grounded_continuation_v1/weights.json).",
        "",
        "Журналы содержат ID вопроса, RGB-хеши, сгенерированные токены, текст ответа и результат scorer. Для RealWorldQA доступны ответы с правильным кадром для [R2](grounded_continuation_v1/R2/public/RealWorldQA/correct/predictions.jsonl), [R5](grounded_continuation_v1/R5/public/RealWorldQA/correct/predictions.jsonl) и [R6](grounded_continuation_v1/R6/public/RealWorldQA/correct/predictions.jsonl). В соседнем каталоге shuffled лежит парный контроль. Аналогичная структура используется для MMStar и detection_test64.",
        "",
        "Для новой картинки запустите в окружении репозитория команду ниже. Она загружает родительский чекпойнт, обученную голову, MLP и LoRA, извлекает признаки напрямую из картинки и генерирует ответ.",
        "",
        "~~~bash",
        'python scripts/infer_grounded_continuation.py --method R6 --image photo.jpg --question "What is visible in this photo?"',
        "~~~",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    validation = verify_bundle(ROOT, check_receipt=False)
    atomic(
        OUT / "report_validation.json",
        dict(
            status="passed",
            **validation,
            weights=weights,
            original_study_sha256=sha(OLD / "report_validation.json"),
        ),
    )


def verify_bundle(bundle, *, check_receipt=True):
    """Check the published tables against the selected weights' saved answers without a GPU."""
    output = Path(bundle) / "research_results" / OUT.name
    report_file = output.parent / REPORT.name
    markdown = report_file.read_text()
    with (output / "summary.csv").open() as handle:
        table = list(csv.DictReader(handle))
    assert {(r["method"], r["dataset"]) for r in table} == {
        (m, d) for m in METHODS for d in ("GQA", "RealWorldQA", "MMStar")
    }
    assert len(table) == 9
    checked = 0
    for r in table:
        cells = " | ".join(
            [
                r["method"],
                r["dataset"],
                r["n"],
                f"{float(r['correct']):.2f}",
                f"{float(r['shuffled']):.2f}",
                f"{float(r['difference_pp']):+.2f}",
                f"[{float(r['ci95_low']):.2f}, {float(r['ci95_high']):.2f}]",
            ]
        )
        assert ("| " + cells + " |") in markdown
        base = output / r["method"]
        if r["dataset"] == "GQA":
            raw = read(base / "semantic/test.json")["rows"]
            for key in ("correct", "shuffled"):
                assert abs(100 * np.mean([item[key] for item in raw]) - float(r[key])) < 1e-8
            continue
        for cond in ("correct", "shuffled", "text_only"):
            directory = base / "public" / r["dataset"] / cond
            path = directory / "predictions.jsonl"
            assert sha(path) == read(directory / "summary.json")["sha256"]
            raw = rows(path)
            assert len(raw) == int(r["n"]) == len({item["index"] for item in raw})
            score = 100 * np.mean([item["choice"] == item["target"] for item in raw])
            assert abs(score - float(r[cond])) < 1e-8
            assert abs(score - read(directory / "official_score.json")["accuracy_percent"]) < 1e-8
            checked += len(raw)
    with (output / "detection.csv").open() as handle:
        detection = list(csv.DictReader(handle))
    assert len(detection) == 3 and {r["method"] for r in detection} == set(METHODS)
    source = read(output.parent / "image_grounding_v1/data/detection_test64.json")["records"]
    for r in detection:
        for cond in ("correct", "shuffled", "text_only"):
            directory = output / r["method"] / "public/detection_test64" / cond
            path = directory / "predictions.jsonl"
            assert sha(path) == read(directory / "summary.json")["sha256"]
            raw = sorted(rows(path), key=lambda item: item["ordinal"])
            assert len(raw) == 64 and [v["index"] for v in raw] == [v["index"] for v in source]
            scores = [score_record(item["record"], a["prediction"]) for item, a in zip(source, raw)]
            assert abs(aggregate(scores)["primary_score"] - float(r[cond])) < 1e-8
            checked += len(raw)
    result = dict(
        report_sha256=sha(report_file),
        summary_sha256=sha(output / "summary.csv"),
        checked_primary_rows=len(table),
        rescored_public_answers=checked,
    )
    if check_receipt:
        receipt = read(output / "report_validation.json")
        assert receipt["status"] == "passed" and all(receipt[k] == v for k, v in result.items())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--verify-bundle", type=Path)
    args = parser.parse_args()
    if args.verify_bundle:
        print(verify_bundle(args.verify_bundle))
    elif args.partial:
        status()
    else:
        report()
