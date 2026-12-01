"""Track spatial continuation and compare its public predictions with the locked direct parents."""

import argparse
import csv
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import atomic, read, rows, sha

OUT = ROOT / "research_results/spatial_grounding_v2"
PRIOR = OUT.parent / "direct_grounding_v1"
OLD = OUT.parent / "image_grounding_v1"
METHODS = ("R2", "R5", "R6")
DATASETS = ("RealWorldQA", "MMStar", "detection_test64")
MODES = ("correct", "shuffled", "text_only")


def write(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(value)
    tmp.replace(path)


def status():
    lines = [
        "# Дообучение GigaChat с пространственными признаками 8×8",
        "",
        "| Вариант | Обновлений из 256 | Последний шаг проверки | GQA dev, % | Детекция dev, F1 | Публичных условий из 9 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        folder = OUT / method
        progress = folder / "progress.jsonl"
        logs = rows(progress) if progress.exists() else []
        step = max((r["step"] for r in logs if r["event"] == "update"), default=0)
        valid = next((r for r in reversed(logs) if r["event"] == "validation"), None)
        scores = (
            f"{valid['step']} | {100 * valid['correct']:.2f} | {valid['f1']:.2f}"
            if valid
            else "— | — | —"
        )
        cells = len(list(folder.glob("public/*/*/summary.json")))
        lines.append(f"| {method} | {step} | {scores} | {cells} |")
    lines += [
        "",
        "GQA dev и 24 запроса detection validation служат для выбора весов. Шаг 0 — точка до обучения. Итоговые тесты запускаются после выбора всех трёх чекпойнтов.",
        "",
    ]
    write(OUT / "STATUS.md", "\n".join(lines))


def aligned_scores(folder, records, perm, mode, detection, binding):
    from src.eval.research_detection_v1 import score_record

    protocol = folder / "protocol.json"
    answers = folder / "predictions.jsonl"
    summary = read(folder / "summary.json")
    if (
        read(protocol)["weights"] != binding
        or summary["weights"] != binding
        or summary["sha256"] != sha(answers)
    ):
        raise ValueError("Published answers differ from checkpoint or journal")
    saved = sorted(rows(answers), key=lambda r: r["ordinal"])
    protocol_sha = sha(protocol)
    values = []
    for i, (record, sub, row) in enumerate(zip(records, perm, saved, strict=True)):
        h = record["image"]["rgb_sha256"]
        expected = (
            records[sub["target_ordinal"]]["image"]["rgb_sha256"]
            if mode == "shuffled"
            else h
            if mode == "correct"
            else None
        )
        if (
            row["ordinal"],
            row["index"],
            row["text_sha256"],
            row["input_image"],
            row["source_image"],
            row["protocol_sha256"],
        ) != (i, record["index"], record["text_sha256"], expected, h, protocol_sha):
            raise ValueError("Question, intervention or scorer provenance changed")
        if (
            row["visual_tokens"] != (66 if expected else 0)
            or row["image_derived_text_tokens"] != 0
            or (mode == "shuffled" and h == expected)
        ):
            raise ValueError("Invalid visual input")
        if detection:
            score = score_record(record["record"], row["prediction"])
            if row["detection_score"] != score:
                raise ValueError("Detection scorer disagrees")
            values.append(score["iou50"]["f1"])
        else:
            from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item

            name = folder.parent.name
            choice = extract_answer_from_item(
                None,
                dict(
                    question=record["question"],
                    prediction=row["prediction"],
                    **record["options"],
                ),
                dataset_name=name,
            )["opt"]
            if choice != row["choice"] or row["score"] != int(
                choice == record["answer"]
            ):
                raise ValueError("Option extraction differs")
            values.append(row["score"])
    return values


def report():
    import numpy as np
    from scripts.report_image_grounding_v1 import paired_effect
    from src.eval.vlm_benchmark_runtime_v1 import check_harness

    check_harness()
    table = []
    detection_rows = []
    for method in METHODS:
        receipt = read(OUT / method / "selection.json")
        if (
            sha(ROOT / "runs/research/spatial_grounding_v2" / method / "best.pt")
            != receipt["sha256"]
        ):
            raise ValueError("New weights have changed")
        for name in DATASETS:
            records = read(OLD / "data" / (name + ".json"))["records"]
            perm = read(OLD / "permutations" / (name + ".json"))["rows"]
            det = name == "detection_test64"
            if det:
                for mode in MODES:
                    location = OUT / method / "public" / name / mode
                    evidence = rows(location / "predictions.jsonl")
                    scores = [r["detection_score"] for r in evidence]
                    detection_rows.append((
                        method, mode,
                        sum(r["format_valid"] for r in scores), len(scores),
                        sum(r["negative_correct"] for r in scores),
                        sum(r["target_count"] == 0 for r in scores),
                    ))
            used = np.array(
                [
                    bool(r["record"]["detection"]["objects"]) if det else True
                    for r in records
                ]
            )
            clusters = [r["image"]["rgb_sha256"] for r, u in zip(records, used) if u]

            def scores(source, binding, mode):
                return np.array(
                    aligned_scores(
                        source / method / "public" / name / mode,
                        records,
                        perm,
                        mode,
                        det,
                        binding,
                    )
                )[used]

            c, s, t = [scores(OUT, receipt["sha256"], mode) for mode in MODES]
            old_c, old_s = [
                scores(PRIOR, receipt["direct_sha256"], mode) for mode in MODES[:2]
            ]
            result = dict(
                method=method,
                dataset=name,
                n=len(c),
                correct=100 * c.mean(),
                shuffled=100 * s.mean(),
                text_only=100 * t.mean(),
                direct_correct=100 * old_c.mean(),
            )
            for key, left, right in [
                ("gain", c, s),
                ("vs_text", c, t),
                ("accuracy_change", c, old_c),
                ("gain_change", c - s, old_c - old_s),
            ]:
                e = paired_effect(left, right, clusters)
                result.update(
                    {
                        key: e["difference_pp"],
                        key + "_low": e["ci95_low"],
                        key + "_high": e["ci95_high"],
                    }
                )
            table.append(result)
    csv_path = OUT / "summary.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=table[0])
    writer.writeheader()
    writer.writerows(table)
    write(csv_path, buf.getvalue())
    lines = [
        "# Что изменилось после пространственного дообучения",
        "",
        "В таблице указаны точность и положительный macro F1@IoU0.5 в процентах. Изменения измерены в процентных пунктах на тех же изображениях относительно предыдущего прямого адаптера. Парные 95%-е интервалы относятся к фиксированным весам и одной перестановке.",
        "",
        "| Модель | Набор | N | Своя | Чужая | Без картинки | Своя − чужая [95%] | Изменение со своей [95%] | Изменение выигрыша [95%] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in csv.DictReader(csv_path.open()):

        def val(k):
            return float(row[k])

        def interval(k):
            return f"{val(k):+.2f} [{val(k + '_low'):+.2f}, {val(k + '_high'):+.2f}]"

        lines.append(
            f"| {row['method']} | {row['dataset']} | {row['n']} | {val('correct'):.2f} | {val('shuffled'):.2f} | {val('text_only'):.2f} | {interval('gain')} | {interval('accuracy_change')} | {interval('gain_change')} |"
        )
    lines += ["", "## Формат и отрицательные запросы детекции", "",
              "| Модель | Кадр | Валидные ответы | Верные пустые ответы |",
              "|---|---|---:|---:|"]
    for method, mode, valid, n, empty, negatives in detection_rows:
        lines.append(f"| {method} | {mode} | {valid}/{n} | {empty}/{negatives} |")
    lines += [
        "",
        "[Поэкземплярные ответы и CSV](spatial_grounding_v2/) · [Предыдущие адаптеры](DIRECT_GROUNDING_RESULTS.md)",
        "",
    ]
    path = OUT.parent / "SPATIAL_GROUNDING_RESULTS.md"
    write(path, "\n".join(lines))
    atomic(
        OUT / "report_validation.json",
        dict(rows=len(table), summary_sha256=sha(csv_path), report_sha256=sha(path)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    status()
    if not args.status:
        report()
