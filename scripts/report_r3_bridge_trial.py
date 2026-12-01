"""Recompute all paired full-answer statistics of the Giga R3 bridge study from JSONL."""

import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = "r3_projector_transfer_v1"
ARMS = {
    "native": "Исходный R3",
    "transfer": "Перенос R5",
    "trained": "Перенос + дообучение",
}
DATASETS = ("GQA_fresh", "RealWorldQA", "MMStar")
DISPLAY = {
    "GQA_fresh": "GQA, противоположные ответы",
    "RealWorldQA": "RealWorldQA",
    "MMStar": "MMStar",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    if path.is_file() and path.read_text() == content:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content)
    tmp.replace(path)


def tabulate(data):
    fh = io.StringIO(newline="")
    writer = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return fh.getvalue()


def paired_rows(folder, method, dataset, work, protocol, trained):
    root = folder / method / dataset
    spec = read(root / "protocol.json")
    expected_weight = {
        "native": protocol["parent"],
        "transfer": protocol["vision_donor"],
        "trained": trained["sha256"],
    }[method]
    assert spec["weights"] == expected_weight and spec["trial"] == digest(
        folder / "protocol.json"
    )
    tag = digest(root / "protocol.json")
    raw = [json.loads(s) for s in (root / "predictions.jsonl").read_text().splitlines()]
    by = {(r["id"], r["condition"]): r for r in raw}
    assert len(raw) == len(by) == len(work)
    for w in work:
        r = by[w["id"], w["condition"]]
        assert all(r[k] == v for k, v in w.items()) and r["protocol"] == tag
        assert (
            r["score"] == int(r["target"] == r["choice"])
            and len(r["visual_tokens"]) == 1
        )
    paired = []
    for a in raw:
        if a["condition"] != "correct":
            continue
        if dataset == "GQA_fresh":
            (partner,) = [i for i in a["pair"] if i != a["id"]]
            b = by[partner, "correct"]
            assert a["options"] == b["options"] and a["target"] != b["target"]
            cluster = ",".join(sorted(a["pair"]))
        else:
            b = by[a["id"], "shuffled"]
            cluster = a["source"]
        assert (
            a["q"] == b["q"]
            and a["prompt_sha256"] == b["prompt_sha256"]
            and a["image"] != b["image"]
        )
        paired.append(
            {
                "dataset": dataset,
                "arm": method,
                "id": a["id"],
                "cluster": cluster,
                "own_rgb": a["image"],
                "shuffled_rgb": b["image"],
                "prompt_sha256": a["prompt_sha256"],
                "target": a["target"],
                "correct_raw_id": a["id"],
                "shuffled_raw_id": b["id"],
                "own_answer": a["answer"],
                "other_answer": b["answer"],
                "own_choice": a["choice"],
                "other_choice": b["choice"],
                "own": int(a["choice"] == a["target"]),
                "other": int(b["choice"] == a["target"]),
                "own_valid": int(a["choice"] in a["options"]),
                "other_valid": int(b["choice"] in a["options"]),
                "visual_tokens": a["visual_tokens"][0],
            }
        )
    return sorted(paired, key=lambda r: str(r["id"]))


def status(bundle):
    folder = bundle / "research_results/continuations" / NAME
    if not (folder / "test_inputs.json").exists():
        return
    work = read(folder / "test_inputs.json")
    lines = [
        "# Состояние сравнения R3",
        "",
        "Сохранённые полные генерации. В парной GQA один ответ используется для двух условий.",
        "",
        "| Вариант | GQA | RealWorldQA | MMStar |",
        "|---|---:|---:|---:|",
    ]
    for arm, title in ARMS.items():
        counts = []
        for name in DATASETS:
            path = folder / arm / name / "predictions.jsonl"
            n = path.read_bytes().count(b"\n") if path.is_file() else 0
            counts.append(f"{n}/{len(work[name])}")
        lines.append("| " + " | ".join([title, *counts]) + " |")
    if (folder / "training.json").is_file():
        fixed, trained = read(folder / "protocol.json"), read(folder / "training.json")
        finished = []
        for arm, title in ARMS.items():
            for name in DATASETS:
                path = folder / arm / name / "predictions.jsonl"
                if not path.is_file() or path.read_bytes().count(b"\n") != len(
                    work[name]
                ):
                    continue
                values = paired_rows(folder, arm, name, work[name], fixed, trained)
                own = sum(r["own"] for r in values)
                other = sum(r["other"] for r in values)
                finished.append(
                    f"| {title} | {DISPLAY[name]} | {own}/{len(values)} | {other}/{len(values)} |"
                )
        if finished:
            lines += [
                "",
                "Завершённые проверки полных ответов",
                "",
                "| Вариант | Набор | Своя картинка | Чужая картинка |",
                "|---|---|---:|---:|",
                *finished,
            ]
    progress = folder / "training_progress.json"
    if progress.exists():
        lines += [
            "",
            f"Дообучение зрительного адаптера завершило {read(progress)['step']} из 64 шагов.",
        ]
    if (folder / "verification.json").exists():
        lines += [
            "",
            "[Итоговая таблица и парные интервалы](../../R3_PROJECTOR_TRANSFER_RESULTS.md)",
        ]
    write(folder / "STATUS.md", "\n".join(lines) + "\n")


def main(bundle):
    results = bundle / "research_results"
    folder = results / "continuations" / NAME
    protocol, trained = read(folder / "protocol.json"), read(folder / "training.json")
    assert trained["selection_protocol"] == digest(folder / "selection_protocol.json")
    assert (
        digest(folder / "test_inputs.json") == protocol["inputs"]
        and digest(folder / "splits.json") == protocol["splits"]
    )
    inputs = read(folder / "test_inputs.json")
    splits = read(folder / "splits.json")
    train, dev = [{h for p in splits[k] for h in p["images"]} for k in ("train", "dev")]
    test = {r[k] for work in inputs.values() for r in work for k in ("source", "image")}
    assert not ((train & dev) | (train & test) | (dev & test))
    summary, comparisons, all_rows = [], [], []
    for name in DATASETS:
        scores = {}
        coordinates = None
        for method in ARMS:
            paired = paired_rows(folder, method, name, inputs[name], protocol, trained)
            all_rows += paired
            population = [
                (
                    r["id"],
                    r["cluster"],
                    r["own_rgb"],
                    r["shuffled_rgb"],
                    r["target"],
                    r["prompt_sha256"],
                )
                for r in paired
            ]
            if coordinates is None:
                coordinates = population
            assert coordinates == population
            scores[method] = np.array([[r["own"], r["other"]] for r in paired])
        groups = defaultdict(list)
        for i, (_, cluster, *_) in enumerate(coordinates):
            groups[cluster].append(i)
        samples = np.random.default_rng(42).integers(
            len(groups), size=(10000, len(groups))
        )
        sizes = np.array([len(v) for v in groups.values()])

        def estimate(x, groups=groups, samples=samples, sizes=sizes):
            values = np.array([x[v].sum() for v in groups.values()])
            boot = values[samples].sum(1) / sizes[samples].sum(1)
            lo, hi = np.percentile(boot * 100, [2.5, 97.5])
            return tuple(round(float(t), 3) for t in (x.mean() * 100, lo, hi))

        for arm, x in scores.items():
            c, s = x.T
            gain, low, high = estimate(c - s)
            paired = [r for r in all_rows if (r["dataset"], r["arm"]) == (name, arm)]
            summary.append(
                {
                    "dataset": name,
                    "arm": arm,
                    "n": len(c),
                    "clusters": len(groups),
                    "correct": int(sum(c)),
                    "shuffled": int(sum(s)),
                    "correct_pct": round(c.mean() * 100, 3),
                    "shuffled_pct": round(s.mean() * 100, 3),
                    "gain_pp": gain,
                    "ci_low": low,
                    "ci_high": high,
                    "correct_to_wrong": int(((c == 1) & (s == 0)).sum()),
                    "wrong_to_correct": int(((c == 0) & (s == 1)).sum()),
                    "changed": sum(
                        r["own_choice"] != r["other_choice"] for r in paired
                    ),
                    "valid_correct": sum(r["own_valid"] for r in paired),
                    "valid_shuffled": sum(r["other_valid"] for r in paired),
                }
            )
        for arm, baseline in (
            ("transfer", "native"),
            ("trained", "transfer"),
            ("trained", "native"),
        ):
            diff = scores[arm] - scores[baseline]
            correct = estimate(diff[:, 0])
            gain = estimate(diff[:, 0] - diff[:, 1])
            comparisons.append(
                {
                    "dataset": name,
                    "arm": arm,
                    "baseline": baseline,
                    "correct_delta": correct[0],
                    "correct_lo": correct[1],
                    "correct_hi": correct[2],
                    "gain_delta": gain[0],
                    "gain_lo": gain[1],
                    "gain_hi": gain[2],
                }
            )
    write(
        folder / "paired_answers.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows),
    )
    write(folder / "summary.csv", tabulate(summary))
    write(folder / "comparisons.csv", tabulate(comparisons))
    choices = []
    for name in DATASETS:
        for arm in ARMS:
            records = [r for r in all_rows if r["dataset"] == name and r["arm"] == arm]
            for condition, key in (
                ("correct", "own_choice"),
                ("shuffled", "other_choice"),
                ("gold", "target"),
            ):
                freq = Counter(r[key] for r in records)
                choices.append(
                    dict(
                        dataset=name,
                        arm=arm,
                        condition=condition,
                        n=len(records),
                        **{c: freq[c] for c in "ABCD"},
                        unparsed=len(records) - sum(freq[c] for c in "ABCD"),
                    )
                )
    write(folder / "choices.csv", tabulate(choices))
    # Markdown table values and the opening conclusions are read back from the exported CSVs.
    with (folder / "summary.csv").open() as f:
        table = list(csv.DictReader(f))
    with (folder / "comparisons.csv").open() as f:
        comp = list(csv.DictReader(f))
    assert len(table) == len(comp) == 9

    def num(x):
        return f"{float(x):.2f}".replace(".", ",")

    def signed(x):
        return f"{float(x):+.2f}".replace(".", ",").replace("-", "−")

    def interval(lo, hi):
        return f"[{signed(lo)}, {signed(hi)}]"

    def describe(row, col, lo, hi):
        return f"{signed(row[col])} п.п. (95% ДИ {interval(row[lo], row[hi])})"

    gqa = {r["arm"]: r for r in table if r["dataset"] == "GQA_fresh"}
    direct = next(
        r
        for r in comp
        if (r["dataset"], r["arm"], r["baseline"])
        == ("GQA_fresh", "trained", "transfer")
    )
    old = next(
        r
        for r in comp
        if (r["dataset"], r["arm"], r["baseline"]) == ("GQA_fresh", "trained", "native")
    )

    def label(r):
        return (
            "выигрыш подтверждён"
            if float(r["ci_low"]) > 0
            else (
                "правильная картинка ухудшила результат"
                if float(r["ci_high"]) < 0
                else "интервал включает ноль"
            )
        )

    ref = "continuations/" + NAME + "/"
    native_counts = [r["visual_tokens"] for r in all_rows if r["arm"] == "native"]
    assert {r["visual_tokens"] for r in all_rows if r["arm"] != "native"} == {66}
    body = [
        "# Влияет ли перенос зрительного адаптера R5 на GigaChat R3?",
        "",
        "На 400 вопросах GQA с одной формулировкой на пару изображений эффект правильной картинки составил "
        + ", ".join(
            f"{signed(gqa[a]['gain_pp'])} п.п. для варианта «{ARMS[a]}» ({label(gqa[a])})"
            for a in ARMS
        )
        + ".",
        "",
        f"На этой выборке наибольшую точность со своей картинкой показал вариант «{ARMS[max(gqa, key=lambda a: int(gqa[a]['correct']))]}». Относительно прямого переноса короткое дообучение изменило точность на правильных изображениях на "
        + describe(direct, "correct_delta", "correct_lo", "correct_hi")
        + " и выигрыш от правильной картинки на "
        + describe(direct, "gain_delta", "gain_lo", "gain_hi")
        + ".",
        "",
        "После дообучения эффект правильной картинки на публичных подвыборках составил "
        + ". ".join(
            f"{r['dataset']} {describe(r, 'gain_pp', 'ci_low', 'ci_high')} — {label(r)}"
            for r in table
            if r["arm"] == "trained" and r["dataset"] != "GQA_fresh"
        )
        + ".",
        "",
        "## Полные сгенерированные ответы",
        "",
        "| Набор | Вариант | Своя картинка | Подмена | Разница, п.п. [95% ДИ] | Смена выбора | Верно → ошибка / ошибка → верно | Допустимый выбор, своя / чужая |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        body.append(
            f"| {DISPLAY[r['dataset']]} | {ARMS[r['arm']]} | {r['correct']}/{r['n']} ({num(r['correct_pct'])}%) | "
            f"{r['shuffled']}/{r['n']} ({num(r['shuffled_pct'])}%) | {signed(r['gain_pp'])} {interval(r['ci_low'], r['ci_high'])} | "
            f"{r['changed']}/{r['n']} | {r['correct_to_wrong']} / {r['wrong_to_correct']} | {r['valid_correct']}/{r['n']} · {r['valid_shuffled']}/{r['n']} |"
        )
    body += [
        "",
        "## Парные различия между вариантами",
        "",
        "| Набор | Сравнение | Изменение точности со своей картинкой, п.п. [95% ДИ] | Изменение выигрыша своя − чужая, п.п. [95% ДИ] |",
        "|---|---|---:|---:|",
    ]
    for r in comp:
        body.append(
            f"| {DISPLAY[r['dataset']]} | {ARMS[r['arm']]} к {ARMS[r['baseline']]} | "
            f"{signed(r['correct_delta'])} {interval(r['correct_lo'], r['correct_hi'])} | "
            f"{signed(r['gain_delta'])} {interval(r['gain_lo'], r['gain_hi'])} |"
        )
    body += [
        "",
        "## Метод и границы вывода",
        "",
        f"Исходная языковая база GigaChat3.1 содержит 10,673 млрд параметров всего и 1,825 млрд активных на токен. Все три варианта используют один энкодер Qwen2.5-VL-7B и исходных экспертов R3. Перенос включает MLP, непрерывную семантическую проекцию, пространственные позиции, распознаватель и четыре коэффициента детализации. На вход R3 после переноса подаются 66 зрительных токенов. Донорские LoRA в языковых слоях исключены. У исходного R3 на этих входах было от {min(native_counts)} до {max(native_counts)} зрительных токенов. Сравнение с исходным R3 включает и изменение длины зрительного входа. Для прямого переноса и дообучения длина одинакова.",
        "",
        f"64 шага AdamW, LR 0,00012, одна пара GQA на шаг. Оптимизировали {trained['trainable']:,} параметров зрительного адаптера. Распознаватель, энкодер, языковая модель, маски и четыре визуальных блока в каждом из 25 MoE-слоёв R3 оставались замороженными. На 24 отдельных парах сначала сравнивали шаги 16/32/48/64 по первому токену. Из-за частого начала ответа со слова Answer до оценки обученной модели на тесте зафиксировали дополнительный отбор. Кандидата первого отбора и последний шаг сравнили на тех же 24 парах по полным ответам (приоритет — своя минус чужая, затем точность и более ранний шаг). По первому токену прошёл шаг {trained['first_token_step']}, финальный шаг — {trained['trained_steps']}. По полным ответам выбран шаг {trained['step']}. Итоговую точность считали по свободной greedy-генерации до 64 токенов и штатному извлечению ответа VLMEvalKit.",
        "",
        "У GQA в каждой паре совпадают вопрос и варианты, ответы противоположны. Перестановка меняет изображения местами. Один и тот же фактический вход декодирован один раз и привязан к обеим оценкам. Для публичных задач оба условия декодированы отдельно. Порядок вариантов, текст промпта и подмены совпадают между методами. RGB-хеши обучающих, проверочных и тестовых изображений этого дообучения разделены.",
        "",
        "95%-е интервалы получены по 10 000 парным bootstrap-выборкам, по парам GQA и исходным изображениям публичных задач. Они описывают изменчивость тестовых примеров при фиксированных весах и одном training seed. Выборка GQA бинарная и сбалансированная. RealWorldQA и MMStar представлены по 32 вопроса из ранее зафиксированных подвыборок. Все три набора ранее использовались в исследованиях предшествующих моделей.",
        "",
        "Смена выбранного варианта учитывает и переходы между двумя ошибками. Чистую пользу подмены на правильное изображение показывает разность переходов между правильными и ошибочными ответами, делённая на число вопросов.",
        "",
        f"В GQA эталоны сбалансированы (200 A, 200 B). После прямого переноса извлечены варианты из {gqa['transfer']['valid_correct']}/400 полных ответов, после дообучения — из {gqa['trained']['valid_correct']}/400. "
        + "Частоты на правильном изображении: "
        + ", ".join(
            f"{ARMS[r['arm']]} — {r['A']} A, {r['B']} B"
            for r in choices
            if r["dataset"] == "GQA_fresh" and r["condition"] == "correct"
        )
        + f". [Частоты выбора по всем условиям]({ref}choices.csv).",
        "",
        "## Примеры",
        "",
    ]
    for name in DATASETS:
        candidates = [
            r for r in all_rows if r["dataset"] == name and r["arm"] == "trained"
        ]
        chosen = []
        for own, other in [(1, 0), (0, 1)]:
            item = next(
                (r for r in candidates if (r["own"], r["other"]) == (own, other)), None
            )
            if item:
                chosen.append(item)
        if not chosen:
            chosen = [candidates[0]]
        for r in chosen:
            body.append(
                f"- {DISPLAY[name]}, ID `{r['id']}`, эталон {r['target']}. Своё изображение дало {r['own_choice']}, чужое — {r['other_choice']}. [Полные ответы]({ref}trained/{name}/predictions.jsonl)"
            )
    body += [
        "",
        "## Что можно утверждать по этому запуску",
        "",
        f"- После дообучения замена правильной картинки в парной GQA изменила точность на {num(gqa['trained']['gain_pp'])} п.п. (своя минус чужая).",
        f"- Относительно исходного R3 эффект соответствия изображения после переноса и обучения изменился на {describe(old, 'gain_delta', 'gain_lo', 'gain_hi')}.",
        "- Каждое утверждение о переносе на публичные задания ограничено размером подвыборки и соответствующим интервалом в таблице.",
        "",
        f"[Итоговый CSV]({ref}summary.csv) · [Парные сравнения]({ref}comparisons.csv) · [Ответы по вопросам]({ref}paired_answers.jsonl) · [Команды]({ref}COMMANDS.md) · [Протокол]({ref}protocol.json) · [Ревизии данных и scorer]({ref}sources.json) · [Проверка переноса весов]({ref}donor_replay.json)",
    ]
    report = results / "R3_PROJECTOR_TRANSFER_RESULTS.md"
    write(report, "\n".join(body) + "\n")
    for r in table:
        assert int(r["correct"]) - int(r["shuffled"]) == int(
            r["correct_to_wrong"]
        ) - int(r["wrong_to_correct"])
    receipt = {
        "questions_per_arm": sum(int(r["n"]) for r in table if r["arm"] == "native"),
        "paired_records": len(all_rows),
        "report_sha256": digest(report),
        "files": {
            n: digest(folder / n)
            for n in (
                "summary.csv",
                "comparisons.csv",
                "choices.csv",
                "paired_answers.jsonl",
                "protocol.json",
                "splits.json",
                "test_inputs.json",
                "training.json",
                "selection_protocol.json",
                "sources.json",
                "donor_replay.json",
            )
        },
        "raw_files": {
            str(p.relative_to(folder)): digest(p)
            for p in sorted(folder.glob("*/*/predictions.jsonl"))
        },
    }
    write(folder / "verification.json", json.dumps(receipt, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT)
    p.add_argument("--status", action="store_true")
    args = p.parse_args()
    if not args.status:
        main(args.bundle.resolve())
    status(args.bundle.resolve())
