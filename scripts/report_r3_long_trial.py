"""Report the time-bounded Giga R3 study from resumable prediction files on CPU."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import atomic, read, rows, sha
from scripts.report_r3_bridge_trial import write

OUT = ROOT / "research_results/continuations/r3_long_grounding_v1"
TITLES = {
    "transfer": "Прямой перенос",
    "response": "Полный ответ",
    "anchored": "Полный ответ с сохранением зрительных признаков",
    "residual": "Остаточный адаптер",
    "finalist": "Лучший обученный вариант",
    "runner_up": "Второй обученный вариант",
    "third": "Третий обученный вариант",
}


def progress():
    budget = read(OUT / "budget.json")
    state = read(OUT / "status.json") if (OUT / "status.json").exists() else {}
    stamp = lambda t: time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t))
    lines = [
        "# Длинная серия GigaChat R3 с энкодером Qwen",
        "",
        f"Начало {stamp(budget['started'])}. Плановая граница новых циклов обучения {stamp(budget['train_end'])}. Жёсткий предел всей серии {stamp(budget['deadline'])}.",
        "",
        "Этап — "
        + state.get("phase", "подготовка")
        + ". Последнее обновление "
        + stamp(state.get("utc", budget["started"]))
        + ".",
    ]
    import shutil

    free = shutil.disk_usage(OUT).free / 2**30
    lines += [
        "",
        f"На рабочем диске свободно {free:.1f} ГиБ. Резерв для сохранения весов — 32 ГиБ.",
    ]
    if "arm" in state:
        lines += [
            "",
            f"Вариант {TITLES.get(state['arm'], state['arm'])}, шаг {state.get('step', 0)}.",
        ]
    if (OUT / "round.json").exists():
        record = read(OUT / "round.json")
        lines += [
            "",
            f"Последний общий цикл {record['round']} завершён на шаге {record['step']} для всех трёх вариантов. Длительность цикла {record['seconds'] / 60:.1f} мин.",
            "",
        ]
    lines += [
        "",
        "| Вариант | Шаг | Dev со своей картинкой | С чужой | Разница, п.п. |",
        "|---|---:|---:|---:|---:|",
    ]
    log = ROOT / "logs/research/r3_long_grounding_v1/train.log"
    if log.exists():
        updates = {}
        for line in log.read_text(errors="replace").splitlines():
            fields = line.split()
            if len(fields) == 6 and fields[0] == "update":
                _, arm, step, objective, anchor, norm = fields
                updates[(arm, int(step))] = (objective, anchor, norm)
        if updates:
            write(
                OUT / "training_curve.csv",
                "arm,step,supervised_loss,anchor_loss,grad_norm_before_clip\n"
                + "".join(
                    f"{arm},{step},{obj},{anchor},{norm}\n"
                    for (arm, step), (obj, anchor, norm) in sorted(updates.items())
                ),
            )
    markers = [OUT / "dev/transfer/summary.json"]
    markers += sorted((OUT / "dev").glob("*/step_*/summary.json"))
    for p in markers:
        if not p.exists():
            continue
        r = read(p)
        arm = "transfer" if p.parent.name == "transfer" else p.parents[1].name
        step = 0 if arm == "transfer" else int(p.parent.name[5:])
        lines.append(
            f"| {TITLES.get(arm, arm)} | {step} | {r['correct']}/{r['n']} | {r['shuffled']}/{r['n']} | {r['gain'] * 100 / r['n']:+.2f} |"
        )
    for p in sorted((OUT / "heldout").glob("*/*/predictions.jsonl")):
        n = sum(1 for _ in p.open())
        lines += [
            "",
            f"{TITLES.get(p.parents[1].name, p.parents[1].name)}, {p.parent.name} — сохранено {n} генераций.",
        ]
    write(OUT / "STATUS.md", "\n".join(lines) + "\n")


def stats(folder, dataset):

    info = read(folder / "summary.json")
    file = folder / "predictions.jsonl"
    if (
        sha(file) != info["predictions_sha256"]
        or read(folder / "protocol.json")["weights"] != info["weights"]
    ):
        raise ValueError("Inconsistent evaluated checkpoint: " + str(folder))
    raw = rows(file)
    by = {(r["id"], r["condition"]): r for r in raw}
    if len(by) != len(raw):
        raise ValueError("Duplicate prediction")
    protocol = sha(folder / "protocol.json")
    keyed = {}
    for a in raw:
        assert (
            a["protocol"] == protocol
            and a["score"] == int(a["choice"] == a["target"])
            and a["visual_tokens"] == [66]
        )
        if a["condition"] != "correct":
            continue
        if "pair" in a:
            b = by[next(i for i in a["pair"] if i != a["id"]), "correct"]
            group = tuple(sorted(a["pair"]))
        else:
            b = by[a["id"], "shuffled"]
            group = a["source"]
        if (
            a["image"] == b["image"]
            or a["prompt_sha256"] != b["prompt_sha256"]
            or a["options"] != b["options"]
        ):
            raise ValueError("Invalid paired inputs")
        keyed[str(a["id"])] = (
            group,
            a["source"],
            b["image"],
            a["target"],
            int(a["choice"] == a["target"]),
            int(b["choice"] == a["target"]),
            int(a["choice"] != b["choice"]),
            int(a["choice"] in a["options"]),
        )
    assert (
        len(keyed)
        == info["n"]
        == {"GQA_new": 320, "RealWorldQA": 765, "MMStar": 1500}[dataset]
    )
    assert (
        sum(r[4] for r in keyed.values()) == info["correct"]
        and sum(r[5] for r in keyed.values()) == info["shuffled"]
    )
    return keyed


def estimate(groups, scores):
    from collections import defaultdict

    import numpy as np

    clustered = defaultdict(list)
    for group, value in zip(groups, scores, strict=True):
        clustered[group].append(value)
    sums = np.array([sum(x) for x in clustered.values()])
    sizes = np.array([len(x) for x in clustered.values()])
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(40):
        draws = rng.integers(len(sums), size=(250, len(sums)))
        boot.extend(sums[draws].sum(1) / sizes[draws].sum(1))
    limits = np.percentile(boot, [2.5, 97.5]) * 100
    return [float(np.mean(scores) * 100), *map(float, limits)]


def report(bundle, final=False):
    import numpy as np

    from scripts.report_r3_bridge_trial import tabulate

    results = bundle / "research_results"
    out = results / "continuations/r3_long_grounding_v1"
    budget = read(out / "budget.json")
    selection = (
        read(out / "selection.json") if (out / "selection.json").is_file() else None
    )
    tables = []
    diffs = []
    checks = {}
    for dataset in ("GQA_new", "RealWorldQA", "MMStar"):
        matched = {}
        for arm in ("transfer", "finalist", "runner_up", "third"):
            folder = out / "heldout" / arm / dataset
            if not (folder / "summary.json").is_file():
                continue
            keyed = stats(folder, dataset)
            checks[str((folder / "predictions.jsonl").relative_to(out))] = sha(
                folder / "predictions.jsonl"
            )
            ids = sorted(keyed)
            coords = [keyed[i][:4] for i in ids]
            arr = np.array([keyed[i][4:] for i in ids])
            c, s, ch, valid = arr.T
            effect, low, hi = estimate([r[0] for r in coords], c - s)
            tables.append(
                dict(
                    dataset=dataset,
                    arm=arm,
                    n=len(ids),
                    correct=int(c.sum()),
                    shuffled=int(s.sum()),
                    own_accuracy=round(100 * c.mean(), 4),
                    shuffled_accuracy=round(100 * s.mean(), 4),
                    gain_pp=round(effect, 4),
                    lower=round(low, 4),
                    upper=round(hi, 4),
                    changed=int(ch.sum()),
                    valid=int(valid.sum()),
                    correct_to_wrong=int(((c == 1) & (s == 0)).sum()),
                    wrong_to_correct=int(((c == 0) & (s == 1)).sum()),
                )
            )
            matched[arm] = (ids, coords, arr)
        if "transfer" not in matched:
            continue
        ids, coords, base = matched["transfer"]
        for arm in ("finalist", "runner_up", "third"):
            if arm not in matched:
                continue
            j, other, x = matched[arm]
            assert ids == j and coords == other
            d = x - base
            acc = estimate([r[0] for r in coords], d[:, 0])
            gain = estimate([r[0] for r in coords], d[:, 0] - d[:, 1])
            diffs.append(
                dict(
                    dataset=dataset,
                    arm=arm,
                    own_delta=round(acc[0], 4),
                    own_lo=round(acc[1], 4),
                    own_hi=round(acc[2], 4),
                    gain_delta=round(gain[0], 4),
                    gain_lo=round(gain[1], 4),
                    gain_hi=round(gain[2], 4),
                )
            )
    if tables:
        write(out / "summary.csv", tabulate(tables))
    if diffs:
        write(out / "comparisons.csv", tabulate(diffs))
    name = lambda arm: (
        TITLES[arm]
        if not selection or arm == "transfer"
        else TITLES[
            selection["ranking"][{"finalist": 0, "runner_up": 1, "third": 2}[arm]]
        ]
    )
    expected = {
        (arm, dataset)
        for arm in ("transfer", "finalist")
        for dataset in ("GQA_new", "RealWorldQA", "MMStar")
    }
    complete = expected.issubset({(r["arm"], r["dataset"]) for r in tables})
    title = "Длительное дообучение GigaChat R3 с визуальным входом Qwen"
    lines = ["# " + title, ""]
    if not complete:
        lines += [
            "Промежуточный отчёт. Основное сравнение завершено для "
            + str(len([d for d in diffs if d["arm"] == "finalist"]))
            + " из трёх наборов.",
            "",
        ]
    if selection:
        lines += [
            f"По заранее зафиксированной проверке на dev выбран вариант «{TITLES[selection['deployment']]}». "
            f"Лучший из обученных вариантов — «{name('finalist')}». Каждый прошёл {selection['steps_per_arm']} шагов.",
            "",
        ]
    else:
        lines += [
            "Обученные варианты отбираются по 128 вопросам отдельной GQA dev. Прямой перенос R5 служит исходным контролем.",
            "",
        ]
    for r in diffs:
        if r["arm"] == "finalist":
            lines += [
                f"**{r['dataset']}**. Изменение точности с правильной картинкой относительно контроля {r['own_delta']:+.2f} п.п. "
                f"(95% ДИ {r['own_lo']:+.2f}…{r['own_hi']:+.2f}). Изменение эффекта соответствия вопроса изображению "
                f"{r['gain_delta']:+.2f} п.п. (95% ДИ {r['gain_lo']:+.2f}…{r['gain_hi']:+.2f}).",
                "",
            ]
    if tables:
        lines += [
            "| Набор | Вариант | Верно со своей | Верно с чужой | Выигрыш, п.п. [95% ДИ] | Смена ответа |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in tables:
            lines += [
                f"| {r['dataset']} | {name(r['arm'])} | {r['correct']}/{r['n']} ({r['own_accuracy']:.2f}%) | {r['shuffled']}/{r['n']} ({r['shuffled_accuracy']:.2f}%) | {r['gain_pp']:+.2f} [{r['lower']:+.2f}, {r['upper']:+.2f}] | {r['changed']} |"
            ]
    text_scores = []
    for path in sorted((out / "text_only").glob("*/summary.json")):
        summary = read(path)
        file = path.parent / "predictions.jsonl"
        assert sha(file) == summary["predictions_sha256"]
        raw = rows(file)
        assert (
            len(raw) == summary["n"]
            and all(r["visual_tokens"] == [] for r in raw)
            and sum(r["choice"] == r["target"] for r in raw) == summary["correct"]
        )
        text_scores.append(
            dict(
                dataset=path.parent.name,
                n=summary["n"],
                correct=summary["correct"],
                accuracy=100 * summary["correct"] / summary["n"],
            )
        )
    if text_scores:
        write(out / "text_only_summary.csv", tabulate(text_scores))
        lines += [
            "",
            "## Общий текстовый контроль",
            "",
            "У всех вариантов одна замороженная языковая часть. На тех же вопросах проверили путь без изображения. Вызов проектора запрещён проверочным хуком, число зрительных токенов равно нулю.",
            "",
            "| Набор | Верно по одному тексту |",
            "|---|---:|",
        ]
        for r in text_scores:
            lines.append(
                f"| {r['dataset']} | {r['correct']}/{r['n']} ({r['accuracy']:.2f}%) |"
            )
    second_scores = []
    for path in sorted((out / "second_shuffle").glob("*/*/summary.json")):
        entry = read(path)
        protocol = read(path.parent / "protocol.json")
        predictions = path.parent / "predictions.jsonl"
        own_file = (
            out / "heldout" / entry["arm"] / entry["dataset"] / "predictions.jsonl"
        )
        assert sha(predictions) == entry["predictions_sha256"]
        assert sha(own_file) == protocol["own_predictions_sha256"]
        raw = rows(predictions)
        own_count = sum(
            r["score"] for r in rows(own_file) if r["condition"] == "correct"
        )
        assert len(raw) == entry["n"] and own_count == entry["own"]
        assert sum(r["score"] for r in raw) == entry["second_shuffled"]
        second_scores.append(
            {k: v for k, v in entry.items() if k != "predictions_sha256"}
        )
    if second_scores:
        write(out / "second_shuffle_summary.csv", tabulate(second_scores))
        lines += [
            "",
            "## Проверка на второй карте подмен",
            "",
            "Для каждого вопроса взята другая фотография, отличная по RGB и от исходной, и от первой подмены. Эти ответы получены после отбора модели.",
            "",
            "| Набор | Вариант | Своя | Вторая подмена | Выигрыш, п.п. [95% ДИ] |",
            "|---|---|---:|---:|---:|",
        ]
        for r in second_scores:
            lines.append(
                f"| {r['dataset']} | {name(r['arm'])} | {r['own']}/{r['n']} | {r['second_shuffled']}/{r['n']} | {r['gain_pp']:+.2f} [{r['lower']:+.2f}, {r['upper']:+.2f}] |"
            )
    ref = "continuations/r3_long_grounding_v1/"
    lines += [
        "",
        "Сравниваются свободные ответы на одни и те же вопросы с исходным и чужим изображением. В GQA изображения меняются местами внутри пары с противоположными эталонами. Для 95%-х интервалов выполнено 10 000 парных bootstrap-выборок по парам GQA или исходным изображениям публичных заданий. Выводы относятся к одному training seed и фиксированным весам.",
        "",
        f"[Ход серии]({ref}STATUS.md) · [Протокол и команды]({ref}PROTOCOL.md)",
    ]
    if tables:
        lines[-1] += f" · [Таблица]({ref}summary.csv)"
    if diffs:
        lines[-1] += f" · [Парные различия]({ref}comparisons.csv)"
    file = results / "R3_LONG_GROUNDING_RESULTS.md"
    write(file, "\n".join(lines) + "\n")
    if final:
        import csv

        if tables:
            with (out / "summary.csv").open() as handle:
                saved = list(csv.DictReader(handle))
            assert len(saved) == len(tables)
            for row, data in zip(saved, tables, strict=True):
                assert row == {k: str(v) for k, v in data.items()}
                expected_cells = (
                    f"| {name(row['arm'])} | {row['correct']}/{row['n']} "
                    f"({float(row['own_accuracy']):.2f}%) | {row['shuffled']}/{row['n']} "
                    f"({float(row['shuffled_accuracy']):.2f}%) | {float(row['gain_pp']):+.2f}"
                )
                if expected_cells not in file.read_text():
                    raise ValueError("Markdown and published CSV differ")
        stamp = out / "finished.json"
        existing = read(stamp) if stamp.exists() else {}
        ended = existing.get("end", time.time())
        atomic(
            stamp,
            dict(
                end=ended,
                wall_hours=round((ended - budget["started"]) / 3600, 4),
                complete=complete,
                paired_datasets=sum(d["arm"] == "finalist" for d in diffs),
                paired_comparisons=len(diffs),
                answers_sha256=checks,
                report_sha256=sha(file),
                scores_sha256=sha(out / "summary.csv") if tables else None,
                comparisons_sha256=sha(out / "comparisons.csv") if diffs else None,
                verified_csv_rows=len(tables),
            ),
        )
        if bundle == ROOT:
            atomic(
                out / "status.json",
                dict(
                    phase="завершено"
                    if complete
                    else "бюджет исчерпан, результаты частичные",
                    utc=ended,
                ),
            )
            progress()
    print(file, flush=True)


def publish_final():
    """Verify that each finished score and its weights reached the two server-side bundles."""
    import subprocess

    manifest = read(OUT / "weights.json") if (OUT / "weights.json").is_file() else {}
    evidence = [
        ROOT / "research_results/R3_LONG_GROUNDING_RESULTS.md",
        OUT / "finished.json",
        OUT / "PROTOCOL.md",
        OUT / "STATUS.md",
        OUT / "pairs.json",
    ]
    evidence += [
        p
        for p in (
            OUT / "summary.csv",
            OUT / "comparisons.csv",
            OUT / "text_only_summary.csv",
            OUT / "second_shuffle_summary.csv",
            OUT / "weights.json",
        )
        if p.is_file()
    ]
    evidence.extend(sorted(OUT.glob("second_shuffle/*/map.json")))
    for summary in [
        *OUT.glob("heldout/*/*/summary.json"),
        *OUT.glob("text_only/*/summary.json"),
        *OUT.glob("second_shuffle/*/*/summary.json"),
    ]:
        evidence += [
            summary,
            summary.parent / "predictions.jsonl",
            summary.parent / "protocol.json",
        ]
    for profile in ("metrics", "all-final"):
        subprocess.run(
            [
                sys.executable,
                "scripts/prepare_paper_export_v2.py",
                "--profile",
                profile,
            ],
            cwd=ROOT,
            check=True,
        )
        bundle = ROOT / "exports/paper_v2" / profile
        for file in evidence:
            if sha(bundle / file.relative_to(ROOT)) != sha(file):
                raise ValueError(f"Published {profile} file differs: {file}")
        for rel, expected in manifest.items():
            if profile == "metrics":
                if (bundle / rel).exists():
                    raise ValueError("Weights in metrics-only bundle")
            elif sha(bundle / rel) != expected["sha256"]:
                raise ValueError("Published model differs from selection receipt")
    print(
        "Verified both exports, files",
        len(evidence),
        "weights",
        len(manifest),
        flush=True,
    )


def monitor():
    budget = read(OUT / "budget.json")
    previous = None
    while not (OUT / "finished.json").is_file():
        markers = [
            *sorted((OUT / "heldout").glob("*/*/summary.json")),
            *sorted((OUT / "text_only").glob("*/summary.json")),
            *sorted((OUT / "second_shuffle").glob("*/*/summary.json")),
            OUT / "selection.json",
        ]
        current = [(str(p), p.stat().st_mtime_ns) for p in markers if p.is_file()]
        if time.time() >= budget["deadline"] + 15:
            report(ROOT, final=True)
            publish_final()
            break
        progress()
        if previous != current:
            report(ROOT)
            previous = current
        time.sleep(60)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--final", action="store_true")
    p.add_argument("--bundle", type=Path, default=ROOT)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if a.watch:
        monitor()
        raise SystemExit(0)
    if a.bundle.resolve() == ROOT:
        progress()
    report(a.bundle.resolve(), final=a.final)
    if a.final and a.bundle.resolve() == ROOT:
        publish_final()
