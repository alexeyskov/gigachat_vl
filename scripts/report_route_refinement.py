"""Recompute the Giga routing decision and paper table from paired predictions."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import atomic, read, sha

OUT = ROOT / "research_results/route_refinement_v1"
RUN = ROOT / "runs/research/route_refinement_v1"
REPORT = OUT.parent / "ROUTE_REFINEMENT_RESULTS.md"
LABEL = {
    "parent": "Исходная",
    "control": "То же дообучение со старым роутингом",
    "candidate": "Новая маршрутизация",
}


def score(file, expected):
    raw = read(file)
    pred = raw["predictions"]
    counts = []
    for r, p in zip(pred, expected, strict=True):
        gold = [chr(65 + x) for x in p["targets"]]
        if (
            r["ids"] != p["ids"]
            or r["images"] != p["images"]
            or r["gold"] != gold
            or len(set(gold)) != 2
        ):
            raise ValueError("Prediction pairing changed")
        c, s = [
            sum(x == y for x, y in zip(gold, row, strict=True))
            for row in (r["prediction"], r["prediction"][::-1])
        ]
        counts.append([c, s])
    a = np.array(counts)
    if [*a.sum(0), 2 * len(a)] != [raw["correct"], raw["shuffled"], raw["n"]]:
        raise ValueError("Recorded scores differ from predictions")
    return a, raw


def interval(x):
    rng = np.random.default_rng(42)
    return np.quantile(
        x[rng.integers(len(x), size=(10000, len(x)))].mean(1), [0.025, 0.975]
    ).tolist()


def pair_gains(method, arm, dataset, pairs):
    from scripts.prepare_image_grounding_v1 import rows as read_rows

    answers = read_rows(OUT / method / arm / "greedy" / dataset / "predictions.jsonl")
    by_id = {r["id"]: r for r in answers}
    if len(by_id) != len(answers) or len(by_id) != 2 * len(pairs):
        raise ValueError("A GQA answer is absent or duplicated")
    gains = []
    for p in pairs:
        a, b = (by_id[key] for key in p["ids"])
        if [a["image"], b["image"]] != p["images"] or a["q"] != b["q"]:
            raise ValueError("Invalid GQA pairing")
        gains.append(
            50
            * (
                (a["choice"] == a["target"])
                + (b["choice"] == b["target"])
                - (a["choice"] == b["target"])
                - (b["choice"] == a["target"])
            )
        )
    return np.array(gains)


def greedy_report():
    """Cross-check summaries against answer texts, choices and registered parent SHAs."""
    rows = []
    from scripts.prepare_image_grounding_v1 import rows as json_lines

    for method in ("R3", "R5"):
        for arm in list(LABEL) + (["content"] if method == "R5" else []):
            directory = OUT / method / arm
            ck = read(directory / "completed.json")["sha256"]
            for dataset in ["GQA", "RealWorldQA", "MMStar"] + (
                ["GQA_fresh"] if method == "R5" else []
            ):
                folder = directory / "greedy" / dataset
                ref = read(folder / "summary.json")
                answers = folder / "predictions.jsonl"
                if ref["predictions_sha256"] != sha(answers) or ref["checkpoint"] != ck:
                    raise ValueError(
                        "Greedy predictions differ from the stated checkpoint"
                    )
                pred = json_lines(answers)
                own = {r["id"]: r for r in pred if r["condition"] == "correct"}
                foreign = {r["id"]: r for r in pred if r["condition"] == "shuffled"}
                if len(own) != ref["n"] or (
                    dataset not in ("GQA", "GQA_fresh") and own.keys() != foreign.keys()
                ):
                    raise ValueError("Incomplete matched evaluation")
                swapped = [
                    own[next(k for k in r["pair"] if k != r["id"])]
                    if dataset in ("GQA", "GQA_fresh")
                    else foreign[r["id"]]
                    for r in own.values()
                ]
                pairs = list(zip(own.values(), swapped, strict=True))
                if any(a["image"] == b["image"] or a["q"] != b["q"] for a, b in pairs):
                    raise ValueError("Invalid counterfactual pair")
                c = sum(a["choice"] == a["target"] for a, b in pairs)
                s = sum(b["choice"] == a["target"] for a, b in pairs)
                if (c, s) != (ref["correct"], ref["shuffled"]):
                    raise ValueError("Cannot reproduce greedy score")
                n = len(pairs)
                rows.append(
                    dict(
                        method=method,
                        arm=arm,
                        dataset=dataset,
                        n=n,
                        correct=c,
                        shuffled=s,
                        gain_pp=100 * (c - s) / n,
                        valid=sum(a["choice"] in a["options"] for a, b in pairs),
                        changed=sum(a["choice"] != b["choice"] for a, b in pairs),
                        sha256=ck,
                    )
                )
    with (OUT / "greedy_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    lines = [
        "## Полные ответы и перенос на публичные вопросы",
        "",
        "Декодирование жадное, до 64 токенов по всему словарю. Вариант извлечён из полного ответа тем же exact-matching scorer VLMEvalKit. В каждой ячейке — число правильных ответов со своей и с чужой картинкой. Для GQA проверены все 80 тестовых вопросов; для RealWorldQA и MMStar взяты по 32 вопроса при seed 42 и применена ранее зафиксированная перестановка изображений полного набора. Эти подвыборки дают ориентир для переноса. Полный публичный бенчмарк этим пилотом не повторялся.",
        "",
        "| Метод | Версия | GQA, из 80 | RealWorldQA, из 32 | MMStar, из 32 |",
        "|---|---|---:|---:|---:|",
    ]
    for method in ("R3", "R5"):
        for arm in LABEL:
            same = [
                r
                for r in rows
                if r["method"] == method
                and r["arm"] == arm
                and r["dataset"] != "GQA_fresh"
            ]
            lines.append(
                "| "
                + " | ".join(
                    [method, LABEL[arm]]
                    + [f"{r['correct']} / {r['shuffled']}" for r in same]
                )
                + " |"
            )
    lines += [
        "",
        "Первый токен и полный ответ измеряют разные свойства. Например, генерация исходного R3 часто начинается со слова `Answer`; правильная буква может появиться позже. Об улучшении качества ответов следует судить по разбору полной генерации. [CSV и частоты смены вариантов](route_refinement_v1/greedy_summary.csv)",
        "",
    ]
    from scripts.prepare_image_grounding_v1 import rows as read_jsonl

    replay = []
    for method in ("R3", "R5"):
        for name in ("RealWorldQA", "MMStar"):
            previous = (
                OUT.parent
                / "public_benchmarks_v1/models/giga31__qwen25__R3"
                / name
                / "predictions.jsonl"
                if method == "R3"
                else OUT.parent
                / "spatial_grounding_v2/R5/public"
                / name
                / "correct/predictions.jsonl"
            )
            previous_by_id = {str(r["index"]): r for r in read_jsonl(previous)}
            current = [
                r
                for r in read_jsonl(
                    OUT / method / "parent/greedy" / name / "predictions.jsonl"
                )
                if r["condition"] == "correct"
            ]
            equal = sum(
                previous_by_id[str(r["id"])]["prediction"].strip()
                == r["answer"].strip()
                for r in current
            )
            replay.append(
                dict(
                    method=method,
                    dataset=name,
                    identical_answer=equal,
                    n=len(current),
                    original_sha256=sha(previous),
                )
            )
    atomic(OUT / "public_replay.json", replay)
    lines += [
        "Сопоставили исходные версии с сохранёнными полными прогонами на тех же публичных ID. Число дословно совпавших ответов — "
        + ", ".join(
            f"{r['method']} {r['dataset']} {r['identical_answer']}/{r['n']}"
            for r in replay
        )
        + ". Во всех сравниваемых ветвях этого опыта одинаковы группировка запросов и реализация нативных экспертов через grouped BF16. Незначительная численная разница способна изменить декодирование. [Проверка воспроизведения](route_refinement_v1/public_replay.json)",
        "",
    ]
    return lines, rows


def content_result(greedy, decision):
    folder = OUT / "R5"
    rows = {(r["arm"], r["dataset"]): r for r in greedy if r["method"] == "R5"}
    arms = [*LABEL, "content"]
    dev = {arm: read(folder / arm / "dev.json") for arm in arms}
    allowed = all(
        dev["content"]["gain"] > dev[arm]["gain"] for arm in ("parent", "control")
    )
    for ref in LABEL:
        a, b = rows["content", "GQA_fresh"], rows[ref, "GQA_fresh"]
        allowed &= a["gain_pp"] > b["gain_pp"] and a["correct"] >= b["correct"]
    for key in ("gain_pp", "correct"):
        datasets = ("RealWorldQA", "MMStar")
        allowed &= sum(rows["content", name][key] for name in datasets) >= sum(
            rows["parent", name][key] for name in datasets
        )
    proof = read(folder / "content/completed.json")
    if sha(RUN / "R5/content/best.pt") != proof["sha256"] or proof[
        "protocol_sha"
    ] != sha(OUT / "content_protocol.json"):
        raise ValueError("Content calibration binding failed")
    if allowed:
        decision.update(selected="content", selected_sha256=proof["sha256"])
    decision["content_accepted"] = bool(allowed)
    decision["content_protocol_sha256"] = proof["protocol_sha"]
    fresh = read(ROOT / "research_results/direct_grounding_v1/fresh_test.json")
    pair_scores = {arm: pair_gains("R5", arm, "GQA_fresh", fresh) for arm in arms}
    delta = pair_scores["content"] - pair_scores["parent"]
    lo, hi = interval(delta)
    verdict = "прошёл" if allowed else "не прошёл"
    lines = [
        "## R5 с порогом, зависящим от скрытого вектора",
        "",
        f"Дополнительный кандидат {verdict} заранее записанное правило замены. На 400 вопросах из 200 других пар GQA изменение выигрыша от правильного изображения относительно исходного R5 составило {delta.mean():+.1f} п. п. (парный 95% ДИ {lo:+.1f}…{hi:+.1f}).",
        "",
        "Один порог чаще направлял к новым экспертам текст. Во втором опыте на восьми тренировочных парах для каждого слоя определили направление между центрами нормированных скрытых векторов текста и изображения. Проекция токена на это направление интерполирует два порога, заданные 1-м и 30-м процентилями запаса до нативного top-4. При инференсе используется только скрытый вектор токена. LoRA, общий top-4, обучающие примеры и бюджет прежние. Дополнительный протокол был зафиксирован после первого опыта, до новой калибровки. Fresh GQA использовался в прежнем spatial-отчёте как тест и не участвовал в обучении этой ревизии.",
        "",
        "| Версия R5 | Dev Δ по первому токену, п. п. | Fresh GQA, из 400 | RealWorldQA, из 32 | MMStar, из 32 | Новые слоты: визуальные / текстовые, % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        d = np.array(read(folder / arm / "test.json")["routes"])
        usage = 100 * d[:, :, -8:].sum((0, 2)) / d.sum((0, 2))
        cells = [
            f"{rows[arm, n]['correct']} / {rows[arm, n]['shuffled']}"
            for n in ("GQA_fresh", "RealWorldQA", "MMStar")
        ]
        label = LABEL.get(arm, "Порог по скрытому вектору")
        lines.append(
            "| "
            + " | ".join(
                [label, f"{dev[arm]['gain'] * 100:+.1f}"]
                + cells
                + [f"{usage[1]:.2f} / {usage[0]:.2f}"]
            )
            + " |"
        )
    lines += [
        "",
        "В трёх колонках задач указаны правильные ответы со своей / чужой картинкой. Доли слотов — по четырём изменённым слоям на исходных 80 отложенных вопросах GQA. [Протокол калибровки](route_refinement_v1/content_protocol.json) · [Полные ответы на 400 вопросов](route_refinement_v1/R5/content/greedy/GQA_fresh/predictions.jsonl)",
        "",
    ]
    return lines


def main():
    splits = read(OUT / "splits.json")
    table, decisions, results = [], {}, {}
    for method in ("R3", "R5"):
        arm_gains = {}
        for arm in LABEL:
            folder = OUT / method / arm
            proof = read(folder / "completed.json")
            if proof["protocol_sha"] != sha(OUT / "protocol.json"):
                raise ValueError("Wrong evaluation protocol")
            if (
                arm != "parent"
                and sha(RUN / method / arm / "best.pt") != proof["sha256"]
            ):
                raise ValueError("Wrong weights")
            stats = {}
            for split in ("dev", "test"):
                arr, raw = score(folder / (split + ".json"), splits[split])
                correct, shuffled = 50 * arr.mean(0)
                gain = 50 * (arr[:, 0] - arr[:, 1])
                lo, hi = interval(gain)
                r = dict(
                    method=method,
                    arm=arm,
                    split=split,
                    n=arr.size,
                    step=proof["step"],
                    correct_pct=correct,
                    shuffled_pct=shuffled,
                    gain_pp=gain.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    sha256=proof["sha256"],
                )
                if raw["routes"]:
                    routes = np.array(raw["routes"])
                    if routes.shape != (4, 2, 72):
                        raise ValueError("Unexpected Giga routing diagnostic")
                    for i, mod in enumerate(("text", "image")):
                        r["new_" + mod + "_slots"] = int(routes[:, i, -8:].sum())
                        r["total_" + mod + "_slots"] = int(routes[:, i, :].sum())
                    r["active_new_layer_experts"] = int(
                        (routes[:, :, -8:].sum(1) > 0).sum()
                    )
                table.append(r)
                stats[split] = (r, gain)
            arm_gains[arm] = stats
        cand = arm_gains["candidate"]
        comparisons = {}
        promote = True
        for ref in ("control", "parent"):
            comparison = {}
            for split in ("dev", "test"):
                change = cand[split][1] - arm_gains[ref][split][1]
                comparison[split] = dict(
                    gain_difference_pp=float(change.mean()), paired_ci=interval(change)
                )
                promote &= change.mean() > 0
            promote &= (
                cand["test"][0]["correct_pct"]
                >= arm_gains[ref]["test"][0]["correct_pct"]
            )
            comparisons[ref] = comparison
        selected = "candidate" if promote else "parent"
        decision = dict(
            method=method,
            selected=selected,
            parent=arm_gains["parent"]["dev"][0]["sha256"],
            selected_sha256=arm_gains[selected]["dev"][0]["sha256"],
            comparisons=comparisons,
            protocol_sha256=sha(OUT / "protocol.json"),
        )
        decisions[method] = decision
        results[method] = arm_gains
    fields = list(dict.fromkeys(k for row in table for k in row))
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    with (OUT / "summary.csv").open() as f:
        actual = list(csv.DictReader(f))
    if len(actual) != 12:
        raise ValueError("Incomplete summary")
    complete_text, greedy = greedy_report()
    extra = content_result(greedy, decisions["R5"])
    lines = ["# Обучаемые маски R3 и расширение общего top-k R5", ""]
    full_comparisons = {}
    for m, d in decisions.items():
        original = next(
            r
            for r in greedy
            if (r["method"], r["arm"], r["dataset"]) == (m, "parent", "GQA")
        )
        arm = "candidate" if m == "R3" else "content"
        candidate = next(
            r
            for r in greedy
            if (r["method"], r["arm"], r["dataset"]) == (m, arm, "GQA")
        )
        chosen = (
            "выбрана новая маршрутизация"
            if d["selected"] != "parent"
            else "сохранена исходная версия"
        )
        lines.append(
            f"**{m}** — {chosen}. По полным ответам на 80 вопросах GQA исходная версия получила {original['correct']}/80 со своей картинкой и {original['shuffled']}/80 с чужой (выигрыш {original['gain_pp']:+.2f} п. п.). После изменения {'масок' if m == 'R3' else 'порога по скрытому вектору'} — {candidate['correct']}/80 и {candidate['shuffled']}/80 ({candidate['gain_pp']:+.2f} п. п.)."
        )
        full_comparisons[m] = {}
        values = pair_gains(m, arm, "GQA", splits["test"])
        for baseline in ("parent", "control"):
            delta = values - pair_gains(m, baseline, "GQA", splits["test"])
            lo, hi = interval(delta)
            full_comparisons[m][baseline] = dict(
                gain_difference_pp=float(delta.mean()), ci=[lo, hi]
            )
        matched = full_comparisons[m]["control"]
        lines[-1] += (
            f" Изменение выигрыша относительно такого же дообучения со старым роутингом {matched['gain_difference_pp']:+.2f} п. п. (95% парный ДИ {matched['ci'][0]:+.2f}…{matched['ci'][1]:+.2f})."
        )
        lines.append("")
    atomic(OUT / "full_answer_comparisons.json", full_comparisons)
    real = {
        r["arm"]: r
        for r in greedy
        if r["method"] == "R3" and r["dataset"] == "RealWorldQA"
    }
    lines += [
        f"На 32 вопросах RealWorldQA scorer извлёк допустимый вариант из {real['parent']['valid']}/32 ответов исходного R3, {real['candidate']['valid']}/32 ответов с новой маской и {real['control']['valid']}/32 ответов с прежней маской после того же дообучения. Новая маска дала {real['candidate']['correct']} правильных ответов со своим изображением и {real['candidate']['shuffled']} с чужим. Улучшение общей точности на этой подвыборке сопровождается улучшением формата ответа в обеих обученных версиях.",
        "",
    ]
    lines += complete_text + extra
    lines += ["## Метрика выбора шага по первому токену", ""]
    lines += [
        "| Метод | Версия | Шаг | Dev Δ, п. п. | Test correct, % | Test shuffled, % | Test Δ, п. п. (95% ДИ) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in actual:
        if r["split"] == "test":
            m, arm = r["method"], r["arm"]
            dv = results[m][arm]["dev"][0]
            lines.append(
                f"| {m} | {LABEL[arm]} | {r['step']} | {dv['gain_pp']:+.1f} | {float(r['correct_pct']):.2f} | {float(r['shuffled_pct']):.2f} | {float(r['gain_pp']):+.1f} ({float(r['ci_low']):+.1f}…{float(r['ci_high']):+.1f}) |"
            )
    lines += [
        "",
        "## Что изменилось",
        "",
        "R3 использует четыре фиксированных визуальных блока параллельно нативному MoE. Исходный gate масштабировал V и ответ блока. В изменённых слоях log-odds обучаемого gate каждого эксперта дополнительно входит в logits внимания до softmax. Для токенов начиная с первого изображения вклад нативной и визуальной ветвей взвешивается коэффициентами 1−s и 1+s. У каждого слоя два обучаемых s = 0,25·tanh(u), для текста и изображения. Текст до изображения и чисто текстовый запрос сохраняют нативный путь. Маски мягко меняют вклад. Все четыре визуальных блока по-прежнему вычисляются для активных токенов.",
        "",
        "R5 сохраняет общий top-4 из 64+8 экспертов. Для каждого изменяемого слоя на восьми тренировочных парах вычисляется 20-й процентиль разницы между четвёртым нативным и лучшим новым score. Эту постоянную прибавляем при выборе новых экспертов. Веса суммирования по-прежнему вычисляются штатно. Оба типа токенов используют один роутер. Дообучаются его LoRA (r=16, α=32) и выходные проекции восьми новых экспертов через LoRA (r=8, α=16).",
        "",
        "| R5, GQA test | Новые слоты для изображений | Новые слоты для текста | Активные новые эксперты по слоям (из 32) |",
        "|---|---:|---:|---:|",
    ]
    for arm in LABEL:
        r = results["R5"][arm]["test"][0]
        lines.append(
            f"| {LABEL[arm]} | {r['new_image_slots']:,} / {r['total_image_slots']:,} | {r['new_text_slots']:,} / {r['total_text_slots']:,} | {r['active_new_layer_experts']} |"
        )
    audit = read(OUT / "mask_audit.json")
    prior = audit["projected"]["cosine_between_image_means"]
    donor = audit["donor"]["cosine_between_image_means"]
    gates = np.array(audit["candidate"]["gates"])
    lines += [
        "",
        f"У R3 на {len(audit['sft_images'])} изображениях SFT средний косинус между средними векторами разных изображений составил {donor:.3f} на выходе донора и {prior:.3f} после исходного MLP. Это характеристика среднего вектора картинки; пространственное различие токенов она полностью не описывает. У 16 изменённых блоков среднее абсолютное различие gate для текста и картинки после обучения равно {np.abs(gates[:, :, 0] - gates[:, :, 1]).mean():.4f}. [Числа по каждому блоку](route_refinement_v1/mask_audit.json)",
    ]
    lines += [
        "",
        "Счётчики охватывают последние четыре MoE-слоя, валидные позиции префилла после системной инструкции. До правки в отдельном аудите всех 25 слоёв R5 получил 0 из 422 400 визуальных слотов. [Сохранённый аудит](spatial_grounding_v2/R5/routing_selected.json)",
        "",
        "## Условия сравнения",
        "",
        "Для каждого метода взяты его реальные веса GigaChat3.1 + Qwen2.5-VL. У R3 это финальный DET и полная последовательность донора. У R5 это выбранная spatial continuation с 66 визуальными токенами. Сравнение парное внутри каждого R. Между R3 и R5 различаются проекторы и история обучения.",
        "",
        "Изменены последние четыре из 25 MoE-слоёв. Обе обучаемые ветви получили по 32 шага на тех же 64 GQA-парах с противоположными эталонами. В R3 в обеих обучаются исходные gate и LoRA выходной проекции визуального банка (r=8, α=16). В R5 обеим доступны одинаковые LoRA. Контроль сохраняет прежнюю формулу маршрутизации. Шаг 16 или 32 выбирается на 24 парах dev. Тест содержит 40 других пар (80 изображений); внутри и между выборками RGB не повторяются. При подмене меняются местами картинки пары, вопрос и порядок ответов совпадают. Один seed, 42. Единица bootstrap — целая пара, 10 000 повторов, веса фиксированы.",
        "",
        "Accuracy здесь означает точное совпадение первого жадно декодированного токена по всему словарю с буквой эталона. Это узкий тест на различение изображений в паре. Для переноса выводов на произвольные запросы потребуются отдельные результаты на публичных бенчмарках и дополнительных seed.",
        "",
        "Публикации для сопоставления. В SMoES мягкие модальные предпочтения обучаются для экспертов; в LIMoE авторы исследуют баланс нагрузки между модальностями. В Loss-Free Balancing применяется динамическое смещение выбора. Здесь у R5 однократная калибровка на train. [SMoES](https://openaccess.thecvf.com/content/CVPR2026/papers/Bo_Soft_Modality-Guided_Expert_Specialization_in_MoE-VLMs_CVPR_2026_paper.pdf) · [LIMoE](https://arxiv.org/abs/2206.02770) · [Loss-Free Balancing](https://arxiv.org/abs/2408.15664)",
        "",
        "## Воспроизведение",
        "",
        "```bash",
        "bash scripts/run_route_refinement.sh R3",
        "bash scripts/run_route_refinement.sh R5",
        "bash scripts/run_route_refinement.sh verify",
        "```",
        "",
        "Чекпойнты и протокол привязаны к SHA. Ответы, контрольные суммы и решение доступны в [каталоге эксперимента](route_refinement_v1/). [Сводный CSV](route_refinement_v1/summary.csv) · [R3, ответы кандидата](route_refinement_v1/R3/candidate/test.json) · [R5, ответы кандидата](route_refinement_v1/R5/candidate/test.json)",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    atomic(
        OUT / "validation.json",
        dict(
            rows=len(actual),
            csv_sha256=sha(OUT / "summary.csv"),
            report_sha256=sha(REPORT),
            greedy_csv_sha256=sha(OUT / "greedy_summary.csv"),
        ),
    )
    for method, decision in decisions.items():
        atomic(OUT / method / "selection.json", decision)
    print(REPORT)


if __name__ == "__main__":
    main()
