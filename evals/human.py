import csv
import json
import math
from pathlib import Path
import random
from typing import Any
import uuid

CRITERIA = ("faithfulness", "coverage", "tone", "clarity")


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def export_blind(run_json: Path | str) -> tuple[Path, Path]:
    """Export blind CSV for human scoring and a separate id-to-system key file."""
    run_path = Path(run_json)
    data = json.loads(run_path.read_text(encoding="utf-8"))

    rows: list[dict[str, str]] = []
    key_entries: dict[str, dict[str, Any]] = {}

    for item in data["items"]:
        source_file = item["source_file"]
        for system in ("baseline", "pipeline"):
            entry_id = uuid.uuid4().hex[:8]
            while entry_id in key_entries:
                entry_id = uuid.uuid4().hex[:8]

            draft = item[system]["draft"]
            text = f"{draft['title']}\n\n{draft['body']}"
            rows.append(
                {
                    "id": entry_id,
                    "source_file": source_file,
                    "text": text,
                    "faithfulness": "",
                    "coverage": "",
                    "tone": "",
                    "clarity": "",
                }
            )
            key_entries[entry_id] = {
                "source_file": source_file,
                "system": system,
                "judge_scores": item[system]["scores"],
            }

    random.shuffle(rows)

    human_dir = Path("evals/human")
    human_dir.mkdir(parents=True, exist_ok=True)
    blind_csv = human_dir / "blind.csv"
    key_file = human_dir / "key.json"

    fieldnames = [
        "id",
        "source_file",
        "text",
        "faithfulness",
        "coverage",
        "tone",
        "clarity",
    ]
    with blind_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    key_payload = {
        "run_json": str(run_path),
        "entries": key_entries,
    }
    key_file.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")
    return blind_csv, key_file


def _load_key(csv_path: Path) -> dict[str, dict[str, Any]]:
    candidate = csv_path.with_name("key.json")
    if not candidate.exists():
        candidate = Path("evals/human/key.json")
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    return payload["entries"]


def agreement(csv_path: Path | str) -> dict[str, Any]:
    """Compute within-1-point share and Pearson correlation vs judge scores."""
    path = Path(csv_path)
    entries = _load_key(path)

    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    per_criterion: dict[str, dict[str, float | int | None]] = {}
    all_human: list[float] = []
    all_judge: list[float] = []

    for criterion in CRITERIA:
        human_vals: list[float] = []
        judge_vals: list[float] = []
        for row in rows:
            raw_val = (row.get(criterion) or "").strip()
            if not raw_val:
                continue
            row_id = row["id"]
            if row_id not in entries:
                raise KeyError(f"Unknown id in blind CSV: {row_id}")
            human_score = float(raw_val)
            judge_score = float(entries[row_id]["judge_scores"][criterion])
            human_vals.append(human_score)
            judge_vals.append(judge_score)

        within_1 = sum(
            1 for h, j in zip(human_vals, judge_vals) if abs(h - j) <= 1.0
        )
        n = len(human_vals)
        share = round(within_1 / n, 3) if n else 0.0
        corr = _pearson(human_vals, judge_vals)
        per_criterion[criterion] = {
            "count": n,
            "within_1_share": share,
            "correlation": round(corr, 3) if corr is not None else None,
        }
        all_human.extend(human_vals)
        all_judge.extend(judge_vals)

    total_n = len(all_human)
    overall_within_1 = (
        round(
            sum(1 for h, j in zip(all_human, all_judge) if abs(h - j) <= 1.0)
            / total_n,
            3,
        )
        if total_n
        else 0.0
    )
    overall_corr = _pearson(all_human, all_judge)
    result: dict[str, Any] = {
        "per_criterion": per_criterion,
        "overall_within_1_share": overall_within_1,
        "overall_correlation": round(overall_corr, 3)
        if overall_corr is not None
        else None,
    }

    for criterion, metrics in per_criterion.items():
        corr_str = (
            f"{metrics['correlation']:.3f}"
            if metrics["correlation"] is not None
            else "N/A"
        )
        print(
            f"{criterion}: within_1={metrics['within_1_share']:.3f}, "
            f"correlation={corr_str} (n={metrics['count']})"
        )
    overall_corr_str = (
        f"{result['overall_correlation']:.3f}"
        if result["overall_correlation"] is not None
        else "N/A"
    )
    print(
        f"Overall: within_1={overall_within_1:.3f}, "
        f"correlation={overall_corr_str}"
    )
    return result
