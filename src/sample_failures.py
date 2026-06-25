from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import audit, config

MODES = {
    "fp16_correct_quant_wrong",
    "fp16_wrong_quant_correct",
    "quant_wrong",
    "fp16_wrong",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_raw_map(raw_dir: Path, probe: str, quant: str) -> dict[str, dict]:
    path = raw_dir / f"{probe}__{quant}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    return {row["id"]: row for row in load_jsonl(path)}


def load_probe_map(probe: str) -> dict[str, dict]:
    path = config.PROBES_DIR / f"{probe}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    return {row["id"]: row for row in load_jsonl(path)}


def truncate_middle(text: str, limit: int = 2200) -> str:
    if len(text) <= limit:
        return text
    keep = max(1, (limit - 80) // 2)
    return text[:keep].rstrip() + "\n\n[... middle truncated ...]\n\n" + text[-keep:].lstrip()


def matches_mode(fp16: dict, quant_row: dict, mode: str) -> bool:
    fp16_correct = bool(fp16["correct"])
    quant_correct = bool(quant_row["correct"])
    if mode == "fp16_correct_quant_wrong":
        return fp16_correct and not quant_correct
    if mode == "fp16_wrong_quant_correct":
        return not fp16_correct and quant_correct
    if mode == "quant_wrong":
        return not quant_correct
    if mode == "fp16_wrong":
        return not fp16_correct
    raise ValueError(f"unknown mode {mode!r}")


def _format_choices(item: dict) -> str:
    choices = item.get("choices")
    if not choices:
        return ""
    lines = ["Choices:"]
    for idx, choice in enumerate(choices):
        lines.append(f"- {idx}: {choice}")
    return "\n".join(lines)


def write_failure_samples(
    *,
    probe: str,
    quant: str,
    mode: str,
    n: int,
    raw_dir: Path,
    out_path: Path,
) -> Path:
    if quant == "fp16":
        raise ValueError("quant must be a non-FP16 level")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    fp16_rows = load_raw_map(raw_dir, probe, "fp16")
    quant_rows = load_raw_map(raw_dir, probe, quant)
    probe_items = load_probe_map(probe)

    ids = [item_id for item_id in sorted(fp16_rows) if item_id in quant_rows and matches_mode(fp16_rows[item_id], quant_rows[item_id], mode)]
    selected = ids[:n]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Failure samples: {probe} / {quant} / {mode}",
        "",
        f"Selected {len(selected)} of {len(ids)} matching cases.",
        "",
    ]
    for item_id in selected:
        item = probe_items[item_id]
        fp16 = fp16_rows[item_id]
        quant_row = quant_rows[item_id]
        lines.extend(
            [
                f"## {item_id}",
                "",
                f"- Gold answer: `{item.get('answer')}`",
                f"- FP16 correct: `{bool(fp16['correct'])}`",
                f"- {quant} correct: `{bool(quant_row['correct'])}`",
                "",
            ]
        )
        choices = _format_choices(item)
        if choices:
            lines.extend([choices, ""])
        lines.extend(
            [
                "Prompt:",
                "",
                "```text",
                truncate_middle(str(item["prompt"])),
                "```",
                "",
                "FP16 response:",
                "",
                "```text",
                truncate_middle(str(fp16.get("response", "")), limit=1200),
                "```",
                "",
                f"{quant} response:",
                "",
                "```text",
                truncate_middle(str(quant_row.get("response", "")), limit=1200),
                "```",
                "",
            ]
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=config.PROBE_NAMES, required=True)
    parser.add_argument("--quant", choices=config.QUANT_LEVELS[1:], required=True)
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--mode", choices=sorted(MODES), required=True)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_RESULTS_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    out_path = args.out or audit.AUDIT_DIR / "failure_samples" / f"{args.probe}__{args.quant}__{args.mode}.md"
    path = write_failure_samples(
        probe=args.probe,
        quant=args.quant,
        mode=args.mode,
        n=args.n,
        raw_dir=args.raw_dir,
        out_path=out_path,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
