from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.build_probes_v2 import CHAT_PREFIX, CHAT_SUFFIX
from src.scorers import SCORERS


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_probe(path: Path) -> dict:
    rows = load_jsonl(path)
    probe = path.stem
    errors: list[str] = []
    ids: set[str] = set()
    required = {"id", "probe", "type", "prompt", "choices", "answer", "scorer", "max_tokens"}
    for row in rows:
        missing = required - set(row)
        if missing:
            errors.append(f"missing {sorted(missing)}")
        if row.get("id") in ids:
            errors.append(f"duplicate id {row.get('id')}")
        ids.add(str(row.get("id")))
        if row.get("probe") != probe:
            errors.append(f"bad probe field {row.get('probe')}")
        typ = row.get("type")
        if typ not in {"generate", "loglik", "code"}:
            errors.append(f"bad type {typ}")
        if row.get("scorer") not in SCORERS and row.get("scorer") != "loglik_choice":
            errors.append(f"unknown scorer {row.get('scorer')}")
        if not isinstance(row.get("max_tokens"), int) or int(row.get("max_tokens", -1)) < 0 or int(row.get("max_tokens", 9999)) > 1024:
            errors.append(f"bad max_tokens {row.get('max_tokens')}")
        if typ == "loglik":
            choices = row.get("choices")
            answer = row.get("answer")
            if not isinstance(choices, list) or not choices:
                errors.append("loglik missing choices")
            if not isinstance(answer, int) or not isinstance(choices, list) or not 0 <= answer < len(choices):
                errors.append(f"loglik bad answer {answer}")
            if str(row.get("prompt", "")).startswith(CHAT_PREFIX):
                errors.append("loglik prompt uses chat template")
        elif typ in {"generate", "code"}:
            prompt = str(row.get("prompt", ""))
            if not (prompt.startswith(CHAT_PREFIX) and prompt.endswith(CHAT_SUFFIX)):
                errors.append("generate/code prompt missing Qwen chat template")
            if row.get("choices") is not None:
                errors.append("generate/code choices must be null")
        if typ == "generate" and not isinstance(row.get("answer"), (str, int)):
            errors.append("generate answer must be string or int")
        if typ == "code" and row.get("scorer") != "humaneval_pass1":
            errors.append("code scorer must be humaneval_pass1")
    return {
        "probe": probe,
        "path": str(path),
        "n": len(rows),
        "schema_ok": len(errors) == 0 and len(rows) == config.N_ITEMS_PER_PROBE,
        "errors": "; ".join(sorted(set(errors))),
    }


def main() -> None:
    probes_dir = config.V2_PROBES_DIR
    results_dir = config.RESULTS_V2_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for probe in config.V2_PROBE_NAMES:
        path = probes_dir / f"{probe}.jsonl"
        if not path.exists():
            rows.append({"probe": probe, "path": str(path), "n": 0, "schema_ok": False, "errors": "missing file"})
            continue
        rows.append(validate_probe(path))
    out_path = results_dir / "probe_validation.csv"
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["probe", "path", "n", "schema_ok", "errors"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        status = "ok" if row["schema_ok"] else "FAIL"
        print(f"{row['probe']}: {row['n']} {status} {row['errors']}")
    if not all(row["schema_ok"] for row in rows):
        raise SystemExit(1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
