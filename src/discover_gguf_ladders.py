from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.model_registry import list_models
from src.transfer_probe_set import DEFAULT_TARGETED_QUANTS


def quant_suffixes() -> list[str]:
    return sorted(config.QUANT_LEVELS, key=len, reverse=True)


def parse_gguf_name(path: Path) -> tuple[str, str] | None:
    stem = path.stem
    for quant in quant_suffixes():
        suffix = f"-{quant}"
        if stem.endswith(suffix):
            return stem[: -len(suffix)], quant
    return None


def scan_roots(roots: list[Path]) -> dict[tuple[Path, str], dict[str, Path]]:
    groups: dict[tuple[Path, str], dict[str, Path]] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.gguf"):
            parsed = parse_gguf_name(path)
            if parsed is None:
                continue
            prefix, quant = parsed
            groups.setdefault((path.parent, prefix), {})[quant] = path
    return groups


def safe_model_key(prefix: str) -> str:
    key = re.sub(r"[^a-zA-Z0-9]+", "_", prefix).strip("_").lower()
    return key or "candidate_model"


def relative_or_absolute(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(config.ROOT_DIR))
    except ValueError:
        return str(path.resolve())


def registry_entry(model_key: str, directory: Path, prefix: str, quants: list[str]) -> dict:
    return {
        model_key: {
            "display_name": prefix,
            "family": "TODO",
            "size_label": "TODO",
            "gguf_prefix": prefix,
            "models_dir": relative_or_absolute(directory),
            "quant_levels": quants,
            "notes": "Discovered locally. Fill family/size/provenance before running transfer calibration.",
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, action="append", help="Directory to scan recursively. Defaults to ./models.")
    parser.add_argument("--required", action="append", choices=config.QUANT_LEVELS, help="Required quant level. Defaults to targeted transfer quants.")
    parser.add_argument("--include-known", action="store_true", help="Include prefixes already present in the model registry.")
    parser.add_argument("--registry-template", action="store_true", help="Print JSON snippets for complete candidate ladders.")
    args = parser.parse_args()

    roots = args.root or [config.MODELS_DIR]
    required = args.required or DEFAULT_TARGETED_QUANTS
    groups = scan_roots(roots)
    known_prefixes = {cfg.gguf_prefix for cfg in list_models()} if not args.include_known else set()
    if not groups:
        print("no GGUF files with recognized -{quant}.gguf suffixes found")
        return

    complete_templates = {}
    for (directory, prefix), quants in sorted(groups.items(), key=lambda item: (str(item[0][0]), item[0][1])):
        if prefix in known_prefixes:
            print(f"known      prefix={prefix} dir={directory}")
            print("  skipped: already present in model registry")
            continue
        present = [q for q in required if q in quants]
        missing = [q for q in required if q not in quants]
        status = "complete" if not missing else "incomplete"
        print(f"{status:10s} prefix={prefix} dir={directory}")
        print(f"  present: {', '.join(present) if present else '<none>'}")
        print(f"  missing: {', '.join(missing) if missing else '<none>'}")
        if not missing:
            key = safe_model_key(prefix)
            complete_templates.update(registry_entry(key, directory, prefix, required))

    if args.registry_template:
        if complete_templates:
            print(json.dumps(complete_templates, indent=2))
        else:
            print("no complete candidate ladders found for registry template")


if __name__ == "__main__":
    main()
