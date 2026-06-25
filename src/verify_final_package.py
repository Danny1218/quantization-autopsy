from __future__ import annotations

import re
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.check_final_report_claims import write_claim_check


FINAL_REPORT_DIR = config.ROOT_DIR / "final_report"
FIGURES_DIR = FINAL_REPORT_DIR / "figures"

REQUIRED_FINAL_FILES = [
    FINAL_REPORT_DIR / "FINAL_REPORT.md",
    FINAL_REPORT_DIR / "ABSTRACT.md",
    FINAL_REPORT_DIR / "PUBLIC_SUMMARY.md",
    FINAL_REPORT_DIR / "CLAIMS_AND_CAVEATS.md",
    FINAL_REPORT_DIR / "REPRODUCIBILITY.md",
    FINAL_REPORT_DIR / "LIMITATIONS.md",
    FINAL_REPORT_DIR / "RESULTS_INDEX.md",
    FINAL_REPORT_DIR / "CLAIM_CHECK.csv",
]

REQUIRED_FIGURES = [
    FIGURES_DIR / "qwen_v2_paired_degradation_counts.png",
    FIGURES_DIR / "smollm2_paired_degradation_counts.png",
    FIGURES_DIR / "degradation_count_comparison.png",
    FIGURES_DIR / "first_paired_degradation_by_shared_probe.png",
    FIGURES_DIR / "fragility_rank_comparison.png",
]

FIGURE_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def require_existing_nonempty(paths: list[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"missing required final package files:\n{joined}")

    empty = [path for path in paths if path.stat().st_size == 0]
    if empty:
        joined = "\n".join(str(path) for path in empty)
        raise ValueError(f"required final package files are empty:\n{joined}")


def verify_figure_links() -> int:
    report_path = FINAL_REPORT_DIR / "FINAL_REPORT.md"
    report_text = report_path.read_text(encoding="utf-8")
    links = FIGURE_LINK_RE.findall(report_text)
    if not links:
        raise ValueError(f"no figure links found in {report_path}")

    broken: list[str] = []
    outside_figures: list[str] = []
    for link in links:
        link_path = Path(link)
        if link_path.is_absolute() or ".." in link_path.parts or link_path.parts[:1] != ("figures",):
            outside_figures.append(link)
            continue
        resolved = FINAL_REPORT_DIR / link_path
        if not resolved.exists():
            broken.append(link)

    if outside_figures:
        raise ValueError("figure links must point under final_report/figures: " + ", ".join(outside_figures))
    if broken:
        raise FileNotFoundError("broken figure links in final report: " + ", ".join(broken))
    return len(links)


def main() -> None:
    claim_check = write_claim_check(require_final_report=True)
    required_paths = REQUIRED_FINAL_FILES + REQUIRED_FIGURES
    require_existing_nonempty(required_paths)
    figure_link_count = verify_figure_links()
    print(f"verified {len(claim_check)} final-report claims")
    print(f"verified {len(required_paths)} required final package files")
    print(f"verified {figure_link_count} final-report figure links")
    print("final package verification ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
