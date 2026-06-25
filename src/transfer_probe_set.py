from __future__ import annotations


DEFAULT_TRANSFER_PROBES = [
    "arithmetic_easy",
    "char_count",
    "code_humaneval",
    "instruction_format_strict",
    "translation_ende_alias",
    "trivia_alias_checked",
    "blimp_grammar",
]

OPTIONAL_CONTROL_PROBES = [
    "needle_depth_stress",
]

EXCLUDED_FROM_HEADLINE = {
    "char_reverse": "v2 FP16 baseline was floor",
    "arithmetic_multistep": "v2 FP16 baseline was weak",
}

DEFAULT_TARGETED_QUANTS = ["fp16", "q4_k_m", "q3_k_m", "q2_k"]


def selected_transfer_probes(*, include_controls: bool = False, explicit: list[str] | None = None) -> list[str]:
    if explicit:
        return explicit
    probes = list(DEFAULT_TRANSFER_PROBES)
    if include_controls:
        probes.extend(OPTIONAL_CONTROL_PROBES)
    return probes
