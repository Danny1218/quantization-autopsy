# V2 Calibrated Follow-up Plan

## Why V1 Is Valuable But Not Final

The v1 Qwen2.5-3B run is a useful pilot because it produced a complete quantization ladder, frozen probes, item-level raw outputs, and an initial capability-level death-order analysis. The audit adds paired statistics and calibration diagnostics without mutating v1 artifacts.

It is not final because several probes are poorly calibrated for this 3B fallback model. Arithmetic and character manipulation start from weak FP16 baselines, while needle retrieval is at ceiling. Those probes can still reveal failures, but they are not ideal for estimating smooth degradation curves.

## What Calibration Means

Calibration means each probe's FP16 baseline is high enough to show meaningful loss but not so high that only catastrophic failure is visible. For degradation probes, the target FP16 accuracy range is 50% to 90%. Ceiling probes are acceptable only when the question is specifically whether extreme quantization causes a catastrophic break.

## Proposed V2 Probes

- `arithmetic_easy`: simpler one- and two-step arithmetic tuned for a usable FP16 baseline.
- `arithmetic_multistep`: harder arithmetic retained as a stress test, but separated from the easy probe.
- `char_reverse`: string reversal as its own probe.
- `char_count`: character counting as its own probe.
- `translation_ende_alias`: EN-DE phrases with alias-aware German variants and article handling.
- `trivia_alias_checked`: trivia items with checked aliases and answer normalization.
- `needle_depth_stress`: calibrated depth/length buckets, including one explicit ceiling/catastrophic-failure stress split.
- `code_humaneval`: keep as a high-value generative capability probe.
- `blimp_grammar` and/or `winogrande`: keep one or two robust loglik controls.

## Target FP16 Accuracy Ranges

- Most degradation probes should land between 50% and 90% FP16 accuracy.
- Ceiling probes are acceptable only if explicitly labeled as catastrophic-failure probes.
- Avoid using probes below 25% FP16 accuracy as headline degradation evidence.

## Recommended First V2 Sweep

Quant levels:

- `fp16`
- `q4_k_m`
- `q3_k_m`
- `q2_k`

Probes:

- `arithmetic_easy`
- `arithmetic_multistep`
- `code_humaneval`
- `translation_ende_alias`
- `trivia_alias_checked`
- `needle_depth_stress`
- `blimp_grammar` or `winogrande`

Store prompts in `probes_v2_calibrated/`. Do not overwrite `probes/`. The implemented scaffold writes:

- `arithmetic_easy`
- `arithmetic_multistep`
- `char_reverse`
- `char_count`
- `translation_ende_alias`
- `trivia_alias_checked`
- `needle_depth_stress`
- `instruction_format_strict`
- `code_humaneval`
- `blimp_grammar`

Raw v2 model outputs go to `results_v2/raw/`; analysis outputs go to `results_v2/`.

## Acceptance Criteria For Full V2 Expansion

- At least 4 probes have usable FP16 baselines.
- At least 2 probes show paired significant degradation.
- No more than 2 probes are ceiling or floor at FP16.
- Non-monotonic first hits are reported separately from persistent deaths.
- Paired statistics are the primary death rule before expanding to the full ladder.
