# GGUF quantization fragility is model-family-specific: Qwen2.5-3B mostly degraded at Q2_K, while SmolLM2 1.7B showed earlier Q4_K_M/Q3_K_M degradation on shared calibrated probes.

## Abstract / TL;DR

Qwen2.5-3B found 7 paired-significant degradation cells in the calibrated v2 targeted run (Q4=0, Q3=1, Q2=6), a mostly Q2-only pattern. SmolLM2 found 7 paired-significant degradation cells in the transfer run (Q4=1, Q3=2, Q2=4), including earlier Q4/Q3 degradation. The shared Q2-only probes dropped from 5 in Qwen2.5-3B to 2 in SmolLM2, and the cross-model comparison classified the transfer run as `earlier_degradation_in_transfer_model`. The final conclusion is model-family-specific fragility: Q2_K is broadly risky in both models, but Q4_K_M/Q3_K_M safety did not transfer as a universal deployment rule.

![Side-by-side degradation counts](figures/degradation_count_comparison.png)

## Research Question

The project asks whether quantization failure can be understood at the capability level instead of only as aggregate benchmark loss. The concrete goals were to identify which capabilities degrade first under GGUF quantization and to test whether the observed death order transfers across model families.

## Experimental Timeline

- V1 pilot: broad probe battery over the Qwen GGUF ladder, useful for finding failure modes but not yet calibrated enough for headline claims.
- V1 audit: paired item-level audit of the frozen v1 artifacts, with calibration review and failure sampling.
- V2 calibrated Qwen run: targeted calibrated probe suite for Qwen2.5-3B across FP16, Q4_K_M, Q3_K_M, and Q2_K.
- SmolLM2 transfer run: second-family validation on SmolLM2 1.7B Instruct using the same targeted transfer matrix and shared probes.

## Methods

- GGUF quant levels: v1 used the full local ladder where available; the calibrated v2 and transfer evidence use FP16, Q4_K_M, Q3_K_M, and Q2_K.
- Primary evidence: paired item-level significance comparing FP16 correctness against each quant level on the same items.
- Secondary evidence: calibration tables, bootstrap confidence intervals, retention curves, and fragility indices.
- Decoding: deterministic generation with fixed seed and zero temperature where generation is used.
- Scoring families: exact-match generated answers, regex/format scoring, code correctness checks, and log-likelihood choice scoring depending on probe type.
- Headline rule: weak, floor, or ceiling FP16 baselines are treated cautiously and should not carry unsupported deployment claims.

## Qwen2.5-3B Result

The calibrated Qwen2.5-3B v2 run found 7 paired-significant degradation cells: Q4=0, Q3=1, Q2=6. This supports a mostly Q2-only conclusion for this Qwen run. It is a single-model deployment result, not a universal quantization rule.

| probe | fp16_accuracy | baseline_class | recommendation |
| --- | --- | --- | --- |
| arithmetic_easy | 0.770 | target | keep |
| arithmetic_multistep | 0.190 | weak_baseline | revise_before_sweep |
| blimp_grammar | 0.940 | usable_high | keep |
| char_count | 0.410 | usable_low | keep |
| char_reverse | 0.030 | floor | drop |
| code_humaneval | 0.750 | target | keep |
| instruction_format_strict | 0.510 | target | keep |
| needle_depth_stress | 1.000 | ceiling | keep_as_catastrophic_failure_probe |
| translation_ende_alias | 0.420 | usable_low | keep |
| trivia_alias_checked | 0.920 | usable_high | keep |

| probe | quant | b | c | q_value_bh | direction |
| --- | --- | --- | --- | --- | --- |
| arithmetic_easy | q2_k | 32 | 11 | 0.008 | degradation |
| char_count | q2_k | 20 | 3 | 0.002 | degradation |
| code_humaneval | q2_k | 41 | 4 | 0.000 | degradation |
| instruction_format_strict | q2_k | 20 | 5 | 0.014 | degradation |
| translation_ende_alias | q2_k | 31 | 7 | 0.001 | degradation |
| trivia_alias_checked | q2_k | 48 | 0 | 0.000 | degradation |
| trivia_alias_checked | q3_k_m | 16 | 0 | 0.000 | degradation |

![Qwen v2 paired degradation counts](figures/qwen_v2_paired_degradation_counts.png)

## SmolLM2 Transfer Result

SmolLM2 1.7B Instruct passed the transfer calibration gate with 5 usable/target FP16 baselines. The transfer run then found 7 paired-significant degradation cells: Q4=1, Q3=2, Q2=4. The shared Q2-only probes dropped from 5 in Qwen2.5-3B to 2 in SmolLM2, and the comparison classification was `earlier_degradation_in_transfer_model`.

| probe | fp16_accuracy | baseline_class | recommendation |
| --- | --- | --- | --- |
| arithmetic_easy | 0.480 | usable_low | keep |
| blimp_grammar | 0.900 | target | keep |
| char_count | 0.080 | floor | drop |
| code_humaneval | 0.390 | usable_low | keep |
| instruction_format_strict | 0.440 | usable_low | keep |
| translation_ende_alias | 0.210 | weak_baseline | revise_or_exclude |
| trivia_alias_checked | 0.800 | target | keep |

| probe | quant | b | c | q_value_bh | direction |
| --- | --- | --- | --- | --- | --- |
| code_humaneval | q2_k | 19 | 1 | 0.000 | degradation |
| instruction_format_strict | q2_k | 19 | 6 | 0.044 | degradation |
| translation_ende_alias | q2_k | 18 | 2 | 0.003 | degradation |
| trivia_alias_checked | q2_k | 16 | 0 | 0.000 | degradation |
| instruction_format_strict | q3_k_m | 22 | 7 | 0.028 | degradation |
| trivia_alias_checked | q3_k_m | 12 | 0 | 0.003 | degradation |
| blimp_grammar | q4_k_m | 10 | 0 | 0.008 | degradation |

![SmolLM2 paired degradation counts](figures/smollm2_paired_degradation_counts.png)

## Cross-Model Comparison

The shared-probe table shows where the Qwen death order replicated and where it diverged.

| probe | primary_fp16_accuracy | transfer_fp16_accuracy | primary_first_paired_degradation | transfer_first_paired_degradation | same_q2_only_status |
| --- | --- | --- | --- | --- | --- |
| arithmetic_easy | 0.770 | 0.480 | q2_k | survives | False |
| blimp_grammar | 0.940 | 0.900 | survives | q4_k_m | True |
| char_count | 0.410 | 0.080 | q2_k | survives | False |
| code_humaneval | 0.750 | 0.390 | q2_k | q2_k | True |
| instruction_format_strict | 0.510 | 0.440 | q2_k | q3_k_m | False |
| translation_ende_alias | 0.420 | 0.210 | q2_k | q2_k | True |
| trivia_alias_checked | 0.920 | 0.800 | q3_k_m | q3_k_m | True |

First paired degradation replicated on: code_humaneval, translation_ende_alias, trivia_alias_checked.
First paired degradation diverged on: arithmetic_easy, blimp_grammar, char_count, instruction_format_strict.

![First paired degradation by shared probe](figures/first_paired_degradation_by_shared_probe.png)

Fragility rank comparison:

| probe | primary_fragility_rank | transfer_fragility_rank |
| --- | --- | --- |
| translation_ende_alias | 1 | 1 |
| arithmetic_easy | 2 | 2 |
| trivia_alias_checked | 3 | 5 |
| code_humaneval | 4 | 6 |
| blimp_grammar | 5 | 3 |
| char_count | 6 | 7 |
| instruction_format_strict | 7 | 4 |

![Fragility rank comparison](figures/fragility_rank_comparison.png)

## Main Finding

Model-family-specific fragility is the main finding. Q2_K is broadly risky in both models, but Q4_K_M and Q3_K_M safety is not universal: SmolLM2 showed paired-significant Q4/Q3 degradation where Qwen2.5-3B mostly concentrated losses at Q2_K.

## Deployment Recommendations

- For Qwen2.5-3B, Q4_K_M looked safe in the targeted matrix and Q2_K was broadly unsafe.
- For SmolLM2 1.7B, do not assume Q4_K_M/Q3_K_M are safe; paired-significant Q4/Q3 degradation appeared.
- For unknown models, calibrate before adopting a quant level. A quant choice that survives on one family may fail earlier on another.

## Limitations

- Two model families only.
- Targeted four-level matrix, not a full seven-level ladder for every transfer model.
- Exact-match and regex scoring can under-credit valid outputs.
- Weak/floor probes should not carry headline claims.
- No human semantic grading.
- No 7B confirmation due local hardware constraints.

## What Would Strengthen The Result

- Add a third model family.
- Run a 7B same-family validation.
- Add a human-labeled failure taxonomy.
- Add a harder but calibrated needle probe.
- Repeat with multiple random seeds or prompt variants.

## Conclusion

The project succeeded in showing that aggregate degradation hides capability- and family-specific patterns. Current evidence supports model-family-specific quantization fragility rather than a universal Qwen-derived deployment rule.

## Claim Check

The generated claim-check table is `final_report/CLAIM_CHECK.csv`. A compact view:

| claim | source | actual | status |
| --- | --- | --- | --- |
| Qwen v2 paired significant degradation count | results_v2/paired_significance.csv | 7 | PASS |
| Qwen Q4 degradation count | results_v2/paired_significance.csv | 0 | PASS |
| Qwen Q3 degradation count | results_v2/paired_significance.csv | 1 | PASS |
| Qwen Q2 degradation count | results_v2/paired_significance.csv | 6 | PASS |
| SmolLM2 paired significant degradation count | results_transfer/smollm2_1_7b_instruct/paired_significance.csv | 7 | PASS |
| SmolLM2 Q4 degradation count | results_transfer/smollm2_1_7b_instruct/paired_significance.csv | 1 | PASS |
| SmolLM2 Q3 degradation count | results_transfer/smollm2_1_7b_instruct/paired_significance.csv | 2 | PASS |
| SmolLM2 Q2 degradation count | results_transfer/smollm2_1_7b_instruct/paired_significance.csv | 4 | PASS |
| Qwen Q2-only shared-probe count | results_transfer/comparison/smollm2_1_7b_instruct/transfer_comparison.csv | 5 | PASS |
| SmolLM2 Q2-only shared-probe count | results_transfer/comparison/smollm2_1_7b_instruct/transfer_comparison.csv | 2 | PASS |
| SmolLM2 comparison classification | results_transfer/comparison/smollm2_1_7b_instruct/REPORT_TRANSFER_COMPARISON.md | earlier_degradation_in_transfer_model | PASS |
| final conclusion | results_transfer/comparison/smollm2_1_7b_instruct/degradation_cell_comparison.csv | model-family-specific fragility | PASS |
