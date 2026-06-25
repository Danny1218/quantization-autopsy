# V2 Targeted Quantization Fragility Report

## TL;DR

7 paired significant degradation cells were found across 6 probes: Q4=0, Q3=1, Q2=6.
Calibrated v2 conclusion: degradation is mostly Q2-only in this 3B targeted run.

## What Changed From V1

V2 uses calibrated probe families under `probes_v2_calibrated/`, writes raw results to `results_v2/raw/`, and treats paired item-level significance as the primary degradation signal.

## Probe Calibration

Did v2 fix v1's baseline problems? yes.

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

## Targeted Sweep Setup

The intended targeted matrix is FP16, Q4_K_M, Q3_K_M, and Q2_K across the calibrated probe suite. This report reflects whichever raw files are present in `results_v2/raw/`.

## Paired Degradation Results

| probe | quant | b | c | q_value_bh | direction |
| --- | --- | --- | --- | --- | --- |
| arithmetic_easy | q2_k | 32 | 11 | 0.008 | degradation |
| char_count | q2_k | 20 | 3 | 0.002 | degradation |
| code_humaneval | q2_k | 41 | 4 | 0.000 | degradation |
| instruction_format_strict | q2_k | 20 | 5 | 0.014 | degradation |
| translation_ende_alias | q2_k | 31 | 7 | 0.001 | degradation |
| trivia_alias_checked | q3_k_m | 16 | 0 | 0.000 | degradation |
| trivia_alias_checked | q2_k | 48 | 0 | 0.000 | degradation |

## First-Hit vs Persistent-Death Table

| probe | first_retention_below_80 | first_ci_death | first_paired_degradation | persistent_ci_death | persistent_paired_death | monotonicity_violations |
| --- | --- | --- | --- | --- | --- | --- |
| arithmetic_easy | q2_k | q2_k | q2_k | q2_k | q2_k | 1 |
| arithmetic_multistep | survives | survives | survives | survives | survives | 0 |
| blimp_grammar | survives | survives | survives | survives | survives | 1 |
| char_count | q2_k | survives | q2_k | survives | q2_k | 1 |
| char_reverse | survives | survives | survives | survives | survives | 0 |
| code_humaneval | q2_k | q2_k | q2_k | q2_k | q2_k | 0 |
| instruction_format_strict | q2_k | survives | q2_k | survives | q2_k | 1 |
| needle_depth_stress | survives | survives | survives | survives | survives | 0 |
| translation_ende_alias | q2_k | q2_k | q2_k | q2_k | q2_k | 1 |
| trivia_alias_checked | q2_k | q2_k | q3_k_m | q2_k | q3_k_m | 0 |

## Capability-Level Interpretation

| probe | fragility_index |
| --- | --- |
| translation_ende_alias | 0.088 |
| arithmetic_easy | 0.060 |
| trivia_alias_checked | 0.043 |
| code_humaneval | 0.019 |
| blimp_grammar | 0.011 |
| char_count | 0.011 |
| instruction_format_strict | 0.007 |
| needle_depth_stress | 0.000 |

## Deployment Recommendations

Use the paired degradation rows as deployment warnings. `survives` means no significant degradation relative to FP16 in the available matrix, not high absolute accuracy.
For this 3B run, Q4_K_M shows no paired-significant deaths; Q3_K_M has one paired-significant degradation; Q2_K has broad degradation across six capability probes.

## Whether To Expand To The Full Ladder

Full v2 expansion justified? yes.

## Whether To Attempt 7B Or Another Model Family

If the targeted 3B signal is clean and hardware is available, run 7B. If 7B remains impractical, add a second small model family to test whether the fragility ordering transfers.

## Limitations

- Exact-match and regex scoring can under-credit semantically correct answers.
- Targeted v2 starts with four quant levels, not the full ladder.
- Missing raw files are not treated as failures; analyze_v2 only uses present complete pairs.

## Claim Check

| claim | source_csv | value |
| --- | --- | --- |
| probes analyzed | calibration_report.csv | 10 |
| usable/target baselines | calibration_report.csv | 7 |
| paired significant degradations | paired_significance.csv | 7 |
| q4 paired significant degradations | paired_significance.csv | 0 |
| q3 paired significant degradations | paired_significance.csv | 1 |
| q2 paired significant degradations | paired_significance.csv | 6 |
| mostly q2-only conclusion | paired_significance.csv | true |
