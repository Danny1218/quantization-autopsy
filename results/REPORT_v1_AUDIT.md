# V1 Audit: Qwen2.5-3B Quantization Autopsy

## Revised Conservative TL;DR

The v1 run is valuable as a pilot, but the stronger item-paired audit makes the result more cautious: several apparent deaths are Q2-only or non-persistent, and some probes have weak or ceiling FP16 baselines. Treat `survives` as `no statistically significant degradation versus FP16`, not as high absolute performance.

Arithmetic's Q4_K_M CI hit is non-persistent/non-monotonic.

## Current Death Order Summary

| probe | first_ci_death_quant |
| --- | --- |
| arithmetic | q4_k_m |
| trivia_recall | q2_k |
| multihop | survives |
| code_humaneval | q2_k |
| instruction_format | survives |
| logical_deduction | survives |
| winogrande | survives |
| blimp_grammar | survives |
| needle_haystack | q2_k |
| char_manipulation | survives |
| translation_ende | q2_k |
| mmlu_subset | survives |

## Paired Significance Summary

Exact two-sided binomial tests are run on paired discordant items, then adjusted with Benjamini-Hochberg FDR across all probe/quant comparisons.

| probe | first_paired_degradation_quant | persistent_paired_death_quant | interpretation_flag |
| --- | --- | --- | --- |
| arithmetic | q4_k_m | survives | non_monotonic |
| trivia_recall | q2_k | q2_k | clean_degradation |
| multihop | survives | survives | survives |
| code_humaneval | q2_k | q2_k | non_monotonic |
| instruction_format | q2_k | q2_k | non_monotonic |
| logical_deduction | survives | survives | survives |
| winogrande | survives | survives | survives |
| blimp_grammar | survives | survives | survives |
| needle_haystack | q2_k | q2_k | ceiling_fp16_baseline |
| char_manipulation | survives | survives | non_monotonic |
| translation_ende | q2_k | q2_k | clean_degradation |
| mmlu_subset | survives | survives | survives |

Paired significant degradation by probe:

| probe | paired_degradation_quants |
| --- | --- |
| arithmetic | q4_k_m |
| trivia_recall | q2_k |
| code_humaneval | q2_k |
| instruction_format | q2_k |
| needle_haystack | q2_k |
| translation_ende | q2_k |

## Calibration Report Summary

Baseline classes: floor=0, weak_baseline=2, usable=9, ceiling=1.

| probe | fp16_accuracy | baseline_class | zero_width_ci |
| --- | --- | --- | --- |
| arithmetic | 0.120 | weak_baseline | False |
| trivia_recall | 0.250 | usable | False |
| multihop | 0.500 | usable | False |
| code_humaneval | 0.750 | usable | False |
| instruction_format | 0.510 | usable | False |
| logical_deduction | 0.360 | usable | False |
| winogrande | 0.720 | usable | False |
| blimp_grammar | 0.940 | usable | False |
| needle_haystack | 1.000 | ceiling | True |
| char_manipulation | 0.160 | weak_baseline | False |
| translation_ende | 0.410 | usable | False |
| mmlu_subset | 0.430 | usable | False |

## First-Hit vs Persistent Death

| probe | first_ci_death_quant | first_paired_degradation_quant | first_retention_below_80_quant | persistent_ci_death_quant | persistent_paired_death_quant | monotonicity_violations | interpretation_flag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arithmetic | q4_k_m | q4_k_m | q8_0 | survives | survives | 3 | non_monotonic |
| trivia_recall | q2_k | q2_k | q2_k | q2_k | q2_k | 0 | clean_degradation |
| multihop | survives | survives | survives | survives | survives | 3 | survives |
| code_humaneval | q2_k | q2_k | q2_k | q2_k | q2_k | 2 | non_monotonic |
| instruction_format | survives | q2_k | q2_k | survives | q2_k | 3 | non_monotonic |
| logical_deduction | survives | survives | survives | survives | survives | 2 | survives |
| winogrande | survives | survives | survives | survives | survives | 3 | survives |
| blimp_grammar | survives | survives | survives | survives | survives | 1 | survives |
| needle_haystack | q2_k | q2_k | q2_k | q2_k | q2_k | 1 | ceiling_fp16_baseline |
| char_manipulation | survives | survives | q4_k_m | survives | survives | 3 | non_monotonic |
| translation_ende | q2_k | q2_k | q2_k | q2_k | q2_k | 0 | clean_degradation |
| mmlu_subset | survives | survives | survives | survives | survives | 1 | survives |

## Audit Plots

![paired net loss heatmap](plots/audit/paired_net_loss_heatmap.png)

![paired retention overlay](plots/audit/retention_among_fp16_correct_overlay.png)

![baseline calibration](plots/audit/baseline_calibration_bar.png)

![death persistence comparison](plots/audit/death_persistence_comparison.png)

## Should We Continue?

Yes, but treat this as a pilot. The v1 run already shows useful failure structure, especially around Q2_K and arithmetic, but a v2 run should use calibrated probes and paired statistics as the primary analysis rather than a post-hoc audit.

## Recommended V2 Run

- Add new calibrated prompts under `probes_v2_calibrated/` instead of overwriting `probes/`.
- Prioritize arithmetic, code, translation, trivia, needle retrieval, and one robust control.
- Run the first v2 sweep on FP16, Q4_K_M, Q3_K_M, and Q2_K before expanding the full ladder.
- Use paired item-level significance as the default death rule.

## Outputs

- `results/audit/paired_flip_table.csv`
- `results/audit/paired_significance.csv`
- `results/audit/death_persistence.csv`
- `results/audit/calibration_report.csv`
