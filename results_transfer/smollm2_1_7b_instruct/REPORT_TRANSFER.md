# Transfer Run Report

## TL;DR

SmolLM2 1.7B Instruct transfer run has 7 paired-significant degradation cells. Q2-only shared-probe count: primary=5, transfer=2.

## Model and Setup

- model_key: `smollm2_1_7b_instruct`
- display_name: SmolLM2 1.7B Instruct
- family: SmolLM2
- size_label: 1.7B
- gguf_prefix: `smollm2-1.7b-instruct`

## Probe Calibration

| probe | fp16_accuracy | baseline_class | recommendation |
| --- | --- | --- | --- |
| arithmetic_easy | 0.480 | usable_low | keep |
| blimp_grammar | 0.900 | target | keep |
| char_count | 0.080 | floor | drop |
| code_humaneval | 0.390 | usable_low | keep |
| instruction_format_strict | 0.440 | usable_low | keep |
| translation_ende_alias | 0.210 | weak_baseline | revise_or_exclude |
| trivia_alias_checked | 0.800 | target | keep |

## Paired Degradation Results

| probe | quant | b | c | q_value_bh | direction |
| --- | --- | --- | --- | --- | --- |
| blimp_grammar | q4_k_m | 10 | 0 | 0.008 | degradation |
| code_humaneval | q2_k | 19 | 1 | 0.000 | degradation |
| instruction_format_strict | q3_k_m | 22 | 7 | 0.028 | degradation |
| instruction_format_strict | q2_k | 19 | 6 | 0.044 | degradation |
| translation_ende_alias | q2_k | 18 | 2 | 0.003 | degradation |
| trivia_alias_checked | q3_k_m | 12 | 0 | 0.003 | degradation |
| trivia_alias_checked | q2_k | 16 | 0 | 0.000 | degradation |

## First-Hit vs Persistent-Death Table

| probe | first_paired_degradation | persistent_paired_death | monotonicity_violations |
| --- | --- | --- | --- |
| arithmetic_easy | survives | survives | 0 |
| blimp_grammar | q4_k_m | survives | 1 |
| char_count | survives | survives | 2 |
| code_humaneval | q2_k | q2_k | 0 |
| instruction_format_strict | q3_k_m | q3_k_m | 2 |
| translation_ende_alias | q2_k | q2_k | 1 |
| trivia_alias_checked | q3_k_m | q3_k_m | 0 |

## Comparison to Qwen2.5-3B Primary V2

| probe | primary_fp16_accuracy | transfer_fp16_accuracy | primary_first_paired_degradation | transfer_first_paired_degradation | same_q2_only_status |
| --- | --- | --- | --- | --- | --- |
| arithmetic_easy | 0.770 | 0.480 | q2_k | survives | False |
| blimp_grammar | 0.940 | 0.900 | survives | q4_k_m | True |
| char_count | 0.410 | 0.080 | q2_k | survives | False |
| code_humaneval | 0.750 | 0.390 | q2_k | q2_k | True |
| instruction_format_strict | 0.510 | 0.440 | q2_k | q3_k_m | False |
| translation_ende_alias | 0.420 | 0.210 | q2_k | q2_k | True |
| trivia_alias_checked | 0.920 | 0.800 | q3_k_m | q3_k_m | True |

## Does Mostly Q2-Only Replicate?

primary_v2: Q4=0, Q3=1, Q2=6; transfer: Q4=1, Q3=2, Q2=4

## Fragility Ordering Comparison

| probe | primary_fragility_rank | transfer_fragility_rank |
| --- | --- | --- |
| translation_ende_alias | 1 | 1 |
| arithmetic_easy | 2 | 2 |
| trivia_alias_checked | 3 | 5 |
| code_humaneval | 4 | 6 |
| blimp_grammar | 5 | 3 |
| char_count | 6 | 7 |
| instruction_format_strict | 7 | 4 |

Transfer fragility ranking:

| probe | fragility_index |
| --- | --- |
| translation_ende_alias | 0.139 |
| arithmetic_easy | 0.105 |
| blimp_grammar | 0.057 |
| instruction_format_strict | 0.027 |
| trivia_alias_checked | 0.013 |
| code_humaneval | 0.013 |
| char_count | 0.003 |

## Deployment Implications

This transfer run contradicts a universal Qwen-derived Q2-only deployment rule: SmolLM2 has 3 paired-significant Q4/Q3 degradation cells (Q4=1, Q3=2) in addition to Q2=4. Only 2 shared probes are Q2-only in SmolLM2 versus 5 in Qwen2.5-3B, so current evidence supports a model-family-specific fragility result rather than a cross-model rule.

## Limitations

- Transfer conclusions require complete, calibrated FP16/quant pairs.
- Exact-match and regex scorers can under-credit semantically correct generations.
- This report compares against the frozen Qwen2.5-3B primary v2 run.

## Next Recommendation

`add_third_model_family`

| shared_usable_probes | replicated_q2_only_probes | aggregate_q2_pattern_replicates | hardware_available | cloud_planned | stop_local |
| --- | --- | --- | --- | --- | --- |
| 5 | 2 | False | False | False | False |

## Claim Check

| claim | source_csv | value |
| --- | --- | --- |
| transfer probes analyzed | summary.csv | 7 |
| transfer paired significant degradations | paired_significance.csv | 7 |
| primary q2-only shared probes | transfer_comparison.csv | 5 |
| transfer q2-only shared probes | transfer_comparison.csv | 2 |
| next recommendation | comparison artifacts | add_third_model_family |
