# Transfer Comparison Report

Transfer model: SmolLM2 1.7B Instruct (`smollm2_1_7b_instruct`).

High-level classification: `earlier_degradation_in_transfer_model`.

## Degradation Counts

| model | quant | paired_significant_degradations |
| --- | --- | --- |
| primary_v2 | q4_k_m | 0 |
| primary_v2 | q3_k_m | 1 |
| primary_v2 | q2_k | 6 |
| transfer | q4_k_m | 1 |
| transfer | q3_k_m | 2 |
| transfer | q2_k | 4 |

## Shared Probe Comparison

| probe | primary_fp16_accuracy | transfer_fp16_accuracy | primary_first_paired_degradation | transfer_first_paired_degradation | same_q2_only_status |
| --- | --- | --- | --- | --- | --- |
| arithmetic_easy | 0.770 | 0.480 | q2_k | survives | False |
| blimp_grammar | 0.940 | 0.900 | survives | q4_k_m | True |
| char_count | 0.410 | 0.080 | q2_k | survives | False |
| code_humaneval | 0.750 | 0.390 | q2_k | q2_k | True |
| instruction_format_strict | 0.510 | 0.440 | q2_k | q3_k_m | False |
| translation_ende_alias | 0.420 | 0.210 | q2_k | q2_k | True |
| trivia_alias_checked | 0.920 | 0.800 | q3_k_m | q3_k_m | True |

## Fragility Rank Comparison

| probe | primary_fragility_rank | transfer_fragility_rank |
| --- | --- | --- |
| translation_ende_alias | 1 | 1 |
| arithmetic_easy | 2 | 2 |
| trivia_alias_checked | 3 | 5 |
| code_humaneval | 4 | 6 |
| blimp_grammar | 5 | 3 |
| char_count | 6 | 7 |
| instruction_format_strict | 7 | 4 |

## Claim Check

| claim | source_csv | value |
| --- | --- | --- |
| shared probes | transfer_comparison.csv | 7 |
| transfer classification | degradation_cell_comparison.csv | earlier_degradation_in_transfer_model |
| primary q2-only probes | transfer_comparison.csv | 5 |
| transfer q2-only probes | transfer_comparison.csv | 2 |
