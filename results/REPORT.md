# The Quantization Autopsy: Which Capabilities Die First?

## TL;DR

On the hardware-appropriate 3B fallback model, quantization did not degrade every capability uniformly. Arithmetic was the earliest significant collapse, falling from FP16 12% to Q4_K_M 1% accuracy, while code generation, needle retrieval, EN-DE translation, and trivia recall first died at Q2_K. BLiMP grammar, Winogrande, multihop QA, MMLU subset, instruction formatting, logical deduction, and character manipulation survived to Q2_K under the non-overlapping-CI death rule.

## Setup

- Model: Qwen/Qwen2.5-3B-Instruct, official GGUF FP16 merged from split files.
- Hardware deviation: the available RTX 4060 Laptop GPU has 8 GB VRAM, below the 12-24 GB requirement for the 7B path, so the project used the 3B fallback for all phases.
- llama.cpp: Windows CUDA 12.4 build b9672.
- llama-cpp-python: CUDA wheel 0.3.29.
- Ladder: FP16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K.
- Battery: 12 probes x 100 items, all frozen in `probes/` and deterministically scored.
- Decoding: greedy temperature 0, seed 42.
- Confidence intervals: 10,000 bootstrap resamples over item-level correctness.

## Results

### Death Order

Death means the first lower-precision level where retention versus FP16 is below 80% and the 95% bootstrap CI no longer overlaps FP16.

| probe | death_quant | death_bits | retention_at_death | significant |
|---|---:|---:|---:|---:|
| arithmetic | q4_k_m | 4.85 | 8.3% | True |
| code_humaneval | q2_k | 3.35 | 52.0% | True |
| needle_haystack | q2_k | 3.35 | 75.0% | True |
| translation_ende | q2_k | 3.35 | 39.0% | True |
| trivia_recall | q2_k | 3.35 | 36.0% | True |
| blimp_grammar | survives |  |  | False |
| char_manipulation | survives |  |  | False |
| instruction_format | survives |  |  | False |
| logical_deduction | survives |  |  | False |
| mmlu_subset | survives |  |  | False |
| multihop | survives |  |  | False |
| winogrande | survives |  |  | False |

### Degradation Curves

![degradation grid](plots/degradation_grid.png)

![retention overlay](plots/retention_overlay.png)

![death-order heatmap](plots/death_order_heatmap.png)

### Fragility Index

Fragility index is `1 - normalized area under retention-vs-bits curve`; higher means earlier or broader degradation.

| probe | fragility_index |
|---|---:|
| arithmetic | 0.214 |
| logical_deduction | 0.087 |
| translation_ende | 0.041 |
| trivia_recall | 0.034 |
| char_manipulation | 0.032 |
| mmlu_subset | 0.029 |
| code_humaneval | 0.027 |
| multihop | 0.025 |
| winogrande | 0.010 |
| instruction_format | 0.008 |
| needle_haystack | 0.006 |
| blimp_grammar | 0.005 |

![fragility index](plots/fragility_bar.png)

## Statistical Notes

The CI rule is deliberately conservative: if FP16 and a quantized level have overlapping 95% bootstrap CIs, that comparison is not cited as a death even if point estimates differ. The table below lists the lower-precision levels that did not meet the death rule for each probe.

| probe | non-death quant levels vs FP16 |
|---|---|
| arithmetic | q8_0, q6_k, q5_k_m, q3_k_m, q2_k |
| trivia_recall | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m |
| multihop | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |
| code_humaneval | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m |
| instruction_format | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |
| logical_deduction | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |
| winogrande | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |
| blimp_grammar | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |
| needle_haystack | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m |
| char_manipulation | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |
| translation_ende | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m |
| mmlu_subset | q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k |

Calibration caveats: needle_haystack is at FP16 ceiling, with 100% accuracy and a zero-width bootstrap CI, so it is useful for detecting the eventual Q2_K break but not for measuring fine-grained earlier degradation. Arithmetic starts low at FP16, 12%, and character manipulation starts at 16%, so those probes should be treated as difficult for this 3B fallback model rather than clean measures of high-baseline skill loss. The kill criterion of six or more FP16 ceiling/floor probes was not met.

## Size Invariance (Bonus)

Not run. The available hardware forced the 3B model to be the primary model rather than the optional comparison model, and the 7B ladder was outside the GPU and disk budget for this workspace.

## Limitations

- This is a 3B fallback run, not the 7B primary plan, so the death order should be read as a hardware-constrained autopsy of Qwen2.5-3B-Instruct.
- Each probe has 100 items, so small point-estimate changes often remain statistically indistinguishable.
- The probes use greedy decoding only.
- The ladder covers llama.cpp GGUF k-quants, not every quantization method.
- Some baselines are low or high enough to limit interpretation, especially arithmetic, character manipulation, and needle retrieval.
- Raw generation outputs are not included in git because `results/raw/` is intentionally ignored; the reproducible aggregate artifacts are `summary.csv`, `death_order.csv`, `fragility_index.csv`, and the PNG plots.

## Practical Recommendations

- Do not use Q4_K_M or lower for arithmetic-heavy work on this 3B setup; arithmetic is the only capability with an earlier Q4_K_M death.
- Avoid Q2_K for code generation, translation, trivia/fact recall, and long-context needle retrieval; all four showed significant Q2_K deaths.
- Q4_K_M is the practical floor for broad use in this run: none of the non-arithmetic probes had a significant death at Q4_K_M.
- Q2_K can still be acceptable for the probes that survived under this scoring rule, especially BLiMP grammar and Winogrande-style coherence, but the low baselines on some tasks mean this is not a blanket quality guarantee.
