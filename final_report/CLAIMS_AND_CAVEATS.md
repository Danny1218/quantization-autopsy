# Claims And Caveats

## Supported Claims

| claim | explanation | evidence |
| --- | --- | --- |
| Qwen2.5-3B is mostly Q2-only in the calibrated targeted run. | The paired-significant degradation cells are concentrated at Q2_K, with only one Q3_K_M cell and none at Q4_K_M. | results_v2/paired_significance.csv and final_report/CLAIM_CHECK.csv |
| SmolLM2 contradicts a universal Qwen-derived Q2-only rule. | The transfer model shows paired-significant degradation at Q4_K_M and Q3_K_M, so the Qwen pattern does not transfer cleanly. | results_transfer/smollm2_1_7b_instruct/paired_significance.csv and transfer comparison artifacts |
| Q2_K is broadly risky in both models. | Both Qwen2.5-3B and SmolLM2 have multiple paired-significant degradation cells at Q2_K. | final_report/CLAIM_CHECK.csv |
| Q4_K_M/Q3_K_M safety did not transfer cleanly. | Qwen had no Q4_K_M degradation and little Q3_K_M degradation, while SmolLM2 had degradation at both higher precision levels. | results_transfer/comparison/smollm2_1_7b_instruct/degradation_cell_comparison.csv |
| Calibration matters. | The project excludes or cautions weak, floor, or ceiling FP16 baselines so headline claims are not carried by unusable probe baselines. | results_v2/calibration_report.csv and results_transfer/smollm2_1_7b_instruct/calibration_report.csv |

## Unsupported Claims

| unsupported claim | explanation |
| --- | --- |
| All model families behave differently. | Only two families were tested, so the evidence shows one contradiction to a universal rule, not a taxonomy of all families. |
| Q4_K_M is always safe for Qwen-like models. | The Qwen result is one model and one targeted matrix; it does not cover all Qwen-like models or tasks. |
| Q2_K is always unusable for all tasks. | Q2_K is risky in this evidence, but some probes may survive and unrelated tasks need their own validation. |
| Aggregate benchmark loss is useless. | Aggregate loss can still be useful; this project shows that it can hide capability-specific regressions. |
| The result applies to all quantization methods. | The evidence is about GGUF quantization levels tested here, not every quantization algorithm or runtime. |
| The result applies to all 7B+ models. | No 7B+ model was run in the final evidence, so this cannot be claimed. |
