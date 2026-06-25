# Public Summary

GGUF quantization fragility is model-family-specific: Qwen2.5-3B mostly degraded at Q2_K, while SmolLM2 1.7B showed earlier Q4_K_M/Q3_K_M degradation on shared calibrated probes.

## The problem with average benchmark loss

Quantization is usually discussed as a tradeoff between model size, speed, and average benchmark loss. That is useful, but it can miss the kind of failure that matters in deployment. A model can lose only a small amount on average while a specific capability family becomes unreliable. If the affected capability is central to a product, the average score is a poor guide. This project treats quantization as a capability-fragility problem: which tasks fail first as precision is reduced, and do those failures appear in the same order across model families?

## What this project measured

The benchmark uses paired item-level comparisons. For each probe item, the FP16 model and a quantized version answer the same prompt, and the analysis asks whether the quantized model loses items that FP16 got right. That pairing matters because it separates capability loss from ordinary item difficulty. The final evidence combines a calibrated Qwen2.5-3B targeted run with a transfer run on SmolLM2 1.7B Instruct. The probes cover narrow capability families such as arithmetic, code, strict instruction following, grammar judgments, translation aliases, and trivia aliases. The final matrix focuses on FP16, Q4_K_M, Q3_K_M, and Q2_K rather than every possible quantization level. Before a probe can carry a claim, the FP16 baseline has to be usable enough that a quantized failure is interpretable. That calibration step is part of the benchmark, not an afterthought.

## The two-model result

Qwen2.5-3B showed 7 paired-significant degradation cells in the calibrated v2 run: Q4=0, Q3=1, Q2=6. This is a mostly Q2-only pattern. In contrast, SmolLM2 1.7B showed 7 paired-significant degradation cells in the transfer run: Q4=1, Q3=2, Q2=4. That second result includes degradation at Q4_K_M and Q3_K_M, not only at Q2_K. The shared Q2-only probe count dropped from 5 in Qwen2.5-3B to 2 in SmolLM2. The generated `final_report/CLAIM_CHECK.csv` table records these headline numerical claims and points back to the source CSV artifacts. The important point is not that SmolLM2 is worse in every way. It is that the location of the first paired degradation changed, which is exactly the kind of pattern an average score can smooth over.

## Why the SmolLM2 transfer matters

The Qwen result alone could have suggested a simple deployment rule: Q4_K_M and Q3_K_M look acceptable for the tested targeted capabilities, while Q2_K is where most capability loss appears. SmolLM2 makes that rule too broad. It does not merely repeat the Qwen death order. Some shared probes degrade earlier, and the comparison report classifies the transfer run as `earlier_degradation_in_transfer_model`. That does not prove every model family behaves differently. It does show that a Qwen-derived Q2-only rule should not be exported unchanged to another family.

## Practical deployment takeaway

The safest practical reading is conservative. Q2_K was risky in both tested models, so it should receive strong task-specific validation before use. Q4_K_M and Q3_K_M cannot be declared universally safe from the Qwen evidence, because SmolLM2 produced paired-significant degradation at those levels. For an unknown model, a small calibrated probe suite tied to the actual deployment tasks is more informative than assuming a quantization level is safe because it survived on a different model family. In deployment terms, the result argues for a quick local autopsy before choosing a cheaper quantization: pick representative tasks, verify the FP16 baseline, run paired quant comparisons, and look for capability-specific deaths instead of relying only on a leaderboard average.

## Limitations

This is a two-model exploratory study, not a population-level law. The transfer run uses a targeted four-level matrix rather than a full seven-level ladder. The probes are narrow and fixed, and several scorers use exact-match, regex, or automated correctness checks rather than human semantic grading. The models are small instruct models, and no 7B confirmation is included. A `survives` result means no paired-significant degradation in this matrix; it does not guarantee high absolute capability or safety for unrelated tasks.

## What would come next

The next useful step would be a third model family, ideally with the same calibrated transfer probes and the same claim-check discipline. A same-family larger model would also help separate size effects from family effects. Human-labeled failure analysis could add semantic texture to the automated scores, and prompt variants or repeated seeds could test stability. A fuller quantization ladder for the transfer model would show whether intermediate levels fall into the same pattern. Those additions would strengthen the benchmark, but they are not required for the current claim: within this evidence, quantization fragility is model-family-specific.
