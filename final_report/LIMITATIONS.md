# Limitations

## Methodological Limitations

- The final claim rests on two model families, not a broad population of model families.
- The transfer matrix is targeted: FP16, Q4_K_M, Q3_K_M, and Q2_K. It is not a full seven-level transfer ladder.
- Probe prompts are fixed; prompt variants and random seeds were not swept.

## Scoring Limitations

- Exact-match and regex scorers can under-credit semantically correct generations.
- Code probes use automated correctness checks and may miss partial-credit behavior.
- Log-likelihood and generated-answer probes are mixed in one benchmark, which makes probe-level interpretation more reliable than a single aggregate score.
- Weak or floor FP16 baselines should not carry headline claims.

## Model-Selection Limitations

- Qwen2.5-3B and SmolLM2 1.7B are both small instruct models.
- A third family would better separate general deployment guidance from family-specific behavior.

## Hardware Limitations

- No 7B confirmation was run because local hardware did not have enough VRAM/disk margin for the original 7B plan.
- Some conclusions are therefore about small-model quantization fragility, not all deployment settings.

## Statistical Limitations

- Paired item-level significance is the primary evidence, but each probe has 100 items.
- Multiple-testing correction is applied within the generated analysis, but wider prompt/model sweeps would add new multiplicity questions.
- Bootstrap confidence intervals are secondary evidence, not the headline decision rule.

## Deployment Limitations

- `survives` means no paired-significant degradation relative to FP16 in this matrix, not high absolute capability.
- Quantization recommendations should be recalibrated for the exact model family, task mix, and scorer used in deployment.
