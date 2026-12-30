# EnvForge-Bench Claim Ledger

This ledger separates empirical observations from permitted interpretation.
Every evidence statement is derived from `results/processed/consolidated_stress_test.csv`,
`results/processed/repair_ablation_overall.csv`, or the append-only stress-test records.

| ID | Claim | Status | Required wording |
|---|---|---|---|
| C1 | Repair improves structural success. | supported | Frozen-input repair increased fully validated success, with the largest gain on attempt 1. |
| C2 | Repair fully explains the GPT Arm B-to-C difference. | not_supported | Repair accounts for 68/80 (85%) of the observed GPT increase but does not reproduce the full Arm C result. |
| C3 | The original single-seed aggregate scores are unusable. | not_supported | The aggregate score is similar across five seeds, while per-environment labels can remain seed-sensitive. |
| C4 | Individual environment learnability labels are seed-stable. | not_supported | Individual outcomes exhibit material seed sensitivity and should be reported as five-seed fractions or stability classes. |
| C5 | Structural validity implies learnability. | not_supported | Passing structural, execution, and reachability checks does not imply meeting the PPO learnability criterion under budget. |
| C6 | Structural validity is decoupled from learnability. | supported_with_qualification | Structural validity is descriptively decoupled from learnability under the fixed 8,000-step PPO smoke-test budget. |

The term *learnability* must always be qualified as measurable learning under
the frozen 8,000-step PPO smoke-test budget. The results do not establish
theoretical learnability, convergence, or statistical independence.
