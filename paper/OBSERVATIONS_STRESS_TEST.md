# Observations — Repair Ablation and Five-Seed PPO Stress Test

This section reports the frozen-first-pass repair ablation and the five-seed PPO
re-evaluation of the existing EnvForge-Bench environments. Structural outcomes
were measured over 120 prompts per model–arm cell. PPO outcomes used seeds
{0,1,2,3,4}, a fixed 8,000-step budget, and the frozen learnability thresholds.
Counts are exact; displayed percentages contain seven decimal places.

## Structural and learnability results

| Arm | Model | Schema valid | Execution valid | Reachability pass | Fully gated | Seed-0 learnable | Five-seed fixed-prompt score |
|---|---|---|---|---|---|---|---|
| Arm A | Gemini 3 Flash | 117/120 (97.5000000%) | 117/120 (97.5000000%) | 68/120 (56.6666667%) | 68/120 (56.6666667%) | 18/120 (15.0000000%) | 93/600 (15.5000000%) |
| Arm A | Gemini 3.1 Flash Lite | 120/120 (100.0000000%) | 113/120 (94.1666667%) | 67/120 (55.8333333%) | 67/120 (55.8333333%) | 8/120 (6.6666667%) | 56/600 (9.3333333%) |
| Arm A | GPT-5.4 Nano | 118/120 (98.3333333%) | 117/120 (97.5000000%) | 72/120 (60.0000000%) | 72/120 (60.0000000%) | 18/120 (15.0000000%) | 85/600 (14.1666667%) |
| Arm B | Gemini 3 Flash | 111/120 (92.5000000%) | 111/120 (92.5000000%) | 103/120 (85.8333333%) | 103/120 (85.8333333%) | 17/120 (14.1666667%) | 102/600 (17.0000000%) |
| Arm B | Gemini 3.1 Flash Lite | 116/120 (96.6666667%) | 116/120 (96.6666667%) | 108/120 (90.0000000%) | 108/120 (90.0000000%) | 17/120 (14.1666667%) | 87/600 (14.5000000%) |
| Arm B | GPT-5.4 Nano | 41/120 (34.1666667%) | 41/120 (34.1666667%) | 38/120 (31.6666667%) | 38/120 (31.6666667%) | 1/120 (0.8333333%) | 4/600 (0.6666667%) |
| Arm C | Gemini 3 Flash | 116/120 (96.6666667%) | 114/120 (95.0000000%) | 113/120 (94.1666667%) | 111/120 (92.5000000%) | 18/120 (15.0000000%) | 103/600 (17.1666667%) |
| Arm C | Gemini 3.1 Flash Lite | 120/120 (100.0000000%) | 120/120 (100.0000000%) | 120/120 (100.0000000%) | 120/120 (100.0000000%) | 16/120 (13.3333333%) | 88/600 (14.6666667%) |
| Arm C | GPT-5.4 Nano | 120/120 (100.0000000%) | 119/120 (99.1666667%) | 118/120 (98.3333333%) | 117/120 (97.5000000%) | 18/120 (15.0000000%) | 86/600 (14.3333333%) |

Across the nine cells, 807/1080 records reported a
reachability pass and 804/1080 passed the complete schema,
execution, and reachability gate. The three-record difference comprised Arm C
records with `solvable=true` and `execution_valid=false`. PPO was evaluated for
exactly the 804 fully gated records.

The original seed-0 learnability score was 131/1080 (12.1296296%).
The corresponding five-seed fixed-prompt score was
704/5400 (13.0370370%). Across cells, the largest positive
difference was observed for Gemini 3 Flash Arm B, from 17/120 to 102/600, a
difference of 2.8333333 percentage points. The largest negative difference was
observed for GPT-5.4 Nano Arm A, from 18/120 to 85/600, a difference of
-0.8333333 percentage points.

## Frozen-first-pass repair ablation

| Model | No repair | One repair | Up to three | First success A1 | A2 | A3 | Cases with regression |
|---|---|---|---|---|---|---|---|
| Gemini 3 Flash | 103/120 (85.8333333%) | 108/120 (90.0000000%) | 108/120 (90.0000000%) | 5 | 0 | 0 | 12 |
| Gemini 3.1 Flash Lite | 108/120 (90.0000000%) | 114/120 (95.0000000%) | 114/120 (95.0000000%) | 6 | 0 | 0 | 5 |
| GPT-5.4 Nano | 38/120 (31.6666667%) | 96/120 (80.0000000%) | 106/120 (88.3333333%) | 58 | 6 | 4 | 22 |

For GPT-5.4 Nano, the fixed Arm B inputs increased from
38/120 without repair to
96/120 after one attempt and
106/120 after up to three attempts. First
success occurred on attempts 1, 2, and 3 for 58,
6, and 4 cases,
respectively. The up-to-three result remained 12 cases below the independently
generated Arm C result of 118/120. Repair therefore recovered 68 of the 80
additional successes observed between the original GPT Arm B and Arm C cells.

After three attempts, 32 initially failed cases remained
unresolved: 12
for Gemini 3 Flash,
6
for Gemini 3.1 Flash Lite, and
14
for GPT-5.4 Nano.

Of these unresolved cases, 28
ended with failure identifiers disjoint from their original identifiers,
3 retained the same failure
identifiers, and 1 retained at
least one original identifier while also changing the terminal signature. A
repair regression was recorded in 30/32
unresolved cases.

## Seed sensitivity

| Arm | Model | Gated environments | Stable learnable | Stable not learnable | Seed-sensitive | Seed-sensitive rate |
|---|---|---|---|---|---|---|
| Arm A | Gemini 3 Flash | 68 | 14 | 47 | 7 | 10.2941176% |
| Arm A | Gemini 3.1 Flash Lite | 67 | 5 | 50 | 12 | 17.9104478% |
| Arm A | GPT-5.4 Nano | 72 | 9 | 47 | 16 | 22.2222222% |
| Arm B | Gemini 3 Flash | 103 | 15 | 76 | 12 | 11.6504854% |
| Arm B | Gemini 3.1 Flash Lite | 108 | 10 | 79 | 19 | 17.5925926% |
| Arm B | GPT-5.4 Nano | 38 | 0 | 36 | 2 | 5.2631579% |
| Arm C | Gemini 3 Flash | 111 | 15 | 84 | 12 | 10.8108108% |
| Arm C | Gemini 3.1 Flash Lite | 120 | 10 | 90 | 20 | 16.6666667% |
| Arm C | GPT-5.4 Nano | 117 | 10 | 94 | 13 | 11.1111111% |

Of the 804 gated environments, 88 were learnable for
all five seeds, 603 were not learnable for any seed, and
113 were seed-sensitive. These counts correspond to
10.9452736%,
75.0000000%, and
14.0547264%, respectively.

The success-improvement threshold flipped across seeds in all
113 sensitive cases. The return-improvement threshold also
flipped in
66
cases, and the exploit flag changed in
44
cases. The joint driver counts were
48 for return plus success,
18 for return
plus success plus exploit,
21 for success only, and
26 for success plus exploit.

The largest return-improvement standard deviation was observed for
Gemini 3 Flash Arm C
task `GN-D-003`: mean -104.130000,
standard deviation 268.275388, minimum
-400.980000, and maximum
100.000000. The largest
success-improvement standard deviation was observed for
Gemini 3 Flash Arm A
task `GN-D-009`: mean
0.420000, standard deviation
0.725948, minimum
-0.600000, and maximum
1.000000.

## Observable relationship between structural and PPO outcomes

The Arm C cells passed the full structural gate for 111/120 Gemini 3 Flash,
120/120 Gemini 3.1 Flash Lite, and 117/120 GPT-5.4 Nano records. Their
five-seed fixed-prompt learnability scores were 103/600, 88/600, and 86/600,
respectively. Thus, the high structural pass rates did not coincide with
similarly high rates of meeting the frozen PPO criterion.
