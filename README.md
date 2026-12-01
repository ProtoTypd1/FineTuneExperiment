# Fine-tuning a small model

DISCLAIMER: This was made using the help of Claude.

An experiment on LoRA fine-tuning of a small model (Pythia-1B, `EleutherAI/pythia-1b-deduped`) on agentic trajectories, comparing training targets with and without reasoning.

All data was prepared using this command, training on only correct answers.
```
python prepare_data.py <directory> --out data --verified-only
```

## Training setup

| Adapter | Training data | Training target | Train command |
|---|---|---|---|
| `adapter_answer` | `data_answer.json` | `FINAL ANSWER: X` only | `python train_lora.py data_answer.json ./adapter_answer` |
| `adapter_nonreasoning` | `data_cot.json` | Visible written reasoning, then `FINAL ANSWER: X` | `python train_lora.py data_cot.json ./adapter_nonreasoning` |
| `adapter_reasoning` | `data_think.json` | `<think>` reasoning blocks plus the visible reasoning, then `FINAL ANSWER: X` | `python train_lora.py data_think.json ./adapter_reasoning` |

The LORA adapters were trained using these commands
```
python train_lora.py data_cot.json   ./adapter_nonreasoning
python train_lora.py data_think.json ./adapter_reasoning
python train_lora.py data_answer.json ./adapter_answer
```

### Dataset domains

The training set covers 15 domains. The evaluation in `results.json` covers 11 of them (the four domains marked "not evaluated" have no records in `results.json`).

| Domain | Source dataset | Task | Train samples | Eval questions |
|---|---|---|---:|---:|
| arc | `allenai/ai2_arc` (Challenge) | Science reasoning, multiple choice | 548 | 100 |
| knights_knaves | `K-and-K/knights-and-knaves` | Knights & knaves deduction (2-5 people) | 535 | not evaluated |
| commonsense | `tau/commonsense_qa` | Commonsense reasoning, multiple choice | 499 | 100 |
| mmlu | `cais/mmlu` | Broad knowledge, multiple choice | 481 | 100 |
| logiqa | `lucasmccabe/logiqa` | Logical reasoning reading comprehension | 424 | 100 |
| logic_mcq | `hivaze/LOGIC-701` (en) | Logic puzzles, multiple choice | 398 | 100 |
| gsm8k | `openai/gsm8k` | Grade-school word problems | 382 | 100 |
| strategyqa | `ChilleD/StrategyQA` | Multi-step yes/no reasoning | 313 | 100 |
| math | `AI-MO/NuminaMath-CoT` | Competition-style math | 238 | 100 |
| hotpot | `hotpotqa/hotpot_qa` | Multi-hop question answering | 171 | 100 |
| webinstruct | `TIGER-Lab/WebInstruct-verified` | University/PhD science and general knowledge | 162 | not evaluated |
| skywork_math | `Skywork/Skywork-OR1-RL-Data` (math) | Math, answer match | 114 | not evaluated |
| deepmath | `zwhe99/DeepMath-103K` | Hard math, answer match | 97 | 100 |
| numina_pro | `Azure99/NuminaMath-1.5-Pro` | Hard-flagged math, answer match | 32 | 100 |
| open_rl | `TuringEnterprises/Open-RL` | PhD-level STEM problems | 5 | not evaluated |
| **Total** | | | **4,399** | **1,100** |

## Evaluation

```
python eval_adapters.py ./adapter_answer:24 ./adapter_reasoning:700 ./adapter_nonreasoning:700 --save results.json
```

Each adapter is run on the same 100 questions from each of the 11 evaluated domains (1,100 questions per adapter, 3,300 generations in total). Every generation is saved to `results.json`. The number after each adapter is its max new tokens (24 for answer-only, 700 for the reasoning adapters).

> TODO: note any dataset-selection flags used for the 11-domain run, and confirm that the evaluation questions in every domain come from held-out splits rather than the training data.

### Scoring

1. **Mechanical match first:** exact, numeric, and LaTeX-aware comparison of the predicted answer against the gold answer. Generations with no extractable answer are marked incorrect. This settled 2,898 of the 3,300 records in `results.json` (381 correct, 1,061 mismatches, 1,456 with no answer extracted). Looped generations are never given an answer.
2. **Manual review for the rest:** 402 of the 3,300 answers (12.2%) could not be settled mechanically and were marked `unjudged` in `results.json` (hotpot 202, numina_pro 73, deepmath 56, math 54, gsm8k 7, other 10; per adapter: answer 243, reasoning 59, nonreasoning 100). Each was reviewed individually by Claude against the gold answer and the question text. Result: **13 correct** (7 `adapter_answer`, 3 `adapter_reasoning`, 3 `adapter_nonreasoning`), 5 borderline (counted as incorrect) and 384 incorrect. Ten of the 13 correct answers are hotpot, where the gold answer is sometimes a full sentence or a longer form of what the question asks for. Do keep in mind: these are AI reviews, not human ones.

Review rules:
- Counted correct: the same entity or value as gold, or a short form or more specific form that still answers the question. Examples: a surname for a full name (`Cristoforetti`, `Mikael Stanne`), `France` for gold `French` when the question asks for a country of origin, `Munich` for gold `Germany` on "both located where?", `child actress` for `child actor`, an option's text instead of its letter (`Mouth.` for option C), and a letter matching the gold option (`(A)`). Where the gold is a sentence, the entity the sentence points to counts (`Ian Watkins`, `Tenerife`).
- Counted incorrect: wrong or truncated answers, a different letter or number, a restated question, a wrong direction (`before` for `after`, a reversed inequality) and partial answers.
- Borderline, counted incorrect: `1970s` for gold `1970s and 1980s`, `Rock` for `rock and roll`, `Right leg` when the number of jumps was also required, `(1)` for gold `(1)(4)`, and `The Battle of Britain` for gold `Battle of Britain and the Battle of Malta`.

3. **Audit of the automatic scoring (second pass):** because the automatic judge was not fully reliable, every record it settled was checked again.
   - **381 mechanically correct:** all confirmed, no false positives. The non-exact matches are legitimate (`(c)` for `C`, `B.` for `B`, `Yes.` for `yes`, `$1.00` for `1`), and there are no case collisions (for example a predicted `E` matching a gold `e`).
   - **1,061 mechanical mismatches:** all confirmed incorrect. The 727 letter and yes/no mismatches are plain disagreements. The other 334 mismatches (numbers, fractions, names) were read one by one for equivalent forms (fraction vs decimal, `\dfrac` vs `\frac`, `$` and units, option text vs letter) and none was found.
   - **1,456 records with no answer:** 636 are looped generations, which are given no answer by design. For the rest, I searched the text for committed answers. The scorer had pulled answers from `Final Answer: X` statements inside the `<think>` block for 49 `adapter_reasoning` generations, but missed 25 more of the same kind (`Final Answer seems to be X`, `Final Answer is X`). These 25 were re-extracted: 4 are correct and 21 are incorrect. The no-answer count drops from 1,456 to 1,431.
   - **Gold labels:** two items have suspect gold labels and are marked `gold_suspect` in `results_final.json`. They stay in the scores. math 763 has gold `k`, but the question is multiple choice (A-E). logic_mcq 544 has gold `B` (11.43 cm²), but the remaining surface area of the carved cube is 24 + 2π ≈ 30.28 cm², which matches no option except `E`. These were found incidentally, not by a systematic check of all gold labels.
   - **Manual verdicts from step 2:** the ambiguous cases were re-read against the question text and no verdict changed.

Files: `results.json` (raw generations with mechanical scoring, 402 records marked `unjudged`), `results_final.json` (same records with the manual verdicts and the audit fixes: `method` is `manual` or `reextracted` where it changed, `correct` is updated, and every record has `answer_source`; manual verdicts carry `manual_verdict` and `manual_note`, audit fixes and suspect gold labels carry `audit_note`). All numbers below come from `results_final.json`.

## Results

| Adapter | Accuracy | Correct | No answer extracted | Avg tokens | Looped | Hit token cap |
|---|---:|---:|---:|---:|---:|---:|
| `adapter_answer` | 19.7% | 217/1100 | 0 | 9 | 0 | 18/1100 |
| `adapter_nonreasoning` | 10.8% | 119/1100 | 565 | 523 | 281 | 289/1100 |
| `adapter_reasoning` | 5.6% | 62/1100 | 866 | 571 | 356 | 593/1100 |
| *Most-common-answer baseline* | *20.4%* | *224/1100* | | | | |

"No answer extracted" means no committed answer was found in the generation. For `adapter_reasoning` an answer counts if it appears anywhere in the generation as a `FINAL ANSWER: X` or `Final Answer: X` statement, including inside the `<think>` block (see Observations for how this affects the result).
Looped generations are generations that generate the same tokens over and over again. These are generally detected and cut short by the inference script instead of generating until the token limit.
The baseline always guesses the most frequent gold answer for that domain in the eval set.

### Correct answers by domain (out of 100)

| Domain | `adapter_answer` | `adapter_nonreasoning` | `adapter_reasoning` | Baseline |
|---|---:|---:|---:|---:|
| arc | 26 | 15 | 5 | 31 |
| commonsense | 15 | 15 | 5 | 22 |
| deepmath | 14 | 0 | 1 | 17 |
| gsm8k | 2 | 1 | 0 | 3 |
| hotpot | 13 | 10 | 6 | 4 |
| logic_mcq | 24 | 7 | 0 | 26 |
| logiqa | 31 | 1 | 3 | 32 |
| math | 7 | 1 | 0 | 6 |
| mmlu | 29 | 13 | 8 | 30 |
| numina_pro | 1 | 0 | 0 | 2 |
| strategyqa | 55 | 56 | 34 | 51 |
| **Total** | **217** | **119** | **62** | **224** |

### Observations

- **No adapter beat the most-common-answer baseline overall** (20.4%). `adapter_answer` came closest at 19.7%, a gap of 7 answers (0.6 points), which is within noise (see General observations). It was above baseline in three domains (hotpot 13 vs 4, strategyqa 55 vs 51, math 7 vs 6) and below it in the other eight.
- **Answer-only:** it wrote `FINAL ANSWER: X` and stopped on all 1,100 questions, at about 9 tokens each, but its predictions concentrate on one or two options per domain. ARC: `A` 41, `C` 27, `D` 19, `B` 13. mmlu: `C` 49, `D` 27. logiqa: `C` 89 of 100. commonsense: `A` 53, `C` 30. logic_mcq: `B` 57, `C` 29. On strategyqa it said "no" 70 times and "yes" 30. On open-ended math (math, deepmath, numina_pro) it often returned a stray letter or a yes/no (`No` 18, `A` 10, `Yes` 7) instead of an answer.
- **Both reasoning adapters often failed to reach an answer.** `adapter_reasoning` opened with a `<think>` block on 1,100/1,100 questions and `adapter_nonreasoning` opened with `GIVENS:` on 827/1,100. `adapter_nonreasoning` wrote a `FINAL ANSWER:` line on 535 questions. `adapter_reasoning` gave a committed answer on 234 questions, but almost always inside the `<think>` block: it closed the think block on only 357/1,100 questions and wrote a `FINAL ANSWER:` line after it on only 10 (2 correct). Of its 234 answers, 74 came from `Final Answer: X` statements without a `FINAL ANSWER:` line (49 extracted by the original scorer, 25 added in the audit). Some extracted answers are artifacts, for example `...` on hotpot. On gsm8k `adapter_reasoning` produced no answer on any of the 100 questions.
- **Looping and the token cap:** 356/1100 (reasoning) and 281/1100 (nonreasoning) generations were flagged as loops, typically repeating a phrase over and over. Of the rest, 593 reasoning and 289 nonreasoning generations ran to the 700-token cap. Only 151 reasoning (13.7%) and 530 nonreasoning (48.2%) generations ended on their own.
- **When a reasoning adapter produced an answer, it was right about a quarter of the time:** 62 of 234 (26.5%) for `adapter_reasoning` and 119 of 535 (22.2%) for `adapter_nonreasoning`. Much of this comes from strategyqa, a yes/no domain where guessing is already about 50%: 34 of the 62 reasoning-adapter hits and 56 of the 119 nonreasoning-adapter hits.
- **Content was mostly not learned:** both reasoning adapters reproduced the format of the training data (`<think>` blocks, the `GIVENS:` section) without producing working reasoning. Their written reasoning is often self-contradictory (for example, on the ARC forest-fire question `adapter_reasoning` writes a `<think>` block that treats flash floods as caused by lightning).
- **Ranking:** answer-only (19.7%) > nonreasoning (10.8%) > reasoning (5.6%).

### General observations

- **Outside strategyqa and hotpot, everything is at or below chance.** On the five multiple-choice domains `adapter_answer` got 125/500 (25.0%), against about 23% expected from guessing (1 in 4 for arc, logiqa and mmlu, 1 in 5 for commonsense and logic_mcq). When the reasoning adapters did answer a multiple-choice question they were also at chance: `adapter_nonreasoning` 51/231 (22%) and `adapter_reasoning` 21/107 (20%). On the four math-style domains (gsm8k, math, deepmath, numina_pro) the totals are 24/400 for `adapter_answer`, 2/400 for `adapter_nonreasoning` and 1/400 for `adapter_reasoning`, which is the level of lucky guesses.
- **strategyqa carries the reasoning adapters' totals.** It accounts for 25% of `adapter_answer`'s correct answers, 47% of `adapter_nonreasoning`'s and 55% of `adapter_reasoning`'s. Without strategyqa the three adapters score 16.2%, 6.3% and 2.8% on the other 1,000 questions, against 17.3% for the baseline. The strategyqa scores themselves (55, 56, 34) are close to coin-flip: 51% to 58% of the answers given were correct, and `adapter_nonreasoning` said "yes" 67 times against 51 gold "yes" answers.
- **hotpot is the one domain where all three adapters beat the baseline (13, 10 and 6 vs 4), but the bar is low.** The questions are open-ended, so the baseline can only guess one repeated answer. Beating it here is therefore not strong evidence that facts were learned.
- **A generation that loops never gets the answer right.** None of the 356 looped reasoning generations or the 281 looped nonreasoning generations was correct. 118 of the 119 correct `adapter_nonreasoning` answers came from generations that ended on their own, and 42 of the 62 for `adapter_reasoning` (the other 20 were answers extracted from generations cut at the cap). Generations that did finish were right 22% (nonreasoning, 118/530) and 28% (reasoning, 42/151) of the time, which is not far above answer-only's 19.7% and is inflated by strategyqa. Whether a larger token budget would help was not tested.
- **The answer-only adapter looks like it answers from a learned prior, not from the question.** Its letter choices follow a per-domain pattern that does not match the gold distribution (on logiqa it picked `C` 89 times, while `C` is the gold answer for 28 of the 100 questions). It also sometimes returns a letter for questions that need a number or a name.
- **More reasoning text meant lower accuracy.** Per question, the adapters used about 9, 523 and 571 tokens and scored 19.7%, 10.8% and 5.6%. The reasoning adapters' written reasoning is fluent but unreliable (invented facts, contradictions, repeated steps). The data cannot separate the effect of the reasoning format from the effect of the generations being cut off.
- **Per-domain differences are mostly noise.** With 100 questions per domain, one standard error is about 4 to 5 points, so gaps like arc 26 vs 31 or logiqa 31 vs 32 mean little. On the full 1,100 questions one standard error is about 1.2 points for `adapter_answer`, so 19.7% and 20.4% are statistically indistinguishable, while the gaps to `adapter_nonreasoning` (10.8%) and `adapter_reasoning` (5.6%) are far outside noise. The baseline is computed from the eval answers themselves, so it is a slightly optimistic reference.
- **The `adapter_reasoning` score depends on what counts as an answer, but the conclusion does not.** Under the scorer's rule (a committed `Final Answer` statement anywhere, including the think block) it gets 62/1100 (5.6%). Counting only answers written after a closed think block, it gets 2 correct out of 10 answers (0.2%). Also counting weaker statements such as "The answer is C" or "C is the correct answer" in the reasoning text (a regex-based estimate that was not reviewed record by record) adds up to 38 more correct answers, giving about 100/1100 (9.1%). Under the same lenient rule `adapter_nonreasoning` gains 1. In every case the ranking is answer-only > nonreasoning > reasoning and no adapter beats the baseline.
- **Mechanical scoring is strict on open-ended answers.** Manual review changed only 13 of 402 records (3.2%), mostly hotpot answers where the gold was a sentence or a long form. That is small enough not to change any conclusion, but it moved `adapter_answer` from 19.1% to 19.7%.

### Conclusion

This is by no means a conclusive test. Fine tuning should have taken place with a much larger dataset. However, on such a small scale, it appears that reasoning must either be in much larger amounts, or doesn't help at all. Across 1,100 questions in 11 domains, none of the three adapters beat simply guessing the most common answer, and the more reasoning in the training target, the lower the accuracy. Most of the reasoning adapters' failures come from never finishing an answer (looping or hitting the token cap), and most of what they do get right is strategyqa, where guessing is already about 50%. This held up in the second-pass audit of the scoring and under stricter and more lenient rules for what counts as an answer.
