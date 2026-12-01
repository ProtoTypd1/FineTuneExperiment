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

1. **Mechanical match first:** exact, numeric, and LaTeX-aware comparison of the predicted answer against the gold answer. Generations with no extractable answer are marked incorrect (`method: none`).
2. **Unjudged records:** 402 of the 3,300 generations (12.2%) could not be settled mechanically and are marked `unjudged` in `results.json`. They are currently **counted as incorrect**, so every accuracy below is a lower bound. The unjudged records by domain are: hotpot 202, numina_pro 73, deepmath 56, math 54, gsm8k 7, other 10 (commonsense 2, logic_mcq 5, strategyqa 3). Per adapter: `adapter_answer` 243, `adapter_reasoning` 59, `adapter_nonreasoning` 100.

Breakdown of all 3,300 records: 381 mechanically correct, 1,061 mechanical mismatches, 1,456 with no answer extracted, 402 unjudged.

> TODO: the 402 unjudged records have not been reviewed yet. The earlier AI review (`results_final.json`, if present) belongs to a previous version of `results.json` and does not apply to this one. In that earlier review only about 2% of unsettled answers turned out to be correct (5 of 256), but that rate is not guaranteed to carry over. Once reviewed, re-run the totals below. These are AI reviews, not human ones.

Files: `results.json` (raw generations plus mechanical scoring).

## Results

| Adapter | Accuracy | Correct | No answer extracted | Avg tokens | Looped | Hit token cap |
|---|---:|---:|---:|---:|---:|---:|
| `adapter_answer` | 19.1% | 210/1100 | 0 | 9 | 0 | 18/1100 |
| `adapter_nonreasoning` | 10.5% | 116/1100 | 565 | 523 | 281 | 289/1100 |
| `adapter_reasoning` | 5.0% | 55/1100 | 891 | 571 | 356 | 593/1100 |
| *Most-common-answer baseline* | *20.4%* | *224/1100* | | | | |

Accuracies count the 402 unjudged records as incorrect (see Scoring). "No answer extracted" means the scorer found no answer in the generation.
Looped generations are generations that generate the same tokens over and over again. These are generally detected and cut short by the inference script instead of generating until the token limit.
The baseline always guesses the most frequent gold answer for that domain in the eval set.

### Correct answers by domain (out of 100)

| Domain | `adapter_answer` | `adapter_nonreasoning` | `adapter_reasoning` | Baseline |
|---|---:|---:|---:|---:|
| arc | 26 | 15 | 5 | 31 |
| commonsense | 15 | 15 | 3 | 22 |
| deepmath | 13 | 0 | 1 | 17 |
| gsm8k | 2 | 1 | 0 | 3 |
| hotpot | 8 | 7 | 4 | 4 |
| logic_mcq | 24 | 7 | 0 | 26 |
| logiqa | 31 | 1 | 2 | 32 |
| math | 6 | 1 | 0 | 6 |
| mmlu | 29 | 13 | 6 | 30 |
| numina_pro | 1 | 0 | 0 | 2 |
| strategyqa | 55 | 56 | 34 | 51 |
| **Total** | **210** | **116** | **55** | **224** |

### Observations

- **No adapter beat the most-common-answer baseline overall** (20.4%). `adapter_answer` came closest at 19.1%, a gap of 14 answers. It was above baseline in two domains (strategyqa 55 vs 51, hotpot 8 vs 4), tied on math (6 vs 6) and below it in the other eight. Because 243 of its answers are unjudged and counted as incorrect, at least 14 of them would have to be correct for it to match the baseline.
- **Answer-only:** it wrote `FINAL ANSWER: X` and stopped on all 1,100 questions, at about 9 tokens each, but its predictions concentrate on one or two options per domain. ARC: `A` 41, `C` 27, `D` 19, `B` 13. mmlu: `C` 49, `D` 27. logiqa: `C` 89 of 100. commonsense: `A` 53, `C` 30. logic_mcq: `B` 57, `C` 29. On strategyqa it said "no" 70 times and "yes" 30. On open-ended math (math, deepmath, numina_pro) it often returned a stray letter or a yes/no (`No` 18, `A` 10, `Yes` 7) instead of an answer.
- **Both reasoning adapters often failed to reach an answer.** `adapter_reasoning` opened with a `<think>` block on 1,100/1,100 questions and `adapter_nonreasoning` opened with `GIVENS:` on 827/1,100, but only 192 (reasoning) and 537 (nonreasoning) generations wrote a `FINAL ANSWER` line at all. The scorer extracted an answer from 209 reasoning and 535 nonreasoning generations (49 of the reasoning ones without a `FINAL ANSWER` line; some of those extracted answers are artifacts, for example `...` on hotpot). On gsm8k `adapter_reasoning` produced no extractable answer on any of the 100 questions.
- **Looping and the token cap:** 356/1100 (reasoning) and 281/1100 (nonreasoning) generations were flagged as loops, typically repeating a phrase over and over. Of the rest, 593 reasoning and 289 nonreasoning generations ran to the 700-token cap. Only 151 reasoning (13.7%) and 530 nonreasoning (48.2%) generations ended on their own.
- **When a reasoning adapter produced an answer, it was right about a quarter of the time:** 55 of 209 (26.3%) for `adapter_reasoning` and 116 of 535 (21.7%) for `adapter_nonreasoning`. Much of this comes from strategyqa, a yes/no domain where guessing is already about 50%: 34 of the 55 reasoning-adapter hits and 56 of the 116 nonreasoning-adapter hits. `adapter_nonreasoning` scored 56 on strategyqa, above the baseline of 51 and level with the answer-only adapter.
- **Content was mostly not learned:** both reasoning adapters reproduced the format of the training data (`<think>` blocks, the `GIVENS:` section) without producing working reasoning. Their written reasoning is often self-contradictory (for example, the ARC forest-fire question gets a `<think>` block that treats flash floods as caused by lightning).
- **Ranking:** answer-only (19.1%) > nonreasoning (10.5%) > reasoning (5.0%). The reasoning adapters lose mainly because they run out of tokens or loop before answering, not because their finished answers are much worse.

### Conclusion

This is by no means a conclusive test. Fine tuning should have taken place with a much larger dataset. However, on such a small scale, it appears that reasoning must either be in much larger amounts, or doesn't help at all. Across 1,100 questions in 11 domains, none of the three adapters beat simply guessing the most common answer, and the more reasoning in the training target, the lower the accuracy. These figures are lower bounds until the 402 unjudged records are reviewed.
