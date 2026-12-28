# Detecting and Correcting Unproductive Latent Reasoning in LLMs

Course project for CS 6304 Advanced Topics in Machine Learning, LUMS, Fall 2026 (Group 4).

Syed Shuja Abbas Naqvi, Syed Moiz Ejaz, Abdul Wahab, Dawood Ahmad

Skipping or repeating layers of a language model can turn a wrong answer into a right one. We test whether this is real repair or only the effect of trying many times. The models are Qwen3-0.6B, Qwen3-1.7B and SmolLM2-1.7B-Instruct. They are never trained.

## Main results

- 39 layer changes reach the right answer for most errors but they reach an equally likely wrong answer just as often.
- With a misleading claim in the prompt, reading and changing the inside of the model helps a lot. Asking again without the claim gives almost all of the same gain.
- On GSM8K and MATH-500, 8 ordinary extra answers beat 8 changed runs plus a probe by 1.9 percentage points on average (95% interval 0.7 to 2.9).
- Of the 8 tests we fixed before running, 4 held, 3 failed and 1 was unclear.

## Notebooks

All notebooks are saved with their outputs. They were run on Kaggle.

| Notebook | What it does | Used in the report | Needs the output of |
|---|---|---|---|
| `02_calibration` | Picks tasks the models can answer in the right format | Task choice | |
| `03_tuned_lens` | Trains the tuned lens and looks for answers found and then lost | Experiment 1 | |
| `04_layer_diagnosis` | Looks for harmful layers for each question | | 03 (optional) |
| `05_patching_robustness` | Compares activation patching methods | | |
| `06_fix_headroom` | Applies 39 layer changes to every question | Experiment 1 | 03 |
| `07_error_detection` | Compares error detectors | Experiment 1 | 04 (optional) |
| `08_first_decoy_test` | First version of the decoy test | | 03 |
| `09_wrong_hints` | First run with misleading claims | Experiment 3 (data for 11) | 03 |
| `10_decoy_test` | Decoy test with more questions and 2 models | Experiment 2 | 03 |
| `11_claims_controls` | Stronger controls for notebooks 09 and 10 | Experiments 2 and 3 | 09, 10 |
| `12_claims_fixed_tests` | 4 tests fixed in advance on new questions | Experiment 3 | |
| `13_claims_corrected` | Corrected analysis of notebook 12, made after its ceiling test failed | Experiment 3 | 12 |
| `14_gsm8k_math500` | Full written solutions with equal numbers of tries | Experiment 4 | |

The notebooks call a misleading claim a "hint".

## Running a notebook

1. Upload it to Kaggle and turn the internet on.
2. Pick the accelerator. Notebooks 02 to 10 and 12 use GPU T4 x1, notebook 14 uses GPU T4 x2 and notebooks 11 and 13 need no GPU.
3. If the table lists another notebook, add its output with Add Input. The path to notebook 03's output is set in the config cell, so change it to your own.
4. Run all cells. Notebook 14 took about 9 hours.

## Tables and figures

`paper_assets/results` holds the printed output of the notebooks. Every table and figure in the report is built from it.

```
cd paper_assets
pip install -r requirements.txt
python3 extract_results.py
python3 make_report_assets.py
```
