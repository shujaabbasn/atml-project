# Detecting and Correcting Unproductive Latent Reasoning in LLMs

We test whether skipping, repeating or steering the layers of a language model really repairs wrong answers or only helps because it gives extra tries. The models are Qwen3-0.6B, Qwen3-1.7B and SmolLM2-1.7B-Instruct.

## Main results

- Layer changes reach an equally likely wrong answer as often as the right one.
- With a misleading claim in the prompt, the inside of the model raises accuracy from 73.6% with the output alone to 78.0% but gives no clear gain once the model is also asked without the claim.
- On GSM8K and MATH-500, 8 extra answers (no layers changed) reach 70.2% on average and 8 changed runs 69.1%. The difference is clear only on GSM8K.

## Notebooks

| Notebook | What it does |
|---|---|
| `02_calibration` | Picks tasks the models can answer in the right format |
| `03_tuned_lens` | Trains the tuned lens and looks for answers found and then lost |
| `04_layer_diagnosis` | Looks for harmful layers for each question |
| `05_patching_robustness` | Compares activation patching methods |
| `06_fix_headroom` | Applies 39 layer changes to every question |
| `07_error_detection` | Compares error detectors |
| `08_first_decoy_test` | First version of the decoy test |
| `09_wrong_hints` | First run with misleading claims (called hints in the notebooks) |
| `10_decoy_test` | Decoy test with more questions and 2 models |
| `11_claims_controls` | Stronger controls for notebooks 09 and 10 |
| `12_claims_fixed_tests` | 4 tests fixed in advance on new questions |
| `13_claims_corrected` | Corrected analysis of notebook 12, made after one of its tests failed |
| `14_gsm8k_math500` | Full written solutions with equal numbers of tries |
| `15_recheck` | Repeats the analysis of notebooks 09, 12 and 14 with selectors that know the claimed answer |
