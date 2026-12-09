# Waking to One Word

Keyword spotting on Speech Commands v0.02. AI Programming (CB2001103), Final Group Project 8, Group 8.

**Question.** How reliably can a small model recognise ten spoken keywords (*yes, no, up, down, left, right, on, off, stop, go*), and how often does it fire on words it was never meant to respond to?

**Answer.** A 242k-parameter CNN on log-mel spectrograms reaches **86.89% keyword accuracy** at a **1.77% false-wake rate** on the test set (threshold τ = 0.67, chosen on validation for a 1% false-wake target). The same fully connected network scores 0.05% on the raw waveform and 77.98% on the log-mel spectrogram, so the input representation does most of the work.

## Results (test set)

| model | decision | parameters | keyword accuracy | false-wake rate |
|---|---|---:|---:|---:|
| Majority (always unknown) | — | 0 | 0.00% | 0.00% |
| MLP, raw waveform | argmax | 4,164,875 | 0.05% | 0.16% |
| MLP, log-mel | argmax | 1,103,115 | 77.98% | 3.84% |
| SmallCNN | argmax | 242,027 | 89.81% | 3.25% |
| **SmallCNN (shipped)** | **τ = 0.67** | **242,027** | **86.89%** | **1.77%** |
| SmallCNN + class weights | argmax | 242,027 | 88.00% | 7.11% |
| SmallCNN + class weights | τ = 0.91 | 242,027 | 79.06% | 1.41% |
| ResNet-18 unchanged | τ = 0.00 | 11,182,155 | 87.33% | 1.69% |

- **Keyword accuracy:** share of keyword clips given the correct keyword.
- **False-wake rate:** share of *unknown* clips given any keyword. This is the number that decides whether the model ships.

On five words held out of training entirely (*backward, cat, forward, tree, wow*), the false-wake rate roughly doubles (2.96% → 6.35%), so the test figure understates false wakes on open-vocabulary speech. See the report for the full analysis and limitations.

## Repository

| path | contents |
|---|---|
| `Group8_WakingToOneWord.ipynb` | Main notebook: data, features, models, training, threshold selection, error analysis, stretch experiments |
| `Group8_WakingToOneWord_Report.pdf` | Final report |
| `report.html` | Source of the report |
| `results.json` | All numbers reported, as produced by the notebook run |
| `figs/` | Figures used in the report |
| `build_notebook.py` | Generates the notebook from its cell definitions (`python build_notebook.py`) |
| `run_local.ipynb` | Executed copy of the notebook from the local run |
| `submission/` | Files as submitted (notebook and report) |

## Reproducing

1. Open `Group8_WakingToOneWord.ipynb` in Google Colab and select a T4 GPU runtime.
2. Run all cells. The notebook downloads Speech Commands v0.02 through `torchaudio.datasets.SPEECHCOMMANDS`, trains every model and prints the headline line.

Dependencies: PyTorch, torchaudio, torchvision, soundfile, NumPy, pandas, scikit-learn, matplotlib. Seed 42 is used for Python, NumPy, PyTorch, the shuffling generator and the choice of held-out words; cuDNN runs in deterministic mode. The reported run used an Apple M2 GPU (MPS); results on other hardware may differ slightly in the last decimal places.

The dataset is not included in this repository.

## Team

| ID | Name | Task |
|---|---|---|
| 202600401 | LOPES JOANA (lead) | Metrics and baselines |
| 202600406 | BERTHAT ALIX CECILE LUCIENNE LEONIE | Controlled experiment: raw waveform vs log-mel |
| 202555404 | Mutuma Isaac Gitonga | Main model, training, class weights, threshold |
| 202555457 | MAKSATOV BEKNAZAR | Log-mel features |
| 202600402 | GAGNY JOSEPH FRANCOIS PAUL ANDRE MARIE | Stretch experiments and reproducibility |
| 202600407 | MACHIRANT RAFAEL SAMUEL | Data pipeline |
| 202555337 | 서민수 | Error analysis |
