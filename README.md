# Confidence Calibration of Quantized Indic LLMs (Qwen3-4B, Gemma-3-4B, Llama-3.2-3B)

M.Tech Sem I, Research Methodology & IPR, Dayananda Sagar University. Guide: Dr. Aditya Pai H.

**Question:** does compressing a language model (quantization) change how well its confidence matches how often it is right,
in English, Tamil, Telugu, Kannada and Malayalam?

## Setup
- **Dataset:** MILU (4-option multiple choice), 500 test questions per language, seed 0 (see `00_Inputs/README.md`).
- **Models (base):** Qwen3-4B-Base, Gemma-3-4B-pt, Llama-3.2-3B.
- **Precisions:** 16-bit reference, INT8, NF4, mp25 (NF4 with the 25% most sensitive blocks kept in 16-bit). Post-training quantization only; nothing is trained or fine-tuned.
- **Confidence:** largest softmax probability over the answer letters A-D, averaged over 4 cyclic option orders.
- **Metrics:** accuracy, adaptive ECE, Brier, NLL, AUROC; paired bootstrap against 16-bit; temperature scaling.

## Folder map
| Folder | Contents |
|---|---|
| `00_Inputs/` | where `MILU.zip` goes (not committed) |
| `01_Documentation/` | literature review and research-paper drafts (.docx) |
| `02_Presentations/` | implementation and final decks (.pptx) and speaker guides (.pdf/.docx) |
| `03_Notebooks/Old_Main_Run_Notebooks/` | main zero-shot study, 4 precisions, 500 q/language (many hours on Colab) |
| `03_Notebooks/New_FewShot_Notebooks/` | few-shot extension, built for a 4-hour Colab limit; reuses saved zero-shot results |
| `04_Code/` | `calib_lib.py` (scoring and metrics), `mixed_precision.py` |
| `05_Results/<Model>/` | main-study results (CSVs and plots) |
| `05_Results/FewShot/<Model>/` | few-shot extension results (all three models done) |
| `05_Results/raw_output_zips/` | the original result zips |
| `06_Complete_Project_Guide/` | full project guide (.docx) |
| `Research_Paper/` | IEEE LaTeX paper (`main.tex`, figures, Overleaf zip) |

## How to run
1. Open a notebook in Google Colab with a GPU (T4 is enough).
2. For Gemma and Llama, accept the licence on Hugging Face and add a Colab secret named `HF_TOKEN`. Never commit tokens.
3. Upload `MILU.zip` when asked. Run all cells.
4. Use the notebooks in `New_FewShot_Notebooks/` (about 2.5-4 h; they stop cleanly at a 3.5 h budget). The old notebooks reproduce the main study and take many hours.

## Main findings (zero-shot, means over 5 languages)
- 4-bit compression costs about 0.2-1.7 accuracy points; INT8 is nearly lossless.
- ECE changes were not statistically significant in any of 45 model/precision/language cells; Brier changed significantly in 19 and NLL in 17.
- Most of the accuracy cost falls on the Indic languages. Letter bias, tokens-per-word and temperature-scaling analyses are in the paper.
- Few-shot extension (200 q/language Qwen and Llama, 150 Gemma; first N of the same sample, so comparison with the 500-question zero-shot is approximate): accuracy about +4-5 points (Qwen), +2-4 (Gemma), +1-3 (Llama); quantization conclusions unchanged.

## Notes
- The paper has not been compiled locally; compile it in Overleaf. References marked `% VERIFY` were cited from memory and must be checked.
- Reword text in your own voice before submission.
- No licence file is included yet; choose one before making the repository public.
