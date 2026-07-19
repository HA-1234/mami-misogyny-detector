# Multimodal Misogyny Detector (MAMI)

A multimodal deep learning system that detects misogynistic content in internet memes by combining text (RoBERTa), image (CLIP), and a fusion of both built as a research portfolio project with a focus on explainability and rigorous error analysis.

⚠️ **Content warning:** This project is built on the MAMI dataset, which by necessity contains offensive and misogynistic content used for research purposes. The live demo also warns visitors of this before use.

🔗 **Live demo:** *https://2f80c65ce610d8fd7b.gradio.live*

---

## Problem

Social media platforms need to moderate large volumes of meme content, where meaning often comes from the combination of image and text rather than either alone. This project investigates how well text-only, image-only, and fused multimodal models detect misogynistic memes and, more importantly, *why* each approach succeeds or fails.

## Dataset

[MAMI (SemEval-2022 Task 5)](https://github.com/MIND-Lab/MAMI) — Fersini et al. (2022). 10,000 memes (9,000 train / 1,000 held-out test), each labeled misogynistic or not by human annotators. Perfectly class-balanced (50/50).

## Architecture

```mermaid
flowchart LR
    A[Meme Caption] --> B[RoBERTa-base]
    B --> C["[CLS] embedding (768-d)"]
    D[Meme Image] --> E[CLIP ViT-B/32]
    E --> F["Image embedding (512-d)"]
    C --> G[Concat: 1280-d]
    F --> G
    G --> H[Fusion MLP]
    H --> I[Misogynous / Not]
    C --> J[Text-only MLP head]
    F --> K[Image-only MLP head]
    J --> I
    K --> I
```

Three models are trained and compared: **text-only** (RoBERTa + MLP head), **image-only** (CLIP + MLP head), and **fusion** (concatenated embeddings → MLP).

## Results

| Model | AUROC | Macro-F1 | Accuracy |
|---|---|---|---|
| RoBERTa text-only | 0.8847 | 0.7970 | 0.7970 |
| CLIP image-only* | 0.9137 | 0.8268 | 0.8270 |
| RoBERTa + CLIP fusion | 0.9086 | 0.8330 | — |
| SemEval-2022 text-only best (reference) | ~0.72 | — | — |
| SemEval-2022 multimodal best (reference) | ~0.82 | — | — |

All three models exceed the published SemEval-2022 reference benchmarks.

**\*Important caveat:** MAMI memes have captions rendered directly onto the image. CLIP was pretrained for image-text alignment, so it can implicitly "read" this in-image text meaning image-only performance is not a clean measure of purely visual understanding. This was verified via a data-leakage check (ruled out) and confirmed via direct Grad-CAM inspection (see Explainability below). Full discussion in `results/week2_metrics.json` and the project write-up.

## Key findings

1. **Fusion is CLIP-dominant, not balanced.** When text and image disagreed, fusion sided with the image model 90.5% of the time but sided with the text model only 54.4% of the time when text was correct and image was wrong. Fusion recovered 51.8% of cases both unimodal models missed.
2. **Grad-CAM refines the "CLIP just reads text" hypothesis.** Manual inspection of 18 qualitative examples found CLIP's attention clustered purely on caption text in only 27.8% of cases 50.0% showed attention split across both text and visual content, suggesting CLIP integrates both cues jointly rather than "cheating" via text alone.
3. **Misogyny in memes has no single "tell."** Error analysis across the full validation set found meaningfully different failure patterns: 390 cases where only the image model succeeded, 90 where only the text model succeeded, and 83 genuinely hard cases neither model solved.

## Explainability

SHAP (text token importance) and Grad-CAM (CLIP visual attention) were applied to 18 qualitative examples spanning all disagreement categories. See `results/week4_figures/` for the full gallery.

## Repository structure

```
mami-misogyny-detector/
├── notebooks/
│   ├── 01-Multimodal_Misogyny_Detector_(MAMI)_Models.ipynb       # Week 1: RoBERTa text-only, Week 2: CLIP image-only, Week 3: Multimodal fusion
│   ├── 02-MAMI_Explainability.ipynb      # Week 4: SHAP + Grad-CAM
│   └── 03-MAMI_Gradio.ipynb              # Week 5: Gradio demo (Colab launch cell)
├── app.py                           # Standalone Gradio app (for HF Spaces, if upgraded to PRO)
├── requirements.txt
├── results/
│   ├── week1_metrics.json … week4_summary.json
│   ├── week4_figures/               # SHAP + Grad-CAM visualizations
│   └── *.csv                        # Predictions and error analyses
└── README.md
```

Model checkpoints are not stored in this repo (large files) — see `notebooks/` for how to regenerate them, or request access to the cached versions.

## Reproducing this project

1. Open any notebook in `notebooks/` in Google Colab
2. Mount your own copy of the MAMI dataset in Google Drive
3. Run top to bottom each notebook caches its outputs so later weeks can reload rather than recompute

## Citation

Fersini, E., Gasparini, F., Rizzi, G., Saibene, A., Chulvi, B., Rosso, P., Lees, A., & Sorensen, J. (2022). SemEval-2022 Task 5: Multimedia Automatic Misogyny Identification. *Proceedings of SemEval-2022*.

## Author

Hajra Ahmad built as part of a research portfolio (NLP evaluation methodology, annotator disagreement, explainable AI).
