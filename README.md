# DayViT: Day-as-Token Vision Transformer for Weekly LTE Traffic Matrix Classification

Lightweight Vision Transformer for 4-class LTE throughput regime classification directly on native `7 × 24` weekly hourly KPI matrices (`58,804` parameters, `901.25 KFLOPs`, `1.48 MB` peak GPU VRAM).

Evaluated on `1,140` balanced weekly matrices from `19` operational LTE cells under dual 5-fold cross-validation (`Stratified` and cell-independent `Stratified GroupKFold`), DayViT achieves **89.39% ± 1.37%** (Stratified) and **89.36% ± 4.31%** (GroupKFold) accuracy—matching ViT-Tiny trained from scratch (`87.20% ± 7.83%` GroupKFold) with ~94× fewer parameters and ~2,385× fewer FLOPs, while outperforming ImageNet-pretrained ViT-Tiny (LP-FT), Random Forest, and RBF SVM on unseen cells.

![DayViT Experimental Pipeline](assets/dayvit_experimental_pipeline.png)

---

## Dataset & Evaluation Protocol

- **Source:** Weekly hourly LTE throughput KPI matrices from `19` radio cells across three frequency bands (`L900`: 3 cells, `L1800`: 8 cells, `L2100`: 8 cells) at an anonymized urban eNodeB site in Indonesia, observed over `15` consecutive weeks.
- **Format:** `N = 1,140` balanced `7 × 24` matrices (rows = Monday–Sunday, columns = hours `00:00–23:00`), `285` samples per class:
  - `UU` — User Uplink
  - `UD` — User Downlink
  - `CU` — Cell Uplink
  - `CD` — Cell Downlink
- **Leak-free preprocessing:** Missing values filled via intra-sample hourly-mean imputation before splitting; normalization scalers fitted strictly on training folds only.
- **Dual 5-Fold CV (`seed = 42`):**
  1. **Stratified 5-Fold CV** (sample-independent): `912` train / `228` val per fold.
  2. **Stratified Group 5-Fold CV** (cell-independent): grouped by LTE cell ID (`60` matrices/cell, `0%` cell overlap between train and val; Folds 1–4 hold out 4 cells / `240` samples, Fold 5 holds out 3 cells / `180` samples).

---

## DayViT Architecture

- **Tokenization:** Day-as-Token linear projection mapping each 24-hour row to one token (`7` daily tokens + `1 [CLS]` = `8` tokens total), avoiding `224 × 224` bicubic upsampling and `16 × 16` square patching (`197` tokens).
- **Encoder:** `L = 3` Pre-LayerNorm Transformer blocks, embedding dim `D = 48`, heads `H = 4`, MLP dim `D_ff = 96` (GELU), dropout `0.05`.
- **Training:** `70` epochs from scratch, batch size `32`, AdamW (`lr = 5e-4`, `wd = 1e-2`), cosine annealing, label smoothing `0.05`, gradient clipping `1.0`.

---

## Benchmark Results

All five models are evaluated on identical 5-fold splits (`outputs/leaderboard/` and `outputs/baselines/`).

| Model | Stratified Acc | GroupKFold Acc (19 Cells) | Macro F1 (Strat / Group) | ROC-AUC (Strat / Group) | Params / Size | FLOPs | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DayViT (Ours)** | **89.39% ± 1.37%** | **89.36% ± 4.31%** | **89.34% / 89.08%** | **0.9717 / 0.9679** | **58,804** | **901.25 KFLOPs** | **1.48 MB** |
| **ViT-Tiny From-Scratch** | 87.28% ± 1.83% | 87.20% ± 7.83% | 87.25% / 86.92% | 0.9584 / 0.9631 | 5,525,188 | 2.15 GFLOPs | 23.98 MB |
| **ViT-Tiny Pretrained (LP-FT)** | 73.51% ± 2.23% | 72.47% ± 3.73% | 72.45% / 70.94% | 0.9281 / 0.9259 | 5,525,188 | 2.15 GFLOPs | 23.98 MB |
| **Random Forest (9 Haar+Stats)** | 87.11% ± 1.18% | 81.58% ± 7.81% | 87.08% / 81.45% | 0.9689 / 0.9475 | 37,150–37,878 nodes | 9 handcrafted feats | CPU |
| **SVM RBF (9 Haar+Stats)** | 85.44% ± 1.22% | 83.17% ± 6.75% | 85.37% / 82.51% | 0.9635 / 0.9587 | 3,681–3,816 SV elems | 9 handcrafted feats | CPU |

### Statistical Significance vs. DayViT (`α = 0.05`)

- **ViT-Tiny Pretrained (LP-FT):** significant (`p = 0.00003` Stratified; `p = 0.00063` GroupKFold, paired *t*-test).
- **Random Forest:** significant (`p = 0.0058` Stratified, `p = 0.0123` GroupKFold paired *t*-test; `p = 0.0369` Stratified OOF McNemar).
- **SVM RBF:** significant (`p = 0.0107` Stratified, `p = 0.0196` GroupKFold paired *t*-test; `p = 0.00013` Stratified OOF McNemar).
- **ViT-Tiny From-Scratch:** not statistically significant (`p = 0.0725` Stratified; `p = 0.2601` GroupKFold, paired *t*-test) — accuracy is competitive while using ~94× fewer parameters, ~2,385× fewer FLOPs, and nearly half the cross-cell standard deviation (`±4.31%` vs. `±7.83%`).

---

## Ablation Study

Evaluated across tokenization orientation, positional embeddings, and encoder depth (`outputs/ablation/`). All variants have `p > 0.05` against DayViT (`L = 3`) under paired *t*-tests in both CV modes.

| Variant | Stratified Acc | GroupKFold Acc | Trainable Params | FLOPs | *p* vs. L=3 (Strat / Group) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DayViT (`L=3`, +Pos) [Ours]** | **89.39% ± 1.37%** | **89.36% ± 4.31%** | 58,804 | 901.25 KFLOPs | — |
| HourViT (`24×7` Hour-Token, `L=3`) | 88.51% ± 2.00% | 87.89% ± 6.09% | 58,804 | 2.78 MFLOPs | 0.350 / 0.310 |
| DayViT w/o PosEmbed (`L=3`) | 89.47% ± 0.93% | 89.53% ± 3.99% | 58,420 | 901.25 KFLOPs | 0.709 / 0.374 |
| DayViT Shallow (`L=2`) | 89.39% ± 0.78% | 88.55% ± 4.37% | 39,844 | 606.34 KFLOPs | 0.995 / 0.340 |
| DayViT Deeper (`L=4`) | 89.56% ± 1.59% | 88.83% ± 4.15% | 77,764 | 1.20 MFLOPs | 0.178 / 0.059 |
| DayViT Deep (`L=6`) | 89.48% ± 1.03% | 89.83% ± 3.83% | 115,684 | 1.79 MFLOPs | 0.704 / 0.280 |

---

## Error Analysis, Attention & Limitations

- **Per-class separation:** Downlink regimes (`UD`, `CD`) reach `98.07%–99.12%` F1. Residual errors concentrate in low-load uplink overlap between `UU` and `CU` (`75` `UU→CU` and `41` `CU→UU` under Stratified OOF; `79` and `31` under GroupKFold OOF).
- **Inter-day attention (`8 × 8`):** Normalized `[CLS]` attention weights across Monday–Sunday stay near uniform (`0.139–0.150`, close to `1/7`), indicating whole-week aggregation rather than a sharp weekday/weekend split.
- **Experimental limitations:** Best checkpoints are selected on the validation fold (final-epoch Stratified accuracy is `88.51% ± 0.94%` vs. `89.39% ± 1.37%`), McNemar tests are computed on Stratified OOF predictions, and experiments use a single split seed (`seed = 42`).

---

## Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Quick Inference Demo
```bash
python demo_inference.py
```

### 3. Unified Neural Benchmark (DayViT, ViT-Tiny Pretrained LP-FT, ViT-Tiny From-Scratch)
```bash
# Sample-independent Stratified 5-Fold CV
python experiments/run_benchmark.py --model all --cv_mode stratified

# Cell-independent Stratified Group 5-Fold CV (19 LTE cells)
python experiments/run_benchmark.py --model all --cv_mode group
```

Individual model runs are also available via `experiments/evaluate_cv_dayvit.py`, `experiments/evaluate_cv_vit_tiny_pretrained.py`, and `experiments/evaluate_cv_vit_tiny_scratch.py` with `--cv_mode stratified|group`.

### 4. Ablation Study
```bash
python experiments/run_ablation_dayvit.py --cv_mode stratified
python experiments/run_ablation_dayvit.py --cv_mode group
```

### 5. Classical ML Baselines (Random Forest & RBF SVM on Identical Folds)
```bash
python experiments/run_baselines.py --cv_mode stratified
python experiments/run_baselines.py --cv_mode group
```

### 6. Interpretability, Convergence & McNemar Test
```bash
python experiments/analyze_interpretability.py
```

---

## Repository Structure

```text
├── assets/         # Experimental pipeline diagram
├── checkpoints/    # Saved model weights
├── experiments/    # Benchmark, ablation, baseline, and interpretability scripts
├── src/            # DayViT, ViT-Tiny, dataset loader, transforms, trainers, profiler
├── demo_inference.py
└── requirements.txt
```

> Note: Raw operator LTE KPI matrices (`data/`) are excluded from the public repository; running the scripts generates evaluation artifacts under `outputs/`.

## License

MIT License — see [LICENSE](LICENSE).
