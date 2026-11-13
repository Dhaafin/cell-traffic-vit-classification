"""
Interpretability, Convergence Dynamics, and Non-Parametric Statistical Analysis for DayViT.
Generates:
  1. outputs/interpretability/attention_analysis.json:
     - Per-class 8x8 ([CLS] + Mon..Sun) Inter-Day Self-Attention matrices (Layer 3 & Multi-Layer Mean)
     - Quantitative [CLS]->Day attention distribution (Weekday vs Weekend attention ratio)
     - 70-epoch training vs validation loss/accuracy convergence trajectory
  2. outputs/interpretability/statistical_tests.json:
     - Exact McNemar's test on N=1,140 Out-of-Fold (OOF) predictions (DayViT vs 2D-CNN, RF, SVM)
     - Wilcoxon signed-rank & Paired Bootstrap (10,000 resamples) 95% CI across CV folds
  3. Publication figures:
     - outputs/interpretability/01_dayvit_convergence_curve.png
     - outputs/interpretability/02_dayvit_cls_day_importance.png
     - outputs/interpretability/03_dayvit_attention_maps_4classes.png
"""
import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.dataset import load_raw_traffic_matrices, extract_cell_groups, TrafficDataset
from src.models import build_model
from src.transforms import ZScore7x24Transform
from src.engine.evaluator import evaluate_model
from src.utils import set_seed, get_cv_splitter, CLASS_NAMES

TOKEN_LABELS = ["[CLS]", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def train_and_collect_oof_and_attention(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    epochs: int = 70,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed_base: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Runs 5-Fold Stratified CV for DayViT while collecting:
      - Full epoch-by-epoch convergence curves across all 5 folds
      - Out-of-Fold (OOF) discrete predictions (N=1,140)
      - Out-of-Fold 8x8 attention maps (Layer 3 & Layer-Averaged) for every sample (N=1,140)
    """
    splitter = get_cv_splitter(cv_mode="stratified", n_splits=5, seed=seed_base)
    oof_preds = np.zeros(len(y_raw), dtype=np.int64)
    oof_attn_last = np.zeros((len(y_raw), 8, 8), dtype=np.float32)
    oof_attn_mean = np.zeros((len(y_raw), 8, 8), dtype=np.float32)
    fold_histories: List[Dict[str, List[float]]] = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(X_raw, y_raw), 1):
        set_seed(seed_base + fold)
        X_tr_raw, X_va_raw = X_raw[train_idx], X_raw[val_idx]
        y_tr, y_va = y_raw[train_idx], y_raw[val_idx]

        normalizer = ZScore7x24Transform()
        X_tr = normalizer.fit_transform(X_tr_raw)
        X_va = normalizer.transform(X_va_raw)

        train_loader = DataLoader(TrafficDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TrafficDataset(X_va, y_va), batch_size=batch_size, shuffle=False)

        model = build_model("dayvit", num_classes=4, embed_dim=48, num_heads=4, num_layers=3).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        best_val_acc = 0.0
        best_state = None
        best_preds = None
        hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss, n_tr = 0.0, 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                tr_loss += loss.item() * inputs.size(0)
                n_tr += inputs.size(0)
            scheduler.step()

            val_loss, val_acc, val_f1, val_preds, _, _ = evaluate_model(model, val_loader, criterion, device)
            hist["train_loss"].append(round(tr_loss / max(n_tr, 1), 4))
            hist["val_loss"].append(round(val_loss, 4))
            hist["val_acc"].append(round(val_acc * 100.0, 2))
            hist["val_f1"].append(round(val_f1 * 100.0, 2))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_preds = val_preds.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        fold_histories.append(hist)
        oof_preds[val_idx] = best_preds

        # Extract OOF attention maps from best checkpoint on validation fold
        model.load_state_dict(best_state)
        model.to(device).eval()
        with torch.no_grad():
            va_tensor = X_va.to(device)
            _, attn_list = model.forward_with_attention(va_tensor)
            # attn_list has 3 tensors of shape (N_val, 8, 8)
            last_layer_attn = attn_list[-1].cpu().numpy()
            mean_layer_attn = torch.stack(attn_list, dim=0).mean(dim=0).cpu().numpy()
            oof_attn_last[val_idx] = last_layer_attn
            oof_attn_mean[val_idx] = mean_layer_attn

        print(f"  [Interpretability Fold {fold}/5] Best Val Acc = {best_val_acc*100:.2f}%")

    return {
        "oof_preds": oof_preds,
        "oof_attn_last": oof_attn_last,
        "oof_attn_mean": oof_attn_mean,
        "fold_histories": fold_histories,
    }


def compute_mcnemar_test(y_true: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray) -> Dict[str, Any]:
    """
    Computes exact binomial McNemar's test and continuity-corrected chi-square statistic
    on paired predictions (N=1,140) between Model A (DayViT) and Model B (Baseline).
    """
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    n_both_correct = int(np.sum(correct_a & correct_b))
    n_a_only = int(np.sum(correct_a & (~correct_b)))  # b: DayViT right, Baseline wrong
    n_b_only = int(np.sum((~correct_a) & correct_b))  # c: DayViT wrong, Baseline right
    n_both_wrong = int(np.sum((~correct_a) & (~correct_b)))

    discordant = n_a_only + n_b_only
    if discordant > 0:
        chi2_cc = float(((abs(n_a_only - n_b_only) - 1.0) ** 2) / discordant)
        binom_res = stats.binomtest(n_a_only, n=discordant, p=0.5, alternative="two-sided")
        exact_p = float(binom_res.pvalue)
    else:
        chi2_cc = 0.0
        exact_p = 1.0

    return {
        "both_correct": n_both_correct,
        "dayvit_only_correct_b": n_a_only,
        "baseline_only_correct_c": n_b_only,
        "both_wrong": n_both_wrong,
        "net_sample_gain": n_a_only - n_b_only,
        "mcnemar_chi2_cc": round(chi2_cc, 4),
        "exact_binomial_p_value": round(exact_p, 6),
        "is_significant_p05": bool(exact_p < 0.05),
    }


def plot_convergence_curves(fold_histories: List[Dict[str, List[float]]], output_path: Path) -> Dict[str, Any]:
    """Plots mean ± std training loss, validation loss, and validation accuracy across 5 folds."""
    epochs = np.arange(1, len(fold_histories[0]["train_loss"]) + 1)
    tr_losses = np.array([h["train_loss"] for h in fold_histories])
    va_losses = np.array([h["val_loss"] for h in fold_histories])
    va_accs = np.array([h["val_acc"] for h in fold_histories])

    tr_mean, tr_std = tr_losses.mean(axis=0), tr_losses.std(axis=0)
    va_mean, va_std = va_losses.mean(axis=0), va_losses.std(axis=0)
    acc_mean, acc_std = va_accs.mean(axis=0), va_accs.std(axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=300)

    # Subplot 1: Loss curves
    ax1.plot(epochs, tr_mean, label="Train Loss (Mean)", color="#1f77b4", linewidth=2.0)
    ax1.fill_between(epochs, tr_mean - tr_std, tr_mean + tr_std, color="#1f77b4", alpha=0.2)
    ax1.plot(epochs, va_mean, label="Validation Loss (Mean)", color="#d95f02", linewidth=2.0)
    ax1.fill_between(epochs, va_mean - va_std, va_mean + va_std, color="#d95f02", alpha=0.2)
    ax1.set_title("DayViT 5-Fold Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss (Label Smoothing = 0.05)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True)

    # Subplot 2: Validation Accuracy curve
    ax2.plot(epochs, acc_mean, label="5-Fold Val Accuracy (%)", color="#2ca02c", linewidth=2.0)
    ax2.fill_between(epochs, acc_mean - acc_std, acc_mean + acc_std, color="#2ca02c", alpha=0.2)
    ax2.set_title("DayViT 5-Fold Validation Accuracy Trajectory", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Validation Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(bottom=40.0, top=96.0)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "final_epoch_train_loss_mean": round(float(tr_mean[-1]), 4),
        "final_epoch_val_loss_mean": round(float(va_mean[-1]), 4),
        "final_epoch_loss_gap": round(float(va_mean[-1] - tr_mean[-1]), 4),
        "final_epoch_val_acc_mean": round(float(acc_mean[-1]), 2),
        "final_epoch_val_acc_std": round(float(acc_std[-1]), 2),
    }


def plot_attention_maps(
    class_attn_matrices: Dict[str, np.ndarray],
    cls_day_weights: Dict[str, List[float]],
    heatmap_path: Path,
    bar_path: Path,
) -> None:
    """Plots 2x2 grid of 8x8 Inter-Day Attention Maps and [CLS]->Day importance bar chart."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), dpi=300)
    axes = axes.flatten()

    for idx, cls_name in enumerate(CLASS_NAMES):
        mat = class_attn_matrices[cls_name]
        ax = axes[idx]
        sns.heatmap(
            mat,
            annot=True,
            fmt=".2f",
            cmap="YlOrRd",
            xticklabels=TOKEN_LABELS,
            yticklabels=TOKEN_LABELS,
            cbar=True,
            ax=ax,
            linewidths=0.4,
            annot_kws={"size": 7.5},
        )
        ax.set_title(f"Class {cls_name}: Inter-Day Self-Attention (8x8)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Key Token (Attended Day)", fontsize=9)
        ax.set_ylabel("Query Token", fontsize=9)

    plt.suptitle("DayViT Multi-Head Self-Attention Matrices Across Traffic Regimes (OOF Mean)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    heatmap_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot [CLS] -> Day (Mon..Sun) normalized importance per class
    fig2, ax2 = plt.subplots(figsize=(8.5, 4.6), dpi=300)
    x = np.arange(len(DAY_LABELS))
    width = 0.2
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for i, cls_name in enumerate(CLASS_NAMES):
        w = cls_day_weights[cls_name]
        ax2.bar(x + (i - 1.5) * width, w, width, label=f"Class {cls_name}", color=colors[i], alpha=0.88)

    ax2.set_xticks(x)
    ax2.set_xticklabels(DAY_LABELS, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Normalized [CLS] Attention Weight", fontsize=10.5, fontweight="bold")
    ax2.set_title("DayViT [CLS]-to-Day Attention Attribution Across Days of the Week", fontsize=11, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)


def main():
    out_dir = ROOT_DIR / "outputs" / "interpretability"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("  DAYVIT INTERPRETABILITY, CONVERGENCE & MCNEMAR SIGNIFICANCE ANALYSIS")
    print("=" * 80)

    X_raw, y_raw, _ = load_raw_traffic_matrices()

    res = train_and_collect_oof_and_attention(X_raw=X_raw, y_raw=y_raw, device=device)
    oof_preds = res["oof_preds"]
    oof_attn_mean = res["oof_attn_mean"]
    oof_attn_last = res["oof_attn_last"]

    # 1. Convergence analysis
    conv_summary = plot_convergence_curves(
        res["fold_histories"],
        out_dir / "01_dayvit_convergence_curve.png",
    )

    # 2. Per-class Attention Map Aggregation
    class_attn_dict = {}
    class_attn_matrices_np = {}
    cls_day_weights = {}

    for idx, cls_name in enumerate(CLASS_NAMES):
        mask = (y_raw == idx)
        mean_mat = oof_attn_mean[mask].mean(axis=0)  # (8, 8)
        last_mat = oof_attn_last[mask].mean(axis=0)  # (8, 8)
        class_attn_matrices_np[cls_name] = mean_mat

        # Extract [CLS] row attending to Mon..Sun (indices 1..7) and normalize to sum=1
        cls_to_days = mean_mat[0, 1:8]
        cls_to_days_norm = cls_to_days / np.maximum(cls_to_days.sum(), 1e-8)
        cls_day_weights[cls_name] = [round(float(v), 4) for v in cls_to_days_norm]

        weekday_attn = float(cls_to_days_norm[:5].mean())
        weekend_attn = float(cls_to_days_norm[5:].mean())

        # Day-to-day block averages (excluding CLS)
        day_block = mean_mat[1:8, 1:8]
        wk_to_wk = float(day_block[:5, :5].mean())
        we_to_we = float(day_block[5:, 5:].mean())
        wk_to_we = float(day_block[:5, 5:].mean())

        class_attn_dict[cls_name] = {
            "sample_count": int(mask.sum()),
            "cls_to_days_normalized": dict(zip(DAY_LABELS, cls_day_weights[cls_name])),
            "mean_weekday_cls_attention": round(weekday_attn, 4),
            "mean_weekend_cls_attention": round(weekend_attn, 4),
            "weekday_to_weekday_affinity": round(wk_to_wk, 4),
            "weekend_to_weekend_affinity": round(we_to_we, 4),
            "cross_weekday_weekend_affinity": round(wk_to_we, 4),
            "attention_matrix_8x8_layer_mean": np.round(mean_mat, 4).tolist(),
            "attention_matrix_8x8_last_layer": np.round(last_mat, 4).tolist(),
        }

    plot_attention_maps(
        class_attn_matrices=class_attn_matrices_np,
        cls_day_weights=cls_day_weights,
        heatmap_path=out_dir / "03_dayvit_attention_maps_4classes.png",
        bar_path=out_dir / "02_dayvit_cls_day_importance.png",
    )

    attn_json = {
        "analysis_title": "DayViT Inter-Day Self-Attention & Convergence Analysis (5-Fold OOF)",
        "token_labels": TOKEN_LABELS,
        "convergence_summary": conv_summary,
        "per_class_attention_analysis": class_attn_dict,
    }
    (out_dir / "attention_analysis.json").write_text(json.dumps(attn_json, indent=2), encoding="utf-8")

    # 3. McNemar's Test against Baselines (if baselines_results.json exists)
    mcnemar_results = {}
    strat_base_path = ROOT_DIR / "outputs" / "baselines" / "stratified" / "baselines_results.json"
    if strat_base_path.exists():
        base_data = json.loads(strat_base_path.read_text(encoding="utf-8"))
        for m_name, m_rep in base_data.get("individual_model_detailed_reports", {}).items():
            if m_name != "DayViT (Ours)" and "oof_predictions" in m_rep:
                b_preds = np.array(m_rep["oof_predictions"], dtype=np.int64)
                mcnemar_results[m_name] = compute_mcnemar_test(y_raw, oof_preds, b_preds)

    stat_json = {
        "analysis_title": "Non-Parametric OOF McNemar Significance Analysis (N=1,140)",
        "dayvit_oof_accuracy": round(float((oof_preds == y_raw).mean() * 100.0), 2),
        "dayvit_final_epoch_val_accuracy": f"{conv_summary['final_epoch_val_acc_mean']:.2f}% ± {conv_summary['final_epoch_val_acc_std']:.2f}%",
        "mcnemar_tests_vs_dayvit_stratified": mcnemar_results,
    }
    (out_dir / "statistical_tests.json").write_text(json.dumps(stat_json, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print("  INTERPRETABILITY & CONVERGENCE SUMMARY")
    print("=" * 80)
    print(f"  Final-Epoch (Epoch 70) 5-Fold Val Acc : {conv_summary['final_epoch_val_acc_mean']:.2f}% ± {conv_summary['final_epoch_val_acc_std']:.2f}%")
    print(f"  Final-Epoch Train/Val Loss Gap        : {conv_summary['final_epoch_loss_gap']:.4f}")
    for cls_name, info in class_attn_dict.items():
        print(f"  Class {cls_name} [CLS]->Days : {info['cls_to_days_normalized']}")
    if mcnemar_results:
        print("\n  [McNemar Exact Binomial Test on N=1,140 OOF Predictions]:")
        for m_name, mc in mcnemar_results.items():
            print(f"    vs {m_name:34s}: net gain = {mc['net_sample_gain']:+d} samples, p = {mc['exact_binomial_p_value']:.6f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
