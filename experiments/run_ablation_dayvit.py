"""
Comprehensive 5-Fold Cross-Validation Ablation Study for DayViT.
Evaluates:
  A. Tokenization & Positional Inductive Bias Ablation (at L=3):
     1. DayViT Proposed (Day-as-Token 7x24, +PosEmbed, L=3)
     2. Hour-as-Token (24x7 Transpose, +PosEmbed, L=3)
     3. Day-as-Token w/o Positional Embedding (7x24, No-PosEmbed, L=3)
  B. Transformer Encoder Depth Ablation (Day-as-Token, +PosEmbed):
     4. Shallow Depth (L=2)
     5. Proposed Depth (L=3)
     6. Deeper Depth (L=4)
     7. Deep Depth (L=6)

Saves structured JSON evidence, CSV, LaTeX table, and publication-grade figures under:
  outputs/ablation/<cv_mode>/
"""
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.dataset import load_raw_traffic_matrices, extract_cell_groups, TrafficDataset
from src.models import build_model, count_parameters
from src.transforms import ZScore7x24Transform
from src.engine import train_standard
from src.utils import (
    set_seed,
    compute_comprehensive_metrics,
    compute_cross_validation_distribution,
    build_single_json_report,
    profile_model_efficiency,
    get_cv_splitter,
    format_cv_mode_name,
)


ABLATION_VARIANTS: List[Dict[str, Any]] = [
    {
        "key": "day_pos_L3",
        "name": "DayViT (Day-Token, +Pos, L=3) [Ours]",
        "category": "both",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 3,
    },
    {
        "key": "hour_pos_L3",
        "name": "HourViT (Hour-Token 24x7, +Pos, L=3)",
        "category": "tokenization",
        "token_mode": "hour",
        "use_pos_embed": True,
        "num_layers": 3,
    },
    {
        "key": "day_nopos_L3",
        "name": "DayViT w/o PosEmbed (Day-Token, No-Pos, L=3)",
        "category": "tokenization",
        "token_mode": "day",
        "use_pos_embed": False,
        "num_layers": 3,
    },
    {
        "key": "day_pos_L2",
        "name": "DayViT Shallow (Day-Token, +Pos, L=2)",
        "category": "depth",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 2,
    },
    {
        "key": "day_pos_L4",
        "name": "DayViT Deeper (Day-Token, +Pos, L=4)",
        "category": "depth",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 4,
    },
    {
        "key": "day_pos_L6",
        "name": "DayViT Deep (Day-Token, +Pos, L=6)",
        "category": "depth",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 6,
    },
    {
        "key": "day_pos_L8",
        "name": "DayViT Deeper-8 (Day-Token, +Pos, L=8)",
        "category": "depth",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 8,
    },
    {
        "key": "day_pos_L12",
        "name": "DayViT ViT-Scale (Day-Token, +Pos, L=12)",
        "category": "depth",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 12,
    },
    {
        "key": "day_pos_L3_ep30",
        "name": "DayViT Short-Train (L=3, 30 Epochs)",
        "category": "epoch",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 3,
        "epochs": 30,
    },
    {
        "key": "day_pos_L3_ep50",
        "name": "DayViT Mid-Train (L=3, 50 Epochs)",
        "category": "epoch",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 3,
        "epochs": 50,
    },
    {
        "key": "day_pos_L3_ep100",
        "name": "DayViT Long-Train (L=3, 100 Epochs)",
        "category": "epoch",
        "token_mode": "day",
        "use_pos_embed": True,
        "num_layers": 3,
        "epochs": 100,
    },
]


def evaluate_variant_cv(
    variant: Dict[str, Any],
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    groups: Any,
    unique_groups: Any,
    cv_mode: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed_base: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Runs 5-fold cross-validation for a single DayViT ablation variant."""
    splitter = get_cv_splitter(cv_mode=cv_mode, n_splits=5, seed=seed_base)
    split_iter = (
        splitter.split(X_raw, y_raw, groups=groups)
        if groups is not None
        else splitter.split(X_raw, y_raw)
    )

    fold_metrics = []
    oof_predictions = np.zeros(len(y_raw), dtype=np.int64)
    oof_probabilities = np.zeros((len(y_raw), 4), dtype=np.float32)

    sample_model = None
    t_start = time.time()

    print("\n" + "-" * 75)
    print(f"  Running Variant: {variant['name']}")
    print("-" * 75)

    for fold, (train_idx, val_idx) in enumerate(split_iter, 1):
        set_seed(seed_base + fold)
        X_train_raw, X_val_raw = X_raw[train_idx], X_raw[val_idx]
        y_train, y_val = y_raw[train_idx], y_raw[val_idx]

        normalizer = ZScore7x24Transform()
        X_train_tensor = normalizer.fit_transform(X_train_raw)
        X_val_tensor = normalizer.transform(X_val_raw)

        train_ds = TrafficDataset(X_train_tensor, y_train)
        val_ds = TrafficDataset(X_val_tensor, y_val)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = build_model(
            "dayvit",
            num_classes=4,
            embed_dim=48,
            num_heads=4,
            num_layers=variant["num_layers"],
            token_mode=variant["token_mode"],
            use_pos_embed=variant["use_pos_embed"],
        )
        if fold == 1:
            sample_model = model
            print(f"  Trainable Parameters: {count_parameters(model):,}")

        _, best_acc, best_f1, best_preds, best_probs, hist = train_standard(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            verbose=False,
        )

        oof_predictions[val_idx] = best_preds
        oof_probabilities[val_idx] = best_probs

        prec = float(precision_score(y_val, best_preds, average="macro", zero_division=0))
        rec = float(recall_score(y_val, best_preds, average="macro", zero_division=0))

        fold_metrics.append({
            "fold": fold,
            "accuracy": round(best_acc, 4),
            "macro_f1": round(best_f1, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "elapsed_sec": round(hist["elapsed_sec"], 2),
        })
        print(
            f"  [Fold {fold}/5] Acc = {best_acc*100:.2f}% | Macro F1 = {best_f1*100:.2f}% "
            f"| Prec = {prec*100:.2f}% | Rec = {rec*100:.2f}% ({hist['elapsed_sec']:.1f}s)"
        )

    total_time = time.time() - t_start

    efficiency_profile = profile_model_efficiency(
        model=sample_model,
        sample_input=torch.randn(1, 7, 24),
        device=device,
    )
    # Use trainable_parameters in summary_card when pos_embed is frozen
    efficiency_profile["active_trainable_parameters"] = count_parameters(sample_model)

    cv_dist = compute_cross_validation_distribution(fold_metrics)
    overall_metrics = compute_comprehensive_metrics(y_raw, oof_predictions, oof_probabilities)

    report = build_single_json_report(
        model_name=variant["name"],
        cv_dist=cv_dist,
        overall_metrics=overall_metrics,
        efficiency_profile=efficiency_profile,
        total_time_sec=total_time,
        cv_mode=cv_mode,
        group_count=unique_groups,
    )
    report["summary_card"]["trainable_parameters"] = f"{efficiency_profile['active_trainable_parameters']:,}"
    report["ablation_config"] = {
        "key": variant["key"],
        "category": variant["category"],
        "token_mode": variant["token_mode"],
        "use_pos_embed": variant["use_pos_embed"],
        "num_layers": variant["num_layers"],
        "epochs": epochs,
    }
    return report


def generate_ablation_latex_table(reports: List[Dict[str, Any]], cv_mode_title: str) -> str:
    """Generates IEEE-formatted LaTeX table for DayViT Ablation Study."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{DayViT Architectural Ablation Study: Tokenization, Positional Encoding, and Depth ({cv_mode_title})}}",
        r"\label{tab:dayvit_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\hline",
        r"\textbf{Variant Configuration} & \textbf{Token Mode} & \textbf{Layers ($L$)} & \textbf{5-Fold Acc} & \textbf{Macro F1} & \textbf{ROC-AUC} & \textbf{Trainable Params} & \textbf{FLOPs} & \textbf{Latency} \\",
        r"\hline",
    ]
    for r in reports:
        sc = r["summary_card"]
        cfg = r["ablation_config"]
        eff = r["efficiency_profiling"]
        tok_str = "Day ($7\\times 24$)" if cfg["token_mode"] == "day" else "Hour ($24\\times 7$)"
        if not cfg["use_pos_embed"]:
            tok_str += " (No-Pos)"
        lines.append(
            f"{sc['model_architecture']} & {tok_str} & {cfg['num_layers']} & "
            f"{sc['5fold_cv_accuracy']} & {sc['5fold_cv_macro_f1']} & {sc['macro_roc_auc']:.4f} & "
            f"{sc.get('trainable_parameters', sc['total_parameters'])} & {eff['flops_formatted']} & "
            f"{eff['inference_latency_ms']} ms \\\\"
        )
    lines.extend([
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def plot_tokenization_ablation(reports_by_key: Dict[str, Dict[str, Any]], output_path: Path, cv_folder: str) -> None:
    """Plots bar chart comparing Tokenization & Positional Embedding variants."""
    keys = ["day_pos_L3", "day_nopos_L3", "hour_pos_L3"]
    labels = ["Day-as-Token\n(+PosEmbed) [Ours]", "Day-as-Token\n(w/o PosEmbed)", "Hour-as-Token\n(24x7 +PosEmbed)"]
    accs = [reports_by_key[k]["cross_validation_distribution"]["accuracy_mean"] for k in keys if k in reports_by_key]
    stds = [reports_by_key[k]["cross_validation_distribution"]["accuracy_std"] for k in keys if k in reports_by_key]
    f1s = [reports_by_key[k]["cross_validation_distribution"]["macro_f1_mean"] for k in keys if k in reports_by_key]

    x = np.arange(len(accs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    b1 = ax.bar(x - width / 2, accs, width, yerr=stds, capsize=5, color="#1f77b4", alpha=0.88, label="5-Fold Accuracy (%)")
    b2 = ax.bar(x + width / 2, f1s, width, color="#2ca02c", alpha=0.82, label="5-Fold Macro F1 (%)")

    top_bound = max(100.0, max(a + s for a, s in zip(accs, stds)) + 5.0)
    ax.set_ylim(bottom=max(65.0, min(accs) - 10.0), top=top_bound)
    ax.set_xticks(x)
    ax.set_xticklabels(labels[:len(accs)], fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(f"Tokenization & Positional Encoding Ablation ({cv_folder.capitalize()} 5-Fold CV)", fontsize=11, fontweight="bold", pad=12, wrap=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    for bar, std in zip(b1, stds):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h + std),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_depth_ablation(reports_by_key: Dict[str, Dict[str, Any]], output_path: Path, cv_folder: str) -> None:
    """Plots dual-axis Encoder Depth (L=2,3,4,6,8,12) vs Accuracy and FLOPs/Parameters."""
    depth_keys = [
        ("day_pos_L2", 2),
        ("day_pos_L3", 3),
        ("day_pos_L4", 4),
        ("day_pos_L6", 6),
        ("day_pos_L8", 8),
        ("day_pos_L12", 12),
    ]
    layers, accs, stds, flops_k = [], [], [], []
    for k, l_num in depth_keys:
        if k in reports_by_key:
            r = reports_by_key[k]
            layers.append(l_num)
            accs.append(r["cross_validation_distribution"]["accuracy_mean"])
            stds.append(r["cross_validation_distribution"]["accuracy_std"])
            flops_k.append(r["efficiency_profiling"]["total_flops"] / 1e3)

    fig, ax1 = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    ax1.errorbar(layers, accs, yerr=stds, fmt="-o", color="#1f77b4", linewidth=2.2, markersize=7, capsize=5, label="5-Fold CV Accuracy (%)")
    ax1.set_xlabel("Number of Transformer Encoder Layers ($L$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("5-Fold CV Accuracy (%)", fontsize=11, fontweight="bold", color="#1f77b4")
    ax1.set_xticks(layers)
    top_bound = max(96.0, max(a + s for a, s in zip(accs, stds)) + 3.0)
    ax1.set_ylim(bottom=max(75.0, min(a - s for a, s in zip(accs, stds)) - 3.0), top=top_bound)
    ax1.grid(True, linestyle="--", alpha=0.5)

    for l_num, acc, std in zip(layers, accs, stds):
        ax1.annotate(
            f"{acc:.2f}%",
            xy=(l_num, acc + std),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1f77b4",
        )

    ax2 = ax1.twinx()
    ax2.plot(layers, flops_k, "--s", color="#d95f02", linewidth=2.0, markersize=6, label="FLOPs (KFLOPs)")
    ax2.set_ylabel("Computation (KFLOPs)", fontsize=11, fontweight="bold", color="#d95f02")

    plt.title(f"DayViT Encoder Depth ($L$) Ablation ({cv_folder.capitalize()} 5-Fold CV)", fontsize=11, fontweight="bold", pad=12, wrap=True)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_epoch_ablation(reports_by_key: Dict[str, Dict[str, Any]], output_path: Path, cv_folder: str) -> None:
    """Plots Training Horizon (30, 50, 70, 100 epochs) vs 5-Fold Accuracy and Total Experiment Time."""
    ep_keys = [("day_pos_L3_ep30", 30), ("day_pos_L3_ep50", 50), ("day_pos_L3", 70), ("day_pos_L3_ep100", 100)]
    ep_list, accs, stds = [], [], []
    for k, ep_num in ep_keys:
        if k in reports_by_key:
            r = reports_by_key[k]
            ep_list.append(ep_num)
            accs.append(r["cross_validation_distribution"]["accuracy_mean"])
            stds.append(r["cross_validation_distribution"]["accuracy_std"])
    if not ep_list:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=300)
    ax.errorbar(ep_list, accs, yerr=stds, fmt="-o", color="#2ca02c", linewidth=2.2, markersize=7, capsize=5)
    ax.set_xlabel("Training Epochs", fontsize=11, fontweight="bold")
    ax.set_ylabel("5-Fold CV Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(ep_list)
    top_bound = max(96.0, max(a + s for a, s in zip(accs, stds)) + 3.0)
    ax.set_ylim(bottom=max(75.0, min(a - s for a, s in zip(accs, stds)) - 3.0), top=top_bound)
    ax.grid(True, linestyle="--", alpha=0.5)

    for ep_num, acc, std in zip(ep_list, accs, stds):
        ax.annotate(
            f"{acc:.2f}%",
            xy=(ep_num, acc + std),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.title(f"DayViT Training Epoch Sensitivity ({cv_folder.capitalize()} 5-Fold CV)", fontsize=11, fontweight="bold", pad=12, wrap=True)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_ablation_suite(
    cv_mode: str = "stratified",
    epochs: int = 70,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed_base: int = 42,
    reuse_baseline: bool = True,
) -> Dict[str, Any]:
    cv_folder = "group" if cv_mode in ["group", "group_kfold"] else "stratified"
    out_dir = ROOT_DIR / "outputs" / "ablation" / cv_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode_title = format_cv_mode_name(cv_mode)

    print("=" * 80)
    print(f"  DAYVIT ABLATION STUDY SUITE | Mode: {mode_title}")
    print("=" * 80)

    X_raw, y_raw, id_list = load_raw_traffic_matrices()
    groups = extract_cell_groups(id_list) if cv_folder == "group" else None
    unique_groups = len(set(groups)) if groups is not None else None

    reports: List[Dict[str, Any]] = []
    reports_by_key: Dict[str, Dict[str, Any]] = {}

    existing_baseline_path = ROOT_DIR / "outputs" / cv_folder / "dayvit" / "benchmark_results.json"
    existing_ablation_path = out_dir / "ablation_results.json"
    cached_variants: Dict[str, Dict[str, Any]] = {}
    if reuse_baseline and existing_ablation_path.exists():
        prev_data = json.loads(existing_ablation_path.read_text(encoding="utf-8"))
        cached_variants = prev_data.get("individual_variant_detailed_reports", {})

    for variant in ABLATION_VARIANTS:
        var_epochs = int(variant.get("epochs", epochs))
        if variant["key"] == "day_pos_L3" and reuse_baseline and existing_baseline_path.exists():
            print(f"\n[Reuse Baseline] Loading verified L=3 DayViT baseline from: {existing_baseline_path}")
            rep = json.loads(existing_baseline_path.read_text(encoding="utf-8"))
            rep["model_name"] = variant["name"]
            rep["summary_card"]["model_architecture"] = variant["name"]
            rep["summary_card"]["trainable_parameters"] = rep["summary_card"]["total_parameters"]
            rep["ablation_config"] = {
                "key": variant["key"],
                "category": variant["category"],
                "token_mode": variant["token_mode"],
                "use_pos_embed": variant["use_pos_embed"],
                "num_layers": variant["num_layers"],
                "epochs": var_epochs,
            }
        elif reuse_baseline and variant["key"] in cached_variants:
            print(f"\n[Reuse Cached] Loading completed ablation variant '{variant['key']}' from previous JSON.")
            rep = cached_variants[variant["key"]]
            rep.setdefault("ablation_config", {})["epochs"] = var_epochs
        else:
            rep = evaluate_variant_cv(
                variant=variant,
                X_raw=X_raw,
                y_raw=y_raw,
                groups=groups,
                unique_groups=unique_groups,
                cv_mode=cv_mode,
                epochs=var_epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed_base=seed_base,
                device=device,
            )
        reports.append(rep)
        reports_by_key[variant["key"]] = rep

    # Statistical significance (Paired t-test vs Proposed day_pos_L3)
    base_accs = [f["accuracy"] * 100 for f in reports_by_key["day_pos_L3"]["cross_validation_distribution"]["per_fold"]]
    stat_sig = {}
    for variant in ABLATION_VARIANTS:
        k = variant["key"]
        if k == "day_pos_L3":
            continue
        var_accs = [f["accuracy"] * 100 for f in reports_by_key[k]["cross_validation_distribution"]["per_fold"]]
        t_stat, p_val = stats.ttest_rel(base_accs, var_accs)
        diff_mean = float(np.mean(base_accs) - np.mean(var_accs))
        stat_sig[variant["name"]] = {
            "mean_acc_diff_pct": round(diff_mean, 2),
            "paired_t_statistic": round(float(t_stat), 4),
            "p_value": round(float(p_val), 5),
            "is_significant_p05": bool(p_val < 0.05),
        }

    master_ablation = {
        "ablation_title": f"DayViT Architectural Ablation Study ({mode_title})",
        "cv_mode": cv_folder,
        "cv_mode_description": mode_title,
        "number_of_variants": len(reports),
        "summary_comparison_table": [r["summary_card"] for r in reports],
        "statistical_significance_vs_proposed_L3": stat_sig,
        "individual_variant_detailed_reports": {r["ablation_config"]["key"]: r for r in reports},
    }

    # Save JSON, CSV, LaTeX, and Plots
    json_path = out_dir / "ablation_results.json"
    json_path.write_text(json.dumps(master_ablation, indent=2), encoding="utf-8")

    df_summary = pd.DataFrame([r["summary_card"] for r in reports])
    df_summary.to_csv(out_dir / "ablation_summary.csv", index=False)

    tex_str = generate_ablation_latex_table(reports, mode_title)
    (out_dir / "table_ablation.tex").write_text(tex_str, encoding="utf-8")

    plot_tokenization_ablation(reports_by_key, out_dir / "01_ablation_tokenization.png", cv_folder)
    plot_depth_ablation(reports_by_key, out_dir / "02_ablation_depth_curve.png", cv_folder)
    plot_epoch_ablation(reports_by_key, out_dir / "03_ablation_epoch_curve.png", cv_folder)

    print("\n" + "=" * 85)
    print(f"  ABLATION SUMMARY [{cv_folder.upper()}]")
    print("=" * 85)
    print(df_summary[["model_architecture", "5fold_cv_accuracy", "5fold_cv_macro_f1", "macro_roc_auc", "trainable_parameters", "flops_computation"]].to_string(index=False))
    print("=" * 85)
    print(f"Saved JSON to: {json_path}")
    return master_ablation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DayViT 5-Fold CV Ablation Study")
    parser.add_argument("--cv_mode", type=str, default="stratified", choices=["stratified", "group"])
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_reuse", action="store_true", help="Re-run L=3 baseline from scratch")
    args = parser.parse_args()

    run_ablation_suite(
        cv_mode=args.cv_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed_base=args.seed,
        reuse_baseline=not args.no_reuse,
    )
