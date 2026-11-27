"""
Cross-Paradigm Baselines Benchmark (Classical ML + Parameter-Matched 2D-CNN vs DayViT).
Evaluates on the EXACT SAME 5-Fold Cross-Validation splits (Stratified & Group 19 eNodeB):
  1. DayViT (Ours: 58.8K params, Native 7x24 Day-as-Token Transformer)
  2. Compact 2D-CNN (58.3K params, Native 7x24 2D Convolutional Network)
  3. Random Forest (Task 5 Champion: 300 trees, max_depth=8, on 9 Haar 2D-DWT + Stat features)
  4. SVM (Task 5 Runner-Up: RBF kernel, C=10.0, on 9 Haar 2D-DWT + Stat features)

Outputs structured JSON, CSV, LaTeX table, confusion matrices, and comparison chart under:
  outputs/baselines/<cv_mode>/
"""
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import pywt
import matplotlib.pyplot as plt
from scipy import stats
import torch
from torch.utils.data import DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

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
    plot_confusion_matrix,
    profile_model_efficiency,
    get_cv_splitter,
    format_cv_mode_name,
)


FEATURE_NAMES_9 = ["E_LL", "E_LH", "E_HL", "E_HH", "Mean", "Median", "Std", "Max", "Min"]


def extract_9_dwt_stat_features(X_raw: np.ndarray) -> np.ndarray:
    """
    Extracts the 9 winning handcrafted features from Task 5 strictly per-sample (zero leakage):
      - 4 Level-1 2D-DWT Haar subband energies (E_LL, E_LH, E_HL, E_HH)
      - 5 time-domain physical descriptors (Mean, Median, Std, Max, Min)
    Args:
        X_raw: np.ndarray of shape (N, 7, 24)
    Returns:
        X_feat: np.ndarray of shape (N, 9)
    """
    feats = np.zeros((X_raw.shape[0], 9), dtype=np.float64)
    for idx, img_7x24 in enumerate(X_raw):
        padded_8x24 = np.pad(img_7x24, ((0, 1), (0, 0)), mode="edge")
        LL, (LH, HL, HH) = pywt.dwt2(padded_8x24, "haar")
        e_ll = float(np.mean(LL ** 2))
        e_lh = float(np.mean(LH ** 2))
        e_hl = float(np.mean(HL ** 2))
        e_hh = float(np.mean(HH ** 2))

        arr = img_7x24.ravel()
        feats[idx] = [
            e_ll,
            e_lh,
            e_hl,
            e_hh,
            float(np.mean(arr)),
            float(np.median(arr)),
            float(np.std(arr)),
            float(np.max(arr)),
            float(np.min(arr)),
        ]
    return feats


def evaluate_classical_ml_cv(
    model_name: str,
    model_key: str,
    X_feat: np.ndarray,
    y_raw: np.ndarray,
    groups: Any,
    unique_groups: Any,
    cv_mode: str,
    seed_base: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluates a classical ML classifier (RF or SVM) using zero-leakage per-fold scaling."""
    splitter = get_cv_splitter(cv_mode=cv_mode, n_splits=5, seed=seed_base)
    split_iter = (
        splitter.split(X_feat, y_raw, groups=groups)
        if groups is not None
        else splitter.split(X_feat, y_raw)
    )

    fold_metrics = []
    oof_predictions = np.zeros(len(y_raw), dtype=np.int64)
    oof_probabilities = np.zeros((len(y_raw), 4), dtype=np.float32)

    t_start = time.time()
    last_clf = None
    last_scaler = None

    print("\n" + "-" * 75)
    print(f"  Running Classical ML Baseline: {model_name}")
    print("-" * 75)

    for fold, (train_idx, val_idx) in enumerate(split_iter, 1):
        t_f0 = time.time()
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_feat[train_idx])
        X_va = scaler.transform(X_feat[val_idx])
        y_tr, y_va = y_raw[train_idx], y_raw[val_idx]

        if model_key == "rf":
            clf = RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                random_state=seed_base + fold,
                n_jobs=-1,
            )
        elif model_key == "svm":
            clf = SVC(
                kernel="rbf",
                C=10.0,
                probability=True,
                random_state=seed_base + fold,
            )
        else:
            raise ValueError(f"Unknown classical model_key: {model_key}")

        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_va)
        probs = clf.predict_proba(X_va).astype(np.float32)
        elapsed_f = time.time() - t_f0

        oof_predictions[val_idx] = preds
        oof_probabilities[val_idx] = probs

        acc = float(accuracy_score(y_va, preds))
        f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))
        prec = float(precision_score(y_va, preds, average="macro", zero_division=0))
        rec = float(recall_score(y_va, preds, average="macro", zero_division=0))

        fold_metrics.append({
            "fold": fold,
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "elapsed_sec": round(elapsed_f, 3),
        })
        print(
            f"  [Fold {fold}/5] Acc = {acc*100:.2f}% | Macro F1 = {f1*100:.2f}% "
            f"| Prec = {prec*100:.2f}% | Rec = {rec*100:.2f}% ({elapsed_f:.2f}s)"
        )
        last_clf = clf
        last_scaler = scaler

    total_time = time.time() - t_start

    # Profile single-sample CPU latency (including feature scaling + inference)
    sample_x = X_feat[:1]
    latencies = []
    for _ in range(10):
        _ = last_clf.predict_proba(last_scaler.transform(sample_x))
    for _ in range(100):
        t0 = time.perf_counter()
        _ = last_clf.predict_proba(last_scaler.transform(sample_x))
        latencies.append((time.perf_counter() - t0) * 1000.0)
    avg_lat_ms = round(float(np.mean(latencies)), 3)
    fps = round(1000.0 / avg_lat_ms, 1) if avg_lat_ms > 0 else 0.0

    if model_key == "rf":
        total_nodes = int(sum(tree.tree_.node_count for tree in last_clf.estimators_))
        param_desc = total_nodes
    else:
        n_sv = int(last_clf.support_vectors_.size)
        param_desc = n_sv

    efficiency_profile = {
        "total_parameters": param_desc,
        "trainable_parameters": param_desc,
        "total_flops": 0,
        "flops_formatted": "Handcrafted (9 Feats)",
        "inference_latency_ms": avg_lat_ms,
        "throughput_fps": fps,
        "peak_vram_mb": 0.0,
        "device_used": "cpu",
        "input_tensor_shape": [1, 9],
    }

    cv_dist = compute_cross_validation_distribution(fold_metrics)
    overall_metrics = compute_comprehensive_metrics(y_raw, oof_predictions, oof_probabilities)

    report = build_single_json_report(
        model_name=model_name,
        cv_dist=cv_dist,
        overall_metrics=overall_metrics,
        efficiency_profile=efficiency_profile,
        total_time_sec=total_time,
        cv_mode=cv_mode,
        group_count=unique_groups,
    )
    report["oof_predictions"] = oof_predictions.tolist()

    cv_folder = "group" if cv_mode in ["group", "group_kfold"] else "stratified"
    plot_confusion_matrix(
        overall_metrics["confusion_matrix"],
        out_dir / f"confusion_matrix_oof_{model_key}.png",
        title=f"{model_name} OOF Confusion Matrix ({cv_folder.capitalize()} 5-Fold CV)",
    )
    return report


def evaluate_cnn_cv(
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
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluates Parameter-Matched Compact 2D-CNN (58.3K params) on native 7x24 matrices."""
    model_name = "Compact 2D-CNN (Native 7x24)"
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
    print(f"  Running Parameter-Matched DL Baseline: {model_name}")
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

        model = build_model("cnn_2d", num_classes=4, dropout=0.05)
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

    cv_dist = compute_cross_validation_distribution(fold_metrics)
    overall_metrics = compute_comprehensive_metrics(y_raw, oof_predictions, oof_probabilities)

    report = build_single_json_report(
        model_name=model_name,
        cv_dist=cv_dist,
        overall_metrics=overall_metrics,
        efficiency_profile=efficiency_profile,
        total_time_sec=total_time,
        cv_mode=cv_mode,
        group_count=unique_groups,
    )
    report["oof_predictions"] = oof_predictions.tolist()

    cv_folder = "group" if cv_mode in ["group", "group_kfold"] else "stratified"
    plot_confusion_matrix(
        overall_metrics["confusion_matrix"],
        out_dir / "confusion_matrix_oof_cnn_2d.png",
        title=f"{model_name} OOF Confusion Matrix ({cv_folder.capitalize()} 5-Fold CV)",
    )
    return report


def plot_baselines_comparison(reports: List[Dict[str, Any]], output_path: Path, cv_folder: str) -> None:
    """Plots 5-Fold CV Accuracy + Macro F1 across DayViT, 2D-CNN, RF, and SVM."""
    names = [r["model_name"].replace(" (Native 7x24)", "\n(Native 7x24)").replace(" (Haar DWT + Stats)", "\n(Haar DWT + Stats)") for r in reports]
    accs = [r["cross_validation_distribution"]["accuracy_mean"] for r in reports]
    stds = [r["cross_validation_distribution"]["accuracy_std"] for r in reports]
    f1s = [r["cross_validation_distribution"]["macro_f1_mean"] for r in reports]

    x = np.arange(len(reports))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    b1 = ax.bar(x - width / 2, accs, width, yerr=stds, capsize=5, color="#1f77b4", alpha=0.88, label="5-Fold Accuracy (%)")
    b2 = ax.bar(x + width / 2, f1s, width, color="#2ca02c", alpha=0.82, label="5-Fold Macro F1 (%)")

    top_bound = max(100.0, max(a + s for a, s in zip(accs, stds)) + 5.0)
    ax.set_ylim(bottom=max(65.0, min(accs) - 10.0), top=top_bound)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Cross-Paradigm Benchmark: DayViT vs 2D-CNN & Classical ML ({cv_folder.capitalize()} 5-Fold CV)",
        fontsize=11,
        fontweight="bold",
        pad=12,
        wrap=True,
    )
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


def run_baselines_suite(
    cv_mode: str = "stratified",
    epochs: int = 70,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed_base: int = 42,
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    cv_folder = "group" if cv_mode in ["group", "group_kfold"] else "stratified"
    out_dir = ROOT_DIR / "outputs" / "baselines" / cv_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = {"cnn_2d", "rf", "svm"} if (not models or "all" in models) else set(models)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode_title = format_cv_mode_name(cv_mode)

    print("=" * 80)
    print(f"  CROSS-PARADIGM BASELINES SUITE | Mode: {mode_title} | Models: {sorted(selected)}")
    print("=" * 80)

    X_raw, y_raw, id_list = load_raw_traffic_matrices()
    groups = extract_cell_groups(id_list) if cv_folder == "group" else None
    unique_groups = len(set(groups)) if groups is not None else None

    json_path = out_dir / "baselines_results.json"
    existing_by_name: Dict[str, Dict[str, Any]] = {}
    if json_path.exists():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        existing_by_name = prev.get("individual_model_detailed_reports", {})

    # 1. Load verified DayViT (Ours) report for direct comparison
    new_reports: Dict[str, Dict[str, Any]] = {}
    dayvit_path = ROOT_DIR / "outputs" / cv_folder / "dayvit" / "benchmark_results.json"
    if dayvit_path.exists():
        rep_dayvit = json.loads(dayvit_path.read_text(encoding="utf-8"))
        new_reports[rep_dayvit["model_name"]] = rep_dayvit

    # 2. Evaluate Parameter-Matched Compact 2D-CNN (if selected)
    if "cnn_2d" in selected:
        rep_cnn = evaluate_cnn_cv(
            X_raw=X_raw,
            y_raw=y_raw,
            groups=groups,
            unique_groups=unique_groups,
            cv_mode=cv_mode,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed_base=seed_base,
            device=device,
            out_dir=out_dir,
        )
        new_reports[rep_cnn["model_name"]] = rep_cnn

    # 3. Extract 9 Handcrafted Features (2D-DWT Haar + Stats) and evaluate RF & SVM (if selected)
    if "rf" in selected or "svm" in selected:
        X_feat = extract_9_dwt_stat_features(X_raw)
        if "rf" in selected:
            rep_rf = evaluate_classical_ml_cv(
                model_name="Random Forest (Haar DWT + Stats)",
                model_key="rf",
                X_feat=X_feat,
                y_raw=y_raw,
                groups=groups,
                unique_groups=unique_groups,
                cv_mode=cv_mode,
                seed_base=seed_base,
                out_dir=out_dir,
            )
            new_reports[rep_rf["model_name"]] = rep_rf

        if "svm" in selected:
            rep_svm = evaluate_classical_ml_cv(
                model_name="SVM RBF (Haar DWT + Stats)",
                model_key="svm",
                X_feat=X_feat,
                y_raw=y_raw,
                groups=groups,
                unique_groups=unique_groups,
                cv_mode=cv_mode,
                seed_base=seed_base,
                out_dir=out_dir,
            )
            new_reports[rep_svm["model_name"]] = rep_svm

    # Merge existing reports (for models not re-run) in deterministic canonical order
    merged_map = {**existing_by_name, **new_reports}
    canonical_order = [
        "DayViT (Ours)",
        "Compact 2D-CNN (Native 7x24)",
        "Random Forest (Haar DWT + Stats)",
        "SVM RBF (Haar DWT + Stats)",
    ]
    reports: List[Dict[str, Any]] = [
        merged_map[name] for name in canonical_order if name in merged_map
    ]
    for name, rep in merged_map.items():
        if name not in canonical_order:
            reports.append(rep)

    # Paired t-tests against DayViT
    stat_sig = {}
    if dayvit_path.exists() and reports:
        dv_accs = [f["accuracy"] * 100 for f in reports[0]["cross_validation_distribution"]["per_fold"]]
        for r in reports[1:]:
            b_accs = [f["accuracy"] * 100 for f in r["cross_validation_distribution"]["per_fold"]]
            t_stat, p_val = stats.ttest_rel(dv_accs, b_accs)
            stat_sig[r["model_name"]] = {
                "mean_acc_diff_pct": round(float(np.mean(dv_accs) - np.mean(b_accs)), 2),
                "paired_t_statistic": round(float(t_stat), 4),
                "p_value": round(float(p_val), 5),
                "is_significant_p05": bool(p_val < 0.05),
            }

    master_baselines = {
        "benchmark_title": f"Cross-Paradigm Baselines Comparison ({mode_title})",
        "cv_mode": cv_folder,
        "cv_mode_description": mode_title,
        "summary_comparison_table": [r["summary_card"] for r in reports],
        "statistical_significance_vs_dayvit": stat_sig,
        "individual_model_detailed_reports": {r["model_name"]: r for r in reports},
    }

    json_path.write_text(json.dumps(master_baselines, indent=2), encoding="utf-8")

    df_summary = pd.DataFrame([r["summary_card"] for r in reports])
    df_summary.to_csv(out_dir / "baselines_summary.csv", index=False)

    plot_baselines_comparison(reports, out_dir / "01_baselines_comparison.png", cv_folder)

    print("\n" + "=" * 85)
    print(f"  CROSS-PARADIGM BASELINES SUMMARY [{cv_folder.upper()}]")
    print("=" * 85)
    print(df_summary[["model_architecture", "5fold_cv_accuracy", "5fold_cv_macro_f1", "macro_roc_auc", "cohen_kappa", "total_parameters", "flops_computation"]].to_string(index=False))
    print("=" * 85)
    print(f"Saved JSON to: {json_path}")
    return master_baselines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Classical ML + 2D-CNN Baselines on identical CV splits")
    parser.add_argument("--cv_mode", type=str, default="stratified", choices=["stratified", "group"])
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "cnn_2d", "rf", "svm"],
        help="Subset model baseline yang akan dijalankan (contoh: --models rf svm)",
    )
    args = parser.parse_args()

    run_baselines_suite(
        cv_mode=args.cv_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed_base=args.seed,
        models=args.models,
    )
