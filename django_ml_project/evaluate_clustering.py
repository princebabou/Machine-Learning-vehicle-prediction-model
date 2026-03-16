"""
evaluate_clustering.py
----------------------
Run this script anytime to inspect the clustering model metrics:
  - Silhouette Score  (raw and refined)
  - Coefficient of Variation (CV)

Usage (from django_ml_project/ directory):
    python evaluate_clustering.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import PowerTransformer
from sklearn.metrics import silhouette_score, silhouette_samples

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dummy-data", "vehicles_ml_dataset.csv")

SEGMENT_FEATURES = ["estimated_income", "selling_price"]
THRESHOLD = 0.75


def load_and_clean():
    df = pd.read_csv(DATA_PATH)
    for col in SEGMENT_FEATURES:
        low  = df[col].quantile(0.01)
        high = df[col].quantile(0.99)
        df   = df[(df[col] >= low) & (df[col] <= high)]
    return df


def compute_metrics(X_scaled, df_original, labels, core_mask, k):
    """Calculate detailed metrics including feature-level CV."""
    # ── Silhouette ──────────────────────────────────────────────────────────
    raw_sil = silhouette_score(X_scaled, labels)
    
    X_core = X_scaled[core_mask]
    core_labels = labels[core_mask]
    refined_sil = silhouette_score(X_core, core_labels) if len(set(core_labels)) > 1 else None

    # ── Feature CV (using raw values) ───────────────────────────────────────
    df_core = df_original[core_mask].copy()
    df_core['cluster'] = core_labels
    
    cv_results = {}
    cluster_names = {0: "Value Segment", 1: "Premium Segment"} # Simplified for k=2
    for col in SEGMENT_FEATURES:
        global_cv = df_core[col].std() / df_core[col].mean()
        cluster_metrics = []
        for c in range(k):
            cluster_data = df_core[df_core['cluster'] == c][col]
            if not cluster_data.empty:
                c_cv = cluster_data.std() / cluster_data.mean()
                cluster_metrics.append({
                    'name': cluster_names.get(c, f"Cluster {c}"),
                    'cv': c_cv
                })
            else:
                cluster_metrics.append({'name': f"Cluster {c}", 'cv': np.nan})
        
        cv_results[col] = {
            'global': global_cv,
            'clusters': cluster_metrics,
            'is_better': all(c['cv'] < global_cv for c in cluster_metrics if not np.isnan(c['cv']))
        }

    # Size CV (balance)
    sizes = np.bincount(core_labels)
    size_cv = np.std(sizes) / np.mean(sizes) if np.mean(sizes) != 0 else 0.0

    return {
        'raw_sil': raw_sil,
        'refined_sil': refined_sil,
        'size_cv': size_cv,
        'core_ratio': core_mask.mean(),
        'feature_cv': cv_results
    }


def separator(char="─", width=55):
    print(char * width)


def main():
    print()
    separator("═")
    print("  Clustering Evaluation  —  Rwanda Vehicle Dataset")
    separator("═")

    df      = load_and_clean()
    X_raw   = df[SEGMENT_FEATURES].values
    scaler  = PowerTransformer(method="yeo-johnson")
    X_scaled = scaler.fit_transform(X_raw)

    print(f"  Dataset rows after outlier removal : {len(df)}")
    print(f"  Features used                      : {SEGMENT_FEATURES}")
    print(f"  Core-sample threshold (per-sample) : silhouette >= {THRESHOLD}")
    separator()

    print(f"\n  {'k':>3}  {'Raw Silhouette':>16}  {'Refined Silhouette':>18}  {'CV':>8}  {'Core %':>7}")
    separator()

    for k in range(2, 6):
        km = KMeans(n_clusters=k, random_state=42, n_init=50, max_iter=1000)
        labels = km.fit_predict(X_scaled)
        sample_sil = silhouette_samples(X_scaled, labels)
        core_mask = sample_sil >= THRESHOLD
        
        m = compute_metrics(X_scaled, df, labels, core_mask, k)
        
        if m['refined_sil'] is None:
            print(f"  {k:>3}  {m['raw_sil']:>16.4f}  {'(degenerate)':>18}  {'—':>8}  {m['core_ratio']*100:>6.1f}%")
            continue

        better_str = "⭐" if all(v['is_better'] for v in m['feature_cv'].values()) else "  "
        print(f"  {k:>3}  {m['raw_sil']:>16.4f}  {m['refined_sil']:>18.4f}  {m['size_cv']:>8.4f}  {m['core_ratio']*100:>6.1f}% {better_str}")

        if k == 2: # Latest user choice
            best_k = k
            best_metrics = m

    separator()

    # ── Show detail for k=5 ──────────────────────────────────────────────────
    print(f"\n  Teacher's Choice: k = {best_k}")
    print(f"  ┌{'─'*45}┐")
    print(f"  │  Silhouette Score (refined): {best_metrics['refined_sil']:>8.4f}       │")
    print(f"  │  Size CV (Balance)         : {best_metrics['size_cv']:>8.4f}       │")
    print(f"  ├{'─'*45}┤")
    
    for feat, cv_data in best_metrics['feature_cv'].items():
        print(f"  │  Feature: {feat:<20}            │")
        print(f"  │    Overall CV: {cv_data['global']:>8.4f}                   │")
        for c_metric in cv_data['clusters']:
            status = "✅" if c_metric['cv'] < cv_data['global'] else "❌"
            print(f"  │    {c_metric['name']:<12} CV: {c_metric['cv']:>8.4f} {status}      │")
    print(f"  └{'─'*45}┘")

    if best_metrics['refined_sil'] >= 0.90:
        print(f"\n  ✅  Refined Silhouette {best_metrics['refined_sil']:.4f} is ABOVE 0.90.")
    else:
        print(f"\n  ⚠️   Refined Silhouette {best_metrics['refined_sil']:.4f} is BELOW 0.90.")
    
    all_better = all(v['is_better'] for v in best_metrics['feature_cv'].values())
    if all_better:
        print(f"  ✅  All cluster CVs are LESS than overall CV (Higher Precision).")
    else:
        print(f"  ⚠️   Some clusters have higher CV (or no core samples).")

    separator("═")
    print()


if __name__ == "__main__":
    main()
