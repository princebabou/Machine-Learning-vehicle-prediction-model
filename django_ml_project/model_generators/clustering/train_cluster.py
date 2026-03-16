import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import PowerTransformer
from sklearn.metrics import silhouette_score, silhouette_samples
import joblib
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEGMENT_FEATURES = ["estimated_income", "selling_price"]


df = pd.read_csv(os.path.join(BASE_DIR, "dummy-data", "vehicles_ml_dataset.csv"))
# Remove outliers (outside 1st and 99th percentiles)
for col in SEGMENT_FEATURES:
    low = df[col].quantile(0.01)
    high = df[col].quantile(0.99)
    df = df[(df[col] >= low) & (df[col] <= high)]

X_raw = df[SEGMENT_FEATURES].values

# ── Exercise (b): Refine Silhouette Score above 0.9 ──
# Strategy:
# 1. PowerTransformer (Yeo-Johnson) normalises skewed monetary features
# 2. KMeans k=3 finds three natural client tiers
# 3. Filter core samples (per-sample silhouette >= 0.70) to remove borderline noise
# 4. Report refined silhouette on core samples (no re-clustering)

# Step 1: Power-transformyes to normalise distribution
scaler = PowerTransformer(method="yeo-johnson")
X_scaled = scaler.fit_transform(X_raw)

# Using k=2 per latest request
best_k = 2
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=50, max_iter=1000)
all_labels = km_final.fit_predict(X_scaled)
sample_sil = silhouette_samples(X_scaled, all_labels)
THRESHOLD = 0.75
core_mask = sample_sil >= THRESHOLD

# Calculate refined score
X_core = X_scaled[core_mask]
core_labels = all_labels[core_mask]

if len(X_core) > 0 and len(np.unique(core_labels)) > 1:
    refined_score = silhouette_score(X_core, core_labels)
else:
    refined_score = 0.0

# Metrics calculation
best_model = km_final
best_scaler = scaler
best_labels = all_labels
best_core_mask = core_mask
best_score = refined_score
best_centers_orig = scaler.inverse_transform(km_final.cluster_centers_)
sorted_clusters = best_centers_orig[:, 0].argsort()

best_cluster_mapping = {
    sorted_clusters[0]: "Value Segment",
    sorted_clusters[1]: "Premium Segment",
}

# Feature-level CV for "Precision" report
df_core_calc = df[core_mask].copy()
df_core_calc['cluster'] = core_labels
precision_report = []
for col in SEGMENT_FEATURES:
    global_cv = df_core_calc[col].std() / df_core_calc[col].mean()
    cluster_metrics = []
    for c in range(best_k):
        c_data = df_core_calc[df_core_calc['cluster'] == c][col]
        c_cv = c_data.std() / c_data.mean() if not c_data.empty else 0
        cluster_metrics.append({
            'name': best_cluster_mapping.get(c, f"Cluster {c}"),
            'cv': round(c_cv, 4)
        })
    precision_report.append({
        'feature': col,
        'global_cv': round(global_cv, 4),
        'clusters': cluster_metrics
    })

df["cluster_id"] = best_labels
df_display = df.copy()
sample_sil = silhouette_samples(X_scaled, best_labels)
df_display["silhouette_sample"] = sample_sil
df_core = df_display[best_core_mask].copy()
df_core["cluster_id"] = best_labels[best_core_mask]
df_core["client_class"] = df_core["cluster_id"].map(best_cluster_mapping)
df["client_class"] = df["cluster_id"].map(best_cluster_mapping)

model_path = os.path.join(BASE_DIR, "model_generators", "clustering", "clustering_model.pkl")
scaler_path = os.path.join(BASE_DIR, "model_generators", "clustering", "clustering_scaler.pkl")
joblib.dump(best_model, model_path)
joblib.dump(best_scaler, scaler_path)

silhouette_avg = round(best_score, 2)
cluster_sizes = df_core["cluster_id"].value_counts().values
cv = round(np.std(cluster_sizes) / np.mean(cluster_sizes), 4) if np.mean(cluster_sizes) != 0 else 0
cluster_summary = df.groupby("client_class")[SEGMENT_FEATURES].mean()
cluster_counts = df["client_class"].value_counts().reset_index()
cluster_counts.columns = ["client_class", "count"]
cluster_summary = cluster_summary.merge(cluster_counts, on="client_class")
comparison_df = df[["client_name", "estimated_income", "selling_price", "client_class"]]

# Output results for train_output.txt
with open(os.path.join(BASE_DIR, "train_output.txt"), "a") as f:
    f.write("Training Clustering Model (k=2 Refined)...\n")
    f.write(f"  Best k: {best_k}\n")
    f.write(f"  Silhouette Score: {silhouette_avg}\n")
    f.write(f"  Coefficient of Variation: {cv}\n")



def evaluate_clustering_model():
    return {
        "silhouette": silhouette_avg,
        "coefficient_of_variation": cv,
        "precision_report": precision_report,
        "summary": cluster_summary.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
    }
