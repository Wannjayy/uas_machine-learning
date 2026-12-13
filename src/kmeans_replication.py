import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans


def run_kmeans_replication(file_path: str, nrows: int = 500000):
    """
    Replikasi K-Means Clustering Customer Segmentation
    Paper: Tabianan et al. (2022), Sustainability (MDPI)
    """
    # 1. Load & Clean Data
    df = pd.read_csv(file_path, nrows=nrows)
    df_clean = df.dropna().copy()
    if len(df_clean) > 340367:
        df_clean = df_clean.sample(n=340367, random_state=42)

    # 2. Feature Extraction & Encoding
    df_clean["main_category"] = df_clean["category_code"].apply(
        lambda x: str(x).split(".")[0]
    )
    df_clean["product_detail"] = df_clean["category_code"].apply(
        lambda x: str(x).split(".")[1] if len(str(x).split(".")) > 1 else "unknown"
    )

    df_clean["event_type_num"] = df_clean["event_type"].map(
        {"view": 1, "cart": 2, "purchase": 3}
    )
    df_clean["brand_num"] = LabelEncoder().fit_transform(df_clean["brand"].astype(str))
    df_clean["category_num"] = LabelEncoder().fit_transform(df_clean["main_category"])
    df_clean["detail_num"] = LabelEncoder().fit_transform(df_clean["product_detail"])

    print(f"Data berhasil dimuat! Ukuran data bersih: {df_clean.shape}")

    # 3. Visualisasi Histogram (Fig. 5, 6, 7, 8)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(
        df_clean["brand_num"], bins=30, color="aliceblue", edgecolor="black"
    )
    axes[0, 0].set_title("Histogram of Product Brand (Fig. 5)")

    axes[0, 1].hist(
        df_clean["event_type_num"], bins=5, color="lightpink", edgecolor="black"
    )
    axes[0, 1].set_title("Histogram of Event Type (Fig. 6)")

    axes[1, 0].hist(
        df_clean["category_num"], bins=15, color="lightblue", edgecolor="black"
    )
    axes[1, 0].set_title("Histogram of Category Code (Fig. 7)")

    axes[1, 1].hist(
        df_clean[df_clean["event_type_num"] == 3]["category_num"],
        bins=15,
        color="cyan",
        edgecolor="black",
    )
    axes[1, 1].set_title("Category Code - Purchase (Fig. 8)")
    plt.tight_layout()
    plt.savefig("histograms_replication.png", dpi=150)
    plt.close()

    # 4. Eksperimen 1: event_type & product_id (Fig. 9 & 10)
    kmeans1 = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clean["cluster_exp1"] = kmeans1.fit_predict(
        df_clean[["event_type_num", "product_id"]]
    )
    print("\n=== EKSPERIMEN 1 (event_type & product_id) ===")
    print("Ukuran tiap klaster:", np.bincount(df_clean["cluster_exp1"]))
    print("Cluster Centers:\n", kmeans1.cluster_centers_)

    # 5. Eksperimen 2: category, detail, & price (Fig. 11)
    kmeans2 = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clean["cluster_exp2"] = kmeans2.fit_predict(
        df_clean[["category_num", "detail_num", "price"]]
    )
    print("\n=== EKSPERIMEN 2 (category, detail, & price) ===")
    print("Ukuran tiap klaster:", np.bincount(df_clean["cluster_exp2"]))
    print("Cluster Centers:\n", kmeans2.cluster_centers_)


if __name__ == "__main__":
    DATASET_PATH = "2019-Oct.csv"
    run_kmeans_replication(DATASET_PATH)
