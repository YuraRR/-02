import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from db import get_engine
from utils import sum_format
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def classify_customers():
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM f_sales", engine)

    features = df.groupby("customer_id").agg(
        total_spent=("line_amount", "sum"),
        total_orders=("order_id", "nunique"),
        avg_order=("line_amount", "mean")
    ).reset_index()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features[["total_spent", "total_orders", "avg_order"]])

    kmeans = KMeans(n_clusters=3, random_state=42)
    features["cluster"] = kmeans.fit_predict(X_scaled)

    cluster_map = (
        features.groupby("cluster")["total_spent"]
        .mean()
        .sort_values()
        .reset_index()
    )

    labels = ["Низький", "Середній", "Високий"]
    cluster_map["label"] = labels

    label_dict = dict(zip(cluster_map["cluster"], cluster_map["label"]))
    features["segment"] = features["cluster"].map(label_dict)

    features["total_spent_fmt"] = features["total_spent"].apply(lambda x: sum_format(x, None))
    features["avg_order_fmt"] = features["avg_order"].apply(lambda x: sum_format(x, None))

    return features, kmeans, scaler



def plot_customer_segments(features):
    segment_order = ["Низький", "Середній", "Високий"]

    plt.figure(figsize=(10, 6))

    for segment in segment_order:
        subset = features[features["segment"] == segment]
        plt.scatter(
            subset["total_spent"],
            subset["avg_order"],
            label=segment,
            s=80
        )

    plt.xlabel("Загальні витрати клієнта", fontsize=12)
    plt.ylabel("Середній чек", fontsize=12)

    plt.title("Сегментація покупців (KMeans)", fontsize=14)

    ax = plt.gca()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))

    plt.legend(title="Сегмент", fontsize=10)

    plt.tight_layout()
    return plt

def plot_spending_distribution(features):
    plt.figure(figsize=(10, 5))

    plt.hist(
        features["total_spent"],
        bins=30,
        color="#4a90e2",
        edgecolor="black",
        alpha=0.8
    )

    plt.title("Розподіл клієнтів за сумарними витратами", fontsize=14)
    plt.xlabel("Сумарні витрати клієнта", fontsize=12)
    plt.ylabel("Кількість клієнтів", fontsize=12)

    ax = plt.gca()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(sum_format))

    plt.tight_layout()
    return plt