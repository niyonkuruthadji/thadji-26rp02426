import os

from flask import Flask, jsonify, render_template, request
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.decomposition import PCA

app = Flask(__name__)


@app.after_request
def add_api_cors_headers(response):
    if request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    return response


CUSTOMER_FEATURES = [
    "Age", "MonthlyIncome_RWF", "VisitsPerMonth", "AvgBasket_RWF",
    "MoMoPayment_Percent", "Distance_km", "Membership_Months",
]
FARM_FEATURES = [
    "FarmSize_ha", "Altitude_m", "Rainfall_mm",
    "Fertilizer_kg_per_ha", "Yield_t_per_ha",
    "MarketDistance_km", "Irrigated_Percent",
]


def finite_number(value):
    return float(value) if np.isfinite(value) else None


def customer_segment(profile):
    if profile["MonthlyIncome_RWF"] == profile["MonthlyIncome_RWF"].max():
        return "Affluent Big-Basket Shoppers"
    if profile["Age"] == profile["Age"].min():
        return "Young Digital Budget Shoppers"
    if profile["VisitsPerMonth"] == profile["VisitsPerMonth"].max():
        return "Loyal Frequent Neighbours"
    return "Middle-Income Regular Families"


def farm_segment(profile):
    if profile["Yield_t_per_ha"] == profile["Yield_t_per_ha"].max():
        return "Peri-urban Commercial Farms"
    if profile["Rainfall_mm"] == profile["Rainfall_mm"].min():
        return "Dry Eastern Lowland Farms"
    if profile["MarketDistance_km"] == profile["MarketDistance_km"].max():
        return "Remote Hillside Subsistence Farms"
    return "Highland Intensive Farms"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run/<dataset>")
def run(dataset):
    k = int(request.args.get("k", 4))
    k = max(2, min(k, 8))

    if dataset == "customers":
        df = pd.read_csv("isoko_customers.csv")
        original_rows = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        for column in ["Age", "MonthlyIncome_RWF", "Distance_km"]:
            df[column] = df[column].fillna(df[column].median())

        transformed = df[CUSTOMER_FEATURES].copy()
        transformed["MonthlyIncome_RWF"] = np.log1p(transformed["MonthlyIncome_RWF"])
        transformed["AvgBasket_RWF"] = np.log1p(transformed["AvgBasket_RWF"])
        X = StandardScaler().fit_transform(transformed)
        profile_source = df[CUSTOMER_FEATURES].copy()
        segment_function = customer_segment
        actions = {
            "Affluent Big-Basket Shoppers": "Home delivery or click-and-collect, VIP loyalty, and premium bundles.",
            "Middle-Income Regular Families": "Family bulk bundles and weekend basket-builder offers.",
            "Loyal Frequent Neighbours": "Daily-essential discounts, visit stamps, and cash-friendly promotions.",
            "Young Digital Budget Shoppers": "MoMo cash-back, mobile coupons, small packs, and referral rewards.",
        }
        id_column = "CustomerID"
        title = "Isoko Customer Segmentation"
    elif dataset == "farms":
        df = pd.read_csv("rwanda_farms.csv")
        original_rows = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        for column in ["Rainfall_mm", "Fertilizer_kg_per_ha", "Yield_t_per_ha"]:
            df[column] = df[column].fillna(df[column].median())
        X = StandardScaler().fit_transform(df[FARM_FEATURES])
        profile_source = df[FARM_FEATURES].copy()
        segment_function = farm_segment
        actions = {
            "Highland Intensive Farms": "Terracing, erosion control, and climate-smart potato/bean seeds.",
            "Dry Eastern Lowland Farms": "Prioritize irrigation, water harvesting, and drought-tolerant varieties.",
            "Peri-urban Commercial Farms": "Provide cooperative, processor, export, and commercial credit links.",
            "Remote Hillside Subsistence Farms": "Improve fertiliser and seed access through village collection points.",
        }
        id_column = "FarmID"
        title = "Rwanda Farm Segmentation"
    else:
        return jsonify({"error": "Unknown dataset"}), 404

    model = KMeans(n_clusters=k, n_init=50, random_state=42)
    labels = model.fit_predict(X)
    hierarchical = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)

    profile_source = profile_source.assign(KMeans_Cluster=labels)
    profile = profile_source.groupby("KMeans_Cluster").mean(numeric_only=True)
    profile.insert(0, "Size", profile_source.groupby("KMeans_Cluster").size())
    name_map = {}
    for cluster, row in profile.iterrows():
        name_map[int(cluster)] = segment_function(row)
    df["Segment"] = [name_map[int(label)] for label in labels]
    df["Cluster"] = labels

    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(X)
    points_data = [
        {
            "id": str(df.iloc[i][id_column]),
            "x": finite_number(points[i, 0]),
            "y": finite_number(points[i, 1]),
            "cluster": int(labels[i]),
            "segment": name_map[int(labels[i])],
        }
        for i in range(len(df))
    ]

    profile_rows = []
    for cluster in sorted(profile.index):
        row = profile.loc[cluster]
        name = name_map[int(cluster)]
        profile_rows.append({
            "cluster": int(cluster),
            "segment": name,
            "size": int(row["Size"]),
            "share": round(float(row["Size"]) / len(df) * 100, 1),
            "action": actions[name],
            "values": {
                feature: finite_number(row[feature])
                for feature in (CUSTOMER_FEATURES if dataset == "customers" else FARM_FEATURES)
            },
        })

    scores = []
    for candidate in range(2, 9):
        candidate_model = KMeans(n_clusters=candidate, n_init=20, random_state=42).fit(X)
        scores.append({
            "k": candidate,
            "inertia": finite_number(candidate_model.inertia_),
            "silhouette": finite_number(silhouette_score(X, candidate_model.labels_)),
            "davies_bouldin": finite_number(davies_bouldin_score(X, candidate_model.labels_)),
        })

    if dataset == "customers":
        features = CUSTOMER_FEATURES
    else:
        features = FARM_FEATURES

    return jsonify({
        "title": title,
        "dataset": dataset,
        "rows": len(df),
        "original_rows": original_rows,
        "duplicates_removed": original_rows - len(df),
        "k": k,
        "features": features,
        "silhouette": finite_number(silhouette_score(X, labels)),
        "davies_bouldin": finite_number(davies_bouldin_score(X, labels)),
        "ari": finite_number(adjusted_rand_score(labels, hierarchical)),
        "explained_variance": [finite_number(v) for v in pca.explained_variance_ratio_],
        "scores": scores,
        "profiles": profile_rows,
        "points": points_data,
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )
