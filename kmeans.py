# =========================================
# 🧑‍🤝‍🧑 Customer Segmentation using K-Means
# =========================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# =========================================
# 📂 LOAD DATA
# =========================================

data = pd.read_csv("Mall_Customers.csv")

print("📊 Dataset Preview:")
print(data.head())

# =========================================
# 🎯 SELECT FEATURES
# =========================================

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# =========================================
# 📈 ELBOW METHOD
# =========================================

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(6, 4))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method (Optimal Clusters)")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

print("\n👉 From the graph, optimal clusters ≈ 5")

# =========================================
# 🧠 APPLY K-MEANS (k = 5)
# =========================================

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)

# Add cluster labels
data['Cluster'] = clusters

# =========================================
# 📊 PRINT CLUSTER INFO
# =========================================

print("\n📌 Cluster Centers:")
print(kmeans.cluster_centers_)

print("\n📌 Cluster Distribution:")
print(data['Cluster'].value_counts())

# =========================================
# 📉 VISUALIZE CLUSTERS
# =========================================

plt.figure(figsize=(7, 5))

plt.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=clusters,
)

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color='red',
    marker='X',
    s=200
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation (K-Means)")
plt.grid(True)

plt.show()

# =========================================
# 🧾 SAVE OUTPUT (IMPORTANT FOR PROJECT)
# =========================================

data.to_csv("clustered_customers.csv", index=False)

print("\n✅ Clustered data saved as 'clustered_customers.csv'")