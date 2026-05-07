# =====================================
# 🧑‍🤝‍🧑 Customer Segmentation (Pro UI)
# =====================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# =====================================
# 🎯 PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

# =====================================
# 🎨 HEADER
# =====================================

st.markdown("""
# 🧑‍🤝‍🧑 Customer Segmentation using K-Means
### 📊 Analyze customer groups based on income and spending behavior
---
""")

# =====================================
# 📂 LOAD DATA
# =====================================

@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

data = load_data()

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# =====================================
# 📊 DATA + ELBOW
# =====================================

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📋 Dataset Preview")
    st.dataframe(data.head(), use_container_width=True)

with col2:
    st.markdown("### 📈 Elbow Method (Optimal K)")

    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)

    fig1, ax1 = plt.subplots(figsize=(5,4))
    ax1.plot(range(1, 11), wcss, marker='o')
    ax1.set_title("Elbow Curve")
    ax1.set_xlabel("Number of Clusters")
    ax1.set_ylabel("WCSS")
    ax1.grid(True)

    st.pyplot(fig1)

# =====================================
# 🎛️ SIDEBAR CONTROL
# =====================================

st.sidebar.header("⚙️ Model Controls")

k = st.sidebar.slider("Select Number of Clusters", 2, 10, 5)

# =====================================
# 🧠 APPLY K-MEANS
# =====================================

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
data['Cluster'] = kmeans.fit_predict(X)

# =====================================
# 📊 METRICS
# =====================================

st.markdown("### 📊 Clustering Insights")

c1, c2, c3 = st.columns(3)

c1.metric("Clusters Selected", k)
c2.metric("Total Customers", len(data))
c3.metric("WCSS", f"{kmeans.inertia_:.0f}")

# =====================================
# 📉 CLUSTER GRAPH
# =====================================

st.markdown("### 📉 Customer Segments Visualization")

colA, colB, colC = st.columns([1,2,1])

with colB:
    fig2, ax2 = plt.subplots(figsize=(6,5))

    scatter = ax2.scatter(
        X.iloc[:,0],
        X.iloc[:,1],
        c=data['Cluster'],
        cmap='viridis'
    )

    # Centroids
    ax2.scatter(
        kmeans.cluster_centers_[:,0],
        kmeans.cluster_centers_[:,1],
        color='red',
        marker='X',
        s=200,
        label="Centroids"
    )

    ax2.set_xlabel("Annual Income (k$)")
    ax2.set_ylabel("Spending Score (1-100)")
    ax2.set_title("Customer Segmentation")

    ax2.legend()
    ax2.grid(True)

    st.pyplot(fig2)

# =====================================
# 📌 BUSINESS INSIGHT
# =====================================

st.markdown("### 💡 Business Insight")

st.info("""
Customers are grouped into distinct segments:

• High Income & High Spending → Premium Customers  
• Low Income & Low Spending → Budget Customers  
• High Income & Low Spending → Potential Targets  
• Low Income & High Spending → Impulsive Buyers  

This helps businesses target marketing strategies effectively.
""")

# =====================================
# 📋 CLUSTERED DATA
# =====================================

st.markdown("### 📋 Clustered Dataset")

st.dataframe(data, use_container_width=True)

# =====================================
# 📥 DOWNLOAD OPTION (PRO FEATURE)
# =====================================

csv = data.to_csv(index=False)

st.download_button(
    "⬇️ Download Clustered Data",
    csv,
    "clustered_customers.csv",
    "text/csv"
)

# =====================================
# 🧾 FOOTER
# =====================================

st.markdown("""
---
Made by **Prakruthi N** 🚀 | Machine Learning Project
""")