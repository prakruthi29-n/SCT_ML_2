# 🧑‍🤝‍🧑 Customer Segmentation using K-Means

This project implements **K-Means Clustering** to group customers based on their **Annual Income** and **Spending Score**.  
It helps businesses understand customer behavior and make data-driven marketing decisions.

---

## 🌐 Live Demo

👉 https://sctml2-a6zciya23rcfdpxpkxxkby.streamlit.app/

---

## 🚀 Features

- 📊 Elbow Method to find optimal number of clusters  
- 🤖 K-Means clustering model  
- 🎛️ Interactive UI (Streamlit)  
- 📈 Cluster visualization with centroids  
- 📊 Metrics dashboard (clusters, customers, WCSS)  
- 📥 Download clustered dataset  

---

## 📸 Project Screenshots

### 🖥️ Application Interface
![App UI](images/image1.png)

### 📈 Elbow Method (Optimal K)
![Elbow](images/image2.png)

### 📊 Customer Segmentation Output
![Clusters](images/image3.png)

---

## 🛠️ Technologies Used

- Python  
- Pandas  
- Scikit-learn  
- Matplotlib  
- Streamlit  

---

## 📊 Model Details

- **Algorithm:** K-Means Clustering  
- **Features Used:**
  - Annual Income (k$)
  - Spending Score (1-100)  
- **Optimal Clusters:** 5 (determined using Elbow Method)  

---

## 💡 Business Insights

- High Income + High Spending → Premium Customers  
- High Income + Low Spending → Potential Targets  
- Low Income + High Spending → Impulsive Buyers  
- Low Income + Low Spending → Budget Customers  

This segmentation helps businesses design targeted marketing strategies.

---

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
