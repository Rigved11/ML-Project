import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("🧠 Customer Segmentation ML Dashboard")

st.write("Interactive Machine Learning Dashboard for Customer Segmentation")

# Load Dataset
df = pd.read_csv("retail_customer_segmentation.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

features = ['annual_income','purchase_frequency','months_active']

X = df[features]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
st.subheader("Elbow Method")

inertia = []

K_range = range(1,10)

for k in K_range:

    model = KMeans(n_clusters=k, random_state=42, n_init=10)

    model.fit(X_scaled)

    inertia.append(model.inertia_)

fig, ax = plt.subplots()

ax.plot(K_range, inertia, marker='o')

ax.set_title("Elbow Method")

ax.set_xlabel("Number of Clusters")

ax.set_ylabel("Inertia")

st.pyplot(fig)

# Cluster Selection
k = st.slider("Select Number of Clusters",2,8,3)

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)

df['Cluster'] = kmeans.fit_predict(X_scaled)

score = silhouette_score(X_scaled, df['Cluster'])

st.write("Silhouette Score:", score)

# Cluster Plot
st.subheader("Customer Segments")

fig2, ax2 = plt.subplots()

sns.scatterplot(
    x=df['annual_income'],
    y=df['purchase_frequency'],
    hue=df['Cluster'],
    palette='viridis',
    ax=ax2
)

st.pyplot(fig2)

# PCA Visualization
st.subheader("PCA Visualization")

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

df['PCA1'] = X_pca[:,0]
df['PCA2'] = X_pca[:,1]

fig3, ax3 = plt.subplots()

sns.scatterplot(
    x=df['PCA1'],
    y=df['PCA2'],
    hue=df['Cluster'],
    palette='viridis',
    ax=ax3
)

st.pyplot(fig3)

# Cluster Summary
st.subheader("Cluster Summary")

cluster_summary = df.groupby('Cluster')[features].mean()

st.dataframe(cluster_summary)

# Predict New Customer
st.subheader("Predict Customer Segment")

income = st.number_input("Annual Income",0,100000)
frequency = st.number_input("Purchase Frequency",0,100)
months = st.number_input("Months Active",0,120)

if st.button("Predict Cluster"):

    new_data = scaler.transform([[income,frequency,months]])

    prediction = kmeans.predict(new_data)

    st.success(f"Customer belongs to Cluster {prediction[0]}")

# Save Model
joblib.dump(kmeans,"segmentation_model.pkl")