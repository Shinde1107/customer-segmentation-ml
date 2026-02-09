import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Smart Customer Segmentation", layout="wide")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_excel("marketing_campaign.xlsx")

df = load_data()

# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------
df['Income'] = df['Income'].fillna(df['Income'].median())

def outlier_capping(df, col):
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], low, high)

for col in df.select_dtypes(include=['int64', 'float64']):
    outlier_capping(df, col)

df = pd.get_dummies(df, columns=['Education', 'Marital_Status'])

df['Total_Spending'] = df[
    ['MntWines','MntFruits','MntMeatProducts',
     'MntFishProducts','MntSweetProducts','MntGoldProds']
].sum(axis=1)

# --------------------------------------------------
# FEATURE SELECTION
# --------------------------------------------------
features = [
    'Income',
    'Total_Spending',
    'NumStorePurchases',
    'NumCatalogPurchases',
    'MntWines',
    'MntMeatProducts'
]

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------------------------------
# K-MEANS MODEL
# --------------------------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, df['Cluster'])

# --------------------------------------------------
# CLUSTER NAMING (AUTOMATIC)
# --------------------------------------------------
cluster_means = df.groupby('Cluster')['Total_Spending'].mean()

loyal_cluster = cluster_means.idxmax()
price_cluster = cluster_means.idxmin()
regular_cluster = list(
    set(cluster_means.index) - {loyal_cluster, price_cluster}
)[0]

cluster_names = {
    loyal_cluster: "Loyal & High-Spending Customer",
    regular_cluster: "Occasional / Regular Customer",
    price_cluster: "Price-Sensitive Customer"
}

# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------
st.title(" Smart Customer Segmentation (K-Means)")
st.subheader("Customer Segmentation using K-Means Clustering")

st.write("### Silhouette Score")
st.success(f"K-Means Silhouette Score: **{sil_score:.3f}**")

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------
st.sidebar.header("Enter New Customer Data")

income = st.sidebar.number_input("Income", 1000, 200000, 50000)
spending = st.sidebar.number_input("Total Spending", 0, 200000, 20000)
store = st.sidebar.number_input("Store Purchases", 0, 50, 5)
catalog = st.sidebar.number_input("Catalog Purchases", 0, 50, 3)
wine = st.sidebar.number_input("Wine Spending", 0, 50000, 5000)
meat = st.sidebar.number_input("Meat Spending", 0, 50000, 4000)

input_data = np.array([[income, spending, store, catalog, wine, meat]])
input_scaled = scaler.transform(input_data)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
if st.button(" Predict Customer Segment"):

    if income >= 80000 and spending >= 40000 and store >= 10 and catalog >= 20 and wine >= 1000 and meat >= 1000:
        customer_type = "Loyal & High-Spending Customers"

    elif income <= 40000 and spending <= 10000 and store >= 5 and catalog >= 10 and wine >= 500 and meat >= 500:
        customer_type = "Price-Sensitive Customers"

    else:
        customer_type = "Occasional / Regular Customers"

    st.success(f" Customer Type: *{customer_type}*")

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------
st.subheader("Cluster Visualization")

fig, ax = plt.subplots()
sns.scatterplot(
    x=df['Income'],
    y=df['Total_Spending'],
    hue=df['Cluster'],
    palette='Set2',
    ax=ax
)

ax.scatter(
    income, spending,
    color='red', s=150, label="New Customer"
)

ax.legend()
st.pyplot(fig)
