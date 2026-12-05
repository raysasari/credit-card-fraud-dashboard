
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ==========================================
# 1. PENGATURAN HALAMAN
# ==========================================

st.set_page_config(
    page_title="Fraud Guard",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# 2. MEMBACA DATA HASIL PREDIKSI
# ==========================================

df = pd.read_csv("hasil_prediksi_testing_threshold_04.csv")

# ==========================================
# 3. MENGHITUNG HASIL EVALUASI
# ==========================================

y_asli = df["Class"]
y_prediksi = df["Prediksi"]

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

akurasi = accuracy_score(y_asli, y_prediksi)
precision = precision_score(y_asli, y_prediksi, zero_division=0)
recall = recall_score(y_asli, y_prediksi, zero_division=0)
f1 = f1_score(y_asli, y_prediksi, zero_division=0)

cm = confusion_matrix(y_asli, y_prediksi, labels=[0, 1])

# ==========================================
# 4. TEMA BLACK CARD
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0B0B0D;
    color: #F5F5F5;
}

h1, h2, h3 {
    color: #D6B56D;
}

.metric-card {
    background: linear-gradient(145deg, #242424, #111111);
    border: 1px solid #806B3E;
    border-radius: 15px;
    padding: 22px;
    text-align: center;
}

.metric-title {
    color: #B8B8B8;
    font-size: 14px;
}

.metric-value {
    color: #E5C77A;
    font-size: 30px;
    font-weight: bold;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #806B3E;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. HEADER DASHBOARD
# ==========================================

st.markdown("# 💳 FRAUD GUARD")
st.markdown("### CREDIT CARD FRAUD DETECTION")
st.caption("Logistic Regression | Threshold 0.4")

st.divider()

# ==========================================
# 6. KARTU METRIK
# ==========================================

st.markdown("## Model Performance")

col1, col2, col3, col4 = st.columns(4)

metrik = [
    ("Accuracy", akurasi),
    ("Precision", precision),
    ("Recall", recall),
    ("F1-Score", f1)
]

for kolom, (judul, nilai) in zip(
    [col1, col2, col3, col4], metrik
):
    with kolom:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">{judul}</div>
            <div class="metric-value">{nilai * 100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

st.markdown("## Confusion Matrix")

fig = go.Figure(data=go.Heatmap(
    z=cm,
    x=["Predicted Normal", "Predicted Fraud"],
    y=["Actual Normal", "Actual Fraud"],
    text=cm,
    texttemplate="%{text}",
    colorscale=[
        [0, "#171717"],
        [1, "#B99A52"]
    ],
    showscale=False
))

fig.update_layout(
    paper_bgcolor="#0B0B0D",
    plot_bgcolor="#0B0B0D",
    font=dict(color="white"),
    height=400
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 8. RINGKASAN PREDIKSI
# ==========================================

st.markdown("## Prediction Summary")

total_fraud = (df["Prediksi"] == 1).sum()
total_normal = (df["Prediksi"] == 0).sum()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Transactions", len(df))

with col2:
    st.metric("Predicted Fraud", int(total_fraud))

with col3:
    st.metric("Predicted Normal", int(total_normal))

st.divider()

# ==========================================
# 9. TABEL HASIL PREDIKSI
# ==========================================

st.markdown("## Transaction Prediction Results")

kolom_tampil = [
    kolom for kolom in [
        "Time",
        "Amount",
        "Probabilitas_Fraud",
        "Prediksi",
        "Class",
        "Status_Prediksi"
    ]
    if kolom in df.columns
]

st.dataframe(
    df[kolom_tampil],
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "FRAUD GUARD | Logistic Regression Model | "
    "Testing Dataset: 284 Transactions"
)
