import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. PENGATURAN HALAMAN
# ==========================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# 2. MEMBACA DATA HASIL PREDIKSI
# ==========================================

df = pd.read_csv("hasil_prediksi_testing_threshold_04.csv")

# ==========================================
# 3. MENGHITUNG METRIK EVALUASI
# ==========================================

y_asli = df["Class"]
y_prediksi = df["Prediksi"]

akurasi = accuracy_score(y_asli, y_prediksi)
precision = precision_score(y_asli, y_prediksi, zero_division=0)
recall = recall_score(y_asli, y_prediksi, zero_division=0)
f1 = f1_score(y_asli, y_prediksi, zero_division=0)

# Menghitung confusion matrix
cm = confusion_matrix(y_asli, y_prediksi, labels=[0, 1])

# Mengambil nilai dari confusion matrix
tn, fp, fn, tp = cm.ravel()

# ==========================================
# 4. TEMA DASHBOARD
# ==========================================

st.markdown("""
<style>

/* Latar belakang utama */
.stApp {
    background-color: #080808;
    color: #FFFFFF;
}

/* Warna seluruh teks */
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stMarkdown,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

/* Judul dashboard */
h1, h2, h3 {
    color: #FFFFFF !important;
    font-weight: 700;
}

/* Tulisan kecil */
.stCaption {
    color: #D1D1D1 !important;
}

/* Kartu metrik */
.metric-card {
    background: #191919;
    border: 1px solid #C5A45A;
    border-radius: 14px;
    padding: 22px;
    text-align: center;
}

/* Nama metrik */
.metric-title {
    color: #FFFFFF;
    font-size: 16px;
    font-weight: 600;
}

/* Nilai metrik */
.metric-value {
    color: #F3D58A;
    font-size: 32px;
    font-weight: bold;
}

/* Tabel */
[data-testid="stDataFrame"] {
    border: 1px solid #C5A45A;
    border-radius: 10px;
}

/* Garis pemisah */
hr {
    border-color: #555555;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. HEADER DASHBOARD
# ==========================================

st.title("💳 CREDIT CARD FRAUD DETECTION")

st.markdown(
    "Dashboard untuk menampilkan hasil deteksi transaksi "
    "kartu kredit menggunakan **Logistic Regression**."
)

st.caption("Model: Logistic Regression | Threshold: 0.4")

st.divider()

# ==========================================
# 6. KARTU METRIK EVALUASI
# ==========================================

st.header("Model Performance")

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
# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

st.header("Confusion Matrix")

st.markdown(
    "Perbandingan antara kondisi transaksi sebenarnya "
    "dan hasil prediksi model."
)

# Membuat tabel confusion matrix
tabel_cm = pd.DataFrame(
    cm,
    index=["Actual Normal", "Actual Fraud"],
    columns=["Predicted Normal", "Predicted Fraud"]
)

# Menampilkan tabel dengan warna hitam dan emas
tabel_cm_tampil = (
    tabel_cm.style
    .format("{:.0f}")
    .set_properties(**{
        "background-color": "#191919",
        "color": "#FFFFFF",
        "text-align": "center",
        "font-size": "18px",
        "font-weight": "bold",
        "border": "1px solid #806B3E"
    })
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#806B3E"),
                ("color", "#FFFFFF"),
                ("text-align", "center"),
                ("font-weight", "bold"),
                ("border", "1px solid #806B3E")
            ]
        },
        {
            "selector": "caption",
            "props": [
                ("color", "#FFFFFF"),
                ("font-size", "16px")
            ]
        }
    ])
)

st.table(tabel_cm_tampil)

# Penjelasan hasil confusion matrix
st.markdown("### Confusion Matrix Explanation")

col1, col2 = st.columns(2)

with col1:
    st.metric("True Negative (TN)", int(tn))
    st.caption("Transaksi normal yang berhasil diprediksi normal.")

    st.metric("False Positive (FP)", int(fp))
    st.caption("Transaksi normal yang salah diprediksi fraud.")

with col2:
    st.metric("False Negative (FN)", int(fn))
    st.caption("Transaksi fraud yang salah diprediksi normal.")

    st.metric("True Positive (TP)", int(tp))
    st.caption("Transaksi fraud yang berhasil dideteksi.") 
# ==========================================
# 8. RINGKASAN HASIL PREDIKSI
# ==========================================

st.header("Prediction Summary")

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

st.header("Transaction Prediction Results")

st.markdown(
    "Berikut adalah hasil prediksi model untuk setiap transaksi."
)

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
    "Credit Card Fraud Detection | "
    "Logistic Regression | Testing Dataset: 284 Transactions" 
) 
