import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Gagal Bayar Kartu Kredit", layout="wide")
st.title("Prediksi Risiko Gagal Bayar Nasabah Kartu Kredit")
st.caption("Sumber: UCI Credit Card Default | Satuan uang: NT$ (New Taiwan Dollar)")

MODEL_FILE = "model_credit_default.joblib"

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("Model belum tersedia. Jalankan train_model.py lalu unggah model_credit_default.joblib.")
    st.stop()

pipeline = bundle["pipeline"]
feature_cols = bundle["feature_columns"]
pay_col = bundle.get("pay_col", "PAY_0")

with st.expander("Ringkasan Metrik Evaluasi (Test & CV)"):
    m_test = bundle.get("metrics_test", {})
    if m_test:
        cols = st.columns(len(m_test))
        for col, (k, v) in zip(cols, m_test.items()):
            col.metric(f"Test {k}", f"{v:.4f}")

st.subheader("Input Fitur Utama Nasabah (NT$)")
c1, c2, c3 = st.columns(3)
with c1:
    limit_bal = st.number_input("LIMIT_BAL (NT$)", min_value=0.0, value=200000.0, step=10000.0)
    age = st.number_input("AGE (tahun)", min_value=18, max_value=100, value=30)
    sex = st.selectbox("SEX", [1, 2], format_func=lambda x: "1 - Pria" if x == 1 else "2 - Wanita")
with c2:
    education = st.selectbox("EDUCATION", [1, 2, 3, 4], format_func=lambda x: {1: "1 - Pascasarjana", 2: "2 - Sarjana", 3: "3 - SMA", 4: "4 - Lainnya"}[x])
    marriage = st.selectbox("MARRIAGE", [1, 2, 3], format_func=lambda x: {1: "1 - Menikah", 2: "2 - Lajang", 3: "3 - Lainnya"}[x])
    pay_last = st.number_input(f"{pay_col} (status bulan lalu)", min_value=-2, max_value=9, value=0)
with c3:
    bill_amt1 = st.number_input("BILL_AMT1 (NT$)", value=50000.0, step=5000.0)
    pay_amt1 = st.number_input("PAY_AMT1 (NT$)", value=10000.0, step=5000.0)
    threshold = st.slider("Threshold Gagal Bayar", 0.1, 0.9, 0.5, 0.05)

row = {c: 0 for c in feature_cols}
row.update({
    "LIMIT_BAL": limit_bal,
    "SEX": sex,
    "EDUCATION": education,
    "MARRIAGE": marriage,
    "AGE": age,
    pay_col: pay_last,
    "BILL_AMT1": bill_amt1,
    "PAY_AMT1": pay_amt1,
})
X_input = pd.DataFrame([row])[feature_cols]

if st.button("Prediksi Risiko", type="primary"):
    proba = float(pipeline.predict_proba(X_input)[0, 1])
    pred = int(proba >= threshold)
    if pred == 1:
        st.error(f"Prediksi: Gagal Bayar (1) — Probabilitas: {proba:.2%}")
    else:
        st.success(f"Prediksi: Lancar (0) — Probabilitas Gagal Bayar: {proba:.2%}")