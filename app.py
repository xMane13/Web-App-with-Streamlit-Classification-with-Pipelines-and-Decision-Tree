# app.py
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import joblib
from pathlib import Path

st.set_page_config(page_title="Credit Card Default - EDA & Prediction", layout="wide")
st.title("💳 Credit Card Default (Taiwan) — EDA & Decision Tree Prediction")

# --------------------------
# DATA LOADER
# --------------------------
st.sidebar.header("Upload dataset")
uploaded = st.sidebar.file_uploader(
    "Upload XLS/CSV (Taiwan Credit Default)", type=["xls", "xlsx", "csv"]
)

def load_data(file):
    if file is None:
        st.info("Upload the original UCI XLS or a CSV export of it.")
        st.stop()
    name = file.name.lower()
    # Lectura robusta por extensión
    if name.endswith(".xls"):
        # requiere xlrd
        df_raw = pd.read_excel(file, header=1, engine="xlrd")
    elif name.endswith(".xlsx"):
        # requiere openpyxl
        df_raw = pd.read_excel(file, header=1, engine="openpyxl")
    else:
        df_raw = pd.read_csv(file)

    # Renombrados consistentes con el entrenamiento
    df = df_raw.rename(columns={
        'default payment next month': 'default',
        'SEX': 'sex',
        'EDUCATION': 'education',
        'MARRIAGE': 'marriage',
        'AGE': 'age',
        'LIMIT_BAL': 'limit_bal'
    })

    # Correcciones de categorías (igual que en el training)
    if 'education' in df.columns:
        df['education'] = df['education'].replace({0:4, 5:4, 6:4})
    if 'marriage' in df.columns:
        df['marriage'] = df['marriage'].replace({0:3})

    # Asegurar tipo entero si existe ID en el dataset
    if 'ID' in df.columns:
        df['ID'] = pd.to_numeric(df['ID'], errors='coerce').fillna(0).astype(int)

    return df

df = load_data(uploaded) if uploaded else None

# --------------------------
# EDA
# --------------------------
st.header("📊 EDA — Interactive Dashboard")
if df is not None:
    st.write(f"Rows: **{df.shape[0]}**, Columns: **{df.shape[1]}**")
    st.dataframe(df.head(10))

    # Filters
    with st.expander("Filters"):
        col1, col2, col3, col4 = st.columns(4)
        sex_filter = col1.multiselect("sex", sorted(df['sex'].dropna().unique().tolist())) if 'sex' in df.columns else []
        edu_filter = col2.multiselect("education", sorted(df['education'].dropna().unique().tolist())) if 'education' in df.columns else []
        mar_filter = col3.multiselect("marriage", sorted(df['marriage'].dropna().unique().tolist())) if 'marriage' in df.columns else []
        default_filter = col4.multiselect("default", sorted(df['default'].dropna().unique().tolist())) if 'default' in df.columns else []

    df_f = df.copy()
    if sex_filter: df_f = df_f[df_f['sex'].isin(sex_filter)]
    if edu_filter: df_f = df_f[df_f['education'].isin(edu_filter)]
    if mar_filter: df_f = df_f[df_f['marriage'].isin(mar_filter)]
    if 'default' in df_f.columns and default_filter: df_f = df_f[df_f['default'].isin(default_filter)]

    # KPIs
    c1, c2, c3 = st.columns(3)
    default_rate = df_f['default'].mean() if 'default' in df_f.columns else np.nan
    c1.metric("Default Rate", f"{default_rate*100:.2f}%" if not np.isnan(default_rate) else "—")
    c2.metric("Avg LIMIT_BAL", f"{df_f['limit_bal'].mean():,.0f}" if 'limit_bal' in df_f.columns else "—")
    c3.metric("Avg AGE", f"{df_f['age'].mean():.1f}" if 'age' in df_f.columns else "—")

    # Chart 1: Class distribution
    if 'default' in df_f.columns:
        st.subheader("Class Distribution (default)")
        dist = df_f['default'].value_counts(dropna=False).rename_axis("default").reset_index(name="count")
        chart1 = alt.Chart(dist).mark_bar().encode(
            x=alt.X("default:N", title="default (0=No, 1=Yes)"),
            y=alt.Y("count:Q"),
            tooltip=["default","count"]
        ).interactive()
        st.altair_chart(chart1, use_container_width=True)

    # Chart 2: Boxplot LIMIT_BAL vs default
    if {'limit_bal','default'}.issubset(df_f.columns):
        st.subheader("LIMIT_BAL by default (boxplot)")
        chart2 = alt.Chart(df_f).mark_boxplot().encode(
            x=alt.X("default:N", title="default (0=No, 1=Yes)"),
            y=alt.Y("limit_bal:Q", title="LIMIT_BAL"),
            tooltip=["default","limit_bal"]
        ).interactive()
        st.altair_chart(chart2, use_container_width=True)

    # Chart 3: Scatter AGE vs LIMIT_BAL
    if {'age','limit_bal','default'}.issubset(df_f.columns):
        st.subheader("AGE vs LIMIT_BAL (colored by default)")
        chart3 = alt.Chart(df_f.sample(min(len(df_f), 5000))).mark_circle(size=30).encode(
            x=alt.X("age:Q"),
            y=alt.Y("limit_bal:Q"),
            color=alt.Color("default:N"),
            tooltip=["age","limit_bal","default"]
        ).interactive()
        st.altair_chart(chart3, use_container_width=True)

    # Chart 4: Correlation heatmap (extra)
    num_cols = df_f.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        st.subheader("Correlation Heatmap (numerical)")
        corr = df_f[num_cols].corr().stack().reset_index()
        corr.columns = ['var1','var2','correlation']
        heat = alt.Chart(corr).mark_rect().encode(
            x='var1:N', y='var2:N', color='correlation:Q',
            tooltip=['var1','var2','correlation']
        ).properties(height=400)
        st.altair_chart(heat, use_container_width=True)

# --------------------------
# PREDICCIÓN (Cargar pipeline + Form)
# --------------------------
st.header("🔮 Prediction — Decision Tree Pipeline")

# Usa ruta relativa al proyecto (ajústala si quieres absoluta)
model_path = Path("cc_default_pipeline.pkl")
pipe = None
if model_path.exists():
    pipe = joblib.load(model_path)
else:
    st.error("No se encontró cc_default_pipeline.pkl. Entrena y expórtalo primero.")
    st.stop()

st.write("Completa el formulario con una fila nueva. El pipeline hará el preprocesado + predicción.")

# ----- Mapeos: labels bonitos -> códigos numéricos -----
SEX_MAP = {"Female": 2, "Male": 1}
EDU_MAP = {
    "Graduate school": 1,
    "University": 2,
    "High school": 3,
    "Others": 4,    # 0/5/6 se normalizaron a 4 en el training
}
MARRIAGE_MAP = {
    "Married": 1,
    "Single": 2,
    "Others": 3,    # 0 -> 3 en el training
}
PAY_LABELS = ["-2","-1","0","1","2","3","4","5","6","7","8","9"]
pay_index_default = 2  # "0"

# Campos del formulario alineados con el entrenamiento
with st.form("new_row_form", clear_on_submit=False):
    c1, c2, c3 = st.columns(3)
    limit_bal = c1.number_input("LIMIT_BAL", min_value=0, value=200000, step=10000)
    sex_label = c2.selectbox("SEX", list(SEX_MAP.keys()), index=0)          # Female/Male
    edu_label = c3.selectbox("EDUCATION", list(EDU_MAP.keys()), index=2)    # High school

    c4, c5, c6 = st.columns(3)
    marriage_label = c4.selectbox("MARRIAGE", list(MARRIAGE_MAP.keys()), index=1)  # Single
    age = c5.number_input("AGE", min_value=18, max_value=100, value=35)
    pay0 = c6.selectbox("PAY_0 (status last month)", PAY_LABELS, index=pay_index_default)

    c7, c8, c9 = st.columns(3)
    pay2 = c7.selectbox("PAY_2", PAY_LABELS, index=pay_index_default)
    pay3 = c8.selectbox("PAY_3", PAY_LABELS, index=pay_index_default)
    pay4 = c9.selectbox("PAY_4", PAY_LABELS, index=pay_index_default)

    c10, c11, c12 = st.columns(3)
    pay5 = c10.selectbox("PAY_5", PAY_LABELS, index=pay_index_default)
    pay6 = c11.selectbox("PAY_6", PAY_LABELS, index=pay_index_default)
    bill1 = c12.number_input("BILL_AMT1", value=0, step=1000)

    c13, c14, c15 = st.columns(3)
    bill2 = c13.number_input("BILL_AMT2", value=0, step=1000)
    bill3 = c14.number_input("BILL_AMT3", value=0, step=1000)
    bill4 = c15.number_input("BILL_AMT4", value=0, step=1000)

    c16, c17, c18 = st.columns(3)
    bill5 = c16.number_input("BILL_AMT5", value=0, step=1000)
    bill6 = c17.number_input("BILL_AMT6", value=0, step=1000)
    pay_amt1 = c18.number_input("PAY_AMT1", value=0, step=500)

    c19, c20, c21 = st.columns(3)
    pay_amt2 = c19.number_input("PAY_AMT2", value=0, step=500)
    pay_amt3 = c20.number_input("PAY_AMT3", value=0, step=500)
    pay_amt4 = c21.number_input("PAY_AMT4", value=0, step=500)

    c22, c23, c24 = st.columns(3)
    pay_amt5 = c22.number_input("PAY_AMT5", value=0, step=500)
    pay_amt6 = c23.number_input("PAY_AMT6", value=0, step=500)

    submitted = st.form_submit_button("Predict")

    if submitted:
        # ----- convertir labels a códigos -----
        sex = SEX_MAP[sex_label]
        education = EDU_MAP[edu_label]
        marriage = MARRIAGE_MAP[marriage_label]
        # PAY_* vienen como strings: convertir a int
        to_i = lambda s: int(s)
        pay0 = to_i(pay0); pay2 = to_i(pay2); pay3 = to_i(pay3)
        pay4 = to_i(pay4); pay5 = to_i(pay5); pay6 = to_i(pay6)

        row = {
            'limit_bal': limit_bal,
            'sex': sex,
            'education': education,
            'marriage': marriage,
            'age': age,
            'PAY_0': pay0, 'PAY_2': pay2, 'PAY_3': pay3, 'PAY_4': pay4, 'PAY_5': pay5, 'PAY_6': pay6,
            'BILL_AMT1': bill1, 'BILL_AMT2': bill2, 'BILL_AMT3': bill3, 'BILL_AMT4': bill4, 'BILL_AMT5': bill5, 'BILL_AMT6': bill6,
            'PAY_AMT1': pay_amt1, 'PAY_AMT2': pay_amt2, 'PAY_AMT3': pay_amt3, 'PAY_AMT4': pay_amt4, 'PAY_AMT5': pay_amt5, 'PAY_AMT6': pay_amt6
        }
        X_new = pd.DataFrame([row])

        # mismas correcciones que en entrenamiento
        X_new['education'] = X_new['education'].replace({0:4, 5:4, 6:4})
        X_new['marriage']  = X_new['marriage'].replace({0:3})

        # ====== Alinear columnas con lo que espera el pipeline ======
        # 1) Idealmente Pipeline tiene feature_names_in_ (scikit-learn >=1.0)
        expected_cols = None
        if hasattr(pipe, "feature_names_in_"):
            expected_cols = list(pipe.feature_names_in_)
        else:
            # 2) Fallback: usar columnas actuales (mejor que fallar)
            expected_cols = list(X_new.columns)

        # 3) Crear columnas faltantes (ej. 'ID') con valor neutro
        for c in expected_cols:
            if c not in X_new.columns:
                X_new[c] = 0 if c == "ID" or c.upper() == "ID" else np.nan

        # 4) Reordenar exactamente
        X_new = X_new[expected_cols]

        # ====== Predicción ======
        pred = pipe.predict(X_new)[0]
        proba = pipe.predict_proba(X_new)[0][1] if hasattr(pipe, "predict_proba") else None

        # Mapear predicción numérica a texto
        pred_label = "Yes (Default)" if int(pred) == 1 else "No (No Default)"

        st.success(f"Predicted default: **{pred_label}**")
        if proba is not None:
            st.write(f"Probability of default: **{proba:.3f}**")

