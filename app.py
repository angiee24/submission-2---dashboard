import inspect
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

%%writefile app.py
st.set_page_config(
    page_title="Jaya Jaya Institut - Prediksi Dropout Siswa",
    page_icon="🎓",
    layout="wide",
)


def _stretch_kwarg(widget_fn=None):
    ver = tuple(int(x) for x in st.__version__.split(".")[:2])
    if ver >= (1, 50):
        return {"width": "stretch"}
    return {"use_container_width": True}


@st.cache_resource
def load_artifacts():
    model_path = "model/model.joblib" if os.path.exists("model/model.joblib") else "model.joblib"
    info_path = "model/model_info.json" if os.path.exists("model/model_info.json") else "model_info.json"

    model = None
    info = None
    if os.path.exists(model_path) and os.path.exists(info_path):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", InconsistentVersionWarning)
                loaded_model = joblib.load(model_path)
                has_version_mismatch = any(
                    issubclass(w.category, InconsistentVersionWarning) for w in caught
                )
            if not has_version_mismatch:
                with open(info_path, "r", encoding="utf-8") as f:
                    info = json.load(f)
                model = loaded_model
        except Exception:
            model = None

    if model is None or info is None:
        df = pd.read_csv("data.csv", sep=";")
        X = df.drop(columns=["Status"])
        y = df["Status"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        f1 = round(float(f1_score(y_test, y_pred, average="weighted")), 4)

        imp = model.feature_importances_
        top_idx = np.argsort(imp)[::-1][:10]
        features = list(X.columns)
        info = {
            "best_model": "Gradient Boosting",
            "results": {"Gradient Boosting": {"accuracy": acc, "weighted_f1": f1}},
            "features": features,
            "top_features": {features[i]: round(float(imp[i]), 4) for i in top_idx},
            "classes": list(model.classes_),
        }
        if os.path.exists(info_path):
            with open(info_path, "r", encoding="utf-8") as f:
                saved_info = json.load(f)
            if "results" in saved_info:
                info["results"] = saved_info["results"]

    return model, info


@st.cache_data
def load_defaults():
    df = pd.read_csv("data.csv", sep=";")
    X = df.drop(columns=["Status"])
    defaults = {}
    for col in X.columns:
        defaults[col] = float(X[col].median())
    return defaults


model, info = load_artifacts()
defaults = load_defaults()

st.title("🎓 Jaya Jaya Institut — Sistem Deteksi Dini Dropout Siswa")
st.markdown(
    "Aplikasi *prototype* berbasis **Machine Learning (Gradient Boosting)** untuk "
    "memprediksi risiko *dropout* siswa secara dini sehingga institusi dapat memberikan "
    "bimbingan dan intervensi yang tepat."
)

tab1, tab2 = st.tabs(["🔮 Prediksi Siswa", "📊 Performa Model & Faktor Kunci"])

with tab1:
    st.subheader("Masukkan Data Akademik & Finansial Siswa")
    col1, col2, col3 = st.columns(3)

    with col1:
        tuition_up_to_date = st.selectbox(
            "Pembayaran SPP Tepat Waktu?",
            options=[1, 0],
            format_func=lambda x: "Ya (Lunas / Tepat Waktu)" if x == 1 else "Tidak (Menunggak)",
            index=0,
        )
        scholarship = st.selectbox(
            "Penerima Beasiswa?",
            options=[0, 1],
            format_func=lambda x: "Ya" if x == 1 else "Tidak",
            index=0,
        )
        debtor = st.selectbox(
            "Memiliki Tunggakan (Debtor)?",
            options=[0, 1],
            format_func=lambda x: "Ya" if x == 1 else "Tidak",
            index=0,
        )
        age = st.number_input("Usia saat Mendaftar", min_value=17, max_value=70, value=20)

    with col2:
        sem1_enrolled = st.number_input("Unit Kurikuler Diambil (Sem 1)", min_value=0, max_value=26, value=6)
        sem1_evaluations = st.number_input("Jumlah Evaluasi (Sem 1)", min_value=0, max_value=45, value=6)
        sem1_approved = st.number_input("Unit Kurikuler Lulus (Sem 1)", min_value=0, max_value=26, value=5)
        sem1_grade = st.number_input("Rata-rata Nilai (Sem 1)", min_value=0.0, max_value=20.0, value=12.5, step=0.1)

    with col3:
        sem2_enrolled = st.number_input("Unit Kurikuler Diambil (Sem 2)", min_value=0, max_value=23, value=6)
        sem2_evaluations = st.number_input("Jumlah Evaluasi (Sem 2)", min_value=0, max_value=33, value=6)
        sem2_approved = st.number_input("Unit Kurikuler Lulus (Sem 2)", min_value=0, max_value=20, value=5)
        sem2_grade = st.number_input("Rata-rata Nilai (Sem 2)", min_value=0.0, max_value=20.0, value=12.5, step=0.1)

    with st.expander("⚙️ Pengaturan Fitur Tambahan (Opsional)"):
        c_a, c_b = st.columns(2)
        with c_a:
            admission_grade = st.number_input(
                "Nilai Ujian Masuk (Admission Grade)", min_value=0.0, max_value=200.0,
                value=float(defaults["Admission_grade"]), step=0.5
            )
            prev_qual_grade = st.number_input(
                "Nilai Kualifikasi Sebelumnya", min_value=0.0, max_value=200.0,
                value=float(defaults["Previous_qualification_grade"]), step=0.5
            )
        with c_b:
            unemployment_rate = st.number_input(
                "Tingkat Pengangguran (%)", min_value=0.0, max_value=30.0,
                value=float(defaults["Unemployment_rate"]), step=0.1
            )
            gdp = st.number_input(
                "Pertumbuhan GDP", min_value=-10.0, max_value=10.0,
                value=float(defaults["GDP"]), step=0.1
            )

    if st.button("🔍 Prediksi Status Siswa", type="primary", **_stretch_kwarg(st.button)):
        input_data = defaults.copy()
        input_data.update({
            "Tuition_fees_up_to_date": tuition_up_to_date,
            "Scholarship_holder": scholarship,
            "Debtor": debtor,
            "Age_at_enrollment": age,
            "Curricular_units_1st_sem_enrolled": sem1_enrolled,
            "Curricular_units_1st_sem_evaluations": sem1_evaluations,
            "Curricular_units_1st_sem_approved": sem1_approved,
            "Curricular_units_1st_sem_grade": sem1_grade,
            "Curricular_units_2nd_sem_enrolled": sem2_enrolled,
            "Curricular_units_2nd_sem_evaluations": sem2_evaluations,
            "Curricular_units_2nd_sem_approved": sem2_approved,
            "Curricular_units_2nd_sem_grade": sem2_grade,
            "Admission_grade": admission_grade,
            "Previous_qualification_grade": prev_qual_grade,
            "Unemployment_rate": unemployment_rate,
            "GDP": gdp,
        })

        input_df = pd.DataFrame([input_data])[info["features"]]
        pred = model.predict(input_df)[0]
        probs = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({"Status": info["classes"], "Probabilitas": probs}).sort_values(
            "Probabilitas", ascending=False
        )

        st.divider()
        res_col1, res_col2 = st.columns([1, 1.2])
        with res_col1:
            if pred == "Dropout":
                st.error(f"### Hasil Prediksi: **{pred}** ⚠️")
                st.warning(
                    "**Rekomendasi:** Siswa ini berisiko tinggi mengalami *dropout*. "
                    "Segera jadwalkan sesi konseling akademik, evaluasi kendala pembayaran SPP, "
                    "dan berikan program bimbingan belajar tambahan."
                )
            elif pred == "Enrolled":
                st.info(f"### Hasil Prediksi: **{pred}** 📘")
                st.write(
                    "**Rekomendasi:** Siswa diprediksi masih aktif (*Enrolled*). "
                    "Pertahankan pemantauan berkala pada capaian unit kurikuler semester berikutnya."
                )
            else:
                st.success(f"### Hasil Prediksi: **{pred}** 🎉")
                st.write(
                    "**Rekomendasi:** Siswa diprediksi dapat menyelesaikan studi tepat waktu (*Graduate*)."
                )

        with res_col2:
            st.markdown("**Distribusi Probabilitas Prediksi**")
            st.bar_chart(prob_df.set_index("Status"))

with tab2:
    st.subheader("Perbandingan Performa Model")
    res_df = pd.DataFrame(info["results"]).T
    st.dataframe(res_df, **_stretch_kwarg(st.dataframe))

    st.subheader("Top 10 Fitur Paling Berpengaruh (Gradient Boosting)")
    imp_df = pd.DataFrame(
        list(info["top_features"].items()), columns=["Fitur", "Importance"]
    ).set_index("Fitur")
    st.bar_chart(imp_df)
