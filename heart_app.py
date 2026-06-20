import streamlit as st
import numpy as np
import joblib
from gemini_helper import generate_clinical_explanation


def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(page_title="Quantum Heart Disease Predictor", layout="wide")

load_css()

st.title("❤️Heart Disease Predictor")
with st.container(border=True):
    st.subheader("⚛️ Quantum vs Classical AI Comparison")

    st.caption(
        "Predict heart disease using Classical Machine Learning (XGBoost) and Quantum Machine Learning (QSVC)"
    )
# st.write("Compare Classical ML (XGBoost) and Quantum ML (QSVC)")

# ==================================
# LOAD MODELS
# ==================================

xgb_model = joblib.load("models/xgboost_heart_model.pkl")
xgb_scaler = joblib.load("models/xgboost_scaler.pkl")

qsvc_model = joblib.load("models/qsvc_heart_model.pkl")
qsvc_scaler = joblib.load("models/qsvc_scaler.pkl")

# ==================================
# USER INPUTS
# ==================================

# st.subheader("🩺 Patient Information")

left, center, right = st.columns([0.7, 4, 0.7])

with center:
    # with st.container(border=True):
    with st.form("patient_form"):

        st.markdown(
            """
                <h2 style='text-align:center; margin-bottom:10px;'>
                🩺 Patient Information
                </h2>
                """,
            unsafe_allow_html=True,
        )

        left_space, col1, col2, right_space = st.columns([0.2, 1, 1, 0.2])

        with col1:
            age = st.number_input("Age", 20, 100, 50)

            sex = st.selectbox("Sex", ["Male", "Female"])

            chest_pain = st.selectbox(
                "Chest Pain Type",
                [
                    "Typical Angina",
                    "Atypical Angina",
                    "Non-Anginal Pain",
                    "Asymptomatic",
                ],
            )

            resting_bp = st.number_input("Resting Blood Pressure(mmHg)", 50, 250, 120)

            cholesterol = st.number_input("Cholesterol(mg/dL)", 0, 700, 200)

            fasting_bs = st.selectbox(
                "Fasting Blood Sugar",
                ["Blood sugar ≤ 120 mg/dL", "Blood sugar > 120 mg/dL"],
            )

        with col2:

            resting_ecg = st.selectbox(
                "Resting ECG", ["Normal", "ST-T Abnormality", "LV Hypertrophy"]
            )

            max_hr = st.number_input("Maximum Heart Rate", 50, 250, 150)

            exercise_angina = st.selectbox("Exercise Angina", ["No", "Yes"])

            oldpeak = st.number_input("ST Depression (Oldpeak)", -5.0, 10.0, 1.0)

            st_slope = st.selectbox("ST Slope", ["Upsloping", "Flat", "Downsloping"])

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            predict_btn = st.form_submit_button(
                "🔍 Predict Heart Disease",
                use_container_width=True,
            )


sex = 1 if sex == "Male" else 0

fasting_bs = 1 if fasting_bs == "Blood sugar > 120 mg/dL" else 0

exercise_angina = 1 if exercise_angina == "Yes" else 0

cp_map = {
    "Typical Angina": 1,
    "Atypical Angina": 2,
    "Non-Anginal Pain": 3,
    "Asymptomatic": 4,
}

chest_pain = cp_map[chest_pain]

ecg_map = {"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2}

resting_ecg = ecg_map[resting_ecg]

slope_map = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}

st_slope = slope_map[st_slope]

# Save text values for Gemini

sex_text = sex
chest_pain_text = chest_pain
fasting_bs_text = fasting_bs
resting_ecg_text = resting_ecg
exercise_angina_text = exercise_angina
st_slope_text = st_slope

# ==================================
# PREDICTION
# ==================================
if predict_btn:

    # -------------------------------
    # XGBOOST INPUT (11 FEATURES)
    # -------------------------------

    xgb_input = np.array(
        [
            [
                age,
                sex,
                chest_pain,
                resting_bp,
                cholesterol,
                fasting_bs,
                resting_ecg,
                max_hr,
                exercise_angina,
                oldpeak,
                st_slope,
            ]
        ]
    )

    xgb_input_scaled = xgb_scaler.transform(xgb_input)

    xgb_pred = xgb_model.predict(xgb_input_scaled)

    xgb_prob = xgb_model.predict_proba(xgb_input_scaled)

    xgb_confidence = np.max(xgb_prob) * 100

    # -------------------------------
    # QSVC INPUT (5 FEATURES)
    # -------------------------------

    qsvc_input = np.array([[st_slope, exercise_angina, chest_pain, max_hr, oldpeak]])

    qsvc_input_scaled = qsvc_scaler.transform(qsvc_input)

    qsvc_pred = qsvc_model.predict(qsvc_input_scaled)
    qsvc_score = qsvc_model.decision_function(qsvc_input_scaled)

    qsvc_confidence = min(abs(float(qsvc_score[0])) * 20, 100)

    # ==================================
    # RESULTS
    # ==================================

    st.markdown("---")

    col1, col2 = st.columns(2)

    # XGBOOST RESULT

    with col1:

        st.markdown(
            """
            <div class="model-title">
            🧠 Classical XGBoost
            </div>
            """,
            unsafe_allow_html=True,
        )

        if xgb_pred[0] == 1:

            st.markdown(
                """
            <div class="danger-card">
            ⚠️ Heart Disease Detected
            </div>
            """,
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
            <div class="success-card">
            ✅ No Heart Disease
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="confidence-box">
            <div class="confidence-label">
            XGBOOST Confidence
            </div>

            <div class="confidence-value">
            {xgb_confidence:.2f}%
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if xgb_confidence >= 90:
            st.markdown(
                """
            <div class="confidence-high">
            🔥 Very High Confidence
            </div>
            """,
                unsafe_allow_html=True,
            )

        elif xgb_confidence >= 70:
            st.markdown(
                """
            <div class="confidence-medium">
            🟠 Moderate Confidence
            </div>
            """,
                unsafe_allow_html=True,
            )

        else:
            st.markdown(
                """
            <div class="confidence-low">
            🟡 Low Confidence - Prediction should be interpreted carefully
            </div>
            """,
                unsafe_allow_html=True,
            )

    # QSVC RESULT

    with col2:

        st.markdown(
            """
            <div class="model-title">
            ⚛️ Quantum QSVC
            </div>
            """,
            unsafe_allow_html=True,
        )

        if qsvc_pred[0] == 1:

            st.markdown(
                """
                <div class="danger-card">
                ⚠️ Heart Disease Detected
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
                <div class="success-card">
                ✅ No Heart Disease
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="confidence-box">
            <div class="confidence-label">
            Quantum Confidence
            </div>

            <div class="confidence-value">
            {qsvc_confidence:.2f}%
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if qsvc_confidence >= 75:
            st.markdown(
                """
            <div class="confidence-high">
            🔥 Very High Confidence
            </div>
            """,
                unsafe_allow_html=True,
            )

        elif qsvc_confidence >= 50:
            st.markdown(
                """
            <div class="confidence-medium">
            🟠 Moderate Confidence
            </div>
            """,
                unsafe_allow_html=True,
            )

        else:
            st.markdown(
                """
            <div class="confidence-low">
            🟡 Low Confidence - Prediction should be interpreted carefully
            </div>
            """,
                unsafe_allow_html=True,
            )

    # ==================================
    # HYBRID FINAL ASSESSMENT
    # ==================================

    st.markdown("---")

    # Weighted Hybrid Voting
    hybrid_score = (xgb_pred[0] * 0.8) + (qsvc_pred[0] * 0.2)

    final_prediction = 1 if hybrid_score >= 0.5 else 0

    st.subheader("🏥 Hybrid Final Assessment")

    if final_prediction == 1:

        st.markdown(
            f"""
            <div class="danger-card">

            <b>⚠️ Heart Disease Detected</b><br><br>

            Primary Model: XGBoost<br>
            Hybrid Confidence: {xgb_confidence:.2f}%<br><br>

            Decision Method:<br>
            80% XGBoost + 20% Quantum QSVC

            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            f"""
            <div class="success-card">

            <b>✅ No Heart Disease Detected</b><br><br>

            Primary Model: XGBoost<br>
            Hybrid Confidence: {xgb_confidence:.2f}%<br><br>

            Decision Method:<br>
            80% XGBoost + 20% Quantum QSVC

            </div>
            """,
            unsafe_allow_html=True,
        )

    # Model Agreement Indicator

    if xgb_pred[0] == qsvc_pred[0]:

        st.success("✅ Both models agree with the final assessment")

    else:

        st.warning("⚠️ Models disagree - Hybrid voting used for final decision")

    st.markdown("---")
    st.subheader("🤖 Gemini AI Clinical Explanation")

    with st.spinner("Generating AI explanation..."):

        explanation = generate_clinical_explanation(
            age,
            "Male" if sex == 1 else "Female",
            chest_pain,
            resting_bp,
            cholesterol,
            fasting_bs,
            resting_ecg,
            max_hr,
            "Yes" if exercise_angina == 1 else "No",
            oldpeak,
            st_slope,
            xgb_pred[0],
            xgb_confidence,
            qsvc_pred[0],
            qsvc_confidence,
            final_prediction,
        )

    st.markdown(
        f"""
        <div class="ai-card">
        <div class="ai-title">
        🤖 AI Clinical Explanation
        </div>

        {explanation}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # st.info("Quantum Confidence Score is calculated from the QSVC decision boundary.")
    st.markdown("---")
    st.subheader("Model Summary")
    st.write("XGBoost Accuracy: 92.0%")
    st.write("QSVC Accuracy: 80.0%")
