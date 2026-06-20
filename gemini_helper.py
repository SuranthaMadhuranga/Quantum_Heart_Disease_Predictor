import os
from dotenv import load_dotenv
import google.generativeai as genai

# ==================================
# LOAD GEMINI API KEY
# ==================================

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")


# ==================================
# GEMINI CLINICAL EXPLANATION
# ==================================


def generate_clinical_explanation(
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
    xgb_pred,
    xgb_confidence,
    qsvc_pred,
    qsvc_confidence,
    final_prediction,
):

    prompt = f"""
    You are an AI healthcare assistant.

    PATIENT INFORMATION

    Age: {age}
    Sex: {sex}
    Chest Pain Type: {chest_pain}
    Resting Blood Pressure: {resting_bp}
    Cholesterol: {cholesterol}
    Fasting Blood Sugar: {fasting_bs}
    Resting ECG: {resting_ecg}
    Maximum Heart Rate: {max_hr}
    Exercise Angina: {exercise_angina}
    ST Depression (Oldpeak): {oldpeak}
    ST Slope: {st_slope}

    MODEL RESULTS

    XGBoost Prediction:
        {"Heart Disease" if xgb_pred == 1 else "No Heart Disease"}

    XGBoost Confidence:
        {xgb_confidence:.2f}%

     Quantum QSVC Prediction:
        {"Heart Disease" if qsvc_pred == 1 else "No Heart Disease"}

    Quantum QSVC Confidence:
        {qsvc_confidence:.2f}%

    FINAL HYBRID ASSESSMENT

        {"Heart Disease Detected" if final_prediction == 1 else "No Heart Disease Detected"}

    INSTRUCTIONS
    
    Generate the response using EXACTLY these sections:

    ## Explanation
    Explain the prediction in simple patient-friendly language.

    ## Factors Influencing Prediction
    List 3-5 important factors that may have influenced the prediction.

    ## Recommendations
    Provide 3-5 practical recommendations.

    ## Disclaimer
    State clearly that this is an AI-generated educational assessment and not a medical diagnosis.

    Additional Rules:
        - Use simple medical language.
        - Be professional and supportive.
        - Do not create panic.
        - Keep the response between 150 and 200 words.
        """

    try:

        response = model.generate_content(prompt)

        return response.text

    except Exception as e:

        return f"Gemini Error: {str(e)}"
