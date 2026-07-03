from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ==========================================
# Load Model Files
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))

# ==========================================
# Home Page
# ==========================================

@app.route("/")
def home():

    dropdowns = {}

    for column, encoder in encoders.items():
        dropdowns[column] = list(encoder.classes_)

    return render_template(
        "index.html",
        dropdowns=dropdowns
    )

# ==========================================
# Prediction
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = {}

        # --------------------------
        # Gender
        # --------------------------

        gender = request.form["CODE_GENDER"]

        gender = "M" if gender == "Male" else "F"

        data["CODE_GENDER"] = encoders["CODE_GENDER"].transform([gender])[0]

        # --------------------------
        # Own Car
        # --------------------------

        car = "Y" if request.form["FLAG_OWN_CAR"] == "Yes" else "N"

        data["FLAG_OWN_CAR"] = encoders["FLAG_OWN_CAR"].transform([car])[0]

        # --------------------------
        # Own House
        # --------------------------

        house = "Y" if request.form["FLAG_OWN_REALTY"] == "Yes" else "N"

        data["FLAG_OWN_REALTY"] = encoders["FLAG_OWN_REALTY"].transform([house])[0]

        # --------------------------
        # Numeric Inputs
        # --------------------------

        age = int(request.form["AGE"])

        experience = int(request.form["EXPERIENCE"])

        data["CNT_CHILDREN"] = int(
            request.form["CNT_CHILDREN"]
        )

        data["AMT_INCOME_TOTAL"] = float(
            request.form["AMT_INCOME_TOTAL"]
        )

        data["DAYS_BIRTH"] = -(age * 365)

        data["DAYS_EMPLOYED"] = -(experience * 365)

        data["FLAG_MOBIL"] = (
            1 if request.form["FLAG_MOBIL"] == "Yes" else 0
        )

        data["FLAG_WORK_PHONE"] = (
            1 if request.form["FLAG_WORK_PHONE"] == "Yes" else 0
        )

        data["FLAG_PHONE"] = (
            1 if request.form["FLAG_PHONE"] == "Yes" else 0
        )

        data["FLAG_EMAIL"] = (
            1 if request.form["FLAG_EMAIL"] == "Yes" else 0
        )

        data["CNT_FAM_MEMBERS"] = float(
            request.form["CNT_FAM_MEMBERS"]
        )

        # --------------------------
        # Encode Remaining Fields
        # --------------------------

        other_columns = [

            "NAME_INCOME_TYPE",

            "NAME_EDUCATION_TYPE",

            "NAME_FAMILY_STATUS",

            "NAME_HOUSING_TYPE",

            "OCCUPATION_TYPE"

        ]

        for col in other_columns:

            value = request.form[col]

            data[col] = encoders[col].transform([value])[0]

        # --------------------------
        # Prepare Input
        # --------------------------

        input_df = pd.DataFrame([data])

        input_df = input_df[feature_columns]

        prediction = model.predict(input_df)[0]

        # --------------------------
        # Prediction Confidence
        # --------------------------

        try:

            probability = model.predict_proba(input_df)[0]

            if prediction == 0:

                confidence = round(probability[0] * 100, 2)

            else:

                confidence = round(probability[1] * 100, 2)

        except:

            confidence = "Not Available"
                    # --------------------------
        # Prediction Result
        # --------------------------

        if prediction == 0:
            result = "Credit Card Approved ✅"
            recommendation = "Eligible for Credit Card"
        else:
            result = "Credit Card Rejected ❌"
            recommendation = "Not Eligible for Credit Card"

        return render_template(
            "result.html",

            prediction=result,
            confidence=confidence,
            model_name=type(model).__name__,

            gender=request.form["CODE_GENDER"],
            age=age,
            experience=experience,
            income=request.form["AMT_INCOME_TOTAL"],
            occupation=request.form["OCCUPATION_TYPE"],
            education=request.form["NAME_EDUCATION_TYPE"],
            family=request.form["NAME_FAMILY_STATUS"],
            house=request.form["NAME_HOUSING_TYPE"],
            recommendation=recommendation
        )

    except Exception as e:

        return f"""
        <h2 style='color:red;'>Application Error</h2>
        <hr>
        <b>{e}</b>
        """


# ==========================================
# Analytics Dashboard
# ==========================================

@app.route("/dashboard")
def dashboard():

    total = 36457
    approved = 35841
    rejected = 616

    approval_rate = round(
        (approved / total) * 100,
        2
    )

    accuracies = {

        "Logistic Regression": 98.31,

        "Decision Tree": 97.97,

        "Random Forest": 98.11,

        "XGBoost": 98.20

    }

    return render_template(

        "dashboard.html",

        total=total,

        approved=approved,

        rejected=rejected,

        approval_rate=approval_rate,

        accuracies=accuracies

    )


# ==========================================
# Run Flask
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )
