
from pathlib import Path
import logging

import pandas as pd
from flask import Flask, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =====================================================
# 1. FLASK CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["SECRET_KEY"] = "customer-churn-project-secret"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =====================================================
# 2. DATASET CONFIGURATION
# =====================================================

DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =====================================================
# 3. DROPDOWN OPTIONS
# =====================================================

FORM_OPTIONS = {

    "gender": ["Female", "Male"],

    "Partner": ["Yes", "No"],

    "Dependents": ["Yes", "No"],

    "PhoneService": ["Yes", "No"],

    "MultipleLines": [
        "Yes",
        "No",
        "No phone service"
    ],

    "InternetService": [
        "DSL",
        "Fiber optic",
        "No"
    ],

    "OnlineSecurity": [
        "Yes",
        "No",
        "No internet service"
    ],

    "OnlineBackup": [
        "Yes",
        "No",
        "No internet service"
    ],

    "DeviceProtection": [
        "Yes",
        "No",
        "No internet service"
    ],

    "TechSupport": [
        "Yes",
        "No",
        "No internet service"
    ],

    "StreamingTV": [
        "Yes",
        "No",
        "No internet service"
    ],

    "StreamingMovies": [
        "Yes",
        "No",
        "No internet service"
    ],

    "Contract": [
        "Month-to-month",
        "One year",
        "Two year"
    ],

    "PaperlessBilling": [
        "Yes",
        "No"
    ],

    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}


# =====================================================
# 4. LOAD DATASET
# =====================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + ["Churn"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    # Convert TotalCharges into numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Convert Churn into binary values
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    df = df.dropna(subset=["Churn"])

    df["Churn"] = df["Churn"].astype(int)

    return df


# =====================================================
# 5. PREPROCESSING
# =====================================================

def create_model():

    numeric_transformer = Pipeline(steps=[

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    categorical_transformer = Pipeline(steps=[

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )

    ])

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),

            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )

        ]

    )

    # Random Forest Model

    model = Pipeline(steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            RandomForestClassifier(

                n_estimators=300,

                random_state=42,

                class_weight="balanced",

                min_samples_split=5,

                n_jobs=-1

            )
        )

    ])

    return model


# =====================================================
# 6. TRAIN MACHINE LEARNING MODEL
# =====================================================

df = load_dataset()

X = df[FEATURES]

y = df["Churn"]

model = create_model()

model.fit(X, y)

logger.info("Model training completed successfully.")

logger.info("Dataset shape: %s", df.shape)


# =====================================================
# 7. CREATE CUSTOMER INPUT
# =====================================================

def create_customer_input(form):

    customer_data = {}

    # Numerical features

    try:

        senior_citizen = int(
            form.get("SeniorCitizen", "")
        )

        tenure = int(
            form.get("tenure", "")
        )

        monthly_charges = float(
            form.get("MonthlyCharges", "")
        )

        total_charges = float(
            form.get("TotalCharges", "")
        )

    except (ValueError, TypeError):

        raise ValueError(
            "Please enter valid numerical values."
        )

    if senior_citizen not in [0, 1]:
        raise ValueError("Senior Citizen must be 0 or 1.")

    if not 0 <= tenure <= 72:
        raise ValueError("Tenure must be between 0 and 72.")

    if monthly_charges < 0 or total_charges < 0:
        raise ValueError("Charges cannot be negative.")

    customer_data["SeniorCitizen"] = senior_citizen

    customer_data["tenure"] = tenure

    customer_data["MonthlyCharges"] = monthly_charges

    customer_data["TotalCharges"] = total_charges

    # Categorical features

    for field, allowed_values in FORM_OPTIONS.items():

        value = form.get(field, "")

        if value not in allowed_values:

            raise ValueError(
                f"Invalid selection for {field}."
            )

        customer_data[field] = value

    # Create DataFrame with correct feature order

    input_df = pd.DataFrame(
        [customer_data],
        columns=FEATURES
    )

    return input_df


# =====================================================
# 8. HOME PAGE
# =====================================================

@app.route("/", methods=["GET"])
def home():

    return render_template(

        "index.html",

        options=FORM_OPTIONS,

        result=None,

        probability=None,

        error=None,

        form_data={}

    )


# =====================================================
# 9. CUSTOMER CHURN PREDICTION
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get customer details

        customer_df = create_customer_input(
            request.form
        )

        logger.info(
            "Input shape: %s",
            customer_df.shape
        )

        # Predict customer churn

        prediction = int(
            model.predict(customer_df)[0]
        )

        # Calculate churn probability

        probabilities = model.predict_proba(
            customer_df
        )[0]

        classes = list(model.classes_)

        churn_index = classes.index(1)

        churn_probability = float(
            probabilities[churn_index] * 100
        )

        # Prediction result

        if prediction == 1:

            result = "Customer is likely to churn"

        else:

            result = "Customer is unlikely to churn"

        logger.info(
            "Prediction: %s",
            result
        )

        logger.info(
            "Churn Probability: %.2f%%",
            churn_probability
        )

        return render_template(

            "index.html",

            options=FORM_OPTIONS,

            result=result,

            probability=round(
                churn_probability, 2
            ),

            error=None,

            form_data=request.form

        )

    except ValueError as exc:

        logger.warning(
            "Input validation error: %s",
            exc
        )

        return render_template(

            "index.html",

            options=FORM_OPTIONS,

            result=None,

            probability=None,

            error=str(exc),

            form_data=request.form

        )

    except Exception as exc:

        logger.exception(
            "Prediction failed"
        )

        return render_template(

            "index.html",

            options=FORM_OPTIONS,

            result=None,

            probability=None,

            error="Prediction failed. Please check the application logs.",

            form_data=request.form

        )


# =====================================================
# 10. RUN FLASK APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )
