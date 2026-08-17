"""
================================================================================
 HEART DISEASE PREDICTION SYSTEM  (SINGLE-FILE VERSION + MATPLOTLIB GRAPHS)
================================================================================
 Disease being predicted : HEART DISEASE
 Dataset                 : heart.csv (Cleveland Heart Disease dataset)

 This single file contains BOTH project modules, combined for convenience:

   DATA ENGINE : DATA PREPROCESSING & MACHINE LEARNING MODEL ENGINE
              - loads & cleans the dataset
              - trains 6 ML algorithms (Logistic Regression, KNN, Decision
                Tree, Random Forest, SVM, Naive Bayes)
              - evaluates each with Accuracy / Precision / Recall / F1
              - picks the best model and saves it (+ scaler) to /models
              - shows a matplotlib graph of the target class balance

   PREDICTION ENGINE : PREDICTION SYSTEM & MENU (SWITCH-CASE) INTERFACE
              - loads the saved model/scaler
              - menu-driven interface using Python's match-case (switch
                statement equivalent):
                    1. View dataset / project info
                    2. View model accuracy report (table + matplotlib chart)
                    3. Predict disease for a new patient (+ matplotlib chart
                       of the predicted probability)
                    4. View confusion matrix graph for the best model
                    5. Exit
              - asks the user CATEGORICAL (plain word) questions and turns
                them into numbers before giving them to the model

 NOTE: This is the plain console (text-menu) version. Graphs pop up in their
 own matplotlib window - close that window to go back to the menu.

 HOW TO RUN:
   1. pip install pandas numpy scikit-learn matplotlib
   2. python heart_disease_prediction_system.py
      -> On first run it trains the model automatically (Data Engine), then
         opens the menu (Prediction Engine). On later runs it reuses the saved model.
================================================================================
"""


import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# SHARED CONFIG / CONSTANTS
# --------------------------------------------------------------------------
DATA_PATH = "heart.csv"
MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
REPORT_PATH = "models/model_report.json"

FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET_COLUMN = "target"

# These dictionaries turn plain-word answers into the numbers the model needs.
# The wording on the LEFT is what the user sees (kept simple, everyday language).
SEX_MAP = {
    "male": 1,
    "female": 0,
}
YES_NO_MAP = {
    "yes": 1,
    "no": 0,
}
CP_MAP = {
    "sharp chest pain during activity": 0,
    "chest pain not related to activity": 1,
    "chest discomfort, not heart-related": 2,
    "no chest pain": 3,
}
RESTECG_MAP = {
    "normal": 0,
    "mild heart rhythm issue": 1,
    "possible thickened heart muscle": 2,
}
SLOPE_MAP = {
    "heart rate improved during exercise": 0,
    "heart rate stayed about the same": 1,
    "heart rate got worse during exercise": 2,
}
THAL_MAP = {
    "normal blood flow": 1,
    "permanent blood flow issue": 2,
    "temporary blood flow issue": 3,
}


# ============================================================================
# DATA ENGINE: DATA PREPROCESSING & MACHINE LEARNING MODEL ENGINE
# ============================================================================

def load_data(path=DATA_PATH):
    """Load the CSV dataset into a pandas DataFrame."""
    df = pd.read_csv(path)
    print(f"[Data Engine] Dataset loaded successfully -> shape = {df.shape}")
    return df


def explore_data(df):
    """Print a short exploratory summary of the dataset, plus a quick graph."""
    print("\n--- Dataset Info ---")
    print(df.info())
    print("\n--- Missing values per column ---")
    print(df.isnull().sum())
    print("\n--- Target class balance ---")
    print(df[TARGET_COLUMN].value_counts())
    print("\n--- Basic statistics ---")
    print(df.describe())

    plot_target_balance(df)


def plot_target_balance(df):
    """Bar chart showing how many patients do/don't have heart disease."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["No Disease" if idx == 0 else "Heart Disease" for idx in counts.index]

    plt.figure(figsize=(5, 4))
    plt.bar(labels, counts.values, color=["#2e7d32", "#c62828"])
    plt.title("Target Class Balance")
    plt.ylabel("Number of Patients")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 0.5, str(v), ha="center")
    plt.tight_layout()
    print("\n[Graph] Close the chart window to continue...")
    plt.show()


def clean_data(df):
    """
    Basic cleaning:
      - Drop exact duplicate rows
      - Fill any missing numeric values with the column median (
        this particular dataset has none, but real-world data usually does)
    """
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"[Data Engine] Removed {before - after} duplicate rows.")

    if df.isnull().sum().sum() > 0:
        df = df.fillna(df.median(numeric_only=True))
        print("[Data Engine] Filled missing values with column median.")
    else:
        print("[Data Engine] No missing values found.")

    return df


def split_and_scale(df):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"[Data Engine] Training samples: {len(X_train)}  |  Testing samples: {len(X_test)}")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def get_models():
    """Return a dictionary of the ML algorithms we want to compare."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42),
        "Naive Bayes": GaussianNB(),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Train every model in get_models(), evaluate it on the test set,
    and return a results dictionary + the fitted model objects.
    """
    models = get_models()
    results = {}
    fitted_models = {}

    print("\n--- Training & Evaluating Models ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        cm = confusion_matrix(y_test, preds).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,
        }
        fitted_models[name] = model

        print(f"{name:25s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

    return results, fitted_models


def pick_best_model(results, fitted_models):
    """Choose the model with the highest F1-score (good for balanced view of precision+recall)."""
    best_name = max(results, key=lambda name: results[name]["f1_score"])
    print(f"\n[Data Engine] BEST MODEL SELECTED -> {best_name}  "
          f"(F1-score = {results[best_name]['f1_score']})")
    return best_name, fitted_models[best_name]


def save_artifacts(best_name, best_model, scaler, results):
    os.makedirs("models", exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    report = {
        "best_model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "all_results": results,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\n[Data Engine] Saved model      -> {MODEL_PATH}")
    print(f"[Data Engine] Saved scaler     -> {SCALER_PATH}")
    print(f"[Data Engine] Saved report     -> {REPORT_PATH}")


def run_training_pipeline():
    """DATA ENGINE main pipeline: load -> explore -> clean -> train -> save."""
    print("=" * 70)
    print(" DATA ENGINE: DATA PREPROCESSING & MODEL TRAINING PIPELINE")
    print("=" * 70)

    df = load_data()
    explore_data(df)
    df = clean_data(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    results, fitted_models = train_and_evaluate(X_train, X_test, y_train, y_test)
    best_name, best_model = pick_best_model(results, fitted_models)
    save_artifacts(best_name, best_model, scaler, results)

    print("\n[Data Engine] Pipeline complete. Prediction Engine can now load the saved model.")


# ============================================================================
# PREDICTION ENGINE: PREDICTION SYSTEM & MENU (SWITCH-CASE) INTERFACE
# ============================================================================

def load_artifacts():
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        with open(REPORT_PATH, "r") as f:
            report = json.load(f)
        return model, scaler, report
    except FileNotFoundError:
        print("\n[Prediction Engine] ERROR: Trained model not found.")
        print("Please run Data Engine first to train and save the model.\n")
        return None, None, None


def show_dataset_info(report):
    print("\n--- Project Info ---")
    print("Disease predicted : Heart Disease")
    print("Features used     :", ", ".join(report["feature_columns"]))
    print("Best model chosen :", report["best_model_name"])


def show_model_report(report):
    print("\n--- Model Comparison (trained in Data Engine) ---")
    print(f"{'Model':25s}{'Accuracy':>10s}{'Precision':>11s}{'Recall':>9s}{'F1-score':>10s}")
    for name, scores in report["all_results"].items():
        print(f"{name:25s}{scores['accuracy']:>10.4f}{scores['precision']:>11.4f}"
              f"{scores['recall']:>9.4f}{scores['f1_score']:>10.4f}")
    print(f"\n>> Model currently used for prediction: {report['best_model_name']}")

    plot_model_comparison(report["all_results"])


def plot_model_comparison(all_results):
    """Grouped bar chart comparing Accuracy / Precision / Recall / F1 across all models."""
    names = list(all_results.keys())
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score"]

    x = np.arange(len(names))
    width = 0.2

    plt.figure(figsize=(9, 5))
    for i, metric in enumerate(metrics):
        values = [all_results[name][metric] for name in names]
        plt.bar(x + (i - 1.5) * width, values, width, label=metric_labels[i])

    plt.xticks(x, names, rotation=20, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    print("\n[Graph] Close the chart window to continue...")
    plt.show()


def plot_confusion_matrix_for_best_model(report):
    """Heatmap-style plot of the best model's confusion matrix."""
    best_name = report["best_model_name"]
    cm = np.array(report["all_results"][best_name]["confusion_matrix"])

    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks([0, 1], ["No Disease", "Heart Disease"])
    plt.yticks([0, 1], ["No Disease", "Heart Disease"])
    plt.colorbar()

    # Write the counts on top of each cell
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black",
                      fontsize=14, fontweight="bold")

    plt.tight_layout()
    print("\n[Graph] Close the chart window to continue...")
    plt.show()


def ask_choice(question, options_map):
    """
    Show the user a list of word choices, and return the matching number.
    Example: asks "Male / Female" and returns 1 or 0.
    """
    options = list(options_map.keys())
    print(f"\n{question}")
    for i, option in enumerate(options, start=1):
        print(f"   {i}. {option.title()}")

    while True:
        choice = input("Enter option number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            selected_word = options[int(choice) - 1]
            return options_map[selected_word]
        print("Invalid choice, please enter a valid option number.")


def ask_number(question):
    """Ask the user for a plain number and validate it."""
    while True:
        value = input(f"{question}: ").strip()
        try:
            return float(value)
        except ValueError:
            print("Please enter a valid number.")


def collect_patient_data():
    """Ask the user all questions and build one row of data for the model."""
    print("\n--- Enter Patient Details ---")
    print("(If you're not sure about a value, check a recent medical report or ask a doctor.)")

    age = ask_number("Patient's age (in years)")
    sex = ask_choice("Sex:", SEX_MAP)
    cp = ask_choice("What kind of chest pain does the patient have?", CP_MAP)
    trestbps = ask_number("Resting blood pressure (normal is around 120)")
    chol = ask_number("Cholesterol level (normal is around 200)")
    fbs = ask_choice("Is the patient's blood sugar high after fasting (over 120)?", YES_NO_MAP)
    restecg = ask_choice("Resting heart test (ECG) result:", RESTECG_MAP)
    thalach = ask_number("Highest heart rate reached during exercise")
    exang = ask_choice("Does exercise cause the patient chest pain?", YES_NO_MAP)
    oldpeak = ask_number(
        "Heart stress test score (a number from a doctor's exercise ECG test, "
        "usually between 0 and 4)"
    )
    slope = ask_choice("During peak exercise, how did the patient's heart rate change?", SLOPE_MAP)
    ca = ask_number("Number of major blood vessels found blocked (0 to 4)")
    thal = ask_choice("Blood flow test (thalassemia) result:", THAL_MAP)

    patient = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                              thalach, exang, oldpeak, slope, ca, thal]],
                            columns=FEATURE_COLUMNS)
    return patient


def plot_prediction_probability(probability):
    """Simple bar chart showing probability of disease vs. no disease for one patient."""
    no_disease = 100 - probability

    plt.figure(figsize=(5, 4))
    bars = plt.bar(["No Disease", "Heart Disease"], [no_disease, probability],
                    color=["#2e7d32", "#c62828"])
    plt.ylim(0, 100)
    plt.ylabel("Probability (%)")
    plt.title("Predicted Probability")
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 1, f"{height:.1f}%", ha="center")
    plt.tight_layout()
    print("\n[Graph] Close the chart window to continue...")
    plt.show()


def predict_new_patient(model, scaler, report):
    patient_data = collect_patient_data()
    patient_scaled = scaler.transform(patient_data)

    prediction = model.predict(patient_scaled)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(patient_scaled)[0][1] * 100
    else:
        probability = None

    print("\n--- Prediction Result ---")
    if prediction == 1:
        print("Result: The model predicts the patient LIKELY HAS heart disease.")
    else:
        print("Result: The model predicts the patient is UNLIKELY to have heart disease.")

    if probability is not None:
        print(f"Estimated probability of heart disease: {probability:.2f}%")

    print(f"(Prediction made using: {report['best_model_name']})")

    if probability is not None:
        plot_prediction_probability(probability)


def main_menu():
    """PREDICTION ENGINE main entry point: the menu-driven interface."""
    model, scaler, report = load_artifacts()
    if model is None:
        return  # can't continue without a trained model

    while True:
        print("\n" + "=" * 55)
        print("   HEART DISEASE PREDICTION SYSTEM - MAIN MENU")
        print("=" * 55)
        print("1. View Dataset / Project Info")
        print("2. View Model Accuracy Report (table + graph)")
        print("3. Predict Disease for a New Patient")
        print("4. View Confusion Matrix Graph (best model)")
        print("5. Exit")

        choice = input("Enter your choice (1-5): ").strip()

        # ---- SWITCH STATEMENT ----
        match choice:
            case "1":
                show_dataset_info(report)
            case "2":
                show_model_report(report)
            case "3":
                predict_new_patient(model, scaler, report)
            case "4":
                plot_confusion_matrix_for_best_model(report)
            case "5":
                print("\nExiting... Thank you for using the Heart Disease Prediction System!")
                break
            case _:
                print("\nInvalid choice! Please enter a number between 1 and 5.")



def ensure_model_exists():
    """If no trained model exists yet, train one automatically first."""
    if not os.path.exists(MODEL_PATH):
        print("No trained model found yet. Training the model now (Data Engine)...\n")
        run_training_pipeline()
        print("\nTraining complete! Launching the prediction system...\n")


if __name__ == "__main__":
    ensure_model_exists()
    main_menu()
