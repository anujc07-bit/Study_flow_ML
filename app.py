
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "productivity_model.pkl"

try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data["model"]
    features = model_data["features"]
except FileNotFoundError:
    print("Model not found! Run python train_model.py first.")
    raise SystemExit


def get_input(message, minimum, maximum, integer=False):
    while True:
        try:
            value = input(message).strip()

            if not value:
                print("Input cannot be empty.")
                continue

            value = int(value) if integer else float(value)

            if not minimum <= value <= maximum:
                print(f"Enter a value between {minimum} and {maximum}.")
                continue

            return value

        except ValueError:
            print("Please enter a valid number.")


def predict_productivity():
    print("\n--- ENTER YOUR STUDY DETAILS ---")

    data = {
        "sleep_hours": get_input("Sleep hours (3-12): ", 3, 12),
        "study_hours": get_input("Study hours (0-12): ", 0, 12),
        "mobile_usage_hours": get_input("Mobile usage hours (0-8): ", 0, 8),
        "energy_level": get_input("Energy level (1-10): ", 1, 10, True),
        "subject_difficulty": get_input("Subject difficulty (1-5): ", 1, 5, True),
        "breaks_taken": get_input("Number of breaks (0-10): ", 0, 10, True),
        "distractions": get_input("Number of distractions (0-15): ", 0, 15, True)
    }

    user_data = pd.DataFrame([data], columns=features)

    prediction = float(model.predict(user_data)[0])
    prediction = max(0, min(100, prediction))

    if prediction >= 75:
        level = "HIGH"
    elif prediction >= 50:
        level = "MODERATE"
    else:
        level = "NEEDS IMPROVEMENT"

    print("\n========== PREDICTION RESULT ==========")
    print(f"Productivity Score: {prediction:.2f}/100")
    print(f"Productivity Level: {level}")

    print("\nSuggestions:")

    if data["sleep_hours"] < 7:
        print("- Try maintaining a consistent sleep schedule.")

    if data["mobile_usage_hours"] > 2:
        print("- Reduce mobile usage during study sessions.")

    if data["energy_level"] <= 4:
        print("- Consider taking a short rest.")

    if data["distractions"] >= 6:
        print("- Choose a quieter study environment.")

    if data["breaks_taken"] == 0 and data["study_hours"] >= 2:
        print("- Include short breaks during longer study sessions.")

    print("=======================================")


def show_performance():
    print("\n========== MODEL PERFORMANCE ==========")
    print(f"MAE: {model_data['mae']:.2f}")
    print(f"MSE: {model_data['mse']:.2f}")
    print(f"RMSE: {model_data['rmse']:.2f}")
    print(f"R2 Score: {model_data['r2']:.3f}")
    print("=======================================")


def show_coefficients():
    print("\n========== LINEAR REGRESSION COEFFICIENTS ==========")

    for feature, coefficient in zip(features, model.coef_):
        print(f"{feature:<25} {coefficient: .4f}")

    print(f"\nIntercept: {model.intercept_:.4f}")
    print("\nCoefficients describe the fitted linear relationship.")
    print("They do not prove that a feature causes productivity changes.")
    print("====================================================")


def main():
    while True:
        print("\n" + "=" * 45)
        print("              FOCUSFLOW")
        print("       Linear Regression Model")
        print("=" * 45)

        print("1. Predict Productivity")
        print("2. View Model Performance")
        print("3. View Regression Coefficients")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":
            predict_productivity()

        elif choice == "2":
            show_performance()

        elif choice == "3":
            show_coefficients()

        elif choice == "4":
            print("\nThank you for using FocusFlow!")
            break

        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()
