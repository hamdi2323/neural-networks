"""
==================================================================================
Python script to demonstrate Feedforward Neural Networks for Maize yield prediction
=================================================================================
This program demonstrates how rainfall and temperature data can be used to predict maize yield
using a Feedforward Neural Network (FNN).

Machine Learning Workflow:

1. Load maize dataset
2. Validate dataset structure
3. Perform exploratory analysis
4. Prepare features and target
5. Split data into training, validation and testing datasets
6. Scale feature values
7. Train Feedforward Neural Network
8. Evaluate performance
9. Generate predictions
10. Visualise results
11. Save output figures

Input:
files/rainfall_temp_vs_yield.csv

Outputs:
results/correlation_matrix.png
results/training_history.png
results/actual_vs_predicted.png
results/residual_plot.png

Requirements:
        pip install matplotlib numpy pandas seaborn scikit-learn

Author: Xamdi Salaad
Date: 15 June 2026

"""
#---------------------------------------------------------
#0. Import the required modules
#--------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

#---------------------------------------------------------
#1. Constants
#--------------------------------------------------------
DATA_FILE = Path("../files/rainfall_temp_vs_yield.csv")
RESULTS_DIR = Path("../results/")
RANDOM_STATE = 42

# Fixed: Changed 'Yeild' to 'Yield' to match CSV file
REQUIRED_COLUMNS = [
    "ID",
    "Rain_M1",
    "Temp_M1",
    "Rain_M2",
    "Temp_M2",
    "Rain_M3",
    "Temp_M3",
    "Rain_M4",
    "Temp_M4",
    "Yield",  # Changed from "Yeild" to "Yield"
]

#---------------------------------------------------------
#2. Functions
#--------------------------------------------------------
def load_dataset() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset file not found: \n{DATA_FILE.resolve()}")

    df = pd.read_csv(DATA_FILE)

    # Print column names for debugging
    print(f"Columns found in CSV: {list(df.columns)}")

    if df.empty:
        raise ValueError("Dataset file empty")
    return df

def validate_dataset(df: pd.DataFrame) -> None:
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Fixed: Changed 'Yeild' to 'Yield'
    if df['Yield'].isnull().all():
        raise ValueError("All yield values are missing")

def create_correlations_matrix(df: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 8))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="YlGnBu",
        fmt=".2f",
    )
    plt.title("Correlation Matrix")
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "correlation_matrix.png", dpi=300)
    plt.close()

def prepare_data(
        df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()

    df['Total_Rainfall'] = (
        df['Rain_M1']
        + df['Rain_M2']
        + df['Rain_M3']
        + df['Rain_M4']
    )

    df['Average_Temperature'] = (
        df[['Temp_M1', 'Temp_M2', 'Temp_M3', 'Temp_M4']]
    ).mean(axis=1)

    feature_columns = [
        "Rain_M1",
        "Temp_M1",
        "Rain_M2",
        "Temp_M2",
        "Rain_M3",
        "Temp_M3",
        "Rain_M4",
        "Temp_M4",
        "Total_Rainfall",
        "Average_Temperature",
    ]

    x = df[feature_columns]
    # Fixed: Changed 'Yeild' to 'Yield'
    y = df['Yield']

    return x, y

def build_model() -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        max_iter=1,
        warm_start=True,
        random_state=RANDOM_STATE,
    )

def train_model(
        model: MLPRegressor,
        x_train: np.ndarray,
        y_train: pd.Series,
        x_validation: np.ndarray,
        y_validation: pd.Series,
        epochs: int = 200
) -> tuple[MLPRegressor, list[float], list[float]]:
    train_losses = []
    validation_losses = []

    for epoch in range(epochs):
        model.fit(x_train, y_train)

        train_predictions = model.predict(x_train)
        validation_predictions = model.predict(x_validation)

        train_loss = mean_squared_error(y_train, train_predictions)
        validation_loss = mean_squared_error(y_validation, validation_predictions)

        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch {epoch + 1:3d}/{epochs} |"
                f"Train Loss: {train_loss:.3f} |"
                f"Validation Loss: {validation_loss:.3f}"
            )

    return model, train_losses, validation_losses

def evaluate_model(
        model: MLPRegressor,
        x_test: np.ndarray,
        y_test: pd.Series,
) -> tuple:
    predictions = model.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return mae, rmse, r2, predictions

def plot_training_history(
        train_losses: list[float],
        validation_losses: list[float],
) -> None:
    plt.figure(figsize=(12, 8))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(validation_losses, label="Validation Loss")

    plt.title("Training History")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "training_history.png", dpi=300)
    plt.close()

def plot_actual_vs_predictions(
        actual: pd.Series,
        predicted: np.ndarray,
) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.8)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--"
    )
    plt.title("Actual vs Predicted Yield")
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=300)
    plt.close()

def plot_residuals(
        actual: pd.Series,
        predicted: np.ndarray,
) -> None:
    residuals = actual - predicted

    plt.figure(figsize=(8, 6))

    plt.scatter(predicted, residuals, alpha=0.8)
    plt.axhline(
        y=0,
        linestyle="--",
    )
    plt.title("Residuals")
    plt.xlabel("Predicted Yield")
    plt.ylabel("Residuals")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "residuals.png", dpi=300)
    plt.close()

# ---------------------------------------------------------
# 3. Main Execution Function
#--------------------------------------------------------
def main() -> None:
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        print("Loading dataset...")
        df = load_dataset()

        print("Validating dataset...")
        validate_dataset(df)

        print("Handling missing values...")
        df = df.dropna()

        print("Creating correlation matrix...")
        create_correlations_matrix(df)

        print("Preparing features...")
        x, y = prepare_data(df)

        print("Splitting dataset...")
        # Split into train+temp (70%) and test (30%)
        x_train, x_temp, y_train, y_temp = train_test_split(
            x,
            y,
            test_size=0.3,
            random_state=RANDOM_STATE,
        )
        # Split temp into validation (15%) and test (15%)
        x_validation, x_test, y_validation, y_test = train_test_split(
            x_temp,
            y_temp,
            test_size=0.5,
            random_state=RANDOM_STATE,
        )

        print("Scaling features...")
        scaler = StandardScaler()

        x_train_scaled = scaler.fit_transform(x_train)
        x_validation_scaled = scaler.transform(x_validation)
        x_test_scaled = scaler.transform(x_test)

        print("Building neural network...")
        model = build_model()

        print("Training neural network...")
        model, train_losses, validation_losses = train_model(
            model,
            x_train_scaled,
            y_train,
            x_validation_scaled,
            y_validation,
            epochs=200
        )

        print("Evaluating model...")
        mae, rmse, r2, predictions = evaluate_model(
            model,
            x_test_scaled,
            y_test,
        )

        print("Generating visualizations...")
        plot_training_history(train_losses, validation_losses)
        plot_actual_vs_predictions(y_test, predictions)
        plot_residuals(y_test, predictions)

        print("\n------------------------------------------------")
        print("MAIZE YIELD PREDICTION RESULTS")
        print("-------------------------------------------------\n")

        print(f"Training Records: {len(x_train)}")
        print(f"Validation Records: {len(x_validation)}")
        print(f"Testing Records: {len(x_test)}")
        print(f"\nMAE (Mean Absolute Error): {mae:.4f}")
        print(f"RMSE (Root Mean Square Error): {rmse:.4f}")
        print(f"R² (R-squared Score): {r2:.4f}")
        print(f"\nOutput files saved to: {RESULTS_DIR.resolve()}")
        print("\nEnd of DEMONSTRATION")

    except Exception as error:
        print(f"\nError:\n{error}")

#---------------------------------------------------------
#4. Run the script by invoking its main function
#--------------------------------------------------------
if __name__ == "__main__":
    main()