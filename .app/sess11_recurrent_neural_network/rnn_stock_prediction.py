"""
=======================================================================================
Python script to demonstrate Recurrent Neural Networks to predict stock prices
=======================================================================================

This program demonstrates RNN for stock prediction using TensorFlow & Keras.
It showcased how Recurrent nns learn temporel patterns within financial time series data.

The network predicts the next closing stock price using historical prices obtained
from Yahoo Finance

Learning outcomes

1. How sequential data differs from conventional datasets.
2. Why recurrent neural networks are suitable for time series.
3. How historical observations are transformed into input sequences.
4. How stock price prediction is performed using an RNN.
5. How regression models are evaluated using common error metrics.

Requirements:
    matplotlib, numpy, scikit-learn, tensorflow, keras
    Optional: yfinance (if available)
"""

# -----------------------------------------------------------------------
# 0. Import required modules
# -----------------------------------------------------------------------
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.layers import Dense, SimpleRNN
from keras.models import Sequential
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import os
from pathlib import Path

# Suppress warnings for cleaner output demo
warnings.filterwarnings("ignore")

# Try to import yfinance, fall back to alternative if not available
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
    print("Using yfinance for data loading")
except ImportError:
    YFINANCE_AVAILABLE = False
    print("yfinance not available. Using simulated data for demonstration.")
    print("To install yfinance: pip install yfinance")


# -----------------------------------------------------------------------------
# 1. Function to load the dataset
# -----------------------------------------------------------------------------
def load_dataset(
        ticker: str = "NVDA", start_date: str = "2020-01-01", end_date: str = "2025-10-01"
) -> tuple:
    """
    Load stock price data. Uses yfinance if available, otherwise generates
    simulated data for demonstration.
    """
    print(f"\nLoading data for {ticker} from {start_date} to {end_date}...")

    if YFINANCE_AVAILABLE:
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if data.empty:
                raise ValueError(
                    f"No data found for ticker '{ticker}' between {start_date} and {end_date}."
                )
            closing_prices = data["Close"].values.reshape(-1, 1)
            print(f"Successfully loaded {len(closing_prices)} days of data")
        except Exception as e:
            print(f"Error downloading data: {e}")
            print("Falling back to simulated data...")
            closing_prices = generate_simulated_data()
    else:
        print("Generating simulated stock data for demonstration...")
        closing_prices = generate_simulated_data()

    # Normalize the data
    scaler = MinMaxScaler()
    scaled_prices = scaler.fit_transform(closing_prices)
    return scaled_prices, scaler


def generate_simulated_data(n_days: int = 1000) -> np.ndarray:
    """
    Generate simulated stock price data for demonstration purposes.
    """
    np.random.seed(42)

    # Start with a base price
    price = 100.0
    prices = []

    # Generate random walk with some trend and volatility
    for i in range(n_days):
        # Random walk with drift
        change = np.random.normal(0.001, 0.02)  # Mean 0.1% daily return, 2% volatility
        price = price * (1 + change)

        # Add some cyclical patterns
        if i % 50 < 10:  # Periodic small dips
            price = price * 0.99

        prices.append(price)

    return np.array(prices).reshape(-1, 1)


# -----------------------------------------------------------------------------
# 2. Function to create input sequences for time series prediction
# -----------------------------------------------------------------------------
def create_sequences(data: np.ndarray, sequence_length: int = 60) -> tuple:
    """
    Create sequences of historical data for time series prediction.
    """
    x_data = []
    y_data = []

    for index in range(len(data) - sequence_length):
        x_data.append(
            data[
                index: index + sequence_length,
                0,
            ]
        )
        y_data.append(
            data[
                index + sequence_length,
                0,
            ]
        )

    x_data = np.array(x_data)
    y_data = np.array(y_data)

    # Reshape for RNN input: (samples, timesteps, features)
    x_data = x_data.reshape(
        x_data.shape[0],
        x_data.shape[1],
        1,
    )
    return x_data, y_data


# -----------------------------------------------------------------------------
# 3. Function to split the dataset into training and testing sets
# -----------------------------------------------------------------------------
def split_dataset(
        x_data: np.ndarray, y_data: np.ndarray, train_size: float = 0.8
) -> tuple:
    """
    Split data into training and testing sets.
    """
    split_index = int(len(x_data) * train_size)
    x_train = x_data[:split_index]
    x_test = x_data[split_index:]

    y_train = y_data[:split_index]
    y_test = y_data[split_index:]

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")

    return x_train, y_train, x_test, y_test


# -----------------------------------------------------------------------------
# 4. Function to construct a simple recurrent nn
# -----------------------------------------------------------------------------
def build_rnn(sequence_length: int) -> Sequential:
    """
    Build a simple RNN model for time series prediction.
    """
    model = Sequential()

    # First RNN layer with return sequences for stacking
    model.add(SimpleRNN(50, return_sequences=True, input_shape=(sequence_length, 1)))
    # Second RNN layer
    model.add(SimpleRNN(50))
    # Output layer
    model.add(Dense(1))

    model.compile(loss="mse", optimizer="adam")
    return model


# -----------------------------------------------------------------------------
# 5. Function to train the RNN Model
# -----------------------------------------------------------------------------
def train_model(model, x_train, y_train, epochs: int = 20, batch_size: int = 64):
    """
    Train the RNN model.
    """
    print("\nTraining RNN model...")
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        validation_split=0.1
    )
    return history


# -----------------------------------------------------------------------------
# 6. Function to evaluate the RNN Model
# -----------------------------------------------------------------------------
def evaluate_model(model, x_test, y_test, scaler):
    """
    Evaluate the model and calculate error metrics.
    """
    print("\nEvaluating model...")
    predictions = scaler.inverse_transform(model.predict(x_test, verbose=0))
    actual_values = scaler.inverse_transform(y_test.reshape(-1, 1))

    mse = mean_squared_error(actual_values, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual_values, predictions)

    # Display metrics
    print("\n" + "=" * 70)
    print("MODEL EVALUATION METRICS")
    print("=" * 70)
    print(f"Mean Squared Error (MSE):     {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"Mean Absolute Error (MAE):    {mae:.2f}")
    print("=" * 70)

    return actual_values, predictions


# -----------------------------------------------------------------------------
# 7. Function to visualise actual and predicted prices
# -----------------------------------------------------------------------------
def visualise_results(actual_values, predictions, ticker, save_path=None):
    """
    Visualize actual vs predicted stock prices.
    """
    plt.figure(figsize=(12, 8))
    plt.plot(actual_values, label="Actual Price", linewidth=2)
    plt.plot(predictions, label="Predicted Price", linewidth=2, alpha=0.8)
    plt.title(f"{ticker} Stock Price Prediction with RNN", fontsize=14, fontweight='bold')
    plt.xlabel("Trading Days", fontsize=12)
    plt.ylabel("Closing Price (USD)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")

    plt.show()


def plot_training_history(history, save_path=None):
    """
    Plot training and validation loss.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Training History', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Training history saved to {save_path}")

    plt.show()


# -----------------------------------------------------------------------------
# 8. Main execution function
# -----------------------------------------------------------------------------
def main() -> None:
    # Configuration
    ticker = "NVDA"
    sequence_length = 60
    train_size = 0.8
    epochs = 20
    batch_size = 64

    # Create results directory
    results_dir = Path("../files/results/rnn_stock_prediction")
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("RECURRENT NEURAL NETWORK - STOCK PRICE PREDICTION")
    print("=" * 70)
    print(f"Ticker:                     {ticker}")
    print(f"Sequence Length:            {sequence_length}")
    print(f"Training/Test Split:        {train_size:.0%} / {1-train_size:.0%}")
    print(f"Epochs:                     {epochs}")
    print(f"Batch Size:                 {batch_size}")
    print(f"Architecture:               Simple RNN (2 layers, 50 units each)")
    print("=" * 70)

    try:
        # 1. Load and prepare data
        scaled_prices, scaler = load_dataset(ticker=ticker)

        # 2. Create sequences
        x_data, y_data = create_sequences(scaled_prices, sequence_length)
        print(f"\nSequence data shape: {x_data.shape}")

        # 3. Split data
        x_train, y_train, x_test, y_test = split_dataset(x_data, y_data, train_size)

        # 4. Build model
        model = build_rnn(sequence_length)
        print("\nModel Architecture:")
        model.summary()

        # 5. Train model
        history = train_model(model, x_train, y_train, epochs, batch_size)

        # 6. Plot training history
        plot_training_history(history, results_dir / "training_history.png")

        # 7. Evaluate model
        actual_values, predictions = evaluate_model(model, x_test, y_test, scaler)

        # 8. Visualize results
        visualise_results(
            actual_values,
            predictions,
            ticker,
            results_dir / "prediction_results.png"
        )

        # 9. Save predictions to CSV
        results_df = pd.DataFrame({
            'Actual': actual_values.flatten(),
            'Predicted': predictions.flatten(),
            'Error': actual_values.flatten() - predictions.flatten()
        })
        results_df.to_csv(results_dir / 'predictions.csv', index=False)
        print(f"Predictions saved to {results_dir / 'predictions.csv'}")

        print("\n" + "=" * 70)
        print("DEMO COMPLETED SUCCESSFULLY")
        print("=" * 70)

    except Exception as e:
        print(f"\nError in execution: {e}")
        print("Please check your data source and try again.")


# -----------------------------------------------------------------------------
# 9. Run the script
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    main()