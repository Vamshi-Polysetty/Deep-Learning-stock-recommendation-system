from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Model # type: ignore
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, LSTM, Dense, Dropout # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore
import os
import io
import base64

app = Flask(__name__)

# Directory for stock data
STOCK_DATA_DIR = "data/"

global df, future_preds, target_scaler 

# Load Fundamental Data
fundamental_df = pd.read_csv("Nifty50_Financial_Data.csv")

def load_stock_data(ticker):
    """
    Load stock data from the corresponding CSV file based on the ticker.
    """
    file_path = os.path.join(STOCK_DATA_DIR, f"{ticker}.csv")
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(by="Date")
        return df
    else:
        return None

def preprocess_data(df):
    """
    Preprocess the stock data for TCN-LSTM model.
    """
    scaler = MinMaxScaler()
    features = df.drop(columns=["Date", "time_idx", "Close","ticker"], errors='ignore')
    df_scaled = scaler.fit_transform(features)

    target_scaler = MinMaxScaler()
    df["Close"] = target_scaler.fit_transform(df[["Close"]])
    return df, df_scaled, target_scaler

def create_sequences(data, target, seq_length=30):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(target[i + seq_length])
    return np.array(X), np.array(y)

def build_tcn_lstm_model(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(64, 3, padding="causal", activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = LSTM(64, return_sequences=True)(x)
    x = LSTM(32)(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.2)(x)
    output = Dense(1)(x)
    model = Model(inputs, output)
    model.compile(optimizer=Adam(0.001), loss="mse", metrics=["mae"])
    return model

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation, reason, fundamental_data, plot_url = None, None, None, None

    if request.method == "POST":
        ticker = request.form["ticker"].upper()

        # Load stock data
        df = load_stock_data(ticker)
        if df is None:
            return render_template("index.html", error=f"Data for {ticker} not found.")

        df, df_scaled, target_scaler = preprocess_data(df)

        # Create sequences
        SEQ_LEN = 30
        train_size = int(len(df) * 0.8)
        train_data = df_scaled[:train_size]
        train_target = df["Close"].values[:train_size]
        test_data = df_scaled[train_size:]
        test_target = df["Close"].values[train_size:]

        X_train, y_train = create_sequences(train_data, train_target, SEQ_LEN)
        X_test, y_test = create_sequences(test_data, test_target, SEQ_LEN)

        # Build and train model
        model = build_tcn_lstm_model((SEQ_LEN, X_train.shape[2]))
        model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test), verbose=0)

        # Predict next 30 days
        last_sequence = X_test[-1].reshape(1, SEQ_LEN, X_test.shape[2])
        future_preds = []
        for _ in range(30):
            pred = model.predict(last_sequence)[0][0]
            future_preds.append(pred)
            last_sequence = np.roll(last_sequence, shift=-1, axis=1)
            last_sequence[0, -1, 0] = pred

        future_preds = target_scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()

        # Fundamental analysis
        fundamental_html = get_fundamental_data(ticker)

        # Generate recommendation
        # recommendation, reason = get_trend_based_recommendation(future_preds)
        recommendation, reason = generate_stock_recommendation(ticker,future_preds,fundamental_df)

        # return render_template("index.html", recommendation=recommendation, reason=reason, fundamental_data=fundamental_html, plot_url=plot_url)
        # return render_template("result.html", recommendation=recommendation, reason=reason, fundamental_data=fundamental_html, plot_url=plot_url)
        return render_template("res.html", recommendation=recommendation, reason=reason)

    return render_template("index.html")

def get_fundamental_data(ticker):
    ticker_ns = f"{ticker}.NS"
    ticker_data = fundamental_df[fundamental_df["Symbol"] == ticker_ns]
    if not ticker_data.empty:
        return ticker_data.drop(columns=["Symbol"]).to_html(classes="table table-striped", index=False)
    return "No fundamental data available."

def get_trend_based_recommendation(predictions):
    trend = np.polyfit(range(len(predictions)), predictions, 1)[0]
    if trend > 0:
        return "Buy", "Stock price is trending upwards."
    elif trend < 0:
        return "Sell", "Stock price is trending downwards."
    return "Hold", "No clear trend detected."



def get_fundamental_strength(symbol, fundamental_df):

    ticker_ns = symbol + ".NS"
    stock_data = fundamental_df[fundamental_df["Symbol"] == ticker_ns].sort_values(by="Date", ascending=False)
    
    if len(stock_data) < 2:
        return "Insufficient data for fundamental analysis.", 0

    latest = stock_data.iloc[0]
    previous = stock_data.iloc[1]

    # Key Financial Indicators
    net_income_growth = latest["Net Income"] > previous["Net Income"]
    revenue_growth = latest["Total Revenue"] > previous["Total Revenue"]
    eps_growth = latest["Diluted EPS"] > previous["Diluted EPS"]
    assets_growth = latest["Total Assets"] > previous["Total Assets"]
    
    roe_latest = latest["Net Income"] / (latest["Total Assets"] - latest["Total Liabilities Net Minority Interest"] + 1e-6)  # Avoid division by zero
    roe_previous = previous["Net Income"] / (previous["Total Assets"] - previous["Total Liabilities Net Minority Interest"] + 1e-6)
    roe_growth = roe_latest > roe_previous

    debt_to_equity_latest = latest["Total Liabilities Net Minority Interest"] / (latest["Total Assets"] - latest["Total Liabilities Net Minority Interest"] + 1e-6)
    debt_to_equity_previous = previous["Total Liabilities Net Minority Interest"] / (previous["Total Assets"] - previous["Total Liabilities Net Minority Interest"] + 1e-6)
    improving_debt_ratio = debt_to_equity_latest < debt_to_equity_previous

    score = sum([net_income_growth, revenue_growth, eps_growth, assets_growth, roe_growth, improving_debt_ratio])
    
    if score >= 5:
        return "Fundamentally Strong: Financial performance has consistently improved.", score
    elif score >= 3:
        return "Moderate Fundamentals: Some improvements seen, but concerns exist.", score
    else:
        return "Weak Fundamentals: Financial performance is declining.", score

def generate_stock_recommendation(symbol, predictions, fundamental_df):
    
    tech_reco, tech_reason = get_trend_based_recommendation(predictions)  # Using trend-based logic now
    fundamental_reason, fundamental_score = get_fundamental_strength(symbol, fundamental_df)

    final_score = (fundamental_score / 6) * 0.3 + (1 if tech_reco == "Buy" else -1 if tech_reco == "Sell" else 0) * 0.7

    # Final Recommendation
    if final_score >= 0.8:
        final_reco = "Buy"
    elif final_score >= 0.4:
        final_reco = "Buy"
    elif final_score <= -0.8:
        final_reco = "Sell"
    elif final_score <= -0.4:
        final_reco = "Sell"
    else:
        final_reco = "Hold"

    reason = f"{tech_reason} {fundamental_reason}"

    return final_reco, reason

# def generate_plot(df, future_preds):
#     # plt.figure(figsize=(10, 5))
#     # plt.plot(df["Date"], df["Close"], label="Actual Close Price", color="blue")
#     # future_dates = pd.date_range(df["Date"].iloc[-1], periods=31, freq="D")[1:]
#     # plt.plot(future_dates, future_preds, label="Predicted Future Price", linestyle="dashed", color="red")
#     # plt.xlabel("Date")
#     # plt.ylabel("Stock Price")
#     # plt.title("Stock Price Prediction")
#     # plt.legend()
#     # plt.tight_layout()

#     # Ensure Date column is in datetime format
#     df["Date"] = pd.to_datetime(df["Date"])

#     # Initialize and fit MinMaxScaler if not already fitted
#     if "Close_original" not in df.columns:
#         target_scaler = MinMaxScaler()
#         target_scaler.fit(df[["Close"]])  # Fit the scaler on actual Close prices

#     # Inverse transform actual Close prices
#     df["Close_original"] = target_scaler.inverse_transform(df[["Close"]])

#     # Generate future dates for predictions
#     future_dates = pd.date_range(start=df["Date"].iloc[-1], periods=31, freq="D")[1:]  # Next 30 days

#     # Ensure future_preds is transformed correctly
#     future_preds = np.array(future_preds).reshape(-1, 1)
#     future_preds_original = target_scaler.inverse_transform(future_preds)

#     # Plot actual vs predicted prices
#     plt.figure(figsize=(12, 6))
#     plt.plot(df["Date"], df["Close_original"], label="Actual Close Prices", color="blue")
#     plt.plot(future_dates, future_preds_original, label="Predicted Close Prices (Next 30 Days)", linestyle="dashed", color="red")

#     # Formatting the plot
#     plt.xlabel("Date")
#     plt.ylabel("Stock Price")
#     plt.title("Stock Price Trend with Future Predictions")
#     plt.legend()
#     plt.xticks(rotation=45)
#     plt.grid(True)

#     # Convert plot to Base64 for Flask rendering
#     img = io.BytesIO()
#     plt.savefig(img, format="png")
#     img.seek(0)
#     plot_url = base64.b64encode(img.getvalue()).decode()

#     plt.close()  # Prevent memory leaks
#     return render_template("plot.html", plot_url=plot_url)



# @app.route("/generate_plots", methods=["POST"])
# def generate_plots(df, future_preds):
#     # global target_scaler

#     symbol = request.form.get("symbol", "TCS.NS")  # Default to TCS if no symbol is provided

#     df["Date"] = pd.to_datetime(df["Date"])

#     # Fit MinMaxScaler if not already fitted
#     if "Close_original" not in df.columns:
#         target_scaler = MinMaxScaler()
#         target_scaler.fit(df[["Close"]])

#     df["Close_original"] = target_scaler.inverse_transform(df[["Close"]])

#     # Generate future dates
#     future_dates = pd.date_range(start=df["Date"].iloc[-1], periods=31, freq="D")[1:]

#     # Convert predictions back to original scale
#     future_preds = np.array(future_preds).reshape(-1, 1)
#     future_preds_original = target_scaler.inverse_transform(future_preds)

#     # Generate stock recommendation
#     recommendation, reason = generate_stock_recommendation(symbol, future_preds_original.flatten(), fundamental_df)

#     # Plot actual vs predicted prices
#     plt.figure(figsize=(12, 6))
#     plt.plot(df["Date"], df["Close_original"], label="Actual Close Prices", color="blue")
#     plt.plot(future_dates, future_preds_original, label="Predicted Close Prices (Next 30 Days)", linestyle="dashed", color="red")

#     # Annotate recommendation
#     plt.text(df["Date"].iloc[-1], df["Close_original"].iloc[-1], f"Recommendation: {recommendation}", fontsize=12, color="black", bbox=dict(facecolor="yellow", alpha=0.5))
    
#     plt.xlabel("Date")
#     plt.ylabel("Stock Price")
#     plt.title(f"Stock Price Trend for {symbol} with Future Predictions")
#     plt.legend()
#     plt.xticks(rotation=45)
#     plt.grid(True)

#     # Convert plot to Base64 for Flask rendering
#     img = io.BytesIO()
#     plt.savefig(img, format="png")
#     img.seek(0)
#     plot_url = base64.b64encode(img.getvalue()).decode()

#     plt.close()

#     # return render_template("index.html", plot_url=plot_url)    
#     return render_template("plot.html", plot_url=plot_url, recommendation=recommendation, reason=reason)


# def generate_plots(df, future_preds):
#     """
#     Generates a stock price prediction plot and converts it to Base64 for rendering in Flask.
#     """
#     df["Date"] = pd.to_datetime(df["Date"])

#     # Fit MinMaxScaler if not already fitted
#     target_scaler = MinMaxScaler()
#     # target_scaler.fit(df[["Close"]])
#     df["Close"] = df["Close"].astype(float)  # Ensure column is float
#     df[["Close"]] = target_scaler.fit_transform(df[["Close"]])


#     # Preserve original close prices
#     # df["Close_original"] = target_scaler.inverse_transform(df[["Close"]])
#     df["Close_original"] = target_scaler.inverse_transform(df[["Close"]])
    

#     # Convert predictions back to original scale
#     future_preds = np.array(future_preds).reshape(-1, 1)
#     future_preds_original = target_scaler.inverse_transform(future_preds)

#     # Generate future dates
#     future_dates = pd.date_range(start=df["Date"].iloc[-1], periods=len(future_preds) + 1, freq="D")[1:]

#     # Generate stock recommendation
#     # recommendation, reason = generate_stock_recommendation(symbol, future_preds_original.flatten())

#     # 📌 Plot actual vs predicted prices
#     plt.figure(figsize=(12, 6))
#     plt.plot(df["Date"], df["Close_original"], label="Actual Close Prices", color="blue")
#     plt.plot(future_dates, future_preds_original, label="Predicted Close Prices (Next 30 Days)", linestyle="dashed", color="red")

#     # Annotate recommendation
#     # plt.text(df["Date"].iloc[-1], df["Close_original"].iloc[-1], 
#     #          fontsize=12, color="black", bbox=dict(facecolor="yellow", alpha=0.5))
    
#     plt.xlabel("Date")
#     plt.ylabel("Stock Price")
#     plt.title(f" Stock Price Trend with Future Predictions")
#     plt.legend()
#     plt.xticks(rotation=45)
#     plt.grid(True)

#     # Convert plot to Base64 for Flask rendering
#     img = io.BytesIO()
#     plt.savefig(img, format="png")
#     img.seek(0)
#     plot_url = base64.b64encode(img.getvalue()).decode()
#     plt.close()

#     return plot_url


def generate_plots(df, future_preds):
    df["Date"] = pd.to_datetime(df["Date"])

    # Ensure MinMaxScaler was fitted
    target_scaler = MinMaxScaler()
    df["Close"] = target_scaler.fit_transform(df[["Close"]])  # Fit the scaler

    # Reverse transformation for actual close prices
    df["Close_original"] = target_scaler.inverse_transform(df[["Close"]])

    # Reverse transformation for predicted future prices
    future_preds = np.array(future_preds).reshape(-1, 1)
    future_preds_original = target_scaler.inverse_transform(future_preds)

    # Generate future dates based on trading days
    future_dates = pd.date_range(start=df["Date"].iloc[-1], periods=31, freq="B")[1:]  # Use business days

    # Plot actual and predicted prices
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Close_original"], label="Actual Close Prices", color="blue")
    plt.plot(future_dates, future_preds_original, label="Predicted Close Prices (Next 30 Days)", linestyle="dashed", color="red")

    # Formatting
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.title("Stock Price Prediction")
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True)

    # Convert to Base64 for Flask rendering
    img = io.BytesIO()
    plt.savefig(img, format="png")
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()

    plt.close()
    return plot_url

# def generate_plots(df, predictions, symbol):
    """
    Generate two plots:
    1. Next 30 days stock price prediction.
    2. Historical stock prices + future trend.
    """
    # Convert predictions back to original scale
    predictions_original = target_scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

    # Generate future dates
    future_dates = pd.date_range(start=df["Date"].iloc[-1], periods=len(predictions) + 1, freq="D")[1:]

    # 1️⃣ Plot Predicted Prices (Next 30 Days)
    plt.figure(figsize=(10, 5))
    plt.plot(range(len(predictions)), predictions_original, label="Predicted Price", color="red")
    plt.xlabel("Days Ahead")
    plt.ylabel("Stock Price")
    plt.title(f"{symbol} Stock Price Prediction for Next 30 Days")
    plt.legend()
    plt.grid()

    # Convert to Base64 for rendering in Flask
    img1 = io.BytesIO()
    plt.savefig(img1, format="png")
    img1.seek(0)
    plot_url1 = base64.b64encode(img1.getvalue()).decode()
    plt.close()

    # 2️⃣ Plot Actual vs Predicted Prices (Historical + Future)
    df["Close_original"] = df["Close"].values  # Preserve original scale
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Close_original"], label="Actual Close Prices", color="blue")
    plt.plot(future_dates, predictions_original, label="Predicted Close Prices", linestyle="dashed", color="red")
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.title(f"{symbol} Stock Price Trend")
    plt.legend()
    plt.grid()

    # Convert to Base64 for rendering in Flask
    img2 = io.BytesIO()
    plt.savefig(img2, format="png")
    img2.seek(0)
    plot_url2 = base64.b64encode(img2.getvalue()).decode()
    plt.close()

    return plot_url1, plot_url2


if __name__ == "__main__":
    app.run(debug=True)
