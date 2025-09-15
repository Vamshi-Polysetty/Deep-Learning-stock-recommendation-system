Stock Price Prediction and Recommendation System
Project Structure

Stock-Recommendation-System/
│
├── app.py
├── data/
│   ├── tcs.csv
│   ├── infy.csv
│   └── (other stock data files)
│
├── Nifty50_financial_data.csv
│
└── templates/
    ├── index.html
    └── res.html

Project Overview
This project is a web-based Stock Recommendation System that predicts future stock prices using a TCN-LSTM hybrid model and generates actionable "Buy", "Sell", or "Hold" recommendations by combining technical analysis and fundamental analysis.

Key Features
Load and preprocess stock data from CSV files.

Create time-series sequences for model training.

Build and train a TCN-LSTM model to predict future stock prices.

Perform fundamental analysis using key financial indicators.

Generate final stock recommendations with weighted technical and fundamental analysis.

User-friendly web interface built with Flask.

Files and Folders
app.py: Main Flask application handling backend logic (model training, prediction, recommendation).

templates/

index.html: Homepage where users input the stock ticker.

res.html: Result page displaying the stock recommendation and reasons.

data/: Contains individual stock data CSV files (e.g., tcs.csv, infy.csv).

Nifty50_financial_data.csv: Dataset containing financial ratios and fundamentals for Nifty50 companies.

How to Run the Project
Install required Python libraries:

pip install flask pandas numpy scikit-learn tensorflow
Run the Flask application:

python app.py
Open your browser and navigate to:

http://127.0.0.1:5000/
Enter a stock ticker (e.g., TCS, INFY) to get predictions and recommendations.

Technologies Used

Flask for the web framework.

TensorFlow/Keras for building the TCN-LSTM model.

scikit-learn for data preprocessing.

pandas and numpy for data handling.

HTML/CSS (Bootstrap) for frontend templates.


