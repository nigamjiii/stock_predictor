# Stock Predictor

This project predicts stock price movements for multiple companies (AAPL, GOOG, TSLA) using machine learning models. It fetches historical stock data, engineers features, trains models, and visualizes results.

## Project Structure

- `main.py` — Main script for data processing, feature engineering, model training, and evaluation.
- `seeder.py` — Script to download stock data using yfinance and save it as a CSV file.
- `requirements.txt` — List of required Python packages.
- `dataset/stocks_dataset.csv` — Dataset containing historical stock prices for selected tickers.
- `.venv/` — Python virtual environment (recommended for package isolation).

## Setup Instructions

1. **Clone the repository** (if applicable) and navigate to the project folder.
2. **Create and activate a virtual environment**:
   ```zsh
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```zsh
   pip install -r requirements.txt
   ```
4. **Download stock data** (optional, if you want fresh data):
   ```zsh
   python seeder.py
   ```
   This will create `dataset/stocks_dataset.csv` with data for AAPL, GOOG, and TSLA.

## Usage

1. **Run the main script**:
   ```zsh
   python main.py
   ```
   - The script will:
     - Load the dataset
     - Engineer features
     - Train three models: Logistic Regression, SVC (Poly Kernel), and XGBoost
     - Print ROC AUC scores for training and validation sets
     - Plot confusion matrices for each model
   - You can change the ticker (e.g., to "AAPL" or "TSLA") in `main.py` to analyze a different stock.

## Customization

- **Add more tickers**: Edit the `tickers` list in `seeder.py` and rerun the script.
- **Change analysis period**: Adjust the `start` and `end` dates in `seeder.py`.
- **Feature engineering**: Modify or add features in `main.py` for improved predictions.

## Requirements

- Python 3.12+
- See `requirements.txt` for all required packages:
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - xgboost
  - yfinance

## Output

- ROC AUC scores for each model
- Confusion matrix heatmaps for model predictions

## License

This project is for educational purposes. Please check individual package licenses for commercial use.
