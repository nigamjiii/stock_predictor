import yfinance as yf

# Download multiple tickers
tickers = ["AAPL", "GOOG", "TSLA"]
data = yf.download(tickers, start="2015-01-01", end="2025-01-01")

# Flatten multi-level columns
data.columns = ['_'.join(col).strip() for col in data.columns.values]

# Reset index so Date becomes a column
data = data.reset_index()

# Save to CSV
data.to_csv("./dataset/stocks_dataset.csv", index=False)

print("✅ Data saved to stocks_dataset.csv")
