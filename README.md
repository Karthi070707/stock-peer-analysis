# 📈 Stock Peer Analysis Dashboard (Streamlit + YFinance)

A fully interactive **Stock Peer Analysis Dashboard** built using **Streamlit**, **Python**, **yfinance**, **pandas**, **numpy**, and **Altair**.  
This app allows users to compare multiple stocks from the same sector or across sectors using normalized price performance, peer-average analysis, delta comparison, and raw data visualization.

---

## 🚀 Features

### 🔥 1. Stock Comparison Dashboard
- Select multiple tickers from S&P 100 list (or add your own custom symbols).
- Choose analysis horizon: 1M, 3M, 6M, 1Y, 5Y, 10Y, 20Y.
- Automatically fetches historical stock data using **yfinance**.
- Interactive line chart showing normalized price performance.

### ⭐ 2. Best / Worst Stock Identification
- Automatically calculates **best-performing** and **worst-performing** stock in selected time range.
- Shows percentage growth from normalized base.

### 📊 3. Individual Stock vs Peer Average
- Compares each stock against average of its peers.
- Two charts per stock:
  - Stock vs Peer Average (line chart)
  - Delta vs Peer Average (area chart)

### 📄 4. Raw Data Table
- View raw close prices directly.
- Useful for debugging and analysis.

### 🔁 5. URL Query Parameter Support
- Selected tickers are stored in browser URL.
- Shareable links with pre-loaded stocks.

---

## 🧠 Concepts Used

- **Time-series data analysis**
- **Normalization using first valid closing price**
- **Peer average calculations**
- **Handling missing values & NaN**
- **Altair visualizations**
- **Streamlit layout customization**
- **Caching with Streamlit (`@st.cache_resource`)**
- **Dynamic UI components**

---

## 🛠️ Tech Stack

| Component | Technology |
|----------|------------|
| Frontend | Streamlit UI |
| Backend  | Python |
| Data Fetching | yfinance |
| Visualization | Altair Charts |
| Data Processing | pandas, numpy |

---

## 📁 Project Structure

📦 stock-peer-analysis
│
├── app.py # Streamlit app (your code)
├── requirements.txt # Required libraries
└── README.md # Documentation


## ▶️ How to Run the Project

### 1️⃣ Clone the repository
```sh
git clone https://github.com/Karthi070707/stock-peer-analysis.git
cd stock-peer-analysis
2️⃣ Install dependencies
sh
Copy code
pip install -r requirements.txt
3️⃣ Run the Streamlit app
sh
Copy code
streamlit run app.py
The dashboard will open in your browser at:

arduino
Copy code
http://localhost:8501
