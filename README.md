# GPU Trading Bot (RTX 3090)
# Продвинутая Схема Торгового Бота на GPU

Advanced trading bot using GPU acceleration (RTX 3090) with AI prediction, RL multi-agent optimization, and comprehensive risk management.

## Features

### 📊 Data Sources
- **Market Data**: Order book, trades, candles (OHLCV)
- **News & Social**: Twitter, Reddit sentiment analysis
- **Historical Data**: Candles, technical indicators
- **Alternative Data**: Whale alerts, on-chain data

### 🤖 AI Prediction
- **LSTM/Transformer**: Trend prediction and news analysis
- **CNN**: Chart pattern recognition
- **GPU Accelerated**: Optimized for RTX 3090

### 🎯 RL Multi-Agent Optimization
- **Scalping Agent**: High-frequency order book analysis
- **Portfolio Agent**: Risk management and capital allocation
- **Training & Simulation**: Continuous learning and backtesting

### 🛡️ Risk Management
- **Stop-Loss/Trailing**: Dynamic risk control
- **Capital Management**: Portfolio allocation
- **Portfolio Monitoring**: Real-time performance tracking

### 📈 Backtesting & Logging
- **Performance Analysis**: Comprehensive backtesting
- **Trade History**: Detailed logging and analytics

### 🔄 Exchange Integration
- **Bybit V5 API**: Demo and mainnet support
- **Binance API**: Optional secondary exchange

## Project Structure

```
Bots/
├── config/                 # Configuration files
├── data_sources/          # Data ingestion modules
│   ├── market_data/       # Order book, trades, candles
│   ├── news_sentiment/    # Twitter, Reddit scrapers
│   ├── historical/        # Historical data and indicators
│   └── alternative/       # Whale alerts, on-chain data
├── ai_prediction/         # AI models
│   ├── lstm_transformer/  # Trend and news prediction
│   ├── cnn_patterns/      # Chart pattern recognition
│   └── gpu_optimized/     # GPU acceleration utilities
├── rl_agents/            # Reinforcement learning agents
│   ├── scalping_agent/   # High-frequency trading
│   ├── portfolio_agent/  # Risk & allocation
│   └── training/         # Training and simulation
├── risk_management/      # Risk control modules
│   ├── stop_loss/        # Stop-loss and trailing
│   ├── capital_mgmt/     # Capital allocation
│   └── monitoring/       # Portfolio monitoring
├── backtesting/          # Backtesting framework
│   ├── engine/           # Backtesting engine
│   └── analytics/        # Performance analytics
├── exchange/             # Exchange API integration
│   ├── bybit_v5/         # Bybit V5 API
│   └── binance/          # Binance API (optional)
├── utils/                # Utility functions
├── logs/                 # Log files
├── data/                 # Data storage
├── models/               # Trained models
└── main.py              # Main bot orchestrator
```

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup configuration
cp config/config.example.yaml config/config.yaml
# Edit config.yaml with your API keys
```

## Configuration

Edit `config/config.yaml`:

```yaml
exchange:
  bybit:
    demo: true  # Use demo account
    api_key: "your_api_key"
    api_secret: "your_api_secret"

gpu:
  enabled: true
  device: "cuda:0"  # RTX 3090

trading:
  symbols: ["BTCUSDT", "ETHUSDT"]
  max_position_size: 0.02  # 2% of portfolio
```

## Usage

```bash
# Run in demo mode
python main.py --demo

# Run in production mode
python main.py --production

# Backtesting
python backtesting/run_backtest.py --start 2024-01-01 --end 2024-12-31
```

## Requirements

- Python 3.10+
- CUDA 12.0+ (for RTX 3090)
- 32GB+ RAM recommended
- GPU: RTX 3090 or equivalent

## License

MIT License
