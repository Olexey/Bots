# Quick Start Guide

## Prerequisites

- Python 3.10+
- NVIDIA GPU (RTX 3090 or equivalent) with CUDA 12.0+
- Docker (optional)
- Bybit API keys

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd Bots
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your API keys
nano .env  # or use your preferred editor
```

Add your Bybit API credentials:

```env
BYBIT_API_KEY=your_demo_api_key_here
BYBIT_API_SECRET=your_demo_api_secret_here
```

### 5. Configure trading parameters

Edit `config/config.yaml` to customize:

- Trading symbols
- Position sizes
- Risk management parameters
- AI model settings

## Running the Bot

### Demo Mode (Testnet)

```bash
python main.py --demo
```

### Production Mode

⚠️ **WARNING**: Only use production mode after thorough testing!

```bash
python main.py
```

## Using Docker

### Build and run with Docker Compose

```bash
docker-compose up -d
```

### View logs

```bash
docker-compose logs -f trading-bot
```

### Stop the bot

```bash
docker-compose down
```

## Training AI Models

Before running the bot with AI predictions, you should train the models:

```bash
# Train RL agents
python -m rl_agents.training.train_scalping_agent
python -m rl_agents.training.train_portfolio_agent
```

## Monitoring

Logs are stored in the `logs/` directory:

```bash
tail -f logs/trading_bot_*.log
```

## Testing

Run tests:

```bash
pytest tests/ -v
```

## Common Issues

### GPU not detected

Check CUDA installation:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### API Connection Issues

- Verify API keys are correct
- Check network connectivity
- Ensure you're using the correct testnet/mainnet URL

### Memory Issues

Reduce batch sizes in `config/config.yaml`:

```yaml
gpu:
  batch_size: 128  # Reduce if you get OOM errors
```

## Next Steps

1. Read the full [README.md](README.md) for detailed documentation
2. Review [config/config.yaml](config/config.yaml) for all configuration options
3. Check the architecture diagram in the README
4. Join our community for support

## Safety Reminders

- ✅ Always start with demo mode
- ✅ Test thoroughly before using real funds
- ✅ Set appropriate risk limits
- ✅ Monitor the bot regularly
- ❌ Never risk more than you can afford to lose
- ❌ Don't leave the bot unattended for long periods
