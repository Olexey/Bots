# Makefile for GPU Trading Bot

.PHONY: help install install-dev setup clean test run-demo run-prod train-models

help:
	@echo "GPU Trading Bot - Makefile Commands"
	@echo ""
	@echo "  install        Install dependencies"
	@echo "  install-dev    Install development dependencies"
	@echo "  setup          Initial setup (create directories, copy config)"
	@echo "  clean          Clean temporary files"
	@echo "  test           Run tests"
	@echo "  run-demo       Run bot in demo mode"
	@echo "  run-prod       Run bot in production mode"
	@echo "  train-models   Train AI models"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest pytest-cov black flake8 mypy

setup:
	mkdir -p logs data models
	cp .env.example .env
	@echo "Setup complete! Edit .env file with your API keys"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build dist .pytest_cache .coverage htmlcov

test:
	pytest tests/ -v --cov=. --cov-report=html

run-demo:
	python main.py --demo

run-prod:
	python main.py

train-models:
	python -m rl_agents.training.train_scalping_agent
	python -m rl_agents.training.train_portfolio_agent

format:
	black .
	flake8 .

lint:
	mypy .
	flake8 .
