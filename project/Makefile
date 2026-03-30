.PHONY: install test lint run pipeline analytics backtest report dashboard clean

install:
	pip install -r requirements.txt
	pip install -e ".[all]"

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=investment_analytics --cov-report=term-missing

lint:
	ruff check src/ tests/ scripts/

format:
	ruff format src/ tests/ scripts/

pipeline:
	python scripts/run_data_pipeline.py --source auto

analytics:
	python scripts/run_portfolio_analytics.py

backtest:
	python scripts/run_backtest.py --strategy all

report:
	python scripts/generate_report.py

run:
	python scripts/run_daily_workflow.py

dashboard:
	streamlit run src/investment_analytics/dashboard/app.py

clean:
	rm -rf data/processed/* data/exports/* data/staging/*
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
