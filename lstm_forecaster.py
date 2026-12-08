"""Backward-compatible import/CLI for the original LSTM implementation."""
from fuel_forecaster.models.lstm import *  # noqa: F401,F403
from fuel_forecaster.experiment import main

if __name__ == '__main__':
    main()
