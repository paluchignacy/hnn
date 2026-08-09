"""
Sequential, local Optuna study (no Dask cluster, no MLflow).

Trials run one after another in this single process. Each trial's numeric
metrics land in SQLite immediately (scripts/database.py, queryable mid-run),
and its loss curves + model graph land under runs/<run_tag> for TensorBoard.
Since every trial writes to its own runs/ subdirectory, a single
`tensorboard --logdir runs` running alongside this script shows all
completed (and in-progress) trials overlaid on one live dashboard, so you
don't need parallel workers to compare runs "at the same time".

Usage:
    python run_study.py --n-trials 20
    tensorboard --logdir runs   # in another terminal
"""

import argparse
import logging
import os

import optuna
from database import init_db
from HNN import objective_function

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the HNN Optuna study locally and sequentially"
    )
    parser.add_argument("--n-trials", type=int, default=int(os.environ.get("HNN_N_TRIALS", 20)))
    parser.add_argument(
        "--study-name", type=str, default=os.environ.get("HNN_STUDY_NAME", "staticfields-E01-local")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_db()

    study = optuna.create_study(study_name=args.study_name, direction="minimize")
    study.optimize(objective_function, n_trials=args.n_trials)

    logger.info(f"Best trial: #{study.best_trial.number} value={study.best_value:.6g}")
    logger.info(f"Best params: {study.best_params}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
