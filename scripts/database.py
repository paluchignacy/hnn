import datetime
import logging
import os
import sqlite3

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("HNN_DB_PATH") or "/home/jovyan/mgr/hnn_results_rk45-onlyele.sqlite"

DDL = """
CREATE TABLE IF NOT EXISTS runs_minimal (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp_utc TEXT,
  t_end REAL,
  timestep REAL,
  epochs INTEGER,
  learning_rate REAL,
  batch_size INTEGER,
  optimizer TEXT,
  hnn_hidden_dim INTEGER,
  final_test_loss_mse REAL,
  time_to_tolerance REAL,
  hamiltonian_error REAL,
  trajectory_mse_max REAL,
  hamiltonian_drift REAL,
  hamiltonian_drift_pred REAL,
  hamiltonian_loss_weight REAL,
  E_x REAL, E_y REAL, E_z REAL,
  B_x REAL, B_y REAL, B_z REAL,
  init_vx REAL, init_vy REAL, init_vz REAL,
  run_tag TEXT,
  trial_number INTEGER
);
"""


def _open():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=60)
    cur = con.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA busy_timeout=60000;")
    return con, cur


def init_db():
    con, cur = _open()
    cur.execute(DDL)
    con.commit()
    con.close()


def insert_run_minimal(
    *,
    t_end,
    timestep,
    epochs,
    learning_rate,
    batch_size,
    optimizer,
    hnn_hidden_dim,
    final_test_loss_mse,
    time_to_tolerance,
    hamiltonian_error,
    trajectory_mse_max,
    hamiltonian_drift,
    hamiltonian_drift_pred,
    hamiltonian_loss_weight,
    E_x,
    E_y,
    E_z,
    B_x,
    B_y,
    B_z,
    init_vx,
    init_vy,
    init_vz,
    run_tag,
    trial_number=None,
    enable_db: bool = True,
):
    if not enable_db or os.getenv("HNN_DB_DISABLE") == "1":
        logger.info("DB insert disabled (enable_db=False lub HNN_DB_DISABLE=1). Skipping.")
        return

    row = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "t_end": float(t_end),
        "timestep": float(timestep),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "optimizer": str(optimizer),
        "hnn_hidden_dim": int(hnn_hidden_dim),
        "final_test_loss_mse": float(final_test_loss_mse),
        "time_to_tolerance": float(time_to_tolerance),
        "hamiltonian_error": float(hamiltonian_error),
        "trajectory_mse_max": float(trajectory_mse_max),
        "hamiltonian_drift": float(hamiltonian_drift),
        "hamiltonian_drift_pred": float(hamiltonian_drift_pred),
        "hamiltonian_loss_weight": float(hamiltonian_loss_weight),
        "E_x": float(E_x),
        "E_y": float(E_y),
        "E_z": float(E_z),
        "B_x": float(B_x),
        "B_y": float(B_y),
        "B_z": float(B_z),
        "init_vx": float(init_vx),
        "init_vy": float(init_vy),
        "init_vz": float(init_vz),
        "run_tag": str(run_tag),
        "trial_number": int(trial_number) if trial_number is not None else None,
    }

    cols = ",".join(row.keys())
    qs = ",".join(["?"] * len(row))

    con = None
    try:
        con, cur = _open()
        with con:
            cur.execute(f"INSERT INTO runs_minimal ({cols}) VALUES ({qs})", list(row.values()))
    except Exception as e:
        logger.warning(f"DB insert skipped due to error: {e}")
    finally:
        if con is not None:
            con.close()
