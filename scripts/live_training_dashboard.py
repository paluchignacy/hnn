"""
Standalone live dashboard for training HamiltonianNN.

Runs a local training loop (no Dask/Optuna/MLflow) and shows a live-updating
matplotlib window with two panels, refreshed every epoch:
  - left:  train/test loss curves + time per epoch (learning speed/effectiveness)
  - right: predicted vs true Hamiltonian over the test set (model fit quality)

Usage:
    python live_training_dashboard.py --epochs 60 --E 1.0 0.0 0.0 --B 0.0 0.0 1.0
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from HNN import DIRECTION_LOSS_WEIGHT, load_trajectory_data, test, train
from model import HamiltonianNN
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live training dashboard for HamiltonianNN")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--hamiltonian-loss-weight", type=float, default=0.05)
    parser.add_argument("--timestep", type=float, default=1e-3)
    parser.add_argument("--t-end", type=float, default=10.0)
    parser.add_argument(
        "--E", type=float, nargs=3, default=(1.0, 0.0, 0.0), metavar=("EX", "EY", "EZ")
    )
    parser.add_argument(
        "--B", type=float, nargs=3, default=(0.0, 0.0, 1.0), metavar=("BX", "BY", "BZ")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_data, test_data, t_eval, q_charge, m_mass, E_field, B_field, init_v = (
        load_trajectory_data(
            t_end=args.t_end, timestep=args.timestep, E_field=args.E, B_field=args.B
        )
    )
    train_loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    model = HamiltonianNN(hidden_dim=args.hidden_dim, q_charge=q_charge, m_mass=m_mass).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    writer = SummaryWriter(log_dir=f"/tmp/hnn_live_dashboard_{int(time.time())}")

    test_qp, _, test_H_true = test_data.tensors
    test_qp = test_qp.to(device)
    test_H_true = test_H_true.numpy().flatten()
    test_x_idx = np.arange(len(test_H_true))

    plt.ion()
    fig, (ax_loss, ax_ham) = plt.subplots(1, 2, figsize=(12, 5))

    train_losses: list[float] = []
    test_losses: list[float] = []

    (line_train,) = ax_loss.plot([], [], label="train total loss")
    (line_test,) = ax_loss.plot([], [], label="test total loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_yscale("log")
    ax_loss.legend()
    ax_loss.set_title("Learning speed / effectiveness")

    ax_ham.plot(test_x_idx, test_H_true, label="H true", color="black", linewidth=1.3)
    (line_H_pred,) = ax_ham.plot([], [], label="H pred", color="tab:red", linewidth=1.2)
    ax_ham.set_xlabel("test sample index")
    ax_ham.set_ylabel("H")
    ax_ham.legend()
    ax_ham.set_title("Hamiltonian model fit")

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss = train(
            train_loader,
            model,
            optimizer,
            device,
            writer,
            epoch,
            hamiltonian_loss_weight=args.hamiltonian_loss_weight,
            direction_loss_weight=DIRECTION_LOSS_WEIGHT,
        )
        test_loss = test(
            test_loader,
            model,
            device,
            writer,
            epoch,
            hamiltonian_loss_weight=args.hamiltonian_loss_weight,
        )
        epoch_time = time.time() - epoch_start

        with torch.no_grad():
            H_pred = model(test_qp).cpu().numpy().flatten()

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        line_train.set_data(np.arange(len(train_losses)), train_losses)
        line_test.set_data(np.arange(len(test_losses)), test_losses)
        ax_loss.relim()
        ax_loss.autoscale_view()

        line_H_pred.set_data(test_x_idx, H_pred)
        ax_ham.relim()
        ax_ham.autoscale_view()

        fig.suptitle(
            f"Epoch {epoch + 1}/{args.epochs} | train={train_loss:.4f} test={test_loss:.4f} | "
            f"{epoch_time:.2f}s/epoch"
        )
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.001)

    writer.close()
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
