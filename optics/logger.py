import json
import os
from datetime import datetime
from pathlib import Path
import torch
from pathlib import Path

from optics.visualization import (
    plot_epoch_metrics,
    plot_performance_map,
)




def _make_run_directory(run_id):
    """
    Create a timestamped run directory.

    Returns
    -------
    Path
        Path to the newly created run folder.
    """

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    RUNS_DIR = PROJECT_ROOT / "runs"

    run_path = Path(RUNS_DIR) / f"run_{run_id}"

    run_path.mkdir(parents=True, exist_ok=False)

    return run_path


def _save_json(path, data):
    """
    Save a Python dictionary/list as formatted JSON.
    """

    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def log(
    config,
    epoch_history,
    final_metrics,
    delta_n_raw,
    intensity,
    target,
    optimizer,
    performance,
    distance,
    width,
    performance_map_mse,
    run_id
):
    """
    Save an entire experiment to disk.

    Parameters
    ----------
    config : dict
        Experiment configuration.

    epoch_history : list[dict]
        One dictionary per logged epoch.

    final_metrics : dict
        Final experiment summary statistics.

    delta_n_raw : Tensor

    intensity : Tensor

    target : Tensor

    optimizer : torch.optim.Optimizer

    base_dir : str
        Root runs directory.

    run_id : datetime
        Run identifier

    Returns
    -------
    Path
        Location of the saved experiment.
    """

    # --------------------------------------------------
    # Create run directory
    # --------------------------------------------------

    run_path = _make_run_directory(run_id)

    # --------------------------------------------------
    # Save JSON files
    # --------------------------------------------------

    _save_json(
        run_path / "config.json",
        config
    )

    _save_json(
        run_path / "epochs.json",
        epoch_history
    )

    _save_json(
        run_path / "metrics.json",
        final_metrics
    )

    _save_json(
        run_path / "performance.json",
        performance
    )

    # --------------------------------------------------
    # Save tensors
    # --------------------------------------------------

    torch.save(
        delta_n_raw.detach().cpu(),
        run_path / "final_delta_n.pt"
    )

    torch.save(
        intensity.detach().cpu(),
        run_path / "projection.pt"
    )

    torch.save(
        target.detach().cpu(),
        run_path / "target.pt"
    )

    torch.save(
        optimizer.state_dict(),
        run_path / "optimizer.pt"
    )

    plot_epoch_metrics(
        epoch_history=epoch_history,
        save_path=os.path.join(run_path, "epoch_metrics.png"),
        show=False,
    )

    plot_performance_map(
        distance=distance,
        width=width,
        performance_map_mse=performance_map_mse,
        save_path=os.path.join(run_path, "performance_map.png"),
        show=False,
    )

    print(f"\nRun saved to:\n{run_path}")

    return run_path