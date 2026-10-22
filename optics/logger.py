import csv
import json
import os
from pathlib import Path
import numpy as np
import torch

from optics.visualization import (
    plot_epoch_metrics,
    plot_performance_map,
    plot_inverse_design_progress,
)




def _make_run_directory(run_id, run_path=None):
    """
    Create a timestamped run directory.

    Returns
    -------
    Path
        Path to the newly created run folder.
    """

    if run_path is not None:
        # The notebook owns the run directory and may have saved checkpoints
        # before calling log(). Reuse it rather than creating a second run.
        run_path = Path(run_path).resolve()
        run_path.mkdir(parents=True, exist_ok=True)
        return run_path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    run_path = PROJECT_ROOT / "runs" / f"run_{run_id}"
    run_path.mkdir(parents=True, exist_ok=False)
    return run_path


def _save_json(path, data):
    """
    Save a Python dictionary/list as formatted JSON.
    """

    with open(path, "w") as f:
        json.dump(data, f, indent=4)

def validate_numerical_convergence(
    solver,
    delta_n,
    volume,
    illumination,
    target,
    baseline_image,
    voxel_size,
    distance_after_volume,
    detector_width_m,
    padding_fractions=(0.5, 0.75, 1.0),
    voxel_sizes=(10e-6, 7.5e-6, 5e-6),
    num_samples=1,
    batch_size=1,
):
    """
    Test numerical sensitivity of a trained optical structure.

    The physical Δn distribution is held fixed.

    Padding tests:
        Change computational padding at fixed voxel size.

    Resolution tests:
        Interpolate the manufactured Δn field onto finer
        physical voxel grids, keeping the sphere diameter fixed.

    No optimization or manufacturing-model reevaluation occurs.

    Returns
    -------
    dict
        {
            "baseline": {...},
            "padding": [...],
            "resolution": [...],
            "images": {...}
        }

    Notes
    -----
    This tests numerical sensitivity, not physical manufacturing
    robustness. Interpolation and changes in the representation
    of curved interfaces can themselves affect the results.
    """

    import math
    import torch
    import torch.nn.functional as F

    from optics.volume import Sphere
    from optics.loss import optics_mse, optics_cosine

    if not isinstance(volume, Sphere):
        raise TypeError(
            "This validator currently supports Sphere volumes."
        )

    device = delta_n.device
    dtype = delta_n.dtype

    diameter = float(volume.diameter)
    baseline_voxel_size = float(voxel_size)
    baseline_padding = float(volume.padding_fraction)

    target = target.to(device=device, dtype=dtype)
    baseline_image = baseline_image.to(
        device=device,
        dtype=dtype,
    )

    detector_pixels = int(baseline_image.shape[0])

    if baseline_image.shape != target.shape:
        raise ValueError(
            "Baseline image and target must have matching shapes."
        )

    if baseline_image.ndim != 2:
        raise ValueError("Expected a 2D baseline image.")

    if tuple(delta_n.shape) != tuple(volume.object_shape):
        raise ValueError(
            "delta_n must match the original sphere.object_shape."
        )

    pixel_area = (
        float(detector_width_m) / detector_pixels
    ) ** 2

    def calculate_metrics(image):
        return {
            "mse": float(
                optics_mse(
                    intensity=image,
                    target=target,
                ).item()
            ),
            "cosine": float(
                optics_cosine(
                    intensity=image,
                    target=target,
                    dim=0,
                ).item()
            ),
            "detector_power_w": float(
                image.sum().item() * pixel_area
            ),
            "peak_irradiance_w_m2": float(
                image.max().item()
            ),
        }

    baseline_metrics = calculate_metrics(baseline_image)

    baseline_power = baseline_metrics["detector_power_w"]

    baseline_norm = torch.linalg.vector_norm(
        baseline_image
    ).clamp_min(torch.finfo(dtype).eps)

    results = {
        "baseline": {
            "voxel_size_m": baseline_voxel_size,
            "padding_fraction": baseline_padding,
            **baseline_metrics,
        },
        "padding": [],
        "resolution": [],
        "images": {
            "baseline": baseline_image.detach().cpu()
        },
    }

    def interpolate_delta_n(new_shape):
        """
        Resample the final physical Δn field onto a new
        object grid.

        align_corners=False treats values as voxel-centered
        samples, consistent with Sphere's centered coordinates
        for the tested 1 mm grids.
        """

        if tuple(new_shape) == tuple(delta_n.shape):
            return delta_n.detach().clone()

        source = delta_n.detach()[None, None, ...]

        resized = F.interpolate(
            source,
            size=tuple(new_shape),
            mode="trilinear",
            align_corners=False,
        )

        return resized[0, 0]

    def evaluate(test_voxel_size, test_padding, name):

        test_sphere = Sphere(
            diameter=diameter,
            voxel_size=test_voxel_size,
            padding_fraction=test_padding,
            material=volume.material,
            base_index=volume.base_index,
            device=device,
            dtype=dtype,
        )

        test_delta_n = interpolate_delta_n(
            test_sphere.object_shape
        )

        # Enforce the physical sphere boundary.
        #test_delta_n = (
        #    test_delta_n * test_sphere.object_mask
        #)

        # A fresh solver avoids retaining geometry caches
        # constructed for a different grid.
        test_solver = type(solver)(
            use_checkpoint=solver.use_checkpoint,
            use_fresnel=solver.use_fresnel,
            geometry_mode=solver.geometry_mode,
            normal_mode=solver.normal_mode,
            propagation_scheme=solver.propagation_scheme,
            axial_substeps=solver.axial_substeps,
        )

        # Reuse the existing finite-laser illumination.
        # The illumination object must support generating
        # fields on different Sphere grids.
        with torch.no_grad():
            result = test_solver.forward(
                delta_n_raw=test_delta_n,
                voxel_size=test_voxel_size,
                illumination=illumination,
                volume=test_sphere,
                distance_after_volume=distance_after_volume,
                num_samples=num_samples,
                batch_size=batch_size,
                resample=False,
                detector_pixels=detector_pixels,
                detector_width_m=detector_width_m,
                reference_scattered=False,
            )

        image = result["combined"]

        if image.shape != baseline_image.shape:
            raise RuntimeError(
                f"{name}: detector image shape changed."
            )

        metrics = calculate_metrics(image)

        power_difference = (
            metrics["detector_power_w"] - baseline_power
        )

        metrics.update({
            "voxel_size_m": float(test_voxel_size),
            "padding_fraction": float(test_padding),
            "grid_shape": list(test_sphere.grid_shape),
            "object_shape": list(test_sphere.object_shape),
            "power_difference_w": power_difference,
            "relative_power_difference": (
                power_difference / baseline_power
                if baseline_power != 0
                else float("nan")
            ),
            "relative_image_error": float(
                (
                    torch.linalg.vector_norm(
                        image - baseline_image
                    ) / baseline_norm
                ).item()
            ),
        })

        results["images"][name] = (
            image.detach().cpu()
        )

        return metrics

    # ==================================================
    # Padding convergence
    # ==================================================

    for padding in padding_fractions:

        padding = float(padding)

        if math.isclose(padding, baseline_padding):
            continue

        print(
            f"Validation: padding={padding:.3f}, "
            f"voxel={baseline_voxel_size * 1e6:.2f} µm"
        )

        metrics = evaluate(
            test_voxel_size=baseline_voxel_size,
            test_padding=padding,
            name=f"padding_{padding:.3f}",
        )

        results["padding"].append(metrics)

    # ==================================================
    # Resolution convergence
    # ==================================================

    for resolution in voxel_sizes:

        resolution = float(resolution)

        if math.isclose(
            resolution,
            baseline_voxel_size,
            rel_tol=1e-8,
            abs_tol=0.0,
        ):
            continue

        print(
            f"Validation: voxel={resolution * 1e6:.2f} µm, "
            f"padding={baseline_padding:.3f}"
        )

        metrics = evaluate(
            test_voxel_size=resolution,
            test_padding=baseline_padding,
            name=f"voxel_{resolution * 1e6:.2f}um",
        )

        results["resolution"].append(metrics)

    return results

def log(
    config,
    epoch_history,
    final_metrics,
    delta_n_raw,
    image,
    target,
    optimizer,
    performance,
    distance,
    width,
    performance_map_mse,
    run_id,
    run_path=None,
    validation_results=None,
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

    image : Tensor

    target : Tensor

    optimizer : torch.optim.Optimizer

    run_id : str
        Run identifier.

    run_path : str or Path, optional
        Explicit directory for this run. If omitted, preserve the original
        runs/run_<run_id> convention. If supplied, reuse that directory.

    Returns
    -------
    Path
        Location of the saved experiment.
    """

    # --------------------------------------------------
    # Create run directory
    # --------------------------------------------------

    run_path = _make_run_directory(run_id, run_path=run_path)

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
        image.detach().cpu(),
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

        # --------------------------------------------------
    # Save numerical convergence validation
    # --------------------------------------------------

    if validation_results is not None:

        validation_metrics = {
            k: v
            for k, v in validation_results.items()
            if k != "images"
        }

        _save_json(
            run_path / "convergence_metrics.json",
            validation_metrics,
        )

        torch.save(
            validation_results["images"],
            run_path / "convergence_images.pt",
        )

        print(
            "Numerical convergence results saved."
        )

    print(f"\nRun saved to:\n{run_path}")

    return run_path


class RunLogger:
    """Single owner of simulation-run artifacts; experiment computes physics.

    This class never computes refractive-index fields, losses, or performance maps.
    It delegates all plotting to optics.visualization and preserves log() for
    older notebooks. A new run uses runs/<experiment_name>/<run_id>/.
    """

    def __init__(self, run_id, experiment_name, config, run_path=None):
        self.run_id = str(run_id)
        self.experiment_name = str(experiment_name)
        project_root = Path(__file__).resolve().parent.parent
        self.run_path = (Path(run_path) if run_path is not None else
                         project_root / "runs" / self.experiment_name / self.run_id).resolve()
        self.run_path.mkdir(parents=True, exist_ok=True)
        self.figures_path = self.run_path / "figures"
        self.figures_path.mkdir(exist_ok=True)
        self.config = dict(config)
        self.epoch_history = []
        _save_json(self.run_path / "config.json", self.config)

    def log_epoch(self, epoch, **metrics):
        record = {"epoch": int(epoch)}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().item()
            record[key] = float(value)
        self.epoch_history.append(record)
        return record

    def save_history(self):
        _save_json(self.run_path / "epochs.json", self.epoch_history)
        if not self.epoch_history:
            return
        columns = list(dict.fromkeys(key for row in self.epoch_history for key in row))
        with (self.run_path / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.epoch_history)

    def save_checkpoint(self, name, epoch, model, optimizer, metrics=None,
                        physical_delta_n=None):
        if name not in {"best", "latest"}:
            raise ValueError("Checkpoint name must be 'best' or 'latest'")
        # Model contains trainable logits and manufacturing configuration/buffers.
        payload = {
            "epoch": int(epoch),
            "manufacturing_model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "config": self.config,
            "metrics": dict(metrics or {}),
        }
        if physical_delta_n is not None:
            payload["physical_delta_n"] = physical_delta_n.detach().cpu()
        path = self.run_path / f"{name}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        return path

    def save_progress(self, epoch, image, target, physical_delta_n,
                      baseline_mse=None, show=True, max_delta_n=None):
        path = self.figures_path / f"progress_{int(epoch):05d}.png"
        plot_inverse_design_progress(
            epoch=epoch, image=image, target=target,
            physical_delta_n=physical_delta_n,
            epoch_history=self.epoch_history,
            baseline_mse=baseline_mse, max_delta_n=max_delta_n,
            save_path=path, show=show,
        )
        return path

    def save_evaluation(self, metrics, fields):
        _save_json(self.run_path / "evaluation.json", metrics)
        arrays = {}
        for name, value in fields.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            arrays[name] = np.asarray(value)
        np.savez_compressed(self.run_path / "final_fields.npz", **arrays)

    def finalize(self, final_metrics, physical_delta_n, image, target, optimizer,
                 performance, distance, width, performance_map_mse):
        self.save_history()
        return log(
            config=self.config,
            epoch_history=self.epoch_history,
            final_metrics=final_metrics,
            delta_n_raw=physical_delta_n,
            image=image,
            target=target,
            optimizer=optimizer,
            performance=performance,
            distance=distance,
            width=width,
            performance_map_mse=performance_map_mse,
            run_id=self.run_id,
            run_path=self.run_path,
        )



