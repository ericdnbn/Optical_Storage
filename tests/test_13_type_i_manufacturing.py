
# tests/test_13_type_i_manufacturing.py

import torch

from optics.volume import Cylinder
from optics.manufacturing import TypeIManufacturingModel


def main():
    voxel_size = 8e-6
    max_delta_n = 1e-3

    volume = Cylinder(
        diameter=500e-6,
        height=500e-6,
        voxel_size=voxel_size,
        padding_fraction=0.05,
        device="cpu",
        dtype=torch.float64,
    )

    model = TypeIManufacturingModel(
        volume=volume,
        voxel_size=voxel_size,
        max_delta_n=max_delta_n,
        sigma_xy=16e-6,
        sigma_z=24e-6,
        initial_strength=0.01,
    )

    delta_n = model()

    print("--- TEST 13: Type I Manufacturing ---")
    print("Shape:", tuple(delta_n.shape))
    print("Minimum delta_n:", delta_n.min().item())
    print("Maximum delta_n:", delta_n.max().item())
    print("Mean delta_n:", delta_n.mean().item())

    assert tuple(delta_n.shape) == tuple(volume.object_shape)
    assert torch.isfinite(delta_n).all()
    assert delta_n.min() >= 0
    assert delta_n.max() <= max_delta_n + 1e-12

    outside = ~volume.object_mask.bool()

    assert torch.all(delta_n[outside] == 0)

    print("PASS: Physical bounds and geometry mask")

    # Verify differentiability.
    model.zero_grad()

    loss = delta_n.square().sum()
    loss.backward()

    assert model.logits.grad is not None
    assert torch.isfinite(model.logits.grad).all()
    assert model.logits.grad.abs().sum() > 0

    print("PASS: Differentiable manufacturing response")

    # Verify that the filter suppresses spatial variation.
    with torch.no_grad():
        model.logits.fill_(-5.0)
        model.logits[
            volume.object_shape[0] // 2,
            volume.object_shape[1] // 2,
            volume.object_shape[2] // 2,
        ] = 5.0

    filtered = model()

    assert filtered.max() < (
        max_delta_n * torch.sigmoid(
            torch.tensor(5.0, dtype=torch.float64)
        ).item()
    )

    print("PASS: Finite writing response")
    print("TEST 13 COMPLETED")


if __name__ == "__main__":
    main()
