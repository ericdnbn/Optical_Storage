
import math

import torch

from tests.create_test_complex_native import (
    make_native_complex_volume,
    OUTER_DIAMETER,
    HOLE_DIAMETER,
    HOLE_X,
    HOLE_Y,
    VOXEL_SIZE,
)

from optics.solvers.split_step import (
    embed_mask_in_grid,
    build_boundary_masks,
    build_surface_normal_volume,
    fresnel_unpolarized_transmission,
    apply_entry_fresnel,
    apply_exit_fresnel,
)


DEVICE = "cpu"
DTYPE = torch.float64
N_GLASS = 1.46
WAVELENGTH = 532e-9


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS:", message)


def main():
    print("--- TEST 12: Cavity Normals and Fresnel ---")

    volume = make_native_complex_volume(
        voxel_size=VOXEL_SIZE,
        device=DEVICE,
        dtype=DTYPE,
    )

    grid_mask = embed_mask_in_grid(volume)
    entry, exit_ = build_boundary_masks(grid_mask)

    normals, sdf, smoothed_sdf = (
        build_surface_normal_volume(
            grid_mask=grid_mask,
            voxel_size=VOXEL_SIZE,
            smoothing_sigma_voxels=1.0,
        )
    )

    # --------------------------------------------------------
    # 1. Validate outward normals at both cylindrical walls
    # --------------------------------------------------------

    nz, ny, nx = grid_mask.shape

    x = (
        torch.arange(nx, dtype=DTYPE)
        - (nx - 1) / 2
    ) * VOXEL_SIZE

    y = (
        torch.arange(ny, dtype=DTYPE)
        - (ny - 1) / 2
    ) * VOXEL_SIZE

    Y, X = torch.meshgrid(y, x, indexing="ij")

    outer_r = torch.sqrt(X**2 + Y**2)
    cavity_r = torch.sqrt(
        (X - HOLE_X)**2 + (Y - HOLE_Y)**2
    )

    outer_band = (
        (outer_r - OUTER_DIAMETER / 2).abs()
        <= VOXEL_SIZE
    )

    cavity_band = (
        (cavity_r - HOLE_DIAMETER / 2).abs()
        <= VOXEL_SIZE
    )

    # Avoid top/bottom end caps.
    mid = nz // 2

    normal_xy = normals[:2, mid]

    outer_expected = torch.stack(
        (X, Y)
    ) / outer_r.clamp_min(1e-15)

    cavity_expected = -torch.stack(
        (X - HOLE_X, Y - HOLE_Y)
    ) / cavity_r.clamp_min(1e-15)

    outer_dot = (
        normal_xy * outer_expected
    ).sum(dim=0)

    cavity_dot = (
        normal_xy * cavity_expected
    ).sum(dim=0)

    outer_mean = outer_dot[outer_band].mean().item()
    cavity_mean = cavity_dot[cavity_band].mean().item()

    print()
    print("--- SURFACE NORMALS ---")
    print("Outer mean normal alignment:", outer_mean)
    print("Cavity mean normal alignment:", cavity_mean)

    check(
        outer_mean > 0.85,
        "Outer normals point away from the cylinder axis",
    )

    check(
        cavity_mean > 0.85,
        "Cavity normals point into the cavity",
    )

    # --------------------------------------------------------
    # 2. Fresnel transmission at normal incidence
    # --------------------------------------------------------

    cosine = torch.tensor(
        [1.0], dtype=DTYPE
    )

    expected = (
        1.0
        - ((N_GLASS - 1.0) / (N_GLASS + 1.0))**2
    )

    t_air_glass = fresnel_unpolarized_transmission(
        1.0, N_GLASS, cosine
    ).item()

    t_glass_air = fresnel_unpolarized_transmission(
        N_GLASS, 1.0, cosine
    ).item()

    print()
    print("--- NORMAL-INCIDENCE FRESNEL ---")
    print("Expected:", expected)
    print("Air -> glass:", t_air_glass)
    print("Glass -> air:", t_glass_air)

    check(
        abs(t_air_glass - expected) < 1e-10,
        "Air-to-glass Fresnel transmission",
    )

    check(
        abs(t_glass_air - expected) < 1e-10,
        "Glass-to-air Fresnel transmission",
    )

    # --------------------------------------------------------
    # 3. Total internal reflection
    # --------------------------------------------------------

    critical_angle = math.asin(1.0 / N_GLASS)

    angle_below = critical_angle - math.radians(2)
    angle_above = critical_angle + math.radians(2)

    transmission = fresnel_unpolarized_transmission(
        N_GLASS,
        1.0,
        torch.tensor(
            [
                math.cos(angle_below),
                math.cos(angle_above),
            ],
            dtype=DTYPE,
        ),
    )

    print()
    print("--- TOTAL INTERNAL REFLECTION ---")
    print("Critical angle (deg):", math.degrees(critical_angle))
    print("Below critical angle:", transmission[0].item())
    print("Above critical angle:", transmission[1].item())

    check(
        transmission[0].item() > 0,
        "Transmission below critical angle",
    )

    check(
        transmission[1].item() == 0,
        "Total internal reflection above critical angle",
    )

    # --------------------------------------------------------
    # 4. Test actual Fresnel application functions
    # --------------------------------------------------------

    # A flat interface with normal opposing +z propagation.
    field = torch.ones(
        (1, 5, 5),
        dtype=torch.complex128,
    )

    surface = torch.zeros(
        (3, 5, 5),
        dtype=DTYPE,
    )
    surface[2] = -1.0

    boundary = torch.ones(
        (5, 5),
        dtype=torch.bool,
    )

    index_map = torch.full(
        (5, 5),
        N_GLASS,
        dtype=DTYPE,
    )

    theta = torch.zeros(1, dtype=DTYPE)

    entered = apply_entry_fresnel(
        fields=field,
        theta_x=theta,
        theta_y=theta,
        entry_mask=boundary,
        surface_normals=surface,
        n_inside=index_map,
    )

    entry_power = entered.abs().square().mean().item()

    print()
    print("--- ACTUAL FRESNEL OPERATORS ---")
    print("Entry power transmission:", entry_power)

    check(
        abs(entry_power - expected) < 1e-10,
        "Entry operator applies correct power transmission",
    )

    exit_surface = surface.clone()
    exit_surface[2] = 1.0

    exited = apply_exit_fresnel(
        fields=field,
        wavelengths=torch.tensor(
            [WAVELENGTH], dtype=DTYPE
        ),
        exit_mask=boundary,
        surface_normals=exit_surface,
        n_inside=index_map,
        voxel_size=VOXEL_SIZE,
    )

    exit_power = exited.abs().square().mean().item()

    print("Exit power transmission:", exit_power)

    check(
        abs(exit_power - expected) < 1e-8,
        "Exit operator applies correct power transmission",
    )

    # --------------------------------------------------------
    # 5. Does the solver identify cavity-wall crossings?
    # --------------------------------------------------------

    # At the middle of the cylinder, the through-hole has
    # walls parallel to z. Inspect a ring of cavity-wall
    # voxels for z-entry or z-exit events.

    cavity_wall_3d = cavity_band[None].expand(
        nz, -1, -1
    )

    interior_layers = torch.zeros(
        nz, dtype=torch.bool
    )
    interior_layers[nz // 4:3 * nz // 4] = True

    cavity_wall_interior = (
        cavity_wall_3d
        & interior_layers[:, None, None]
    )

    detected = (
        (entry | exit_)
        & cavity_wall_interior
    ).sum().item()

    print()
    print("--- CAVITY WALL BOUNDARY DETECTION ---")
    print("Z-boundary events on cavity sidewalls:", detected)

    if detected == 0:
        print(
            "DIAGNOSTIC: The current solver does not apply "
            "explicit Fresnel boundary operations at the "
            "z-parallel cavity sidewalls."
        )
    else:
        print(
            "Detected boundary events; inspect whether "
            "they correspond to actual cavity interfaces."
        )

    print()
    print("TEST 12 COMPLETED")


if __name__ == "__main__":
    main()
