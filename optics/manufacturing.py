
# optics/manufacturing.py

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TypeIManufacturingModel(nn.Module):
    """
    Differentiable Type I femtosecond-laser material model.

    Tensor convention: [Nz, Ny, Nx].

    The trainable parameters represent a normalized writing
    strength, not the physical refractive-index change directly.

    The output is a physical delta_n tensor compatible with
    SplitStepSolver.forward(delta_n_raw=...).

    sigma_xy and sigma_z are Gaussian standard deviations
    of the effective writing response, in meters.

    This is a continuous material-response approximation,
    not a laser scan-path simulator.
    """

    def __init__(
        self,
        volume,
        voxel_size,
        max_delta_n=1e-3,
        sigma_xy=16e-6,
        sigma_z=24e-6,
        initial_strength=0.01,
        initialization="random",
        initial_std=0.5,
        seed=42,
    ):
        super().__init__()

        if voxel_size <= 0:
            raise ValueError("voxel_size must be positive")

        if max_delta_n <= 0:
            raise ValueError("max_delta_n must be positive")

        if sigma_xy < 0 or sigma_z < 0:
            raise ValueError("Filter widths must be nonnegative")

        if not 0 < initial_strength < 1:
            raise ValueError(
                "initial_strength must be between 0 and 1"
            )

        if initialization not in ("random", "uniform"):
            raise ValueError("initialization must be 'random' or 'uniform'")
        if initial_std < 0:
            raise ValueError("initial_std must be nonnegative")

        self.voxel_size = float(voxel_size)
        self.max_delta_n = float(max_delta_n)
        self.sigma_xy = float(sigma_xy)
        self.sigma_z = float(sigma_z)

        mask = volume.object_mask.to(
            device=volume.device,
            dtype=volume.dtype,
        )

        self.register_buffer("material_mask", mask)

        initial_logit = math.log(
            initial_strength / (1.0 - initial_strength)
        )

        initial_logits = torch.full(
            volume.object_shape,
            initial_logit,
            device=volume.device,
            dtype=volume.dtype,
        )
        if initialization == "random" and initial_std > 0:
            # CPU generator keeps seeded initialization reproducible on CPU/CUDA.
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))
            noise = torch.randn(
                volume.object_shape,
                generator=generator,
                dtype=volume.dtype,
                device="cpu",
            ).to(device=volume.device)
            initial_logits = initial_logits + initial_std * noise

        self.logits = nn.Parameter(initial_logits)

    @staticmethod
    def _kernel_1d(sigma_voxels, dtype, device):
        if sigma_voxels <= 0:
            return torch.ones(
                1, dtype=dtype, device=device
            )

        radius = math.ceil(3.0 * sigma_voxels)

        coords = torch.arange(
            -radius,
            radius + 1,
            device=device,
            dtype=dtype,
        )

        kernel = torch.exp(
            -0.5 * (coords / sigma_voxels) ** 2
        )

        return kernel / kernel.sum()

    @staticmethod
    def _filter_axis(field, kernel, axis):
        radius = kernel.numel() // 2

        if radius == 0:
            return field

        if axis == "z":
            weight = kernel.view(1, 1, -1, 1, 1)
            padding = (0, 0, 0, 0, radius, radius)

        elif axis == "y":
            weight = kernel.view(1, 1, 1, -1, 1)
            padding = (0, 0, radius, radius, 0, 0)

        elif axis == "x":
            weight = kernel.view(1, 1, 1, 1, -1)
            padding = (radius, radius, 0, 0, 0, 0)

        else:
            raise ValueError(f"Unknown axis: {axis}")

        # Zero padding represents zero writing strength
        # outside the local design volume.
        field = F.pad(
            field,
            padding,
            mode="constant",
            value=0.0,
        )

        return F.conv3d(field, weight)

    def _smooth(self, field):
        sigma_xy_vox = self.sigma_xy / self.voxel_size
        sigma_z_vox = self.sigma_z / self.voxel_size

        kz = self._kernel_1d(
            sigma_z_vox, field.dtype, field.device
        )
        ky = self._kernel_1d(
            sigma_xy_vox, field.dtype, field.device
        )
        kx = self._kernel_1d(
            sigma_xy_vox, field.dtype, field.device
        )

        field = self._filter_axis(field, kz, "z")
        field = self._filter_axis(field, ky, "y")
        field = self._filter_axis(field, kx, "x")

        return field

    def forward(self):
        # 0 <= strength <= 1
        strength = torch.sigmoid(self.logits)

        # Mask before filtering: unmodifiable regions do
        # not contribute to the effective writing response.
        strength = strength * self.material_mask

        field = strength[None, None]

        field = self._smooth(field)

        field = field[0, 0]

        # Enforce the physical material boundary again.
        delta_n = (
            self.max_delta_n
            * field
            * self.material_mask
        )

        return delta_n

    def regularization(self):
        """
        Optional smoothness penalty on the final physical
        refractive-index distribution.

        This is not required to enforce the index bound.
        """
        delta_n = self.forward() / self.max_delta_n

        dz = (
            delta_n[1:] - delta_n[:-1]
        ).square().mean()

        dy = (
            delta_n[:, 1:] - delta_n[:, :-1]
        ).square().mean()

        dx = (
            delta_n[:, :, 1:] - delta_n[:, :, :-1]
        ).square().mean()

        return dx + dy + dz


class TypeISliceManufacturingModel(TypeIManufacturingModel):
    """
    Compact Type I manufacturing model for an axial slice.

    Tensor convention: [Nz, Ny, Nx].

    forward() returns only the physical delta-n slice:
        [z_end - z_start, Ny, Nx]

    full_delta_n() returns the full object-shaped tensor
    for compatibility with existing evaluation functions.
    """

    def __init__(
        self,
        volume,
        voxel_size,
        z_start,
        z_end,
        max_delta_n=1e-3,
        sigma_xy=16e-6,
        sigma_z=24e-6,
        initial_strength=0.01,
        initialization="random",
        initial_std=0.5,
        seed=42,
    ):
        nn.Module.__init__(self)

        nz, ny, nx = volume.object_shape

        if not (0 <= z_start < z_end <= nz):
            raise ValueError("Invalid axial slice boundaries")

        if voxel_size <= 0 or max_delta_n <= 0:
            raise ValueError("Voxel size and max_delta_n must be positive")

        if sigma_xy < 0 or sigma_z < 0:
            raise ValueError("Gaussian widths must be nonnegative")

        if not 0 < initial_strength < 1:
            raise ValueError("initial_strength must be between 0 and 1")

        if initialization not in ("random", "uniform"):
            raise ValueError("Invalid initialization")

        if initial_std < 0:
            raise ValueError("initial_std must be nonnegative")

        self.z_start = int(z_start)
        self.z_end = int(z_end)

        self.object_shape = tuple(volume.object_shape)

        self.voxel_size = float(voxel_size)
        self.max_delta_n = float(max_delta_n)
        self.sigma_xy = float(sigma_xy)
        self.sigma_z = float(sigma_z)

        self.register_buffer(
            "material_mask",
            volume.object_mask[
                self.z_start:self.z_end
            ].to(
                device=volume.device,
                dtype=volume.dtype,
            ).clone()
        )

        shape = (
            self.z_end - self.z_start,
            ny,
            nx,
        )

        initial_logit = math.log(
            initial_strength / (1.0 - initial_strength)
        )

        initial_logits = torch.full(
            shape,
            initial_logit,
            device=volume.device,
            dtype=volume.dtype,
        )

        if initialization == "random" and initial_std > 0:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))

            noise = torch.randn(
                shape,
                generator=generator,
                dtype=volume.dtype,
                device="cpu",
            ).to(volume.device)

            initial_logits = (
                initial_logits + initial_std * noise
            )

        self.logits = nn.Parameter(initial_logits)

    def forward(self):
        # Same manufacturing response as the original class,
        # but computed only over the compact slice.

        strength = torch.sigmoid(self.logits)

        strength = strength * self.material_mask

        field = strength[None, None]

        field = self._smooth(field)

        field = field[0, 0]

        delta_n = (
            self.max_delta_n
            * field
            * self.material_mask
        )

        return delta_n

    def full_delta_n(self, compact_delta_n=None):
        """
        Embed compact delta-n in the full object grid.

        Intended for logging, visualization, TV loss,
        and compatibility with the original full solver.
        """
        if compact_delta_n is None:
            compact_delta_n = self.forward()

        nz, ny, nx = self.object_shape

        before = compact_delta_n.new_zeros(
            (self.z_start, ny, nx)
        )

        after = compact_delta_n.new_zeros(
            (nz - self.z_end, ny, nx)
        )

        return torch.cat(
            [before, compact_delta_n, after],
            dim=0,
        )