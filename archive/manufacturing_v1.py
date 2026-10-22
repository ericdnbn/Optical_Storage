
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

        self.logits = nn.Parameter(
            torch.full(
                volume.object_shape,
                initial_logit,
                device=volume.device,
                dtype=volume.dtype,
            )
        )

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
