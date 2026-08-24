import cmath
import math

import numpy as np
import torch
import torch.nn.functional as F

from .base import OpticalSolver
from .split_step import (
    build_refractive_index_volume,
)


try:
    import meep as mp

except ImportError:
    mp = None


class MaxwellSolver(OpticalSolver):
    """
    Full-vector Maxwell validation solver using Meep FDTD.

    IMPORTANT
    ---------
    This backend is initially intended for:

        - reduced-size spheres
        - cropped regions
        - representative wavelengths/angles
        - validation of SplitStepSolver

    It is NOT currently differentiable through PyTorch.
    """

    def __init__(
        self,
        resolution_per_um=40,
        length_unit_m=1e-6,
        pml_um=0.5,
        air_padding_um=1.0,
        source_bandwidth_fraction=0.05,
        run_after_sources=100,
        max_estimated_cells=100_000_000,
    ):

        if mp is None:
            raise ImportError(
                "Meep is not installed. Install the "
                "official Meep Python package/environment "
                "before using MaxwellSolver."
            )

        self.resolution_per_um = (
            resolution_per_um
        )

        self.length_unit_m = (
            length_unit_m
        )

        self.pml_um = (
            pml_um
        )

        self.air_padding_um = (
            air_padding_um
        )

        self.source_bandwidth_fraction = (
            source_bandwidth_fraction
        )

        self.run_after_sources = (
            run_after_sources
        )

        self.max_estimated_cells = (
            max_estimated_cells
        )

        self._reference_cache = {}


    # =================================================
    # Unit conversion
    # =================================================

    def _to_meep_length(
        self,
        meters,
    ):
        return (
            meters
            / self.length_unit_m
        )


    # =================================================
    # MaterialGrid
    # =================================================

    def _material_grid(
        self,
        n_volume,
    ):
        """
        Convert physical refractive-index volume into a Meep
        MaterialGrid.

        PyTorch:
            [Nz, Ny, Nx]

        Meep MaterialGrid:
            [Nx, Ny, Nz]
        """

        n_xyz = np.transpose(
            n_volume,
            (2, 1, 0),
        )

        epsilon = (
            n_xyz**2
        )

        eps_min = 1.0

        eps_max = float(
            epsilon.max()
        )

        if eps_max <= eps_min:
            eps_max = (
                eps_min
                + 1e-9
            )

        weights = (
            epsilon
            - eps_min
        ) / (
            eps_max
            - eps_min
        )

        weights = np.clip(
            weights,
            0.0,
            1.0,
        )

        nx, ny, nz = (
            weights.shape
        )

        material_grid = mp.MaterialGrid(
            mp.Vector3(
                nx,
                ny,
                nz,
            ),
            mp.Medium(
                epsilon=eps_min
            ),
            mp.Medium(
                epsilon=eps_max
            ),
            weights=weights,
            do_averaging=True,
        )

        return material_grid


    # =================================================
    # Polarization vectors
    # =================================================

    def _polarizations(
        self,
        theta_x,
        theta_y,
    ):
        """
        Return two orthogonal transverse polarizations for
        unpolarized-light averaging.
        """

        k = np.array(
            [
                math.sin(theta_x),
                math.sin(theta_y),
                math.sqrt(
                    max(
                        0.0,
                        1.0
                        - math.sin(theta_x) ** 2
                        - math.sin(theta_y) ** 2,
                    )
                ),
            ],
            dtype=float,
        )

        k /= np.linalg.norm(k)

        zhat = np.array(
            [0.0, 0.0, 1.0]
        )

        s = np.cross(
            zhat,
            k,
        )

        if np.linalg.norm(s) < 1e-12:
            s = np.array(
                [1.0, 0.0, 0.0]
            )

        s /= np.linalg.norm(s)

        p = np.cross(
            k,
            s,
        )

        p /= np.linalg.norm(p)

        return (
            k,
            s,
            p,
        )


    # =================================================
    # Meep current source
    # =================================================

    def _plane_wave_sources(
        self,
        frequency,
        k_hat,
        polarization,
        source_z,
        source_size_x,
        source_size_y,
    ):

        kx = (
            frequency
            * k_hat[0]
        )

        ky = (
            frequency
            * k_hat[1]
        )

        def phase_function(r):

            return cmath.exp(
                1j
                * 2.0
                * math.pi
                * (
                    kx * r.x
                    + ky * r.y
                )
            )

        source_time = mp.GaussianSource(
            frequency=frequency,
            fwidth=(
                self.source_bandwidth_fraction
                * frequency
            ),
        )

        components = (
            mp.Ex,
            mp.Ey,
            mp.Ez,
        )

        sources = []

        for component, amplitude in zip(
            components,
            polarization,
        ):

            if abs(amplitude) < 1e-12:
                continue

            sources.append(
                mp.Source(
                    src=source_time,
                    component=component,
                    center=mp.Vector3(
                        0,
                        0,
                        source_z,
                    ),
                    size=mp.Vector3(
                        source_size_x,
                        source_size_y,
                        0,
                    ),
                    amplitude=float(amplitude),
                    amp_func=phase_function,
                )
            )

        return sources


    # =================================================
    # Cell-size safety
    # =================================================

    def _check_size(
        self,
        sx,
        sy,
        sz,
    ):

        estimated_cells = int(
            sx
            * sy
            * sz
            * self.resolution_per_um**3
        )

        if (
            estimated_cells
            > self.max_estimated_cells
        ):
            raise RuntimeError(
                "Requested Maxwell simulation is too large. "
                f"Estimated Yee cells: {estimated_cells:,}. "
                "Use a smaller validation geometry or lower "
                "resolution."
            )


    # =================================================
    # One polarization
    # =================================================

    def _run_polarization(
        self,
        n_volume,
        voxel_size,
        wavelength,
        theta_x,
        theta_y,
        polarization,
        include_object=True,
    ):

        wavelength_u = (
            self._to_meep_length(
                wavelength
            )
        )

        frequency = (
            1.0
            / wavelength_u
        )

        Nz, Ny, Nx = (
            n_volume.shape
        )

        object_x = self._to_meep_length(
            Nx * voxel_size
        )

        object_y = self._to_meep_length(
            Ny * voxel_size
        )

        object_z = self._to_meep_length(
            Nz * voxel_size
        )

        sx = (
            object_x
            + 2.0 * self.pml_um
        )

        sy = (
            object_y
            + 2.0 * self.pml_um
        )

        sz = (
            object_z
            + 2.0 * self.air_padding_um
            + 2.0 * self.pml_um
        )

        self._check_size(
            sx,
            sy,
            sz,
        )

        cell_size = mp.Vector3(
            sx,
            sy,
            sz,
        )

        pml = [
            mp.PML(
                thickness=self.pml_um
            )
        ]

        geometry = []

        if include_object:

            matgrid = (
                self._material_grid(
                    n_volume
                )
            )

            geometry.append(
                mp.Block(
                    center=mp.Vector3(),
                    size=mp.Vector3(
                        object_x,
                        object_y,
                        object_z,
                    ),
                    material=matgrid,
                )
            )

        source_z = (
            -0.5 * object_z
            - 0.5 * self.air_padding_um
        )

        detector_z = (
            +0.5 * object_z
            + 0.5 * self.air_padding_um
        )

        k_hat, _, _ = (
            self._polarizations(
                theta_x,
                theta_y,
            )
        )

        sources = (
            self._plane_wave_sources(
                frequency=frequency,
                k_hat=k_hat,
                polarization=polarization,
                source_z=source_z,
                source_size_x=object_x,
                source_size_y=object_y,
            )
        )

        sim = mp.Simulation(
            cell_size=cell_size,
            resolution=self.resolution_per_um,
            geometry=geometry,
            sources=sources,
            boundary_layers=pml,
            default_material=mp.air,
            force_complex_fields=True,
        )

        monitor = sim.add_dft_fields(
            [
                mp.Ex,
                mp.Ey,
                mp.Hx,
                mp.Hy,
            ],
            frequency,
            0,
            1,
            center=mp.Vector3(
                0,
                0,
                detector_z,
            ),
            size=mp.Vector3(
                object_x,
                object_y,
                0,
            ),
        )

        sim.run(
            until_after_sources=(
                self.run_after_sources
            )
        )

        Ex = sim.get_dft_array(
            monitor,
            mp.Ex,
            0,
        )

        Ey = sim.get_dft_array(
            monitor,
            mp.Ey,
            0,
        )

        Hx = sim.get_dft_array(
            monitor,
            mp.Hx,
            0,
        )

        Hy = sim.get_dft_array(
            monitor,
            mp.Hy,
            0,
        )

        # Time-averaged +z Poynting flux.
        Sz = (
            0.5
            * np.real(
                Ex
                * np.conj(Hy)
                - Ey
                * np.conj(Hx)
            )
        )

        return Sz


    # =================================================
    # Physical normalization
    # =================================================

    def _reference_key(
        self,
        wavelength,
        theta_x,
        theta_y,
        polarization_index,
    ):

        return (
            float(wavelength),
            float(theta_x),
            float(theta_y),
            int(polarization_index),
        )


    def _normalized_polarization(
        self,
        n_volume,
        voxel_size,
        wavelength,
        theta_x,
        theta_y,
        polarization,
        polarization_index,
        incident_irradiance,
    ):

        key = self._reference_key(
            wavelength,
            theta_x,
            theta_y,
            polarization_index,
        )

        if key not in self._reference_cache:

            reference = (
                self._run_polarization(
                    n_volume=n_volume,
                    voxel_size=voxel_size,
                    wavelength=wavelength,
                    theta_x=theta_x,
                    theta_y=theta_y,
                    polarization=polarization,
                    include_object=False,
                )
            )

            reference_mean = float(
                np.mean(reference)
            )

            self._reference_cache[
                key
            ] = reference_mean

        else:

            reference_mean = (
                self._reference_cache[
                    key
                ]
            )

        if abs(reference_mean) < 1e-15:
            raise RuntimeError(
                "Air-reference Poynting flux is zero; "
                "cannot normalize Maxwell output."
            )

        object_flux = (
            self._run_polarization(
                n_volume=n_volume,
                voxel_size=voxel_size,
                wavelength=wavelength,
                theta_x=theta_x,
                theta_y=theta_y,
                polarization=polarization,
                include_object=True,
            )
        )

        return (
            object_flux
            / reference_mean
            * incident_irradiance
        )


    # =================================================
    # One solar sample
    # =================================================

    def _run_sample(
        self,
        n_volume,
        voxel_size,
        wavelength,
        theta_x,
        theta_y,
        incident_irradiance,
    ):

        (
            _,
            s_pol,
            p_pol,
        ) = self._polarizations(
            theta_x,
            theta_y,
        )

        s_image = (
            self._normalized_polarization(
                n_volume=n_volume,
                voxel_size=voxel_size,
                wavelength=wavelength,
                theta_x=theta_x,
                theta_y=theta_y,
                polarization=s_pol,
                polarization_index=0,
                incident_irradiance=incident_irradiance,
            )
        )

        p_image = (
            self._normalized_polarization(
                n_volume=n_volume,
                voxel_size=voxel_size,
                wavelength=wavelength,
                theta_x=theta_x,
                theta_y=theta_y,
                polarization=p_pol,
                polarization_index=1,
                incident_irradiance=incident_irradiance,
            )
        )

        # Unpolarized sunlight.
        return (
            0.5
            * (
                s_image
                + p_image
            )
        )


    # =================================================
    # Public API
    # =================================================

    def forward(
        self,
        delta_n_raw,
        voxel_size,
        illumination,
        volume,
        distance_after_volume,
        num_samples,
        batch_size=None,
        resample=True,
        output_shape=None,
    ):
        """
        Full-Maxwell validation.

        batch_size is accepted for API compatibility but Meep
        samples are currently evaluated sequentially.
        """

        del distance_after_volume
        del batch_size

        with torch.no_grad():

            n_volume_tensor = (
                build_refractive_index_volume(
                    volume=volume,
                    delta_n_raw=delta_n_raw,
                )
            )

            n_volume = (
                n_volume_tensor
                .detach()
                .cpu()
                .numpy()
            )

            (
                wavelengths,
                theta_x,
                theta_y,
                weights,
            ) = illumination.sample(
                num_samples=num_samples,
                resample=resample,
            )

            wavelengths = (
                wavelengths
                .detach()
                .cpu()
                .numpy()
            )

            theta_x = (
                theta_x
                .detach()
                .cpu()
                .numpy()
            )

            theta_y = (
                theta_y
                .detach()
                .cpu()
                .numpy()
            )

            weights = (
                weights
                .detach()
                .cpu()
                .numpy()
            )

            combined = None

            for (
                wavelength,
                tx,
                ty,
                weight,
            ) in zip(
                wavelengths,
                theta_x,
                theta_y,
                weights,
            ):

                image = (
                    self._run_sample(
                        n_volume=n_volume,
                        voxel_size=voxel_size,
                        wavelength=float(
                            wavelength
                        ),
                        theta_x=float(tx),
                        theta_y=float(ty),
                        incident_irradiance=(
                            illumination.irradiance
                        ),
                    )
                )

                if combined is None:

                    combined = (
                        weight
                        * image
                    )

                else:

                    combined += (
                        weight
                        * image
                    )

            combined = torch.as_tensor(
                combined,
                dtype=volume.dtype,
                device=volume.device,
            )

            if output_shape is not None:

                combined = F.interpolate(
                    combined[
                        None,
                        None,
                    ],
                    size=output_shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]

            return {
                "combined": combined,
                "wavelengths": torch.as_tensor(
                    wavelengths,
                    dtype=volume.dtype,
                    device=volume.device,
                ),
                "theta_x": torch.as_tensor(
                    theta_x,
                    dtype=volume.dtype,
                    device=volume.device,
                ),
                "theta_y": torch.as_tensor(
                    theta_y,
                    dtype=volume.dtype,
                    device=volume.device,
                ),
                "weights": torch.as_tensor(
                    weights,
                    dtype=volume.dtype,
                    device=volume.device,
                ),
            }