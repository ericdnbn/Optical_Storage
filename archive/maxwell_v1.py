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
        reference_cv_tolerance=0.05,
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

        self.reference_cv_tolerance = float(reference_cv_tolerance)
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

    @staticmethod
    def _propagate_dft(fields, wavelength, spacing, distance, kx0=0.0, ky0=0.0):
        """Homogeneous-air vector angular-spectrum propagation, periodic XY."""
        if distance == 0:
            return fields
        shape = fields["Ex"].shape
        if len(shape) != 2 or shape[0] < 2 or shape[1] < 2:
            raise RuntimeError("Expected two-dimensional DFT monitor arrays")
        k0 = 2.0 * np.pi / wavelength
        ky = 2.0 * np.pi * np.fft.fftfreq(shape[0], d=spacing)
        kx = 2.0 * np.pi * np.fft.fftfreq(shape[1], d=spacing)
        KX, KY = np.meshgrid(kx, ky, indexing="xy")
        # Remove Bloch carrier before FFT: the envelope is periodic.
        xx = (np.arange(shape[1]) - shape[1] // 2) * spacing
        yy = (np.arange(shape[0]) - shape[0] // 2) * spacing
        X, Y = np.meshgrid(xx, yy, indexing="xy")
        carrier = np.exp(1j * (kx0 * X + ky0 * Y))
        kz = np.sqrt((k0**2 - (KX + kx0)**2 - (KY + ky0)**2).astype(complex))
        transfer = np.exp(1j * kz * distance)
        return {
            key: np.fft.ifft2(np.fft.fft2(value / carrier) * transfer) * carrier
            for key, value in fields.items()
        }

    @staticmethod
    def _poynting(fields):
        return 0.5 * np.real(
            fields["Ex"] * np.conj(fields["Hy"])
            - fields["Ey"] * np.conj(fields["Hx"])
        )

    def _run_polarization(
        self,
        n_volume,
        voxel_size,
        wavelength,
        theta_x,
        theta_y,
        polarization,
        include_object=True,
        distance_after_volume=0.0,
    ):
        if distance_after_volume < 0:
            raise ValueError("distance_after_volume must be nonnegative")
        wavelength_u = self._to_meep_length(wavelength)
        frequency = 1.0 / wavelength_u
        Nz, Ny, Nx = n_volume.shape
        dx = self._to_meep_length(voxel_size)
        object_x, object_y, object_z = Nx * dx, Ny * dx, Nz * dx
        # Transverse boundaries are periodic; only z has absorbing PML.
        sx, sy = object_x, object_y
        sz = object_z + 2.0 * (self.air_padding_um + self.pml_um)
        self._check_size(sx, sy, sz)
        geometry = []
        if include_object:
            geometry = [mp.Block(
                center=mp.Vector3(),
                size=mp.Vector3(object_x, object_y, object_z),
                material=self._material_grid(n_volume),
            )]
        source_z = -0.5 * object_z - 0.5 * self.air_padding_um
        # Place monitor as close to the exit as requested, but in air.
        monitor_offset = min(
            self._to_meep_length(distance_after_volume),
            0.5 * self.air_padding_um,
        )
        detector_z = 0.5 * object_z + monitor_offset
        remaining = self._to_meep_length(distance_after_volume) - monitor_offset
        k_hat, _, _ = self._polarizations(theta_x, theta_y)
        sources = self._plane_wave_sources(
            frequency=frequency,
            k_hat=k_hat,
            polarization=polarization,
            source_z=source_z,
            source_size_x=sx,
            source_size_y=sy,
        )
        # Bloch boundary phase must agree with the transverse source phase.
        k_point = mp.Vector3(frequency * k_hat[0], frequency * k_hat[1], 0)
        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, sz),
            resolution=self.resolution_per_um,
            geometry=geometry,
            sources=sources,
            boundary_layers=[mp.PML(thickness=self.pml_um, direction=mp.Z)],
            default_material=mp.air,
            k_point=k_point,
            force_complex_fields=True,
        )
        monitor = sim.add_dft_fields(
            [mp.Ex, mp.Ey, mp.Hx, mp.Hy],
            frequency, 0, 1,
            center=mp.Vector3(0, 0, detector_z),
            size=mp.Vector3(sx, sy, 0),
        )
        sim.run(until_after_sources=self.run_after_sources)
        fields = {
            "Ex": np.asarray(sim.get_dft_array(monitor, mp.Ex, 0)),
            "Ey": np.asarray(sim.get_dft_array(monitor, mp.Ey, 0)),
            "Hx": np.asarray(sim.get_dft_array(monitor, mp.Hx, 0)),
            "Hy": np.asarray(sim.get_dft_array(monitor, mp.Hy, 0)),
        }
        shapes = {v.shape for v in fields.values()}
        if len(shapes) != 1:
            raise RuntimeError(f"Inconsistent Meep monitor array shapes: {shapes}")
        if remaining > 0:
            fields = self._propagate_dft(
                fields, wavelength_u, dx, remaining,
                kx0=2.0 * np.pi * frequency * k_hat[0],
                ky0=2.0 * np.pi * frequency * k_hat[1],
            )
        return self._poynting(fields)

    # =================================================
    # Physical normalization
    # =================================================

    def _reference_key(
        self,
        wavelength,
        theta_x,
        theta_y,
        polarization_index,
        n_shape,
        voxel_size,
        distance_after_volume,
    ):

        return (
            tuple(n_shape),
            float(voxel_size),
            float(distance_after_volume),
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
        distance_after_volume,
    ):

        key = self._reference_key(
            wavelength,
            theta_x,
            theta_y,
            polarization_index,
            n_volume.shape,
            voxel_size,
            distance_after_volume,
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
                    distance_after_volume=distance_after_volume,
                )
            )

            reference_mean = float(np.mean(reference))
            reference_cv = float(np.std(reference) / max(abs(reference_mean), 1e-15))
            if reference_mean <= 0 or reference_cv > self.reference_cv_tolerance:
                raise RuntimeError(
                    "Meep air reference rejected: "
                    f"mean Sz={reference_mean:.6g}, CV={reference_cv:.4f}; "
                    f"required CV <= {self.reference_cv_tolerance:.4f}. "
                    "Do not use this run as a Maxwell validation reference."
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
                distance_after_volume=distance_after_volume,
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
        distance_after_volume,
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
                distance_after_volume=distance_after_volume,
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
                distance_after_volume=distance_after_volume,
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

        if distance_after_volume < 0:
            raise ValueError("distance_after_volume must be nonnegative")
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
                        distance_after_volume=distance_after_volume,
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

    def run_checkpointed(
        self, n_volume, voxel_size, wavelength, theta_x=0.0, theta_y=0.0,
        polarization='s', include_object=True, distance_after_volume=0.0,
        reference_flux_mean=None, incident_irradiance=120.0,
        max_checkpoints=40, checkpoint_interval=10.0,
        tolerance=0.01, consecutive_passes=2, callback=None,
    ):
        """Run one Maxwell case and emit each detector checkpoint via callback.

        Uses the same material, source, detector, and Poynting conventions as
        _run_polarization. For object runs, `reference_flux_mean` is the
        previously measured AIR flux for the SAME polarization and setup.
        Returns {flux, irradiance, reference_mean, converged, history}.
        `flux` is in Meep units; `irradiance` is W/m^2 or None for air.
        Checkpoints are diagnostics, not restartable FDTD state.
        """
        if max_checkpoints < 2 or checkpoint_interval <= 0:
            raise ValueError('Invalid checkpoint configuration')
        if include_object and (reference_flux_mean is None or reference_flux_mean <= 0):
            raise ValueError('Object run requires positive air reference flux')
        if polarization not in ('s', 'p'):
            raise ValueError("polarization must be 's' or 'p'")
        if distance_after_volume < 0:
            raise ValueError('distance_after_volume must be nonnegative')

        wavelength_u = self._to_meep_length(wavelength)
        frequency = 1.0 / wavelength_u
        nz, ny, nx = n_volume.shape
        dx = self._to_meep_length(voxel_size)
        sx, sy, oz = nx * dx, ny * dx, nz * dx
        sz = oz + 2.0 * (self.air_padding_um + self.pml_um)
        self._check_size(sx, sy, sz)
        geometry = []
        if include_object:
            geometry = [mp.Block(
                center=mp.Vector3(), size=mp.Vector3(sx, sy, oz),
                material=self._material_grid(n_volume),
            )]
        monitor_offset = min(
            self._to_meep_length(distance_after_volume),
            0.5 * self.air_padding_um,
        )
        remaining = self._to_meep_length(distance_after_volume) - monitor_offset
        source_z = -0.5 * oz - 0.5 * self.air_padding_um
        detector_z = 0.5 * oz + monitor_offset
        k_hat, s_pol, p_pol = self._polarizations(theta_x, theta_y)
        pol = s_pol if polarization == 's' else p_pol
        sources = self._plane_wave_sources(
            frequency, k_hat, pol, source_z, sx, sy,
        )
        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, sz),
            resolution=self.resolution_per_um,
            geometry=geometry, sources=sources,
            boundary_layers=[mp.PML(thickness=self.pml_um, direction=mp.Z)],
            default_material=mp.air,
            k_point=mp.Vector3(frequency * k_hat[0], frequency * k_hat[1], 0),
            force_complex_fields=True,
        )
        monitor = sim.add_dft_fields(
            [mp.Ex, mp.Ey, mp.Hx, mp.Hy], frequency, 0, 1,
            center=mp.Vector3(0, 0, detector_z),
            size=mp.Vector3(sx, sy, 0),
        )
        previous = None
        passes = 0
        converged = False
        history = []
        final_flux = None
        final_irradiance = None
        for step in range(1, max_checkpoints + 1):
            if step == 1:
                sim.run(until_after_sources=self.run_after_sources)
            else:
                sim.run(until=checkpoint_interval)
            fields = {
                key: np.asarray(sim.get_dft_array(monitor, component, 0)).copy()
                for key, component in (
                    ('Ex', mp.Ex), ('Ey', mp.Ey), ('Hx', mp.Hx), ('Hy', mp.Hy)
                )
            }
            if remaining > 0:
                fields = self._propagate_dft(
                    fields, wavelength_u, dx, remaining,
                    kx0=2*np.pi*frequency*k_hat[0],
                    ky0=2*np.pi*frequency*k_hat[1],
                )
            flux = np.asarray(self._poynting(fields), dtype=float)
            if not np.isfinite(flux).all():
                raise RuntimeError('Nonfinite Maxwell detector flux')
            irradiance = (
                flux * (incident_irradiance / reference_flux_mean)
                if include_object else None
            )
            complex_change = flux_change = pattern_change = None
            if previous is not None:
                norm_fields = np.sqrt(sum(np.vdot(v, v).real for v in fields.values()))
                diff_fields = np.sqrt(sum(
                    np.vdot(fields[k]-previous['fields'][k],
                            fields[k]-previous['fields'][k]).real
                    for k in fields
                ))
                complex_change = float(diff_fields / max(norm_fields, 1e-30))
                flux_change = float(
                    np.linalg.norm(flux-previous['flux']) /
                    max(np.linalg.norm(flux), 1e-30)
                )
                p = flux / max(np.linalg.norm(flux), 1e-30)
                q = previous['flux'] / max(np.linalg.norm(previous['flux']), 1e-30)
                pattern_change = float(np.linalg.norm(p-q))
            passed = (
                previous is not None and
                max(complex_change, flux_change, pattern_change) < tolerance
            )
            passes = passes + 1 if passed else 0
            converged = passes >= consecutive_passes
            record = {
                'checkpoint': step, 'meep_time': float(sim.meep_time()),
                'complex_change': complex_change, 'flux_change': flux_change,
                'pattern_change': pattern_change, 'converged': converged,
                'flux_mean': float(flux.mean()),
            }
            history.append(record)
            if callback is not None:
                callback(record, fields, flux, irradiance)
            final_flux = flux
            final_irradiance = irradiance
            if converged:
                break
            previous = {'fields': fields, 'flux': flux}
        return {
            'flux': final_flux, 'irradiance': final_irradiance,
            'reference_mean': float(final_flux.mean()) if not include_object else reference_flux_mean,
            'converged': converged, 'history': history,
        }
