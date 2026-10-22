import torch
import torch.nn as nn
import math

def plane_wave_fields(volume, wavelengths, theta_x, theta_y, irradiance):
    """Shared scalar incident field, |E|^2 = irradiance (W/m^2).

    Angles are in radians; transverse direction cosines are sin(theta_x/y).
    This is the scalar convention used by SplitStepSolver, not SI electric
    field amplitude or Meep current-source amplitude.
    """
    X, Y = volume.entrance_coordinates
    X = X.to(device=volume.device, dtype=volume.dtype)
    Y = Y.to(device=volume.device, dtype=volume.dtype)
    wl = torch.as_tensor(wavelengths, dtype=volume.dtype, device=volume.device).reshape(-1, 1, 1)
    tx = torch.as_tensor(theta_x, dtype=volume.dtype, device=volume.device).reshape(-1, 1, 1)
    ty = torch.as_tensor(theta_y, dtype=volume.dtype, device=volume.device).reshape(-1, 1, 1)
    if bool(torch.any(torch.sin(tx)**2 + torch.sin(ty)**2 >= 1)):
        raise ValueError("Incident direction must have a positive real z component")
    amp = torch.sqrt(torch.as_tensor(irradiance, dtype=volume.dtype, device=volume.device))
    if bool(torch.any(amp < 0)) or not bool(torch.isfinite(amp).all()):
        raise ValueError("Irradiance must be finite and nonnegative")
    return amp * torch.exp(1j * (2 * torch.pi / wl) * (X[None] * torch.sin(tx) + Y[None] * torch.sin(ty)))


class PlaneWaveSpecification:
    """Solver-independent monochromatic plane wave parameters.

    polarization: 's', 'p', 'x', 'y', or 'unpolarized'. Scalar split-step
    ignores polarization; Maxwell uses it to choose vector excitations.
    """
    def __init__(self, wavelength, theta_x=0.0, theta_y=0.0,
                 irradiance=1.0, polarization="unpolarized"):
        self.wavelength = float(wavelength)
        self.theta_x = float(theta_x)
        self.theta_y = float(theta_y)
        self.irradiance = float(irradiance)
        self.polarization = str(polarization).lower()
        if self.wavelength <= 0 or self.irradiance < 0:
            raise ValueError("Wavelength must be positive and irradiance nonnegative")
        if self.polarization not in ("s", "p", "x", "y", "unpolarized"):
            raise ValueError("Unsupported polarization")
        if torch.sin(torch.tensor(self.theta_x))**2 + torch.sin(torch.tensor(self.theta_y))**2 >= 1:
            raise ValueError("Nonpropagating incident direction")


class Illumination(nn.Module):
    """
    Base class for all illumination sources.

    Every illumination object generates the complex optical field
    incident on the entrance surface of the optical volume.
    """

    def __init__(
        self,
        irradiance=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__()

        self.irradiance = irradiance
        self.polarization = "unpolarized"
        self.device = device
        self.dtype = dtype

    def generate_sources(self, volume):
        """
        Returns a list of source dictionaries.

        Each source contains

            field
            wavelength
            weight
        """
        raise NotImplementedError
    
    def build_source(self, field, wavelength, weight=1.0):
    
        return [{
            "field": field,
            "wavelength": wavelength,
            "weight": weight
        }]



class SingleBeamIllumination(Illumination):
    """One deterministic plane wave for both split-step and Maxwell solvers."""

    def __init__(self, wavelength, theta_x=0.0, theta_y=0.0,
                 irradiance=1.0, device="cpu", dtype=torch.float64,
                 polarization="unpolarized"):
        super().__init__(irradiance=irradiance, device=device, dtype=dtype)
        spec = PlaneWaveSpecification(wavelength, theta_x, theta_y, irradiance, polarization)
        self.wavelength = torch.as_tensor(spec.wavelength, dtype=dtype, device=device)
        self.theta_x = torch.as_tensor(spec.theta_x, dtype=dtype, device=device)
        self.theta_y = torch.as_tensor(spec.theta_y, dtype=dtype, device=device)
        self.polarization = spec.polarization

    @property
    def effective_wavelength(self):
        return float(self.wavelength)

    def sample(self, num_samples, resample=True):
        if num_samples != 1:
            raise ValueError("SingleBeamIllumination supports num_samples=1 only")
        return (self.wavelength.reshape(1), self.theta_x.reshape(1),
                self.theta_y.reshape(1),
                torch.ones(1, dtype=self.dtype, device=self.device))

    def generate_fields(self, volume, wavelengths, theta_x, theta_y):
        return plane_wave_fields(volume, wavelengths, theta_x, theta_y, self.irradiance)

    def generate_sources(self, volume):
        wl, tx, ty, _ = self.sample(1)
        return self.build_source(self.generate_fields(volume, wl, tx, ty)[0], float(wl[0]))

    def clear_cache(self):
        pass


class PlaneWave(SingleBeamIllumination):
    """Backward-compatible normal-incidence plane wave."""
    def __init__(self, wavelength, irradiance=1.0, device="cpu", dtype=torch.float64,
                 polarization="unpolarized"):
        super().__init__(wavelength, irradiance=irradiance, device=device,
                         dtype=dtype, polarization=polarization)


class GaussianBeam(Illumination):
    
    def __init__(
        self,
        wavelength,
        beam_waist,
        irradiance=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            irradiance,
            device,
            dtype,
        )

        self.wavelength = wavelength

        self.beam_waist = beam_waist
    
    @property
    def effective_wavelength(self):
        return self.wavelength

    def generate_sources(self, volume):

        X, Y = volume.entrance_coordinates

        r2 = X**2 + Y**2

        amplitude = (
            torch.sqrt(torch.as_tensor(self.irradiance, dtype=self.dtype, device=self.device))
            * torch.exp(
                -r2 / self.beam_waist**2
            )
        )

        field = amplitude.to(torch.complex128)

        return self.build_source(
            field,
            self.wavelength
        )
    


class PointSource(Illumination):
    
    def __init__(
        self,
        wavelength,
        distance,
        irradiance=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            irradiance,
            device,
            dtype,
        )

        self.wavelength = wavelength

        self.distance = distance

    @property
    def effective_wavelength(self):
        return self.wavelength

    def generate_sources(self, volume):

        X, Y = volume.entrance_coordinates

        R = torch.sqrt(
            X**2
            + Y**2
            + self.distance**2
        )

        k = (
            2
            * torch.pi
            / self.wavelength
        )

        field = (
            torch.sqrt(torch.as_tensor(self.irradiance, dtype=self.dtype, device=self.device))
            * self.distance * torch.exp(1j * k * R)
            / R
        )

        return self.build_source(
            field,
            self.wavelength
        )


class FiniteGaussianLaser:
    """
    One normally incident, coherent finite Gaussian beam
    compatible with SplitStepSolver.
    """

    def __init__(
        self,
        wavelength_m,
        waist_m,
        peak_irradiance_w_m2,
        device,
        dtype,
    ):
        self.wavelength = torch.tensor(
            wavelength_m,
            device=device,
            dtype=dtype,
        )

        self.waist_m = float(waist_m)
        self.irradiance = float(peak_irradiance_w_m2)

        self.device = device
        self.dtype = dtype

    def sample(self, num_samples, resample=True):
        if num_samples != 1:
            raise ValueError(
                "FiniteGaussianLaser has exactly one "
                "coherent sample"
            )

        zero = torch.zeros(
            1,
            device=self.device,
            dtype=self.dtype,
        )

        return (
            self.wavelength.reshape(1),
            zero,
            zero,
            torch.ones(
                1,
                device=self.device,
                dtype=self.dtype,
            ),
        )

    def generate_fields(
        self,
        volume,
        wavelengths,
        theta_x,
        theta_y,
    ):
        if not torch.allclose(
            theta_x, torch.zeros_like(theta_x)
        ):
            raise ValueError(
                "Only normal incidence is implemented"
            )

        if not torch.allclose(
            theta_y, torch.zeros_like(theta_y)
        ):
            raise ValueError(
                "Only normal incidence is implemented"
            )

        X, Y = volume.entrance_coordinates

        X = X.to(
            device=self.device,
            dtype=self.dtype,
        )

        Y = Y.to(
            device=self.device,
            dtype=self.dtype,
        )

        amplitude = (
            math.sqrt(self.irradiance)
            * torch.exp(
                -(X.square() + Y.square())
                / self.waist_m**2
            )
        )

        return (
            amplitude.to(torch.complex128)
            .unsqueeze(0)
            .expand(wavelengths.numel(), -1, -1)
        )


# =====================================================
# Deterministic illumination for solver comparison
# =====================================================

class CollimatedBeam(SingleBeamIllumination):
    """Backward-compatible angled plane wave."""
    def __init__(self, wavelength, irradiance=1.0, theta_x=0.0, theta_y=0.0,
                 device="cpu", dtype=torch.float64, polarization="unpolarized"):
        super().__init__(wavelength, theta_x=theta_x, theta_y=theta_y,
                         irradiance=irradiance, device=device, dtype=dtype,
                         polarization=polarization)


class Sunlight(Illumination):
    """
    Direct sunlight represented by QMC samples drawn from a
    SolarSampler.

    Samples wavelength and position on the solar disk directly
    from the physical solar distribution.

    Each source therefore has equal weight:

        weight = 1 / num_samples
    """

    def __init__(
        self,
        solar_sampler,
        irradiance=None,
        device="cpu",
        dtype=torch.float64,
    ):
        if irradiance is None:
            irradiance = float(
                solar_sampler.band_irradiance_w_m2.item()
            )

        super().__init__(
            irradiance=irradiance,
            device=device,
            dtype=dtype,
        )

        self.solar_sampler = solar_sampler

        self._cached_samples = None

    def sample(
        self,
        num_samples,
        resample=True,
    ):
        """
        Return wavelength and angular samples.

        Parameters
        ----------
        num_samples : int
            Number of QMC sunlight samples.

        resample : bool
            True:
                Draw new points from the advancing Sobol sequence.

            False:
                Reuse the currently cached samples if compatible.

        Returns
        -------
        wavelengths : tensor, shape [S]
            Wavelengths in meters.

        theta_x : tensor, shape [S]
            Incident x angles in radians.

        theta_y : tensor, shape [S]
            Incident y angles in radians.

        weights : tensor, shape [S]
            Equal QMC weights summing to 1.
        """

        if num_samples <= 0:
            raise ValueError(
                "num_samples must be greater than zero."
            )

        need_new_samples = (
            resample
            or self._cached_samples is None
            or len(self._cached_samples[0]) != num_samples
        )

        if need_new_samples:

            wavelengths, theta_x, theta_y = (
                self.solar_sampler.sample(
                    num_samples
                )
            )

            self._cached_samples = (
                wavelengths,
                theta_x,
                theta_y,
            )

        else:

            wavelengths, theta_x, theta_y = (
                self._cached_samples
            )

        weights = torch.full(
            (num_samples,),
            1.0 / num_samples,
            dtype=self.dtype,
            device=self.device,
        )

        return (
            wavelengths,
            theta_x,
            theta_y,
            weights,
        )

    def generate_fields(self, volume, wavelengths, theta_x, theta_y):
        return plane_wave_fields(volume, wavelengths, theta_x, theta_y, self.irradiance)

    def clear_cache(self):
        self._cached_samples = None