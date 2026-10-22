import torch
import torch.nn as nn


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



class PlaneWave(Illumination):
    
    """
    Uniform plane wave propagating along +z.
    """

    def __init__(
        self,
        wavelength,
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

    @property
    def effective_wavelength(self):
        return self.wavelength

    def generate_sources(self, volume):
        
        amplitude = torch.sqrt(
            torch.as_tensor(
                self.irradiance,
                dtype=self.dtype,
                device=self.device,
            )
        )

        field = torch.full(
            (volume.grid_voxels, volume.grid_voxels),
            amplitude,
            dtype=torch.complex128,
            device=self.device,
        )

        return self.build_source(
            field,
            self.wavelength
        )
    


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
            self.amplitude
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
            self.amplitude
            * torch.exp(1j * k * R)
            / R
        )

        return self.build_source(
            field,
            self.wavelength
        )


# =====================================================
# Deterministic illumination for solver comparison
# =====================================================

class SingleBeamIllumination:

    def __init__(
        self,
        wavelength,
        theta_x=0.0,
        theta_y=0.0,
        irradiance=1.0,
        device="cpu",
        dtype=torch.float64,
    ):

        self.wavelength = torch.as_tensor(
            wavelength,
            dtype=dtype,
            device=device,
        )

        self.theta_x = torch.as_tensor(
            theta_x,
            dtype=dtype,
            device=device,
        )

        self.theta_y = torch.as_tensor(
            theta_y,
            dtype=dtype,
            device=device,
        )

        self.irradiance = (
            irradiance
        )

        self.device = (
            device
        )

        self.dtype = (
            dtype
        )


    def sample(
        self,
        num_samples,
        resample=True,
    ):

        if num_samples != 1:

            raise ValueError(
                "SingleBeamIllumination supports "
                "num_samples=1 only."
            )

        weights = torch.ones(
            1,
            dtype=self.dtype,
            device=self.device,
        )

        return (
            self.wavelength[None],
            self.theta_x[None],
            self.theta_y[None],
            weights,
        )


    def generate_fields(
        self,
        volume,
        wavelengths,
        theta_x,
        theta_y,
    ):

        X, Y = (
            volume.entrance_coordinates
        )

        X = X.to(
            device=self.device,
            dtype=self.dtype,
        )

        Y = Y.to(
            device=self.device,
            dtype=self.dtype,
        )

        wavelengths = (
            wavelengths[
                :, None, None
            ]
        )

        theta_x = (
            theta_x[
                :, None, None
            ]
        )

        theta_y = (
            theta_y[
                :, None, None
            ]
        )

        k = (
            2.0
            * torch.pi
            / wavelengths
        )

        phase = (
            k
            * (
                X[None]
                * torch.sin(theta_x)
                +
                Y[None]
                * torch.sin(theta_y)
            )
        )

        amplitude = torch.sqrt(
            torch.as_tensor(
                self.irradiance,
                dtype=self.dtype,
                device=self.device,
            )
        )

        fields = (
            amplitude
            * torch.exp(
                1j
                * phase
            )
        )

        return fields


    def clear_cache(
        self,
    ):
        pass
    

class CollimatedBeam(Illumination):
    
    def __init__(
        self,
        wavelength,
        irradiance=1.0,
        theta_x=0.0,
        theta_y=0.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            irradiance,
            device,
            dtype,
        )

        self.wavelength = wavelength

        self.theta_x = theta_x
        self.theta_y = theta_y

    @property
    def effective_wavelength(self):
        return self.wavelength

    def generate_sources(self, volume):

        X, Y = volume.entrance_coordinates

        k = (
            2
            * torch.pi
            / self.wavelength
        )


        phase = (
            k
            * (
                X * torch.sin(self.theta_x)
                + Y * torch.sin(self.theta_y)
            )
        )

        amplitude = torch.sqrt(
            torch.as_tensor(
                self.irradiance,
                dtype=self.dtype,
                device=self.device,
            )
        )

        field = amplitude * torch.exp(1j * phase)

        return self.build_source(
            field,
            self.wavelength
        )
    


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

    def generate_fields(
        self,
        volume,
        wavelengths,
        theta_x,
        theta_y,
    ):
        """
        Generate a batch of collimated solar fields.

        Parameters
        ----------
        wavelengths : tensor [B]
        theta_x : tensor [B]
        theta_y : tensor [B]

        Returns
        -------
        fields : complex tensor [B, N, N]
        """

        X, Y = volume.entrance_coordinates

        X = X.to(
            device=self.device,
            dtype=self.dtype,
        )

        Y = Y.to(
            device=self.device,
            dtype=self.dtype,
        )

        # --------------------------------------------------
        # Add spatial dimensions for broadcasting
        #
        # wavelength:
        #     [B] -> [B, 1, 1]
        #
        # coordinates:
        #     [N, N] -> broadcast against B
        # --------------------------------------------------

        wavelength_batch = wavelengths[:, None, None]

        theta_x_batch = theta_x[:, None, None]
        theta_y_batch = theta_y[:, None, None]

        k = (
            2.0
            * torch.pi
            / wavelength_batch
        )

        phase = (
            k
            * (
                X[None, :, :]
                * torch.sin(theta_x_batch)
                +
                Y[None, :, :]
                * torch.sin(theta_y_batch)
            )
        )

        # --------------------------------------------------
        # Scalar-field convention:
        #
        #     |field|² = irradiance [W/m²]
        # --------------------------------------------------

        amplitude = torch.sqrt(
            torch.as_tensor(
                self.irradiance,
                dtype=self.dtype,
                device=self.device,
            )
        )

        fields = (
            amplitude
            * torch.exp(1j * phase)
        )

        return fields

    def clear_cache(self):
        self._cached_samples = None