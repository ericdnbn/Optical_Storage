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
    Approximate sunlight using multiple wavelengths
    and multiple incident angles.

    The forward model will iterate over every
    wavelength-angle combination and average the
    resulting intensities.
    """

    def __init__(
        self,
        wavelengths,
        wavelength_weights=None,
        irradiance=120.0,
        divergence=0.00465,
        angular_samples=3,
        angle_weights=None,
        angles_deg=None,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            irradiance=irradiance,
            device=device,
            dtype=dtype
        )

        self.wavelengths = wavelengths

        if wavelength_weights is None:
            self.wavelength_weights = torch.ones(
                len(wavelengths),
                dtype=dtype,
                device=device
            )
        else:
            self.wavelength_weights = torch.as_tensor(
                wavelength_weights,
                dtype=dtype,
                device=device
            )
        
        self.wavelength_weights /= self.wavelength_weights.sum()


        # --------------------------------------------------
        # Angular samples
        # --------------------------------------------------

        if angles_deg is not None:

            # Explicit angle values supplied in degrees
            angles = torch.as_tensor(
                angles_deg,
                dtype=dtype,
                device=device,
            )

            angles = torch.deg2rad(angles)

        else:

            # Original behavior:
            # generate evenly spaced angles from
            # -divergence to +divergence

            conv_divergence = torch.deg2rad(
                torch.tensor(
                    divergence,
                    dtype=dtype,
                    device=device
                )
            )

            angles = torch.linspace(
                -conv_divergence,
                conv_divergence,
                angular_samples,
                device=device,
                dtype=dtype,
            )

        self.theta_x = angles
        self.theta_y = angles

        if angle_weights is None:
            self.angle_weights = torch.ones(
                len(angles),
                dtype=dtype,
                device=device,
            )
        else:
            self.angle_weights = torch.as_tensor(
                angle_weights,
                dtype=dtype,
                device=device,
            )

        self.angle_weights /= self.angle_weights.sum()

        self.device = device

        self.dtype = dtype
    
    @property
    def effective_wavelength(self):
        wavelength_weights = self.wavelength_weights / self.wavelength_weights.sum()
        return torch.sum(wavelength_weights * self.wavelengths)

    def generate_sources(self, volume):
    
        sources = []

        for wavelength, wavelength_weight in zip(
            self.wavelengths,
            self.wavelength_weights,
        ):

            for ix, tx in enumerate(self.theta_x):

                for iy, ty in enumerate(self.theta_y):

                    beam = CollimatedBeam(
                        wavelength=wavelength,
                        theta_x=tx,
                        theta_y=ty,
                        irradiance=self.irradiance,
                        device=self.device,
                        dtype=self.dtype,
                    )

                    field = beam.generate_sources(volume)[0]["field"]

                    source_weight = (
                        wavelength_weight
                        * self.angle_weights[ix]
                        * self.angle_weights[iy]
                    )

                    sources.extend(
                        self.build_source(
                            field,
                            wavelength,
                            source_weight,
                        )
                    )

        return sources