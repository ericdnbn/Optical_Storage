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
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__()

        self.amplitude = amplitude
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
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):

        super().__init__(
            amplitude,
            device,
            dtype,
        )

        self.wavelength = wavelength

    @property
    def effective_wavelength(self):
        return self.wavelength

    def generate_sources(self, volume):
        
        field = torch.full(
            (volume.grid_voxels, volume.grid_voxels),
            self.amplitude,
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
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            amplitude,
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
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            amplitude,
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
        amplitude=1.0,
        theta_x=0.0,
        theta_y=0.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            amplitude,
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

        field = self.amplitude * torch.exp(1j * phase)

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
        weights=None,
        amplitude=1.0,
        divergence=0.00465,
        angular_samples=3,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__()

        self.wavelengths = wavelengths

        if weights is None:
            self.weights = torch.ones(
                len(wavelengths),
                dtype=dtype,
                device=device
            )
        else:
            self.weights = torch.as_tensor(
                weights,
                dtype=dtype,
                device=device
            )

        self.amplitude = amplitude

        angles = torch.linspace(
            -divergence,
            divergence,
            angular_samples,
        )

        self.theta_x = angles
        self.theta_y = angles

        self.device = device

        self.dtype = dtype
    
    @property
    def effective_wavelength(self):
        weights = self.weights / self.weights.sum()
        return torch.sum(weights * self.wavelengths)

    def generate_sources(self, volume):
    
        sources = []

        num_angles = len(self.theta_x) * len(self.theta_y)

        for wavelength, weight in zip(
            self.wavelengths,
            self.weights,
        ):

            source_weight = weight / num_angles

            for tx in self.theta_x:

                for ty in self.theta_y:

                    beam = CollimatedBeam(
                        wavelength=wavelength,
                        theta_x=tx,
                        theta_y=ty,
                        amplitude=self.amplitude,
                        device=self.device,
                        dtype=self.dtype,
                    )

                    field = beam.generate_sources(volume)[0]["field"]

                    sources.extend(
                        self.build_source(
                            field,
                            wavelength,
                            source_weight,
                        )
                    )

        return sources