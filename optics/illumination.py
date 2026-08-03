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
        wavelength,
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__()

        self.wavelength = wavelength
        self.amplitude = amplitude
        self.device = device
        self.dtype = dtype

    def generate_field(self, volume):
        raise NotImplementedError



class PlaneWave(Illumination):
    
    """
    Uniform plane wave propagating along +z.
    """

    def generate_field(self, volume):
    
        return torch.full(
            (volume.grid_voxels, volume.grid_voxels),
            self.amplitude,
            dtype=torch.complex128,
            device=self.device,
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
            wavelength,
            amplitude,
            device,
            dtype,
        )

        self.beam_waist = beam_waist

    def generate_field(self, volume):

        X, Y = volume.entrance_coordinates()

        r2 = X**2 + Y**2

        amplitude = (
            self.amplitude
            * torch.exp(
                -r2 / self.beam_waist**2
            )
        )

        return amplitude.to(torch.complex128)
    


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
            wavelength,
            amplitude,
            device,
            dtype,
        )

        self.distance = distance

    def generate_field(self, volume):

        X, Y = volume.entrance_coordinates()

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

        return field
    

class CollimatedBeam(Illumination):
    
    def __init__(
        self,
        wavelength,
        theta_x=0.0,
        theta_y=0.0,
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__(
            wavelength,
            amplitude,
            device,
            dtype,
        )

        self.theta_x = theta_x
        self.theta_y = theta_y

    def generate_field(self, volume):

        X, Y = volume.entrance_coordinates()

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

        return field
    


class Sunlight(nn.Module):
    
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
        theta_x=None,
        theta_y=None,
        amplitude=1.0,
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__()

        self.wavelengths = wavelengths

        self.weights = (
            weights
            if weights is not None
            else [1.0] * len(wavelengths)
        )

        self.theta_x = (
            theta_x
            if theta_x is not None
            else [0.0]
        )

        self.theta_y = (
            theta_y
            if theta_y is not None
            else [0.0]
        )

        self.amplitude = amplitude

        self.device = device

        self.dtype = dtype

    def generate_sources(self):

        sources = []

        for wavelength, weight in zip(
            self.wavelengths,
            self.weights,
        ):

            for tx in self.theta_x:

                for ty in self.theta_y:

                    sources.append(

                        (
                            weight,

                            CollimatedBeam(
                                wavelength=wavelength,
                                theta_x=tx,
                                theta_y=ty,
                                amplitude=self.amplitude,
                                device=self.device,
                                dtype=self.dtype,
                            )
                        )

                    )

        return sources