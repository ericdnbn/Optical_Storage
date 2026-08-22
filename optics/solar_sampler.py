import torch

from optics.solar_spectrum import load_astm_g173


class SolarSampler:
    """
    Quasi-Monte Carlo sampler for direct sunlight.

    Samples illumination conditions from:

        1. ASTM G173 direct solar spectral distribution
        2. Finite angular extent of the solar disk
        3. Optional linear limb-darkening distribution

    A 3-dimensional Sobol sequence is used:

        u[:, 0] -> wavelength
        u[:, 1] -> radial position on solar disk
        u[:, 2] -> azimuthal position on solar disk

    The returned samples are drawn directly from the desired
    probability distributions, so every source can later use
    the same Monte Carlo/QMC weight:

        weight = 1 / num_samples

    Parameters
    ----------
    spectrum_path : str or Path
        Path to the ASTM G173 CSV file.

    wavelength_range_nm : tuple[float, float]
        Minimum and maximum modeled wavelengths in nanometers.

    solar_radius_deg : float
        Apparent angular radius of the Sun in degrees.

    limb_darkening_u : float
        Linear limb-darkening coefficient.

        Uses:

            I(mu) / I(1) = 1 - u * (1 - mu)

        where:

            mu = sqrt(1 - rho^2)

        and rho is normalized radial position on the solar disk.

        Set to 0.0 for a uniformly bright solar disk.

    radial_cdf_resolution : int
        Number of samples used to numerically construct the
        limb-darkened radial CDF.

    scramble : bool
        Whether to scramble the Sobol sequence.

    seed : int or None
        Seed used for Sobol scrambling.

    device : str or torch.device
        Device on which returned samples are stored.

    dtype : torch.dtype
        Floating-point dtype.
    """

    def __init__(
        self,
        spectrum_path,
        wavelength_range_nm=(400.0, 700.0),
        solar_radius_deg=0.2666,
        limb_darkening_u=0.6,
        radial_cdf_resolution=8193,
        scramble=True,
        seed=None,
        device="cpu",
        dtype=torch.float64,
    ):

        self.spectrum_path = spectrum_path

        self.wavelength_min_nm = wavelength_range_nm[0]
        self.wavelength_max_nm = wavelength_range_nm[1]

        self.solar_radius_deg = solar_radius_deg
        self.solar_radius_rad = torch.deg2rad(
            torch.tensor(
                solar_radius_deg,
                dtype=dtype,
                device=device,
            )
        )

        self.limb_darkening_u = limb_darkening_u

        self.radial_cdf_resolution = radial_cdf_resolution

        self.device = torch.device(device)
        self.dtype = dtype

        # --------------------------------------------------
        # Load ASTM G173 spectrum
        # --------------------------------------------------

        wavelengths_nm, spectral_irradiance = load_astm_g173(
            spectrum_path,
            device=device,
            dtype=dtype,
        )

        wavelengths_nm = wavelengths_nm.to(
            device=self.device,
            dtype=self.dtype,
        )

        spectral_irradiance = spectral_irradiance.to(
            device=self.device,
            dtype=self.dtype,
        )

        # --------------------------------------------------
        # Restrict spectrum to desired wavelength range
        # --------------------------------------------------

        (
            self.spectrum_wavelengths_nm,
            self.spectral_irradiance,
        ) = self._restrict_spectrum(
            wavelengths_nm,
            spectral_irradiance,
            self.wavelength_min_nm,
            self.wavelength_max_nm,
        )

        # --------------------------------------------------
        # Construct spectral inverse CDF
        # --------------------------------------------------

        (
            self.spectral_cdf,
            self.band_irradiance_w_m2,
        ) = self._build_cdf(
            self.spectrum_wavelengths_nm,
            self.spectral_irradiance,
        )

        # --------------------------------------------------
        # Construct angular radial inverse CDF
        # --------------------------------------------------

        (
            self.radial_coordinates,
            self.radial_cdf,
        ) = self._build_radial_cdf()

        # --------------------------------------------------
        # Sobol engine
        #
        # Dimensions:
        #
        #   0 -> wavelength
        #   1 -> solar-disk radius
        #   2 -> solar-disk azimuth
        # --------------------------------------------------

        self.engine = torch.quasirandom.SobolEngine(
            dimension=3,
            scramble=scramble,
            seed=seed,
        )

    # ======================================================
    # Public API
    # ======================================================

    def sample(self, num_samples):
        """
        Generate quasi-random solar illumination samples.

        Parameters
        ----------
        num_samples : int
            Number of solar illumination samples.

        Returns
        -------
        wavelengths : torch.Tensor
            Shape = (num_samples,)
            Wavelengths in meters.

        theta_x : torch.Tensor
            Shape = (num_samples,)
            Incident x-angle in radians.

        theta_y : torch.Tensor
            Shape = (num_samples,)
            Incident y-angle in radians.
        """

        if num_samples <= 0:
            raise ValueError(
                "num_samples must be greater than zero."
            )

        # --------------------------------------------------
        # Draw Sobol points
        #
        # Shape:
        #
        #     [num_samples, 3]
        #
        # Values:
        #
        #     [0, 1)
        # --------------------------------------------------

        qmc = self.engine.draw(
            num_samples,
            dtype=self.dtype,
        ).to(self.device)

        u_wavelength = qmc[:, 0]
        u_radius = qmc[:, 1]
        u_azimuth = qmc[:, 2]

        # --------------------------------------------------
        # Spectral sampling
        # --------------------------------------------------

        wavelengths_nm = self._inverse_cdf(
            u_wavelength,
            self.spectral_cdf,
            self.spectrum_wavelengths_nm,
        )

        wavelengths = wavelengths_nm * 1e-9

        # --------------------------------------------------
        # Solar disk radial sampling
        #
        # rho is normalized:
        #
        #     rho = 0 -> center
        #     rho = 1 -> solar limb
        #
        # Limb darkening is already encoded in this CDF.
        # --------------------------------------------------

        rho = self._inverse_cdf(
            u_radius,
            self.radial_cdf,
            self.radial_coordinates,
        )

        angular_radius = (
            rho
            * self.solar_radius_rad
        )

        # --------------------------------------------------
        # Uniform azimuth
        # --------------------------------------------------

        phi = (
            2.0
            * torch.pi
            * u_azimuth
        )

        # --------------------------------------------------
        # Convert polar solar-disk coordinates to
        # x/y incident angles.
        #
        # Because the solar disk is very small,
        # these tangent-plane angular coordinates provide
        # an excellent approximation.
        # --------------------------------------------------

        theta_x = (
            angular_radius
            * torch.cos(phi)
        )

        theta_y = (
            angular_radius
            * torch.sin(phi)
        )

        return (
            wavelengths,
            theta_x,
            theta_y,
        )

    def reset(self):
        """
        Reset the Sobol sequence back to its initial state.
        """

        self.engine.reset()

    # ======================================================
    # Spectrum
    # ======================================================

    def _restrict_spectrum(
        self,
        wavelengths_nm,
        irradiance,
        wavelength_min_nm,
        wavelength_max_nm,
    ):
        """
        Restrict ASTM spectrum to the requested spectral band.

        Endpoint values are interpolated if the requested
        wavelength boundaries do not occur exactly in the
        ASTM data.
        """

        if wavelength_min_nm >= wavelength_max_nm:
            raise ValueError(
                "wavelength_range_nm must satisfy "
                "min < max."
            )

        if wavelength_min_nm < wavelengths_nm.min():
            raise ValueError(
                "Requested minimum wavelength lies below "
                "the available ASTM spectrum."
            )

        if wavelength_max_nm > wavelengths_nm.max():
            raise ValueError(
                "Requested maximum wavelength lies above "
                "the available ASTM spectrum."
            )

        # --------------------------------------------------
        # Interior ASTM samples
        # --------------------------------------------------

        mask = (
            (wavelengths_nm > wavelength_min_nm)
            &
            (wavelengths_nm < wavelength_max_nm)
        )

        interior_wavelengths = wavelengths_nm[mask]
        interior_irradiance = irradiance[mask]

        # --------------------------------------------------
        # Interpolate irradiance exactly at requested bounds
        # --------------------------------------------------

        min_tensor = torch.tensor(
            [wavelength_min_nm],
            dtype=self.dtype,
            device=self.device,
        )

        max_tensor = torch.tensor(
            [wavelength_max_nm],
            dtype=self.dtype,
            device=self.device,
        )

        irradiance_min = self._linear_interpolate(
            min_tensor,
            wavelengths_nm,
            irradiance,
        )

        irradiance_max = self._linear_interpolate(
            max_tensor,
            wavelengths_nm,
            irradiance,
        )

        # --------------------------------------------------
        # Assemble exact requested spectral interval
        # --------------------------------------------------

        selected_wavelengths = torch.cat(
            [
                min_tensor,
                interior_wavelengths,
                max_tensor,
            ]
        )

        selected_irradiance = torch.cat(
            [
                irradiance_min,
                interior_irradiance,
                irradiance_max,
            ]
        )

        return (
            selected_wavelengths,
            selected_irradiance,
        )

    # ======================================================
    # Angular distribution
    # ======================================================

    def _build_radial_cdf(self):
        """
        Construct the radial probability distribution over
        the apparent solar disk.

        Uses a linear limb-darkening law:

            I(mu) = 1 - u * (1 - mu)

        with:

            mu = sqrt(1 - rho^2)

        Because the area of an annulus grows as rho d(rho),
        the radial probability density is:

            p(rho) ∝ rho * I(mu)
        """

        if not (
            0.0
            <= self.limb_darkening_u
            <= 1.0
        ):
            raise ValueError(
                "limb_darkening_u must be between 0 and 1."
            )

        rho = torch.linspace(
            0.0,
            1.0,
            self.radial_cdf_resolution,
            dtype=self.dtype,
            device=self.device,
        )

        # --------------------------------------------------
        # Geometry of the projected solar disk
        #
        # rho = sin(alpha_surface)
        #
        # therefore:
        #
        # mu = cos(alpha_surface)
        #    = sqrt(1 - rho²)
        # --------------------------------------------------

        mu = torch.sqrt(
            torch.clamp(
                1.0 - rho**2,
                min=0.0,
            )
        )

        # --------------------------------------------------
        # Linear limb darkening
        # --------------------------------------------------

        brightness = (
            1.0
            - self.limb_darkening_u
            * (1.0 - mu)
        )

        # --------------------------------------------------
        # Radial probability density
        #
        # Disk area element:
        #
        #     dA ∝ rho d(rho) d(phi)
        # --------------------------------------------------

        radial_pdf = (
            rho
            * brightness
        )

        radial_cdf, _ = self._build_cdf(
            rho,
            radial_pdf,
        )

        return (
            rho,
            radial_cdf,
        )

    # ======================================================
    # Numerical utilities
    # ======================================================

    def _build_cdf(
        self,
        x,
        density,
    ):
        """
        Numerically integrate a density using the trapezoidal
        rule and construct a normalized cumulative distribution.

        Returns
        -------
        cdf : torch.Tensor
            Normalized cumulative distribution.

        integral : torch.Tensor
            Integral of the unnormalized density.
        """

        if x.ndim != 1:
            raise ValueError(
                "x must be one-dimensional."
            )

        if density.ndim != 1:
            raise ValueError(
                "density must be one-dimensional."
            )

        if len(x) != len(density):
            raise ValueError(
                "x and density must have the same length."
            )

        if len(x) < 2:
            raise ValueError(
                "At least two samples are required "
                "to build a CDF."
            )

        dx = (
            x[1:]
            - x[:-1]
        )

        trapezoids = (
            0.5
            * (
                density[:-1]
                + density[1:]
            )
            * dx
        )

        cumulative = torch.cat(
            [
                torch.zeros(
                    1,
                    dtype=self.dtype,
                    device=self.device,
                ),
                torch.cumsum(
                    trapezoids,
                    dim=0,
                ),
            ]
        )

        total = cumulative[-1]

        if total <= 0:
            raise ValueError(
                "Distribution integral must be positive."
            )

        cdf = (
            cumulative
            / total
        )

        # Force numerical endpoint exactly to 1
        cdf[-1] = 1.0

        return (
            cdf,
            total,
        )

    def _inverse_cdf(
        self,
        u,
        cdf,
        values,
    ):
        """
        Transform uniform values u in [0, 1] into samples
        from a distribution represented by a numerical CDF.
        """

        # --------------------------------------------------
        # Find enclosing CDF interval
        # --------------------------------------------------

        indices = torch.searchsorted(
            cdf,
            u,
            right=True,
        )

        indices = torch.clamp(
            indices,
            min=1,
            max=len(cdf) - 1,
        )

        lower = indices - 1
        upper = indices

        cdf_lower = cdf[lower]
        cdf_upper = cdf[upper]

        value_lower = values[lower]
        value_upper = values[upper]

        denominator = (
            cdf_upper
            - cdf_lower
        )

        # Protect against locally flat CDF sections.
        denominator = torch.clamp(
            denominator,
            min=torch.finfo(self.dtype).eps,
        )

        fraction = (
            (u - cdf_lower)
            / denominator
        )

        samples = (
            value_lower
            + fraction
            * (
                value_upper
                - value_lower
            )
        )

        return samples

    def _linear_interpolate(
        self,
        query,
        x,
        y,
    ):
        """
        One-dimensional linear interpolation using PyTorch.
        """

        indices = torch.searchsorted(
            x,
            query,
            right=True,
        )

        indices = torch.clamp(
            indices,
            min=1,
            max=len(x) - 1,
        )

        lower = indices - 1
        upper = indices

        x0 = x[lower]
        x1 = x[upper]

        y0 = y[lower]
        y1 = y[upper]

        fraction = (
            (query - x0)
            / (x1 - x0)
        )

        return (
            y0
            + fraction
            * (y1 - y0)
        )