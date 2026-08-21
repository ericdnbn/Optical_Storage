import pandas as pd
import torch


def load_astm_g173(
    path,
    device="cpu",
    dtype=torch.float64,
):
    df = pd.read_csv(
        path,
        skiprows=1,
    )

    wavelengths_nm = torch.as_tensor(
        df["Wvlgth nm"].to_numpy(),
        dtype=dtype,
        device=device,
    )

    spectral_irradiance = torch.as_tensor(
        df["Direct+circumsolar W*m-2*nm-1"].to_numpy(),
        dtype=dtype,
        device=device,
    )

    return wavelengths_nm, spectral_irradiance