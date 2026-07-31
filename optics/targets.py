import torch

def vertical_line(N, sigma):
    x = torch.arange(N)

    line = torch.exp(
        -(x - N//2)**2 / (2 * sigma**2)
    )

    target = line.repeat(N, 1)

    return target