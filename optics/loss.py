import torch

def optics_mse(intensity, target):
    mse = torch.mean(
        (intensity - target) ** 2
    )

    return mse

def optics_cosine(intensity, target, dim):
    cosine = 1 - torch.nn.functional.cosine_similarity(
        intensity.flatten(),
        target.flatten(),
        dim=0
    )

    return cosine