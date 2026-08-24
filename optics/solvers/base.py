from abc import ABC, abstractmethod


class OpticalSolver(ABC):
    """
    Common interface for optical forward solvers.
    """

    @abstractmethod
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
    ):
        raise NotImplementedError