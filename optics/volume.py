import torch
import torch.nn as nn


class Volume(nn.Module):
    """
    Base class for any optical volume.

    A Volume represents a 3D optical object that modifies the phase
    of an incoming light field as it propagates through it.

    Examples
    --------
    Sphere
    Cube
    Cylinder
    Imported mesh
    """

    def __init__(
        self,
        diameter,
        voxel_size,
        material="Fused Silica",
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
        padding_fraction = 0.25
    ):
        super().__init__()

        # --------------------------------------------------
        # Physical parameters
        # --------------------------------------------------

        self.diameter = float(diameter)
        self.radius = self.diameter / 2.0

        self.voxel_size = float(voxel_size)

        self.material = material

        self.optical_property = optical_property

        self.device = device

        self.dtype = dtype

        self.padding_fraction = float(padding_fraction)


        if material == "Fused Silica":
            self.base_index = 1.458

        else:
            raise ValueError(
                f"Unknown material: {material}"
            )

        # --------------------------------------------------
        # Determine grid dimensions
        # --------------------------------------------------

        self.object_voxels = int(
            torch.ceil(
                torch.tensor(
                    self.diameter / self.voxel_size
                )
            ).item()
        )

        self.padding_voxels = int(
            torch.ceil(
                torch.tensor(
                    self.padding_fraction * self.object_voxels
                )
            ).item()
        )

        self.grid_voxels = (
            self.object_voxels
            + 2 * self.padding_voxels
        )

        self.grid_diameter = (
            self.grid_voxels * self.voxel_size
        )
    
        # --------------------------------------------------
        # Geometry coordinate
        # --------------------------------------------------

        self._build_object_coordinates()

        # --------------------------------------------------
        # Geometry mask
        # --------------------------------------------------

        self.object_mask = self.build_geometry()


       


        # --------------------------------------------------
        # Physical object coordinate system
        # --------------------------------------------------
    def _build_object_coordinates(self):
        object_coords = (
            torch.arange(self.object_voxels, dtype=self.dtype)
            - self.object_voxels // 2
        ) * self.voxel_size

        self.object_x = object_coords.clone()
        self.object_y = object_coords.clone()
        self.object_z = object_coords.clone()

        self.object_X, self.object_Y, self.object_Z = torch.meshgrid(
            self.object_x,
            self.object_y,
            self.object_z,
            indexing="ij",
        )

       


    # ------------------------------------------------------

    def build_geometry(self):
        """
        Implemented by subclasses.
        """
        raise NotImplementedError

    # ------------------------------------------------------

    @property
    def object_shape(self):
        return (
            self.object_voxels,
            self.object_voxels,
            self.object_voxels,
        )
    
    # ------------------------------------------------------

    @property
    def grid_shape(self):
        return (
            self.grid_voxels,
            self.grid_voxels,
            self.grid_voxels,
        )
    
    # ------------------------------------------------------

    @property
    def entrance_coordinates(self):

        coords = (
            torch.arange(
                self.grid_voxels,
                dtype=self.dtype,
                device=self.device,
            )
            - self.grid_voxels // 2
        ) * self.voxel_size

        X, Y = torch.meshgrid(
            coords,
            coords,
            indexing="ij",
        )

        return X, Y

    # ------------------------------------------------------


    def summary(self):

        print()

        print(type(self).__name__)

        print("-" * 40)

        print(f"Material          : {self.material}")

        print(f"Sphere Diameter   : {self.diameter*1000:.2f} mm")

        print(f"Grid Diameter     : {self.grid_diameter*1000:.2f} mm")

        print(f"Object voxels     : {self.object_voxels}")

        print(f"Padding Fraction  : {self.padding_fraction:.2f}")

        print(f"Padding Width     : {self.padding_voxels*self.voxel_size*1000:.3f} mm")

        print(f"Padding voxels    : {self.padding_voxels}")

        print(f"Voxel size        : {self.voxel_size*1e6:.1f} μm")

        print(f"Sphere            : {self.object_Nx} x {self.object_Ny} x {self.object_Nz}")

        print(f"Grid              : {self.grid_Nx} x {self.grid_Ny} x {self.grid_Nz}")

        print(f"Total voxels      : {self.grid_Nx*self.grid_Ny*self.grid_Nz:,}")

        print(f"Inside object     : {self.mask.sum().item():,}")

        print()




class Sphere(Volume):
    
    """
    Voxelized fused silica sphere.
    """

    def build_geometry(self):
    
        object_distance_squared = (
            self.object_X**2
            + self.object_Y**2
            + self.object_Z**2
        )

        object_mask = (
            object_distance_squared
            <= self.radius**2
        )

        return object_mask.to(self.dtype)

    #def build_geometry(self):

    #    grid_distance_squared = (
    #        self.grid_X**2
    #        + self.grid_Y**2
    #        + self.grid_Z**2
    #    )

    #    mask = (
    #        grid_distance_squared
    #        <= self.radius**2
    #    )

    #    return mask.to(self.dtype)