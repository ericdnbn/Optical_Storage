import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# =====================================================
# Material properties
# =====================================================

MATERIAL_REFRACTIVE_INDICES = {
    "Fused Silica": 1.458,
    "Air": 1.0,
}


# =====================================================
# Base Volume
# =====================================================

class Volume(nn.Module):
    """
    Base class for all optical volumes.

    A Volume represents a 3-D physical object embedded inside
    a larger computational propagation grid.

    Subclasses are responsible only for constructing their
    unpadded object_mask.

    The parent class then constructs all common simulation
    geometry:

        object_shape
        grid_shape
        object_slices
        object_origin
        entrance_coordinates
        grid coordinates
        material properties

    Coordinate / tensor convention
    ------------------------------
    All 3-D tensors use:

        [z, y, x]

    The optical propagation direction is +z.

    The transverse optical field therefore has shape:

        [y, x]

    Notes
    -----
    The current split-step solver assumes a square transverse
    x-y propagation plane. The object itself does NOT need to
    have equal x and y dimensions; the parent class centers it
    inside a square transverse computational grid.
    """

    def __init__(
        self,
        voxel_size,
        object_mask,
        padding_fraction=0.05,
        material="Fused Silica",
        base_index=None,
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
    ):
        super().__init__()

        # =================================================
        # Validate basic inputs
        # =================================================

        if voxel_size <= 0:
            raise ValueError(
                "voxel_size must be greater than zero."
            )

        if padding_fraction < 0:
            raise ValueError(
                "padding_fraction must be non-negative."
            )

        self.device = torch.device(
            device
        )

        self.dtype = dtype

        self.voxel_size = float(
            voxel_size
        )

        self.padding_fraction = float(
            padding_fraction
        )

        self.material = material

        self.optical_property = (
            optical_property
        )

        # =================================================
        # Material refractive index
        # =================================================

        if base_index is not None:

            self.base_index = float(
                base_index
            )

        else:

            if (
                material
                not in MATERIAL_REFRACTIVE_INDICES
            ):
                raise ValueError(
                    f"Unknown material '{material}'. "
                    "Either add it to "
                    "MATERIAL_REFRACTIVE_INDICES or pass "
                    "base_index explicitly."
                )

            self.base_index = float(
                MATERIAL_REFRACTIVE_INDICES[
                    material
                ]
            )

        # =================================================
        # Object mask
        # =================================================

        object_mask = torch.as_tensor(
            object_mask,
            dtype=self.dtype,
            device=self.device,
        )

        if object_mask.ndim != 3:
            raise ValueError(
                "object_mask must have shape [z, y, x]."
            )

        if 0 in object_mask.shape:
            raise ValueError(
                "object_mask cannot contain an empty axis."
            )

        # Force binary occupancy representation.
        self.object_mask = (
            object_mask > 0.5
        ).to(
            dtype=self.dtype
        )

        # =================================================
        # Object dimensions
        # =================================================

        self.object_shape = tuple(
            int(v)
            for v in self.object_mask.shape
        )

        (
            self.object_voxels_z,
            self.object_voxels_y,
            self.object_voxels_x,
        ) = self.object_shape

        # Kept only for compatibility with older code that
        # assumed cubic objects.
        #
        # Do NOT use this for indexing new code.
        self.object_voxels = max(
            self.object_shape
        )

        # =================================================
        # Physical object dimensions
        # =================================================

        self.object_size_z = (
            self.object_voxels_z
            * self.voxel_size
        )

        self.object_size_y = (
            self.object_voxels_y
            * self.voxel_size
        )

        self.object_size_x = (
            self.object_voxels_x
            * self.voxel_size
        )

        self.object_size = (
            self.object_size_z,
            self.object_size_y,
            self.object_size_x,
        )

        # =================================================
        # Computational padding
        #
        # Use the largest object dimension to define a
        # consistent physical padding thickness.
        # =================================================

        reference_voxels = max(
            self.object_shape
        )

        self.padding_voxels = int(
            math.ceil(
                reference_voxels
                * self.padding_fraction
            )
        )

        # At least one air voxel if any padding was requested.
        if (
            self.padding_fraction > 0
            and self.padding_voxels == 0
        ):
            self.padding_voxels = 1

        # =================================================
        # Square transverse propagation grid
        #
        # x and y are padded to the same transverse dimension
        # because the current angular-spectrum solver assumes
        # N x N fields.
        # =================================================

        grid_voxels_z = (
            self.object_voxels_z
            + 2 * self.padding_voxels
        )

        grid_voxels_y = (
            self.object_voxels_y
            + 2 * self.padding_voxels
        )

        grid_voxels_x = (
            self.object_voxels_x
            + 2 * self.padding_voxels
        )

        self.grid_shape = (
            grid_voxels_z,
            grid_voxels_y,
            grid_voxels_x,
        )

        (
            self.grid_voxels_z,
            self.grid_voxels_y,
            self.grid_voxels_x,
        ) = self.grid_shape

        # Backward compatibility:
        #
        # illumination code currently uses:
        #
        #     volume.grid_voxels
        #
        # for the transverse N x N field.
        self.grid_voxels = max(
            grid_voxels_y,
            grid_voxels_x,
        )

        # =================================================
        # Center object in computational grid
        # =================================================

        z0 = (
            self.grid_voxels_z
            - self.object_voxels_z
        ) // 2

        y0 = (
            self.grid_voxels_y
            - self.object_voxels_y
        ) // 2

        x0 = (
            self.grid_voxels_x
            - self.object_voxels_x
        ) // 2

        z1 = (
            z0
            + self.object_voxels_z
        )

        y1 = (
            y0
            + self.object_voxels_y
        )

        x1 = (
            x0
            + self.object_voxels_x
        )

        self.object_origin = (
            z0,
            y0,
            x0,
        )

        self.object_end = (
            z1,
            y1,
            x1,
        )

        self.object_slices = (
            slice(z0, z1),
            slice(y0, y1),
            slice(x0, x1),
        )

        # =================================================
        # Physical computational dimensions
        # =================================================

        self.grid_size_z = (
            self.grid_voxels_z
            * self.voxel_size
        )

        self.grid_size_y = (
            self.grid_voxels_y
            * self.voxel_size
        )

        self.grid_size_x = (
            self.grid_voxels_x
            * self.voxel_size
        )

        self.grid_size = (
            self.grid_size_z,
            self.grid_size_y,
            self.grid_size_x,
        )

        # =================================================
        # Coordinates
        # =================================================

        self._build_coordinates()

    # =====================================================
    # Coordinate construction
    # =====================================================

    def _build_coordinates(
        self,
    ):
        """
        Construct centered physical coordinates for the
        propagation grid.

        All coordinates are in meters.

        Returns / stores
        ---------------
        x_coordinates : [Nx]
        y_coordinates : [Ny]
        z_coordinates : [Nz]

        entrance_coordinates :
            tuple (X, Y), each [Ny, Nx]

        These are used by plane-wave / collimated illumination.
        """

        self.x_coordinates = (
            torch.arange(
                self.grid_voxels_x,
                device=self.device,
                dtype=self.dtype,
            )
            - (
                self.grid_voxels_x
                - 1
            ) / 2.0
        ) * self.voxel_size

        self.y_coordinates = (
            torch.arange(
                self.grid_voxels_y,
                device=self.device,
                dtype=self.dtype,
            )
            - (
                self.grid_voxels_y
                - 1
            ) / 2.0
        ) * self.voxel_size

        self.z_coordinates = (
            torch.arange(
                self.grid_voxels_z,
                device=self.device,
                dtype=self.dtype,
            )
            - (
                self.grid_voxels_z
                - 1
            ) / 2.0
        ) * self.voxel_size

        Y, X = torch.meshgrid(
            self.y_coordinates,
            self.x_coordinates,
            indexing="ij",
        )

        self.entrance_coordinates = (
            X,
            Y,
        )

    # =====================================================
    # Convenience properties
    # =====================================================

    @property
    def transverse_shape(
        self,
    ):
        """
        Shape of an optical field on an x-y plane.
        """

        return (
            self.grid_voxels_y,
            self.grid_voxels_x,
        )

    @property
    def physical_volume_m3(
        self,
    ):
        """
        Approximate material volume represented by the
        voxelized object mask.
        """

        return (
            self.object_mask.sum().item()
            * self.voxel_size**3
        )

    @property
    def num_object_voxels(
        self,
    ):
        """
        Number of occupied material voxels.
        """

        return int(
            self.object_mask
            .sum()
            .item()
        )

    def __repr__(
        self,
    ):
        return (
            f"{self.__class__.__name__}("
            f"object_shape={self.object_shape}, "
            f"grid_shape={self.grid_shape}, "
            f"voxel_size={self.voxel_size:.3e} m, "
            f"material='{self.material}', "
            f"base_index={self.base_index})"
        )


# =====================================================
# Sphere
# =====================================================

class Sphere(Volume):
    """
    Solid spherical optical volume.
    """

    def __init__(
        self,
        diameter,
        voxel_size,
        padding_fraction=0.05,
        material="Fused Silica",
        base_index=None,
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
    ):

        if diameter <= 0:
            raise ValueError(
                "diameter must be greater than zero."
            )

        self.diameter = float(
            diameter
        )

        self.radius = (
            self.diameter / 2.0
        )

        # Number of object samples spanning the diameter.
        object_voxels = int(
            math.ceil(
                self.diameter
                / voxel_size
            )
        )

        object_voxels = max(
            object_voxels,
            1,
        )

        coordinates = (
            torch.arange(
                object_voxels,
                device=device,
                dtype=dtype,
            )
            - (
                object_voxels
                - 1
            ) / 2.0
        ) * voxel_size

        Z, Y, X = torch.meshgrid(
            coordinates,
            coordinates,
            coordinates,
            indexing="ij",
        )

        r2 = (
            X**2
            + Y**2
            + Z**2
        )

        object_mask = (
            r2
            <= self.radius**2
        )

        super().__init__(
            voxel_size=voxel_size,
            object_mask=object_mask,
            padding_fraction=padding_fraction,
            material=material,
            base_index=base_index,
            optical_property=optical_property,
            device=device,
            dtype=dtype,
        )


# =====================================================
# Cube / Rectangular prism
# =====================================================

class Cube(Volume):
    """
    Solid cube.

    Parameters
    ----------
    side_length : float
        Physical side length in meters.
    """

    def __init__(
        self,
        side_length,
        voxel_size,
        padding_fraction=0.05,
        material="Fused Silica",
        base_index=None,
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
    ):

        if side_length <= 0:
            raise ValueError(
                "side_length must be greater than zero."
            )

        self.side_length = float(
            side_length
        )

        object_voxels = int(
            math.ceil(
                self.side_length
                / voxel_size
            )
        )

        object_voxels = max(
            object_voxels,
            1,
        )

        object_mask = torch.ones(
            (
                object_voxels,
                object_voxels,
                object_voxels,
            ),
            dtype=torch.bool,
            device=device,
        )

        super().__init__(
            voxel_size=voxel_size,
            object_mask=object_mask,
            padding_fraction=padding_fraction,
            material=material,
            base_index=base_index,
            optical_property=optical_property,
            device=device,
            dtype=dtype,
        )


class RectangularPrism(Volume):
    """
    Solid rectangular prism.

    Parameters
    ----------
    size_z : float
        Physical length along z in meters.

    size_y : float
        Physical length along y in meters.

    size_x : float
        Physical length along x in meters.
    """

    def __init__(
        self,
        size_z,
        size_y,
        size_x,
        voxel_size,
        padding_fraction=0.05,
        material="Fused Silica",
        base_index=None,
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
    ):

        if (
            size_z <= 0
            or size_y <= 0
            or size_x <= 0
        ):
            raise ValueError(
                "All prism dimensions must be greater than zero."
            )

        self.size_z = float(
            size_z
        )

        self.size_y = float(
            size_y
        )

        self.size_x = float(
            size_x
        )

        Nz = max(
            1,
            int(
                math.ceil(
                    size_z
                    / voxel_size
                )
            ),
        )

        Ny = max(
            1,
            int(
                math.ceil(
                    size_y
                    / voxel_size
                )
            ),
        )

        Nx = max(
            1,
            int(
                math.ceil(
                    size_x
                    / voxel_size
                )
            ),
        )

        object_mask = torch.ones(
            (
                Nz,
                Ny,
                Nx,
            ),
            dtype=torch.bool,
            device=device,
        )

        super().__init__(
            voxel_size=voxel_size,
            object_mask=object_mask,
            padding_fraction=padding_fraction,
            material=material,
            base_index=base_index,
            optical_property=optical_property,
            device=device,
            dtype=dtype,
        )


# =====================================================
# Cylinder
# =====================================================

class Cylinder(Volume):
    """
    Solid cylinder aligned with the +z propagation axis.

    Parameters
    ----------
    diameter : float
        Cylinder diameter in meters.

    height : float
        Cylinder length along z in meters.
    """

    def __init__(
        self,
        diameter,
        height,
        voxel_size,
        padding_fraction=0.05,
        material="Fused Silica",
        base_index=None,
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
    ):

        if diameter <= 0:
            raise ValueError(
                "diameter must be greater than zero."
            )

        if height <= 0:
            raise ValueError(
                "height must be greater than zero."
            )

        self.diameter = float(
            diameter
        )

        self.radius = (
            self.diameter / 2.0
        )

        self.height = float(
            height
        )

        Nz = max(
            1,
            int(
                math.ceil(
                    self.height
                    / voxel_size
                )
            ),
        )

        Nxy = max(
            1,
            int(
                math.ceil(
                    self.diameter
                    / voxel_size
                )
            ),
        )

        x = (
            torch.arange(
                Nxy,
                device=device,
                dtype=dtype,
            )
            - (
                Nxy
                - 1
            ) / 2.0
        ) * voxel_size

        y = (
            torch.arange(
                Nxy,
                device=device,
                dtype=dtype,
            )
            - (
                Nxy
                - 1
            ) / 2.0
        ) * voxel_size

        Y, X = torch.meshgrid(
            y,
            x,
            indexing="ij",
        )

        transverse_mask = (
            X**2
            + Y**2
            <= self.radius**2
        )

        object_mask = (
            transverse_mask[None, :, :]
            .expand(
                Nz,
                -1,
                -1,
            )
            .clone()
        )

        super().__init__(
            voxel_size=voxel_size,
            object_mask=object_mask,
            padding_fraction=padding_fraction,
            material=material,
            base_index=base_index,
            optical_property=optical_property,
            device=device,
            dtype=dtype,
        )


# =====================================================
# Imported CAD / mesh geometry
# =====================================================

class ImportedMesh(Volume):
    """
    Optical volume imported from a triangulated mesh.

    Supported formats depend on trimesh and commonly include
    STL, OBJ, PLY, OFF, GLB, and GLTF.

    The mesh is converted into a [z, y, x] object_mask.

    Parameters
    ----------
    mesh_path : str or pathlib.Path
        Path to the mesh file.

    voxel_size : float
        Simulation voxel pitch in meters.

    mesh_unit_scale : float
        Conversion from mesh-coordinate units to meters.

        Examples:
            meters:      1.0
            millimeters: 1e-3
            micrometers: 1e-6

    center_mesh : bool
        Center mesh around its bounding-box center.

    fill : bool
        Fill the interior when using surface voxelization.
        Center voxelization always represents the solid interior.

    require_watertight : bool
        Require a watertight mesh.

    voxelization_method : str
        "center":
            Sample occupancy at voxel centers using
            trimesh point-in-mesh containment.

        "surface":
            Use trimesh surface voxelization, optionally
            followed by interior filling.

    padding_fraction : float
        Padding used by the parent Volume class.

    material : str
        Optical material name.

    base_index : float or None
        Optional refractive index override.

    optical_property : str
        Optical property representation.

    device : str
        PyTorch device.

    dtype : torch.dtype
        PyTorch floating-point dtype.
    """

    def __init__(
        self,
        mesh_path,
        voxel_size,
        mesh_unit_scale=1.0,
        center_mesh=True,
        fill=True,
        require_watertight=True,
        voxelization_method="center",
        padding_fraction=0.05,
        material="Fused Silica",
        base_index=None,
        optical_property="phase",
        device="cpu",
        dtype=torch.float64,
    ):

        # =================================================
        # Lazy import
        # =================================================

        try:
            import trimesh

        except ImportError as exc:
            raise ImportError(
                "ImportedMesh requires trimesh. "
                "Install it with:\n\n"
                "    mamba install -c conda-forge trimesh"
            ) from exc

        # =================================================
        # Validate inputs
        # =================================================

        mesh_path = Path(mesh_path)

        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Mesh file does not exist: {mesh_path}"
            )

        if voxel_size <= 0:
            raise ValueError(
                "voxel_size must be greater than zero."
            )

        if mesh_unit_scale <= 0:
            raise ValueError(
                "mesh_unit_scale must be greater than zero."
            )

        if voxelization_method not in ("center", "surface"):
            raise ValueError(
                "voxelization_method must be "
                "'center' or 'surface'."
            )

        if voxelization_method == "center" and not center_mesh:
            raise ValueError(
                "Center-based voxelization currently requires "
                "center_mesh=True."
            )

        # =================================================
        # Load mesh
        # =================================================

        loaded = trimesh.load(
            mesh_path,
            force="mesh",
        )

        if isinstance(loaded, trimesh.Scene):

            if len(loaded.geometry) == 0:
                raise ValueError(
                    "Imported scene contains no geometry."
                )

            mesh = trimesh.util.concatenate(
                tuple(loaded.geometry.values())
            )

        elif isinstance(loaded, trimesh.Trimesh):

            mesh = loaded

        else:

            raise TypeError(
                "Imported file could not be converted "
                "into a triangular mesh."
            )

        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError(
                "Imported mesh contains no usable geometry."
            )

        # =================================================
        # Convert mesh coordinates to meters
        # =================================================

        mesh = mesh.copy()

        mesh.apply_scale(
            float(mesh_unit_scale)
        )

        # =================================================
        # Clean geometry
        # =================================================

        mesh.remove_unreferenced_vertices()

        if require_watertight and not mesh.is_watertight:
            raise ValueError(
                "Imported mesh is not watertight. "
                "Export a closed solid mesh from CAD or set "
                "require_watertight=False for diagnostic use."
            )

        if (
            voxelization_method == "center"
            and not mesh.is_watertight
        ):
            raise ValueError(
                "Center-based voxelization requires "
                "a watertight mesh."
            )

        # =================================================
        # Center geometry
        # =================================================

        if center_mesh:

            bounds = mesh.bounds

            center = (
                bounds[0] + bounds[1]
            ) / 2.0

            mesh.apply_translation(
                -center
            )

        # =================================================
        # Store mesh metadata
        # =================================================

        self.mesh_path = str(mesh_path)

        self.mesh = mesh

        self.mesh_unit_scale = float(
            mesh_unit_scale
        )

        self.voxelization_method = voxelization_method

        self.mesh_bounds_m = (
            mesh.bounds.copy()
        )

        self.mesh_extents_m = (
            mesh.extents.copy()
        )

        self.mesh_volume_m3 = (
            float(mesh.volume)
            if mesh.is_watertight
            else None
        )

        # =================================================
        # Voxelization
        # =================================================

        if voxelization_method == "center":

            # ---------------------------------------------
            # Determine grid dimensions
            # ---------------------------------------------

            extents = mesh.extents

            Nx, Ny, Nz = [
                max(
                    1,
                    int(
                        math.ceil(
                            float(extent) / voxel_size
                        )
                    ),
                )
                for extent in extents
            ]

            # ---------------------------------------------
            # Construct centered voxel coordinates
            #
            # Matches the coordinate convention used by
            # native analytic volumes.
            # ---------------------------------------------

            x = (
                np.arange(Nx, dtype=np.float64)
                - (Nx - 1) / 2.0
            ) * voxel_size

            y = (
                np.arange(Ny, dtype=np.float64)
                - (Ny - 1) / 2.0
            ) * voxel_size

            z = (
                np.arange(Nz, dtype=np.float64)
                - (Nz - 1) / 2.0
            ) * voxel_size

            # ---------------------------------------------
            # Allocate occupancy array
            #
            # Trimesh convention: [x, y, z]
            # ---------------------------------------------

            occupancy_xyz = np.zeros(
                (Nx, Ny, Nz),
                dtype=np.bool_,
            )

            # ---------------------------------------------
            # Test voxel centers against the mesh
            #
            # Process one z-layer at a time to avoid
            # constructing an enormous 3D points array.
            # ---------------------------------------------

            X, Y = np.meshgrid(
                x,
                y,
                indexing="ij",
            )

            xy_points = np.column_stack(
                (
                    X.ravel(),
                    Y.ravel(),
                )
            )

            for k, z_value in enumerate(z):

                points = np.empty(
                    (xy_points.shape[0], 3),
                    dtype=np.float64,
                )

                points[:, :2] = xy_points
                points[:, 2] = z_value

                try:
                    inside = mesh.contains(points)

                except ImportError as exc:
                    raise ImportError(
                        "Center-based mesh voxelization "
                        "requires trimesh spatial dependencies. "
                        "Try installing:\n\n"
                        "    mamba install -c conda-forge rtree"
                    ) from exc

                occupancy_xyz[:, :, k] = (
                    inside.reshape(Nx, Ny)
                )

        else:

            # ---------------------------------------------
            # Original surface-based voxelization
            # ---------------------------------------------

            voxel_grid = mesh.voxelized(
                pitch=voxel_size,
            )

            if fill:
                voxel_grid = voxel_grid.fill()

            occupancy_xyz = np.asarray(
                voxel_grid.matrix,
                dtype=np.bool_,
            )

        # =================================================
        # Validate occupancy
        # =================================================

        if occupancy_xyz.ndim != 3:
            raise RuntimeError(
                "Voxelization did not produce "
                "a 3-D occupancy array."
            )

        if not occupancy_xyz.any():
            raise ValueError(
                "Voxelization produced an empty object mask. "
                "Check mesh dimensions, voxel size, "
                "and mesh integrity."
            )

        # =================================================
        # Convert axis convention
        #
        # trimesh:   [x, y, z]
        # simulator: [z, y, x]
        # =================================================

        occupancy_zyx = np.transpose(
            occupancy_xyz,
            (2, 1, 0),
        ).copy()

        object_mask = torch.from_numpy(
            occupancy_zyx
        ).to(
            device=device
        )

        # =================================================
        # Initialize common Volume state
        # =================================================

        super().__init__(
            voxel_size=voxel_size,
            object_mask=object_mask,
            padding_fraction=padding_fraction,
            material=material,
            base_index=base_index,
            optical_property=optical_property,
            device=device,
            dtype=dtype,
        )

        # =================================================
        # Voxelization diagnostics
        # =================================================

        self.voxelized_volume_m3 = (
            self.num_object_voxels
            * self.voxel_size**3
        )

        if (
            self.mesh_volume_m3 is not None
            and self.mesh_volume_m3 != 0
        ):

            self.voxelization_volume_error = (
                self.voxelized_volume_m3
                - self.mesh_volume_m3
            ) / self.mesh_volume_m3

        else:

            self.voxelization_volume_error = None