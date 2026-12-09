"""
This module contains all the functions related to wrapping NGSolve meshes to FEniCSx
We adopt the same docstring convention as the FEniCSx project, since this part of
the package will only be used in combination with FEniCSx.
"""

import inspect

import typing
import basix.ufl
import dolfinx

try:
    from dolfinx.io import gmshio
except ImportError:
    from dolfinx.io import gmsh as gmshio
import numpy as np
import numpy.typing as npt
import ufl
from packaging.version import Version
from mpi4py import MPI as _MPI
from ngsPETSc.utils.utils import find_permutation
from ngsPETSc import MeshMapping

# Map from Netgen cell type (integer tuple) to GMSH cell type
_ngs_to_cells = {(2, 3): 2, (3, 3): 2, (3, 4): 3, (2, 4): 3, (3, 4): 4}


def _dim_to_element_wrapper(ngmesh: typing.Any) -> dict[int, typing.Any]:
    """Convenience wrapper to extract elements from a NetGen mesh based on topological dimension"""
    return {
        1: ngmesh.Elements1D,
        2: ngmesh.Elements2D,
        3: ngmesh.Elements3D,
    }


def _numpy_trim(array: npt.ArrayLike, dtype: npt.DTypeLike) -> np.ndarray:
    """Trim zeros from a two dimensional numpy array along axis 1
    and return it as a specified dtype.

    Args:
        array: The input array to trim.
        dtype: The desired output dtype.
    Returns:
        The trimmed array.
    """
    if Version(np.__version__) >= Version("2.2"):
        trimmed = np.trim_zeros(
            array,
            "b",
            axis=1,
        ).astype(dtype)
    else:
        trimmed = np.array(
            [list(np.trim_zeros(a, "b")) for a in list(array)],
            dtype=dtype,
        )
    return trimmed


class GeometricModel:
    """
    This class is used to wrap a Netgen geometric model to a DOLFINx mesh.
    Args:
            geo: The Netgen model
            comm: The MPI communicator to use for mesh creation
    """

    def __init__(self, geo, comm: _MPI.Comm, comm_rank: int = 0):
        self.geo = geo
        self.comm = comm
        self.comm_rank = comm_rank

    @classmethod
    def create_default_partitioner(
        cls,
        ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.shared_facet,
        max_facet_to_cell_links: int = 2,
    ):
        """Create a default partitioner for the mesh based on the DOLFINx version."""
        if not hasattr(dolfinx.mesh, "create_cell_partitioner"):
            partitioner = dolfinx.graph.partitioner()
        else:
            sig = inspect.signature(dolfinx.mesh.create_cell_partitioner)
            part_kwargs = {}
            if "max_facet_to_cell_links" in sig.parameters:
                part_kwargs["max_facet_to_cell_links"] = max_facet_to_cell_links
            partitioner = dolfinx.mesh.create_cell_partitioner(
                ghost_mode, **part_kwargs
            )
        return partitioner

    def model_to_mesh(
        self,
        hmax: float,
        gdim: int = 2,
        partitioner: typing.Callable[
            [_MPI.Comm, int, int, dolfinx.cpp.graph.AdjacencyList_int32],
            dolfinx.cpp.graph.AdjacencyList_int32,
        ]
        | None = None,
        transform: typing.Any = None,
        routine: typing.Any = None,
        meshing_options: dict[str, typing.Any] | None = None,
        ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.shared_facet,
        max_facet_to_cell_links: int = 2,
        num_threads: int = 1,
    ) -> tuple[
        dolfinx.mesh.Mesh,
        tuple[dolfinx.mesh.MeshTags | None, dolfinx.mesh.MeshTags | None],
        dict[tuple[int, str], tuple[int, ...]],
    ]:
        """Given a NetGen model, take all physical entities of the highest
        topological dimension and create the corresponding linear DOLFINx mesh.

        Args:
            hmax: The maximum diameter of the elements in the triangulation
            model: The NetGen model
            gdim: Geometrical dimension of the mesh
            partitioner: Function that computes the parallel
                distribution of cells across MPI ranks
            transform: PETSc DMPLEX Transformation to be applied to the mesh
            routine: Function to be applied to the mesh after generation
                takes as plan the mesh and the NetGen model and returns the
                same objects after the routine has been applied.
            ghost_mode: The ghost mode to use for the mesh. Default is shared_facet.
            max_facet_to_cell_links: The maximum number of cells connected to any facet.
                If you have a T-jointed manifold this should be set to 3. If you have
                a more complex manifold this should be set to the maximum number of cells
                connected to any facet.
            num_threads: The number of threads to use for the loading of the mesh.

        Returns:
            A DOLFINx mesh for the given NetGen model. It also extracts cell tags,
            facet tags and a mapping from the NetGen label to the corresponding integer marker(s).
        """
        if partitioner is None:
            partitioner = self.create_default_partitioner(
                ghost_mode=ghost_mode,
                max_facet_to_cell_links=max_facet_to_cell_links,
            )

        meshing_options = {} if meshing_options is None else meshing_options

        # To be parallel safe, we generate on all processes
        # NOTE: This might change in the future.

        # First we generate a mesh
        ngmesh = self.geo.GenerateMesh(maxh=hmax, **meshing_options)
        self.ngmesh = ngmesh
        # Apply any ngs routine post meshing
        if routine is not None:
            ngmesh, self.geo = routine(ngmesh, self.geo)
        if transform is not None:
            meshMap = MeshMapping(ngmesh)
            transform.setDM(meshMap.plex)
            transform.setUp()
            newplex = transform.apply(meshMap.plex)
            meshMap = MeshMapping(newplex)
            ngmesh = meshMap.ngmesh

        assert ngmesh.dim in (2, 3), "Only 2D and 3D meshes are supported."
        regions = self.extract_regions()
        ct, ft = self.extract_linear_mesh(
            gdim=gdim,
            partitioner=partitioner,
            max_facet_to_cell_links=max_facet_to_cell_links,
            num_threads=num_threads,
            ghost_mode=ghost_mode,
        )
        return self._mesh, (ct, ft), regions

    def extract_regions(self):
        """Extract regions from the Netgen mesh."""
        ngmesh = self.ngmesh
        # Create lookup from cells/facets materials to integer tags
        regions: dict[tuple[int, str], list[int]] = {}
        # Append facet material
        for dim in (ngmesh.dim, ngmesh.dim - 1):
            for name in ngmesh.GetRegionNames(dim=dim):
                regions[(dim, name)] = []
            for i, name in enumerate(ngmesh.GetRegionNames(dim=dim)):
                regions[(dim, name)].append(i + 1)

        for key, value in regions.items():
            regions[key] = tuple(value)
        return regions

    def extract_linear_mesh(
        self,
        gdim: int,
        partitioner: typing.Callable[
            [_MPI.Comm, int, int, dolfinx.cpp.graph.AdjacencyList_int32],
            dolfinx.cpp.graph.AdjacencyList_int32,
        ]
        | None = None,
        ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.shared_facet,
        max_facet_to_cell_links: int = 2,
        num_threads: int = 1,
    ) -> tuple[dolfinx.mesh.MeshTags, dolfinx.mesh.MeshTags]:
        """
        Extract a DOLFINx mesh (and correpsonding cell and facet tags) from the Netgen mesh.

        Args:
            gdim: Geometric dimension of the mesh
            partitioner: Function that computes the parallel distribution of cells across MPI ranks
            ghost_mode: The ghost mode to use for the mesh. Default is shared_facet.
            max_facet_to_cell_links: The maximum number of cells connected to any facet.
                If you have a T-jointed manifold this should be set to 3. If you have a
                more complex manifold this should be set to the maximum number of cells
                connected to any facet.
            num_threads: The number of threads to use for the mesh generation. Default is 1.

        Note:
            This function updates the `self._mesh` to be in sync with the NetGen model.

        Returns:
            The cell and facet tags of the DOLFINx mesh.
        """
        if partitioner is None:
            partitioner = self.create_default_partitioner(
                ghost_mode=ghost_mode,
                max_facet_to_cell_links=max_facet_to_cell_links,
            )

        # Extract the elements from the NetGen mesh
        ngmesh = self.ngmesh
        # Go from geometric dimension and downwards to the first non-zero element
        for topo_dim in reversed(range(0, gdim + 1)):
            elements_as_numpy = _dim_to_element_wrapper(ngmesh)[topo_dim]().NumPy()
            T = elements_as_numpy["nodes"]
            if T.shape[0] > 0:
                break

        # Sort elements by number of vertices, i.e. group them by cell type.
        # Count the (1-based, zero-padded) nodes since Netgen >= 6.2.2608 no
        # longer provides an "np" field.
        number_of_vertices = np.count_nonzero(T, axis=1)
        sorted_index = np.argsort(number_of_vertices)
        self._sorted_mapping = (
            sorted_index  # Store the mapping from ngsolve to DOLFINx ordering
        )
        offset = (
            number_of_vertices[sorted_index[1:]] - number_of_vertices[sorted_index[:-1]]
        )

        type_offset = np.concatenate(
            [
                np.zeros(1, dtype=np.int64),
                np.flatnonzero(offset) + 1,
                np.array([elements_as_numpy.shape[0]], dtype=np.int64),
            ],
        ).astype(np.int64)

        # Defcide if we have a mixed mesh
        num_points_per_cell = number_of_vertices[sorted_index][type_offset[:-1]]
        if len(type_offset) == 2:
            mixed_mesh = False
        else:
            mixed_mesh = True
            assert len(type_offset) == 3, (
                "Only two different cell types are expected in a 2D grid."
            )

        # We extract topology/connectivity (T) and geometry/nodes (V) from the NetGen mesh
        if self.comm.rank == self.comm_rank:
            V = ngmesh.Coordinates()
            if mixed_mesh:
                T_sorted = T[sorted_index]
                del T
                T = []
                for i in range(len(num_points_per_cell)):
                    T_by_type = T_sorted[type_offset[i] : type_offset[i + 1]]
                    T.append(_numpy_trim(T_by_type, dtype=np.int64) - 1)
            else:
                T_by_type = T[sorted_index]
                del T
                T = _numpy_trim(T_by_type, dtype=np.int64) - 1
        else:
            V = np.zeros((0, gdim), dtype=np.float64)
            if mixed_mesh:
                T = [np.zeros((0, nv), dtype=np.int64) for nv in num_points_per_cell]
            else:
                T = np.zeros((0, number_of_vertices[0]), dtype=np.int64)

        # Permute the vertices of the NetGen mesh to match the DOLFINx ordering
        # and create the DOLFINx mesh
        if mixed_mesh:
            ufl_domain = [
                gmshio.ufl_mesh(
                    _ngs_to_cells[(gdim, Ti.shape[1])], gdim, dolfinx.default_real_type
                )
                for Ti in T
            ]
            cell_strs = []
            for udi, Ti in zip(ufl_domain, T):
                cell_str = udi.ufl_coordinate_element().cell_type.name
                cell_strs.append(cell_str)
                Ti[:, :] = Ti[
                    :,
                    dolfinx.cpp.io.perm_vtk(
                        dolfinx.mesh.to_type(cell_str), Ti.shape[1]
                    ),
                ].copy()
            c_els = [
                dolfinx.fem.coordinate_element(
                    dolfinx.mesh.to_type(cell), 1
                )._cpp_object
                for cell in cell_strs
            ]
            T = [Ti.flatten().copy() for Ti in T]
            V = V[:, :gdim].copy()
            _cm = dolfinx.mesh.create_mesh
            _cm_sig = inspect.signature(_cm)
            mesh_kwargs = {}
            if "num_threads" in _cm_sig.parameters:
                mesh_kwargs["num_threads"] = num_threads
            if "ghost_mode" in _cm_sig.parameters:
                mesh_kwargs["ghost_mode"] = ghost_mode
            if hasattr(dolfinx.mesh, "create_geometric_cell_partitioner"):
                mesh_kwargs["cell_weights"] = None
            if "reorder_fn" in _cm_sig.parameters:
                mesh_kwargs["reorder_fn"] = None
            if "max_facet_to_cell_links" in _cm_sig.parameters:
                mesh_kwargs["max_facet_to_cell_links"] = max_facet_to_cell_links
            if Version(dolfinx.__version__) < Version("0.11.0"):
                cpp_mesh = dolfinx.cpp.mesh.create_mesh(
                    self.comm,
                    T,
                    c_els,
                    V,
                    partitioner,
                    max_facet_to_cell_links,
                )
            else:
                create_mesh = dolfinx.cpp.mesh.create_mesh
                if hasattr(dolfinx.cpp.mesh, "_create_mixed_mesh"):
                    create_mesh = dolfinx.cpp.mesh._create_mixed_mesh
                    partitioner = dolfinx.mesh._wrap_partitioner(partitioner)
                cpp_mesh = create_mesh(
                    self.comm,
                    T,
                    c_els,
                    V,
                    partitioner=partitioner,
                    **mesh_kwargs,
                )
            # Wrap as Python object
            mesh = dolfinx.mesh.Mesh(cpp_mesh, domain=None)

        else:
            ufl_domain = gmshio.ufl_mesh(
                _ngs_to_cells[(gdim, T.shape[1])], gdim, dolfinx.default_real_type
            )

            cell_str = ufl_domain.ufl_coordinate_element().cell_type.name
            T = T[
                :, dolfinx.cpp.io.perm_vtk(dolfinx.mesh.to_type(cell_str), T.shape[1])
            ]
            V = V[:, :gdim].copy()
            mesh = dolfinx.mesh.create_mesh(
                self.comm,
                cells=T,
                x=V,
                e=ufl_domain,
            )
        # Extract cell and facet tags (for non-mixed meshes)
        if mixed_mesh:
            ct = None
            ft = None
        else:
            ct = extract_element_tags(
                self.comm_rank, ngmesh, mesh, dim=mesh.topology.dim
            )
            ct.name = "Cell tags"
            ft = extract_element_tags(
                self.comm_rank, ngmesh, mesh, dim=mesh.topology.dim - 1
            )
            ft.name = "Facet tags"

        # Attach DOLFINx mesh to the GeometricModel
        self._mesh = mesh
        return ct, ft

    def curveField(self, order: int, permutation_tol: float = 1e-8):
        """
        This method returns a curved mesh as a Firedrake function.

        :arg order: the order of the curved mesh.
        :arg permutation_tol: tolerance used to construct the permutation of the reference element.
        """
        # Extract cell map(s) from the DOLFINx mesh, to be able to generate
        # the relevant basix elements for the higher order mesh.
        try:
            num_index_maps = len(
                self._mesh.topology.index_maps(self._mesh.topology.dim)
            )
            is_mixed_mesh = num_index_maps > 1
            cells = self._mesh.topology._cpp_object.cell_types
            cell_maps = self._mesh.topology.index_maps(2)
        except AttributeError:
            is_mixed_mesh = False
            cells = [self._mesh.topology.cell_type]
            cell_maps = [self._mesh.topology.index_map(2)]

        if is_mixed_mesh and order > 2:
            raise NotImplementedError(
                "Curved mixed meshes of order > 2 are not supported."
            )

        geom_dim = self.ngmesh.dim
        assert geom_dim == self._mesh.geometry.dim, (
            "Geometrical dimension of DOLFINx mesh does not match Netgen mesh."
        )

        # Create higher order function spaces to create the coordinate element dofmap from
        elements = [
            basix.ufl.element(
                "Lagrange", dolfinx.mesh.to_string(cell), order, shape=(geom_dim,)
            )
            for cell in cells
        ]
        if is_mixed_mesh:
            if hasattr(self._mesh.geometry, "cmaps"):
                _cmap = self._mesh.geometry.cmaps
                orders = [cmap.degree for cmap in _cmap]
            else:
                if hasattr(self._mesh.geometry._cpp_object, "cmaps"):
                    _cmap = self._mesh.geometry._cpp_object.cmaps
                else:
                    _cmap = self._mesh.geometry._cpp_object.cmap
                orders = [_cmap(i).degree for i in range(num_index_maps)]
            assert len(np.unique(orders)) == 1
            if orders[0] == order:
                return self._mesh
            element_args = (None, True)
            if "gdim" in inspect.signature(dolfinx.fem.finiteelement).parameters:
                element_args = (geom_dim, *element_args)
            elements_cpp = [
                dolfinx.cpp.fem.FiniteElement_float64(e.basix_element._e, *element_args)
                for e in elements
            ]
            # NOTE: Both dofmaps have the same IndexMap, but different cell_dofs
            dofmaps = dolfinx.cpp.fem.create_dofmaps(
                self._mesh.comm, self._mesh.topology._cpp_object, elements_cpp
            )

            # Create C++ function space
            V_cpp = dolfinx.cpp.fem.FunctionSpace_float64(
                self._mesh._cpp_object, elements_cpp, dofmaps
            )
            domains = [
                ufl.Mesh(
                    basix.ufl.element(
                        "Lagrange", dolfinx.mesh.to_string(cell), 1, shape=(geom_dim,)
                    )
                )
                for cell in cells
            ]

            function_spaces = [
                dolfinx.fem.FunctionSpace(
                    dolfinx.mesh.Mesh(self._mesh._cpp_object, domain), element, V_cpp
                )
                for element, domain in zip(elements, domains)
            ]
        else:
            if hasattr(self._mesh.geometry, "cmaps"):
                _cmap = self._mesh.geometry.cmaps[0]
            else:
                _cmap = self._mesh.geometry.cmap
            cmap = _cmap if not callable(_cmap) else _cmap()
            if cmap.degree == order:
                return self._mesh
            function_spaces = [dolfinx.fem.functionspace(self._mesh, elements[0])]

        # Prepare array that will host the coordinates of the curved mesh
        first_space = function_spaces[0]
        if is_mixed_mesh:
            # All function spaces (per cell type) shares the same index map.
            # We use the first one
            if hasattr(first_space, "dofmaps"):
                if callable(first_space.dofmaps):
                    space_dm = first_space.dofmaps(0)
                else:
                    space_dm = first_space.dofmaps[0]
            else:
                space_dm = first_space._cpp_object.dofmaps(0)
            space_im = space_dm.index_map
            x = np.zeros(
                (space_im.size_local + space_im.num_ghosts, geom_dim), dtype=np.float64
            )
        else:
            x = first_space.tabulate_dof_coordinates()[:, :geom_dim]

        # Extract global number of cells in the NetGen mesh
        dim_to_element_getter = _dim_to_element_wrapper(self.ngmesh)
        ng_element = dim_to_element_getter[self._mesh.topology.dim]
        ng_dimension = len(ng_element())  # Number of cells in NGS grid (on any rank)

        # For each cell type we compute the curved coordinates by curving the netgen mesh
        offset = 0
        for i, (imap, X_space, element) in enumerate(
            zip(cell_maps, function_spaces, elements)
        ):
            rsp = (
                element.basix_element.x
            )  # NOTE: FIX empty points in basix nanobind wrapper
            _reference_space_points = []
            for lin in rsp:
                if len(lin) != 0:
                    _reference_space_points.append(np.vstack(lin))
            reference_space_points = np.vstack(_reference_space_points)
            # Curve the mesh on rank 0 only
            num_cells = imap.size_global
            if self.comm.rank == self.comm_rank:
                # Construct numpy arrays for physical domain data
                physical_space_points = np.zeros(
                    (ng_dimension, reference_space_points.shape[0], geom_dim)
                )
                curved_space_points = np.zeros(
                    (ng_dimension, reference_space_points.shape[0], geom_dim)
                )
                self.ngmesh.Curve(1)  # Reset mesh to be linear
                self.ngmesh.CalcElementMapping(
                    reference_space_points, physical_space_points
                )
                # Cells in NGSolve that correspond to given mixed type
                local_cells = self._sorted_mapping[offset : offset + num_cells]
                physical_space_points = physical_space_points[local_cells]
                self.ngmesh.Curve(order)
                self.ngmesh.CalcElementMapping(
                    reference_space_points, curved_space_points
                )
                curved_space_points = curved_space_points[local_cells]
                curved = ng_element().NumPy()["curved"][local_cells]

                # Broadcast a boolean array identifying curved cells
                curved = self.comm.bcast(curved, root=self.comm_rank)
                physical_space_points = physical_space_points[curved]
                curved_space_points = curved_space_points[curved]
            else:
                curved = self.comm.bcast(None, root=self.comm_rank)
                # Construct numpy arrays as buffers to receive physical domain data
                ncurved = np.sum(curved)
                physical_space_points = np.zeros(
                    (ncurved, reference_space_points.shape[0], geom_dim)
                )
                curved_space_points = np.zeros(
                    (ncurved, reference_space_points.shape[0], geom_dim)
                )

            # Broadcast curved cell point data
            self.comm.Bcast(physical_space_points, root=self.comm_rank)
            self.comm.Bcast(curved_space_points, root=self.comm_rank)

            # Get coordinates of higher order space on linarized geometry
            if is_mixed_mesh:
                # Use reference space points here to push forward in FEniCSx
                if hasattr(self._mesh.geometry, "cmaps"):
                    cmap = self._mesh.geometry.cmaps[i]
                    dofmap = self._mesh.geometry.dofmaps[i]
                    space_dm = X_space.dofmaps[i]
                    cell_node_map = space_dm.list
                else:
                    if hasattr(self._mesh.geometry._cpp_object, "cmaps"):
                        cmap = self._mesh.geometry._cpp_object.cmaps(i)
                    else:
                        cmap = self._mesh.geometry._cpp_object.cmap(i)
                    dofmap = self._mesh.geometry._cpp_object.dofmaps(i)
                    space_dm = X_space._cpp_object.dofmaps(i)
                    cell_node_map = space_dm.map()

                coords = self._mesh.geometry.x[dofmap][:, :, :geom_dim].copy()
                num_cells_local = imap.size_local + imap.num_ghosts
                assert num_cells_local == coords.shape[0]
                assert element.basix_element.interpolation_is_identity
                assert not X_space._cpp_object.elements(i).needs_dof_transformations
                for c, cell_coords in enumerate(coords):
                    dd = cmap.push_forward(reference_space_points, cell_coords)
                    x[cell_node_map[c], :] = dd
            else:
                num_cells_local = imap.size_local + imap.num_ghosts
                cell_node_map = X_space.dofmap.list[offset : offset + num_cells_local]

            # Determine what cells that is on this rank that should be curved
            new_coordinates = x[:, :][cell_node_map]
            if is_mixed_mesh:
                if not hasattr(
                    self._mesh.topology._cpp_object, "original_cell_indices"
                ):
                    raise RuntimeError(
                        "MixedTopology not supported with this DOLFINx",
                        f" version {dolfinx.__version__}, please update DOLFINx.",
                    )

                o_cell_index = self._mesh.topology._cpp_object.original_cell_indices[i]
                igi_to_dolfinx = np.full(len(ng_element()), -1, dtype=np.int64)
                igi_to_dolfinx[o_cell_index] = np.arange(
                    len(o_cell_index), dtype=np.int64
                )
                cells_with_curving = igi_to_dolfinx[np.flatnonzero(curved)]
                local_cells_with_curving = np.flatnonzero(cells_with_curving >= 0)
            else:
                o_cell_index = self._mesh.topology.original_cell_index
                igi_to_dolfinx = np.full(len(self._sorted_mapping), -1, dtype=np.int64)
                igi_to_dolfinx[o_cell_index] = np.arange(
                    len(o_cell_index), dtype=np.int64
                )
                cells_with_curving = igi_to_dolfinx[np.flatnonzero(curved)]
                local_cells_with_curving = np.flatnonzero(cells_with_curving >= 0)

            # Compute permutation between NetGen higher order nodes and DOLFINx
            if len(local_cells_with_curving) > 0:
                psp_local = physical_space_points[local_cells_with_curving]
                permutation = find_permutation(
                    psp_local,
                    new_coordinates[cells_with_curving][local_cells_with_curving]
                    .reshape(psp_local.shape)
                    .astype(self._mesh.geometry.x.dtype, copy=False),
                    tol=permutation_tol,
                )
            else:
                permutation = np.zeros(
                    (0, physical_space_points.shape[1]), dtype=np.int64
                )

            # Apply the permutation to each cell in turn
            if len(local_cells_with_curving) > 0:
                for ii, jj in enumerate(local_cells_with_curving):
                    curved_space_points[jj] = curved_space_points[jj][permutation[ii]]
                # Assign the curved coordinates to the dat
                x[
                    cell_node_map[cells_with_curving][
                        local_cells_with_curving
                    ].flatten(),
                    :geom_dim,
                ] = curved_space_points[local_cells_with_curving].reshape(-1, geom_dim)
            offset += num_cells

        # Create a DOLFINx mesh which shares topology with the linearized mesh
        # but has a new curved geometry.
        if is_mixed_mesh:
            topology = self._mesh.topology  # Use topology from original mesh
            c_els = [
                dolfinx.fem.coordinate_element(
                    c, order, basix.LagrangeVariant.equispaced
                )._cpp_object
                for c in cells
            ]
            X_space = function_spaces[0]
            if hasattr(X_space, "dofmaps"):
                if callable(X_space.dofmaps):
                    geom_imap = X_space.dofmaps(0).index_map
                else:
                    geom_imap = X_space.dofmaps[0].index_map
            else:
                geom_imap = X_space._cpp_object.dofmaps(0).index_map
            local_node_indices = np.arange(
                geom_imap.size_local + geom_imap.num_ghosts, dtype=np.int32
            )
            igi = geom_imap.local_to_global(local_node_indices)
            node_order = np.argsort(igi)

            _xdofs = []
            for i in range(len(cells)):
                if hasattr(X_space, "dofmaps"):
                    if callable(X_space.dofmaps):
                        space_dm = X_space.dofmaps(i)
                    else:
                        space_dm = X_space.dofmaps[i]
                    _xdofs.append(space_dm.list.flatten())
                else:
                    space_dm = X_space._cpp_object.dofmaps(i)
                    _xdofs.append(space_dm.map().flatten())
            xdofs = geom_imap.local_to_global(np.hstack(_xdofs).astype(np.int32))

            # Sort geometry in the same order as the sorted global dof indices
            coords = x[node_order, :geom_dim].flatten().copy()
            # Create C++ geometry
            geometry = dolfinx.cpp.mesh.create_geometry(
                topology._cpp_object,
                c_els,
                igi[node_order].copy(),
                xdofs,
                coords,
                geom_dim,
            )
            # Create DOLFINx C++ mesh
            if x.dtype == np.float64:
                cpp_mesh = dolfinx.cpp.mesh.Mesh_float64(
                    self._mesh.comm, topology._cpp_object, geometry
                )
            else:
                raise RuntimeError(f"Unsupported dtype for mesh {x.dtype}")
            ufl_domain = None
        else:
            X_space = function_spaces[0]
            # Use topology from original mesh
            topology = self._mesh.topology
            # Use geometry from function_space
            c_el = dolfinx.fem.coordinate_element(elements[0].basix_element)  #  pylint: disable=E1120
            geom_imap = X_space.dofmap.index_map
            local_node_indices = np.arange(
                geom_imap.size_local + geom_imap.num_ghosts, dtype=np.int32
            )
            igi = geom_imap.local_to_global(local_node_indices)
            try:
                geometry = dolfinx.mesh.create_geometry(
                    geom_imap,
                    cell_node_map,
                    c_el._cpp_object,
                    x[:, :geom_dim].copy(),
                    igi,
                )
            except AttributeError:
                geometry = dolfinx.mesh.create_geometry(
                    geom_imap, cell_node_map, c_el, x[:, :geom_dim].copy(), igi
                )

            # Create DOLFINx C++ mesh
            if x.dtype == np.float64:
                cpp_mesh = dolfinx.cpp.mesh.Mesh_float64(
                    self._mesh.comm, topology._cpp_object, geometry._cpp_object
                )
            else:
                raise RuntimeError(f"Unsupported dtype for mesh {x.dtype}")
            ufl_domain = ufl.Mesh(elements[0])  # Use first element as domain

        # Wrap as Python object
        return dolfinx.mesh.Mesh(cpp_mesh, domain=ufl_domain)

    def refineMarkedElements(
        self,
        dim: int,
        elements: npt.NDArray[np.int32],
        netgen_flags: dict | None = None,
    ):
        """Refine mesh based on marked elements."""
        netgen_flags = netgen_flags or {}
        refine_faces = netgen_flags.get("refine_faces", False)
        gdim = self._mesh.geometry.dim
        if gdim not in (2, 3):
            raise RuntimeError("Refinement of 2D and 3D meshes is supported only.")
        # Gather all the element indices for refinement on rank 0.
        # Map elements to incidient cells.
        self._mesh.topology.create_connectivity(dim, self._mesh.topology.dim)
        local_cells = dolfinx.mesh.compute_incident_entities(
            self._mesh.topology, elements, dim, self._mesh.topology.dim
        )
        igi = self._mesh.topology.original_cell_index[local_cells]
        gathered_igi = self._mesh.comm.allgather(igi)

        ng_elements = _dim_to_element_wrapper(self.ngmesh)[self._mesh.topology.dim]()
        ng_dimension = len(ng_elements)
        marker = np.zeros(ng_dimension, dtype=np.int8)
        marker[self._sorted_mapping[np.hstack(gathered_igi)]] = 1
        for refine, el in zip(marker, ng_elements, strict=True):
            if refine:
                el.refine = True
            else:
                el.refine = False
        if not refine_faces and dim == 3:
            _dim_to_element_wrapper(self.ngmesh)[2]().NumPy()["refine"] = 0
        self.ngmesh.Refine(adaptive=True)
        self.ngmesh.Curve(1)  # Reset mesh to be linear

        self._mesh.comm.Barrier()
        ct, ft = self.extract_linear_mesh(gdim=gdim)
        return self._mesh, (ct, ft)


def extract_element_tags(
    comm_rank: int, ngmesh, dolfinx_mesh: dolfinx.mesh.Mesh, dim: int
) -> dolfinx.mesh.MeshTags:
    """
    Extract element tags from a Netgen mesh (on a given MPI rank) and distribute them onto
    the corresponding DOLFINx mesh.

    Args:
        comm_rank: The MPI rank to extract the element from.
        ngmesh: The Netgen mesh object.
        dolfinx_mesh: The DOLFINx mesh to which the facet tags will be distributed to.
        dim: The topological dimension of the entities to extract.
    """

    tdim = dolfinx_mesh.topology.dim
    assert 0 <= dim <= tdim
    if hasattr(dolfinx_mesh.geometry, "cmaps"):
        _cmap = dolfinx_mesh.geometry.cmaps[0]
    else:
        _cmap = dolfinx_mesh.geometry.cmap
    cmap = _cmap if not callable(_cmap) else _cmap()
    assert cmap.degree == 1, "Can only extract element tags from linear grids"
    comm = dolfinx_mesh.comm
    sub_entities = basix.cell.subentity_types(dolfinx_mesh.basix_cell())[dim]
    assert len(np.unique(sub_entities)) == 1, "Only one subentity type is supported"
    entity_type = dolfinx.mesh.to_type(sub_entities[0].name)
    num_vertices_per_cell = dolfinx.cpp.mesh.cell_num_vertices(entity_type)
    if comm.rank == comm_rank:
        ng_entities = _dim_to_element_wrapper(ngmesh)[dim]()
        element_indices = ng_entities.NumPy()["nodes"].astype(np.int64)
        entities = _numpy_trim(element_indices, dtype=np.int64) - 1
        if dim == dolfinx_mesh.topology.dim:
            entity_markers = ng_entities.NumPy()["index"].astype(np.int32)
        else:
            # Can't use the vectorized version, due to a bug in ngsolve:
            # https://forum.ngsolve.org/t/extract-facet-markers-from-netgen-mesh/3256
            entity_markers = np.array(
                [entity.index for entity in ng_entities], dtype=np.int32
            )
    else:
        # NOTE: Mixed meshes on non-simplex geometries requires changes
        entities = np.zeros((0, num_vertices_per_cell), dtype=np.int64)
        entity_markers = np.zeros((0,), dtype=np.int32)

    local_entities, local_values = dolfinx.io.distribute_entity_data(
        dolfinx_mesh, dim, entities, entity_markers
    )
    dolfinx_mesh.topology.create_connectivity(dim, 0)
    adj = dolfinx.graph.adjacencylist(local_entities)
    meshtag = dolfinx.mesh.meshtags_from_entities(
        dolfinx_mesh,
        dim,
        adj,
        local_values,
    )
    return meshtag
