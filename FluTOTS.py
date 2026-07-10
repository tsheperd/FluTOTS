####################################################################################################
## FluTOTS in FEniCSx: Generalized Stokes
####################################################################################################
# Copyright (C) 2026, Travis Sheperd, GNU GPLL version 3.0

# This program is free software: you can redistribute it and/or modify it under the terms of the 
# GNU General Public License as published by the Free Software Foundation, either version 3 of 
# the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; 
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. 
# See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with this program. 
# If not, see <https://www.gnu.org/licenses/>.

# See official FEniCSx examples for more:
#   https://docs.fenicsproject.org/dolfinx/v0.10.0.post5/python/demos/demo_stokes.html
####################################################################################################
## Import requirements
####################################################################################################
from mpi4py import (MPI) # Message Passing Interface for distributed memory
from petsc4py import (PETSc) # Portable, Extensible Toolkit for Scientific Computation
import numpy as np # Python numeric computation library
import scipy as sp # Python scientific computation library
import pyvista # Plotting library
import ufl # Unified Form Language
from basix.ufl import (element, mixed_element) # Finite element tabulator
from dolfinx import (default_real_type, la) # FEniCSx (DOLFINx) functions
from dolfinx.fem import (Constant, Function, bcs_by_block, dirichletbc, extract_function_spaces,
                         form, functionspace, locate_dofs_topological, locate_dofs_geometrical,
                         assemble_scalar, assemble) # FEniCSx FEM functions
from dolfinx.fem.petsc import (LinearProblem, apply_lifting, assemble_matrix, assemble_vector,
                               create_vector, set_bc) # FEniCSx (DOLFINx) FEM PETSc functions
from dolfinx.io import (XDMFFile, VTXWriter) # FEniCSx (DOLFINx) input/output functions
from dolfinx.plot import vtk_mesh # FEniCSx (DOLFINx) plotting functions
from dolfinx.la.petsc import (create_vector_wrap) # FEniCSx (DOLFINx) Linear algebra interface PETSc
from dolfinx.mesh import (CellType, create_rectangle, create_box, locate_entities_boundary, compute_midpoints) # FEniCSx mesh
from pathlib import Path
import time, sys, os, shutil, random
import multiprocessing as mp
np.set_printoptions(threshold=sys.maxsize);
print(f"FluTOTS overall starting"); time_FluTOTS_overall_ini = time.time();


####################################################################################################
## Settings
####################################################################################################
# soln type =     Case Name      (2D vf_step) [2D vf_fin]  (3D vf_step)    [3D vf_fin]
#--------------------------------------------------------------------------------------------------
#     1     = Rugby Ball Benchmark  (0.16)      [0.80]        (0.06)          [0.90]
#     2     =  Pipe Bend Benchmark  (0.70)      [0.25]        (0.60)      [(np.pi**2/100)]
#     3     = Double Pipe Benchmark (0.50)      [0.33]        (0.60)      [(np.pi*5/144)]
#     4     =   Diffuser Benchmark  (0.50)      [0.50]        (0.50)          [0.35]
#--------------------------------------------------------------------------------------------------
# Problem definition type: 0 = Pipe flow,    1 = Rugby Ball Benchmark,    2 = Pipe Bend Benchmark, 
#                          3 = Double Pipe Benchmark,    4 = Diffuser Benchmark
solution_type = 2;
# Volume fraction stepsize for continuation
vf_step = 0.70;
# Final volume fraction
vf_fin = 0.25;

# TS perturbation type: 1 = Convolution perturbation, 2 = Helmholtz-type filter perturbation, 0 = No perturbation
TS_perturb_type = 1;
# Convolution radius (physical length, 0.1)
r_conv = 0.1;
# Radius of the Helmholtz-type PDE Filter (0.01-0.03)
r_Helmholtz = 0.02;

# Tolerance: volume fraction convergence check, objective function convergence check
vf_fin_tol = 1e-8; eps_J = 1e-5;

# J oscillation catch (OC) look back count (N_OC >= 1)
N_OC = 2; N_OC = np.max((int(N_OC), 1));
# J oscillation catch (OC) tolerance
tol_OC = 1e-8;
# Use FPI boolean flag
use_FPI = 1;

# Solver type: 1 = direct, 2 = iterative
solver_type = 1;
# Iterative solver tolerances
solver_iter_rtol = 1.0e-8; solver_iter_atol = solver_iter_rtol; 

# Plot method: 0 = no plots, 1 = active plots, 2 = output plots to files, 3 = output last plot to file
plot_output_option = 0;
# Boolean to push the stdout to a file for saving
save_output = 0;
# Boolean to save the data
save_data = 0;

# Boolean to compute the adjoint (not needed)
use_adjoint = 1;

# Quadrature degrees: general, volume, Helmholtz-type PDE Filter, objective functional
Quad_Deg = 3; Quad_Deg_Vol = Quad_Deg; Quad_Deg_HF = Quad_Deg; Quad_Deg_J = Quad_Deg;

# Boolean dictating a smooth plot or plot only at points
plot_as_points = False;
# Velocity vector scale
glyph_factor = 0.04;
# Plotting point sizes
pnt_size_k = 20;
pnt_size_p = pnt_size_k;
pnt_size_dj = pnt_size_k;
# 3D clipping
use_clipping = 1;
clp_strt = (0.25 if ((solution_type != 2) & (solution_type != 3)) else 1.0/10.0);
clp_end = (0.5 if ((solution_type != 2) & (solution_type != 3)) else 2.0/10.0);
tol_b = 0.005;
tol_b2 = 0.1;
use_crinkle = False;
# Scale of the output plot file: ~1 is good, ~3 is very high resolution
plot_out_scale = 1;
####################################################################################################
## Mesh definitions
####################################################################################################
# Create mesh
N_dim = 2;
N_scale = 100;
x_min = 0.0; x_max = 1.0;
y_min = 0.0; y_max = 1.0;
z_min = 0.0; z_max = (1.0 if ((solution_type != 2) & (solution_type != 3)) else 2.0/5.0) if N_dim == 3 else 0.0;
N_el_x = int(N_scale*(x_max-x_min)); N_el_y = int(N_scale*(y_max-y_min)); N_el_z = int(N_scale*(z_max-z_min));
if N_dim == 2:
    mesh_struct = create_rectangle(MPI.COMM_WORLD, [np.array([x_min, y_min]), np.array([x_max, y_max])],
                                   (N_el_x, N_el_y), CellType.quadrilateral); # triangle, quadrilateral
elif N_dim == 3:
    mesh_struct = create_box(MPI.COMM_WORLD, [np.array([x_min, y_min, z_min]), np.array([x_max, y_max, z_max])],
                             (N_el_x, N_el_y, N_el_z), CellType.hexahedron); # tetrahedron, hexahedron


####################################################################################################
## Taylor-Hood and sundry funtion space definitions
####################################################################################################
P2 = element("Lagrange", mesh_struct.basix_cell(), degree=2, shape=(mesh_struct.geometry.dim,), dtype=default_real_type);
P1 = element("Lagrange", mesh_struct.basix_cell(), degree=1, dtype=default_real_type);
DG0 = element("DG", mesh_struct.basix_cell(), degree=0, dtype=default_real_type);
P2s = element("Lagrange", mesh_struct.basix_cell(), degree=2, dtype=default_real_type); # For compute_TS()
#P2s = element("Lagrange", mesh_struct.basix_cell(), degree=2, shape=(1,), dtype=default_real_type); # For compute_TS()
V = functionspace(mesh_struct, P2); Q = functionspace(mesh_struct, P1); W = functionspace(mesh_struct, DG0);
Vs = functionspace(mesh_struct, P2s); # For compute_TS()


####################################################################################################
## Initialize variables
####################################################################################################
# Define variational problem
u = ufl.TrialFunction(V); p = ufl.TrialFunction(Q); # Variables for the velocity and pressure trials
v = ufl.TestFunction(V);  q = ufl.TestFunction(Q); # Variables for the velocity and pressure tests
f = Constant(mesh_struct, np.repeat(PETSc.ScalarType(0), mesh_struct.geometry.dim) ); # Forcing
u_soln = Function(V); p_soln = Function(Q); # Variables for the velocity and pressure solutions
u_soln_dot = Function(Vs);  # Create a dot product vector in a scalar space of V, for compute_TS()
u_soln_dot_W = Function(W); # Create a dot product vector in a scalar space of W, for compute_TS()
# Initialize alpha as a DG function
alpha = Function(W);
alpha_prev = Function(W);
# Create a TS
dj = Function(W); # For compute_TS()
# Elemental volumes
vol_elem = Function(W); # For update_topo()
# Scalars: mu (dynamic viscocity), rho (density), nu (kinematic viscosity)
mu = Constant(mesh_struct, PETSc.ScalarType(1.0));
rho = Constant(mesh_struct, PETSc.ScalarType(1.0));
nu = mu/rho;
# Maximum and minimum inverse permiability values: min (free flow), max (solid)
alpha_min = Constant(mesh_struct, PETSc.ScalarType(1.0e-8));
alpha_max = Constant(mesh_struct, PETSc.ScalarType(1.0e+8));
# Initialize alpha to alpha_min (free-flow approximation)
alpha.x.array[:] = alpha_min;

# Adjoint
ua = ufl.TrialFunction(V); pa = ufl.TrialFunction(Q); # Variables for the velocity and pressure trials
ua_soln = Function(V); pa_soln = Function(Q); # Variables for the velocity and pressure solutions
fa = Constant(mesh_struct, np.repeat(PETSc.ScalarType(0), mesh_struct.geometry.dim) ); # Forcing


####################################################################################################
## Create the initial domain
####################################################################################################
def InitialDomain(case_idx):
    # Baseline max velocity
    U_max = 1.0;
    
    def parabolic(X,Y,XC,YC,R):
        rp = np.sqrt((XC-X)**2 + (YC-Y)**2);
        return (1 - (rp**2)/(R**2));
    def disk_check(X,Y,XC,YC,R):
        rp = np.sqrt((XC-X)**2 + (YC-Y)**2);
        return rp <= R;
    
    # Set the boundary conditions, etc. for the case requested
    match case_idx:
        case 0:
            print("Pipe flow");
            
            # Domain center
            x_c = (x_max+x_min)/2.0; y_c = (y_max+y_min)/2.0; z_c = (z_max+z_min)/2.0;
            # Radii
            r_c = (y_max-y_min)/2.0;
            # Boolean for using initial inclusions
            use_inc = False;
            # Passivation selection tolerance from initial alpha selection
            ptol = 0.02;
            # 1 = centered box of radius r_inc, 2 = make a pipe
            inc_type = 2;
            # Centered box inclusion radius r_inc (inc_type = 1)
            r_inc = 0.2;
            
            # Inlet
            dirichlet_inlet_value = Function(V);
            def bnd_fcn_inlet_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_max*parabolic(x[1], x[2], y_c, z_c, r_c); # x-value
                return return_val;
            dirichlet_inlet_value.interpolate(bnd_fcn_inlet_val);
            def bnd_fcn_inlet_loc(x):
                return disk_check(x[1], x[2], y_c, z_c, r_c) & np.isclose(x[0], x_min);
            dirichlet_inlet_dofs = locate_dofs_geometrical(V, bnd_fcn_inlet_loc);
            bc_inlet = dirichletbc(dirichlet_inlet_value, dirichlet_inlet_dofs);

            # Outlet
            dirichlet_outlet_value = Function(V);
            def bnd_fcn_outlet_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_max*parabolic(x[1], x[2], y_c, z_c, r_c); # x-value
                return return_val;
            dirichlet_outlet_value.interpolate(bnd_fcn_outlet_val);
            def bnd_fcn_outlet_loc(x):
                return disk_check(x[1], x[2], y_c, z_c, r_c) & np.isclose(x[0], x_max);
            dirichlet_outlet_dofs = locate_dofs_geometrical(V, bnd_fcn_outlet_loc);
            bc_outlet = dirichletbc(dirichlet_outlet_value, dirichlet_outlet_dofs);
            
            # Inlet and outlet DOFs (for passivation)
            dof_IO = np.sort(np.unique(np.concatenate( (dirichlet_inlet_dofs, dirichlet_outlet_dofs) )));
            
            # No-slip walls
            dirichlet_no_slip_value = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            def bnd_fcn_no_slip_loc(x):
                left_set   = np.isclose(x[0], x_min);
                right_set  = np.isclose(x[0], x_max);
                bottom_set = np.isclose(x[1], y_min);
                top_set    = np.isclose(x[1], y_max);
                near_set = np.isclose(x[2], z_min);
                far_set = np.isclose(x[2], z_max);
                if N_dim == 2:
                    return_set = left_set | right_set | bottom_set | top_set;
                elif N_dim == 3:
                    return_set = left_set | right_set | bottom_set | top_set | near_set | far_set;
                return return_set;
            dirichlet_no_slip_dofs = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            dirichlet_no_slip_dofs = np.sort(np.unique(np.setdiff1d(dirichlet_no_slip_dofs, dof_IO)));
            bc_no_slip = dirichletbc(dirichlet_no_slip_value, dirichlet_no_slip_dofs, V);

            # Single Pressure BC
            dirichlet_pres_value = PETSc.ScalarType(0);
            def bnd_fcn_pres_loc(x):
                return np.isclose(x[0], x_min) & np.isclose(x[1], y_c) & np.isclose(x[2], z_c);
            dirichlet_pres_dofs = locate_dofs_geometrical(Q, bnd_fcn_pres_loc);
            bc_pres = dirichletbc(dirichlet_pres_value, dirichlet_pres_dofs, Q);

            # Collect Dirichlet boundary conditions
            bc_set = [bc_no_slip, bc_inlet, bc_outlet, bc_pres];
            
            # Adjoint BC
            dirichlet_no_slip_valuea = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            dirichlet_no_slip_dofsa = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            bc_no_slipa = dirichletbc(dirichlet_no_slip_valuea, dirichlet_no_slip_dofsa, V);
            bc_seta = [bc_no_slipa, bc_pres];
            
            # Set alpha to alpha_max (blocked-flow approximation) in solid locations
            def alpha_fcn_loc(x):
                if use_inc:
                    if inc_type == 1:
                        x_set = ( np.greater_equal(x[0], x_c-r_inc) & np.less_equal(x[0], x_c+r_inc) );
                        y_set = ( np.greater_equal(x[1], y_c-r_inc) & np.less_equal(x[1], y_c+r_inc) );
                        z_set = ( np.greater_equal(x[2], z_c-r_inc) & np.less_equal(x[2], z_c+r_inc) );
                        return_set = x_set & y_set & z_set;
                    elif inc_type == 2:
                        return_set = ~disk_check(x[1], x[2], y_c, z_c, r_c);
                else:
                    return_set = np.array([]);
                return return_set;
            dofs_alpha_inclusion = locate_dofs_geometrical(W, alpha_fcn_loc);
            alpha.x.array[dofs_alpha_inclusion] = alpha_max;
            
            # Force passivation of the initial killed parts
            def passive_fcn_loc(x):
                if use_inc:
                    if inc_type == 1:
                        x_set = ( np.greater_equal(x[0], x_c-r_inc+ptol) & np.less_equal(x[0], x_c+r_inc-ptol) );
                        y_set = ( np.greater_equal(x[1], y_c-r_inc+ptol) & np.less_equal(x[1], y_c+r_inc-ptol) );
                        z_set = ( np.greater_equal(x[2], z_c-r_inc+ptol) & np.less_equal(x[2], z_c+r_inc-ptol) );
                        return_set = x_set & y_set & z_set;
                    elif inc_type == 2:
                        return_set = ~disk_check(x[1], x[2], y_c, z_c, r_c+ptol);
                else:
                    return_set = np.array([]);
                return return_set;
            dof_passive_other = locate_dofs_geometrical(V, passive_fcn_loc);
            
            # Create a passivation list
            dof_passive = np.sort(np.unique(np.concatenate( (dof_IO, dof_passive_other) )));
            
            # Find the element IDs associated with IO Dirichlet conditions (for passivation)
            dofmap = V.dofmap;
            #dof_coords = V.tabulate_dof_coordinates();
            num_cells_local = mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local;
            # Create storage for element IDs
            elem_passive = -np.ones((num_cells_local,1)); elem_idx_flag = np.zeros((num_cells_local,1));
            # Loop over elements
            for cell_index in range(num_cells_local):
                # Get element DOFs
                cell_dofs = dofmap.cell_dofs(cell_index);
                # If the element DOFs are in the IO Dirichlet DOF set, note the element
                dof_inter_temp = np.intersect1d(cell_dofs, dof_passive);
                if len(dof_inter_temp) > 0:
                    elem_passive[cell_index] = cell_index; elem_idx_flag[cell_index] = 1;
                    #print(f"cell_index = {cell_index} {cell_dofs}");
            # Clean the data
            elem_passive = np.sort(np.unique(elem_passive)); elem_passive = elem_passive[1:].astype(int);#https://github.com/numpy/numpy/issues/29583
            elem_active = np.sort(np.unique(np.setdiff1d(range(num_cells_local), elem_passive)));
            #print(f"elem_passive = {elem_passive}"); print(f"elem_active = {elem_active}");
        case 1:
            print("Rugby Ball Benchmark");
            
            # Domain center
            x_c = (x_max+x_min)/2.0; y_c = (y_max+y_min)/2.0; z_c = (z_max+z_min)/2.0;
            # Passivation selection tolerance from initial alpha selection
            ptol = 0.02;
            # Centered box inclusion radius r_inc
            r_inc = (1.0-0.96)**(1/3)/2 if N_dim == 3 else (1.0-0.96)**(1/2)/2;
            # Boolean forcing passivation on the initial inclusion
            use_passive = False;
            
            # Walls
            dirichlet_wall_value = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            dirichlet_wall_value[0] = 1.0;
            def bnd_fcn_wall_loc(x):
                left_set   = np.isclose(x[0], x_min);
                right_set  = np.isclose(x[0], x_max);
                bottom_set = np.isclose(x[1], y_min);
                top_set    = np.isclose(x[1], y_max);
                near_set = np.isclose(x[2], z_min);
                far_set = np.isclose(x[2], z_max);
                if N_dim == 2:
                    return_set = left_set | right_set | bottom_set | top_set;
                elif N_dim == 3:
                    return_set = left_set | right_set | bottom_set | top_set | near_set | far_set;
                return return_set;
            dirichlet_wall_dofs = locate_dofs_geometrical(V, bnd_fcn_wall_loc);
            bc_wall = dirichletbc(dirichlet_wall_value, dirichlet_wall_dofs, V);
            
            # Single Pressure BC
            dirichlet_pres_value = PETSc.ScalarType(0);
            def bnd_fcn_pres_loc(x):
                return np.isclose(x[0], x_min) & np.isclose(x[1], y_c) & np.isclose(x[2], z_c);
            dirichlet_pres_dofs = locate_dofs_geometrical(Q, bnd_fcn_pres_loc);
            bc_pres = dirichletbc(dirichlet_pres_value, dirichlet_pres_dofs, Q);
            
            # Collect Dirichlet boundary conditions
            bc_set = [bc_wall, bc_pres];
            
            # Adjoint BC
            dirichlet_no_slip_valuea = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            dirichlet_no_slip_dofsa = locate_dofs_geometrical(V, bnd_fcn_wall_loc);
            bc_no_slipa = dirichletbc(dirichlet_no_slip_valuea, dirichlet_no_slip_dofsa, V);
            bc_seta = [bc_no_slipa, bc_pres];
            
            # Inlet and outlet DOFs (for passivation)
            dof_IO = np.sort(np.unique( dirichlet_wall_dofs ));
            
            # Set alpha to alpha_max (blocked-flow approximation) in solid locations
            def alpha_fcn_loc(x):
                x_set = ( np.greater_equal(x[0], x_c-r_inc) & np.less_equal(x[0], x_c+r_inc) );
                y_set = ( np.greater_equal(x[1], y_c-r_inc) & np.less_equal(x[1], y_c+r_inc) );
                z_set = ( np.greater_equal(x[2], z_c-r_inc) & np.less_equal(x[2], z_c+r_inc) );
                return_set = x_set & y_set & z_set;
                return return_set;
            dofs_alpha_inclusion = locate_dofs_geometrical(W, alpha_fcn_loc);
            alpha.x.array[dofs_alpha_inclusion] = alpha_max;
            
            # Force passivation of the initial killed parts
            def passive_fcn_loc(x):
                x_set = ( np.greater_equal(x[0], x_c-r_inc+ptol) & np.less_equal(x[0], x_c+r_inc-ptol) );
                y_set = ( np.greater_equal(x[1], y_c-r_inc+ptol) & np.less_equal(x[1], y_c+r_inc-ptol) );
                z_set = ( np.greater_equal(x[2], z_c-r_inc+ptol) & np.less_equal(x[2], z_c+r_inc-ptol) );
                return_set = x_set & y_set & z_set;
                return return_set;
            if use_passive:
                dof_passive_other = locate_dofs_geometrical(V, passive_fcn_loc);
            else:
                dof_passive_other = np.array([]);
            
            # Create a passivation list
            dof_passive = np.sort(np.unique(np.concatenate( (dof_IO, dof_passive_other) )));
            
            # Find the element IDs associated with IO Dirichlet conditions (for passivation)
            dofmap = V.dofmap;
            #dof_coords = V.tabulate_dof_coordinates();
            num_cells_local = mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local;
            # Create storage for element IDs
            elem_passive = -np.ones((num_cells_local,1)); elem_idx_flag = np.zeros((num_cells_local,1));
            # Loop over elements
            for cell_index in range(num_cells_local):
                # Get element DOFs
                cell_dofs = dofmap.cell_dofs(cell_index);
                # If the element DOFs are in the IO Dirichlet DOF set, note the element
                dof_inter_temp = np.intersect1d(cell_dofs, dof_passive);
                if len(dof_inter_temp) > 0:
                    elem_passive[cell_index] = cell_index; elem_idx_flag[cell_index] = 1;
                    #print(f"cell_index = {cell_index} {cell_dofs}");
            # Clean the data
            elem_passive = np.sort(np.unique(elem_passive)); elem_passive = elem_passive[1:].astype(int);#https://github.com/numpy/numpy/issues/29583
            elem_active = np.sort(np.unique(np.setdiff1d(range(num_cells_local), elem_passive)));
            
        case 2:
            print("Pipe Bend Benchmark");
            
            # Domain center
            x_c = (x_max+x_min)/2.0; y_c = (y_max+y_min)/2.0; z_c = (z_max+z_min)/2.0;
            # Radii
            r_I = (1.0/5.0)/2.0; r_O = (1.0/5.0)/2.0;
            # Inlet/outlet offset
            l_offset = 1.0/10.0;
            # Inlet center location
            x_c_I = x_min; y_c_I = y_max - l_offset - r_I; z_c_I = z_c;
            # Outer center location
            x_c_O = x_max - l_offset - r_O; y_c_O = y_min; z_c_O = z_c;
            # Maximum velocities
            U_I_max = U_max; U_O_max = (r_I/r_O)**(N_dim-1)*U_I_max; # Shorthand 2D/3D form
            
            # Inlet
            dirichlet_inlet_value = Function(V);
            def bnd_fcn_inlet_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = +U_I_max*parabolic(x[1], x[2], y_c_I, z_c_I, r_I);
                return return_val;
            dirichlet_inlet_value.interpolate(bnd_fcn_inlet_val);
            def bnd_fcn_inlet_loc(x):
                return disk_check(x[1], x[2], y_c_I, z_c_I, r_I) & np.isclose(x[0], x_min);
            dirichlet_inlet_dofs = locate_dofs_geometrical(V, bnd_fcn_inlet_loc);
            bc_inlet = dirichletbc(dirichlet_inlet_value, dirichlet_inlet_dofs);

            # Outlet
            dirichlet_outlet_value = Function(V);
            def bnd_fcn_outlet_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[1,:] = -U_O_max*parabolic(x[0], x[2], x_c_O, z_c_O, r_O);
                return return_val;
            dirichlet_outlet_value.interpolate(bnd_fcn_outlet_val);
            def bnd_fcn_outlet_loc(x):
                return disk_check(x[0], x[2], x_c_O, z_c_O, r_O) & np.isclose(x[1], y_min);
            dirichlet_outlet_dofs = locate_dofs_geometrical(V, bnd_fcn_outlet_loc);
            bc_outlet = dirichletbc(dirichlet_outlet_value, dirichlet_outlet_dofs);
            
            # Inlet and outlet DOFs (for passivation)
            dof_IO = np.sort(np.unique(np.concatenate( (dirichlet_inlet_dofs, dirichlet_outlet_dofs) )));
            
            # No-slip walls
            dirichlet_no_slip_value = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            def bnd_fcn_no_slip_loc(x):
                left_set   = np.isclose(x[0], x_min);
                right_set  = np.isclose(x[0], x_max);
                bottom_set = np.isclose(x[1], y_min);
                top_set    = np.isclose(x[1], y_max);
                near_set = np.isclose(x[2], z_min);
                far_set = np.isclose(x[2], z_max);
                if N_dim == 2:
                    return_set = left_set | right_set | bottom_set | top_set;
                elif N_dim == 3:
                    return_set = left_set | right_set | bottom_set | top_set | near_set | far_set;
                return return_set;
            dirichlet_no_slip_dofs = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            dirichlet_no_slip_dofs = np.sort(np.unique(np.setdiff1d(dirichlet_no_slip_dofs, dof_IO)));
            bc_no_slip = dirichletbc(dirichlet_no_slip_value, dirichlet_no_slip_dofs, V);

            # Single Pressure BC
            dirichlet_pres_value = PETSc.ScalarType(0);
            def bnd_fcn_pres_loc(x):
                return np.isclose(x[0], x_min) & np.isclose(x[1], y_c_I) & np.isclose(x[2], z_c_I);
            dirichlet_pres_dofs = locate_dofs_geometrical(Q, bnd_fcn_pres_loc);
            bc_pres = dirichletbc(dirichlet_pres_value, dirichlet_pres_dofs, Q);

            # Collect Dirichlet boundary conditions
            bc_set = [bc_no_slip, bc_inlet, bc_outlet, bc_pres];
            
            # Adjoint BC
            dirichlet_no_slip_valuea = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            dirichlet_no_slip_dofsa = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            bc_no_slipa = dirichletbc(dirichlet_no_slip_valuea, dirichlet_no_slip_dofsa, V);
            bc_seta = [bc_no_slipa, bc_pres];
            
            # Force passivation of initially killed parts (none for this)
            dof_passive_other = np.array([]);
            
            # Create a passivation list
            dof_passive = np.sort(np.unique(np.concatenate( (dof_IO, dof_passive_other) )));
            
            # Find the element IDs associated with IO Dirichlet conditions (for passivation)
            dofmap = V.dofmap;
            #dof_coords = V.tabulate_dof_coordinates();
            num_cells_local = mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local;
            # Create storage for element IDs
            elem_passive = -np.ones((num_cells_local,1)); elem_idx_flag = np.zeros((num_cells_local,1));
            # Loop over elements
            for cell_index in range(num_cells_local):
                # Get element DOFs
                cell_dofs = dofmap.cell_dofs(cell_index);
                # If the element DOFs are in the IO Dirichlet DOF set, note the element
                dof_inter_temp = np.intersect1d(cell_dofs, dof_passive);
                if len(dof_inter_temp) > 0:
                    elem_passive[cell_index] = cell_index; elem_idx_flag[cell_index] = 1;
            # Clean the data
            elem_passive = np.sort(np.unique(elem_passive)); elem_passive = elem_passive[1:].astype(int);#https://github.com/numpy/numpy/issues/29583
            elem_active = np.sort(np.unique(np.setdiff1d(range(num_cells_local), elem_passive)));
        case 3:
            print("Double Pipe Benchmark");
            
            # Domain center
            x_c = (x_max+x_min)/2.0; y_c = (y_max+y_min)/2.0; z_c = (z_max+z_min)/2.0;
            # Radii
            r_I_1 = (1.0/6.0)/2.0; r_I_2 = r_I_1; r_O_1 = r_I_1; r_O_2 = r_I_1;
            # Inlet/outlet offset
            l_offset = (1.0/6.0);
            # Inlet 1 (Upper) center location
            x_c_I_1 = x_min; y_c_I_1 = y_max - l_offset - r_I_1; z_c_I_1 = z_c;
            # Inlet 2 (Lower) center location
            x_c_I_2 = x_min; y_c_I_2 = y_min + l_offset + r_I_1; z_c_I_2 = z_c;
            # Outer 1 (Upper) center location
            x_c_O_1 = x_max; y_c_O_1 = y_max - l_offset - r_I_1; z_c_O_1 = z_c;
            # Outer 1 (Lower) center location
            x_c_O_2 = x_max; y_c_O_2 = y_min + l_offset + r_I_1; z_c_O_2 = z_c;
            # Maximum velocities
            U_I_1_max = U_max; U_I_2_max = U_max;
            U_O_1_max = (r_I_1/r_O_1)**(N_dim-1)*U_I_1_max; # Shorthand 2D/3D form
            U_O_2_max = (r_I_2/r_O_2)**(N_dim-1)*U_I_2_max; # Shorthand 2D/3D form
            
            # Inlet 1 (Upper)
            dirichlet_inlet_1_value = Function(V);
            def bnd_fcn_inlet_1_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_max*parabolic(x[1], x[2], y_c_I_1, z_c_I_1, r_I_1);
                return return_val;
            dirichlet_inlet_1_value.interpolate(bnd_fcn_inlet_1_val);
            def bnd_fcn_inlet_1_loc(x):
                return disk_check(x[1], x[2], y_c_I_1, z_c_I_1, r_I_1) & np.isclose(x[0], x_min);
            dirichlet_inlet_1_dofs = locate_dofs_geometrical(V, bnd_fcn_inlet_1_loc);
            bc_inlet_1 = dirichletbc(dirichlet_inlet_1_value, dirichlet_inlet_1_dofs);
            
            # Inlet 2 (Lower)
            dirichlet_inlet_2_value = Function(V);
            def bnd_fcn_inlet_2_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_max*parabolic(x[1], x[2], y_c_I_2, z_c_I_2, r_I_2);
                return return_val;
            dirichlet_inlet_2_value.interpolate(bnd_fcn_inlet_2_val);
            def bnd_fcn_inlet_2_loc(x):
                return disk_check(x[1], x[2], y_c_I_2, z_c_I_2, r_I_2) & np.isclose(x[0], x_min);
            dirichlet_inlet_2_dofs = locate_dofs_geometrical(V, bnd_fcn_inlet_2_loc);
            bc_inlet_2 = dirichletbc(dirichlet_inlet_2_value, dirichlet_inlet_2_dofs);

            # Outlet (Upper)
            dirichlet_outlet_1_value = Function(V);
            def bnd_fcn_outlet_1_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_max*parabolic(x[1], x[2], y_c_O_1, z_c_O_1, r_O_1);
                return return_val;
            dirichlet_outlet_1_value.interpolate(bnd_fcn_outlet_1_val);
            def bnd_fcn_outlet_1_loc(x):
                return disk_check(x[1], x[2], y_c_O_1, z_c_O_1, r_O_1) & np.isclose(x[0], x_max);
            dirichlet_outlet_1_dofs = locate_dofs_geometrical(V, bnd_fcn_outlet_1_loc);
            bc_outlet_1 = dirichletbc(dirichlet_outlet_1_value, dirichlet_outlet_1_dofs);
            
            # Outlet (Lower)
            dirichlet_outlet_2_value = Function(V);
            def bnd_fcn_outlet_2_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_max*parabolic(x[1], x[2], y_c_O_2, z_c_O_2, r_O_2);
                return return_val;
            dirichlet_outlet_2_value.interpolate(bnd_fcn_outlet_2_val);
            def bnd_fcn_outlet_2_loc(x):
                return disk_check(x[1], x[2], y_c_O_2, z_c_O_2, r_O_2) & np.isclose(x[0], x_max);
            dirichlet_outlet_2_dofs = locate_dofs_geometrical(V, bnd_fcn_outlet_2_loc);
            bc_outlet_2 = dirichletbc(dirichlet_outlet_2_value, dirichlet_outlet_2_dofs);
            
            # Inlet and outlet DOFs
            dof_IO = np.sort(np.unique(np.concatenate( (dirichlet_inlet_1_dofs,  dirichlet_inlet_2_dofs,
                                                        dirichlet_outlet_1_dofs, dirichlet_outlet_2_dofs) )));
            
            # No-slip walls
            dirichlet_no_slip_value = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            def bnd_fcn_no_slip_loc(x):
                left_set   = np.isclose(x[0], x_min);
                right_set  = np.isclose(x[0], x_max);
                bottom_set = np.isclose(x[1], y_min);
                top_set    = np.isclose(x[1], y_max);
                near_set = np.isclose(x[2], z_min);
                far_set = np.isclose(x[2], z_max);
                if N_dim == 2:
                    return_set = left_set | right_set | bottom_set | top_set;
                elif N_dim == 3:
                    return_set = left_set | right_set | bottom_set | top_set | near_set | far_set;
                return return_set;
            dirichlet_no_slip_dofs = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            dirichlet_no_slip_dofs = np.sort(np.unique(np.setdiff1d(dirichlet_no_slip_dofs, dof_IO)));
            bc_no_slip = dirichletbc(dirichlet_no_slip_value, dirichlet_no_slip_dofs, V);

            # Single Pressure BC
            dirichlet_pres_value = PETSc.ScalarType(0);
            def bnd_fcn_pres_loc(x):
                return np.isclose(x[0], x_min) & np.isclose(x[1], y_c_I_1) & np.isclose(x[2], z_c_I_1);
            dirichlet_pres_dofs = locate_dofs_geometrical(Q, bnd_fcn_pres_loc);
            bc_pres = dirichletbc(dirichlet_pres_value, dirichlet_pres_dofs, Q);

            # Collect Dirichlet boundary conditions
            bc_set = [bc_no_slip, bc_inlet_1, bc_inlet_2, bc_outlet_1, bc_outlet_2, bc_pres];
            
            # Adjoint BC
            dirichlet_no_slip_valuea = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            dirichlet_no_slip_dofsa = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            bc_no_slipa = dirichletbc(dirichlet_no_slip_valuea, dirichlet_no_slip_dofsa, V);
            bc_seta = [bc_no_slipa, bc_pres];
            
            # Force passivation of initially killed parts (none for this)
            dof_passive_other = np.array([]);
            
            # Create a passivation list
            dof_passive = np.sort(np.unique(np.concatenate( (dof_IO, dof_passive_other) )));
            
            # Find the element IDs associated with IO Dirichlet conditions (for passivation)
            dofmap = V.dofmap;
            #dof_coords = V.tabulate_dof_coordinates();
            num_cells_local = mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local;
            # Create storage for element IDs
            elem_passive = -np.ones((num_cells_local,1)); elem_idx_flag = np.zeros((num_cells_local,1));
            # Loop over elements
            for cell_index in range(num_cells_local):
                # Get element DOFs
                cell_dofs = dofmap.cell_dofs(cell_index);
                # If the element DOFs are in the IO Dirichlet DOF set, note the element
                dof_inter_temp = np.intersect1d(cell_dofs, dof_passive);
                if len(dof_inter_temp) > 0:
                    elem_passive[cell_index] = cell_index; elem_idx_flag[cell_index] = 1;
            # Clean the data
            elem_passive = np.sort(np.unique(elem_passive)); elem_passive = elem_passive[1:].astype(int);#https://github.com/numpy/numpy/issues/29583
            elem_active = np.sort(np.unique(np.setdiff1d(range(num_cells_local), elem_passive)));
        case 4:
            print("Diffuser Benchmark");
            
            # Domain center
            x_c = (x_max+x_min)/2.0; y_c = (y_max+y_min)/2.0; z_c = (z_max+z_min)/2.0;
            # Radii
            r_I = (y_max-y_min)/2.0; r_O = (y_max-y_min)/2.0/3.0;
            # Maximum velocities
            U_I_max = U_max; U_O_max = (r_I/r_O)**(N_dim-1)*U_I_max; # Shorthand 2D/3D form
            
            # Inlet
            dirichlet_inlet_value = Function(V);
            def bnd_fcn_inlet_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_I_max*parabolic(x[1], x[2], y_c, z_c, r_I);
                return return_val;
            dirichlet_inlet_value.interpolate(bnd_fcn_inlet_val);
            def bnd_fcn_inlet_loc(x):
                return disk_check(x[1], x[2], y_c, z_c, r_I) & np.isclose(x[0], x_min);
            dirichlet_inlet_dofs = locate_dofs_geometrical(V, bnd_fcn_inlet_loc);
            bc_inlet = dirichletbc(dirichlet_inlet_value, dirichlet_inlet_dofs);
            
            # Outlet
            dirichlet_outlet_value = Function(V);
            def bnd_fcn_outlet_val(x):
                return_val = np.zeros( (mesh_struct.geometry.dim, x.shape[1]) );
                return_val[0,:] = U_O_max*parabolic(x[1], x[2], y_c, z_c, r_O);
                return return_val;
            dirichlet_outlet_value.interpolate(bnd_fcn_outlet_val);
            def bnd_fcn_outlet_loc(x):
                return disk_check(x[1], x[2], y_c, z_c, r_O) & np.isclose(x[0], x_max);
            dirichlet_outlet_dofs = locate_dofs_geometrical(V, bnd_fcn_outlet_loc);
            bc_outlet = dirichletbc(dirichlet_outlet_value, dirichlet_outlet_dofs);
            
            # Inlet and outlet DOFs (for passivation)
            dof_IO = np.sort(np.unique(np.concatenate( (dirichlet_inlet_dofs, dirichlet_outlet_dofs) )));
            
            # No-slip walls
            dirichlet_no_slip_value = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            def bnd_fcn_no_slip_loc(x):
                left_set   = np.isclose(x[0], x_min);
                right_set  = np.isclose(x[0], x_max);
                bottom_set = np.isclose(x[1], y_min);
                top_set    = np.isclose(x[1], y_max);
                near_set = np.isclose(x[2], z_min);
                far_set = np.isclose(x[2], z_max);
                if N_dim == 2:
                    return_set = left_set | right_set | bottom_set | top_set;
                elif N_dim == 3:
                    return_set = left_set | right_set | bottom_set | top_set | near_set | far_set;
                return return_set;
            dirichlet_no_slip_dofs = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            dirichlet_no_slip_dofs = np.sort(np.unique(np.setdiff1d(dirichlet_no_slip_dofs, dof_IO)));
            bc_no_slip = dirichletbc(dirichlet_no_slip_value, dirichlet_no_slip_dofs, V);

            # Single Pressure BC
            dirichlet_pres_value = PETSc.ScalarType(0);
            def bnd_fcn_pres_loc(x):
                return np.isclose(x[0], x_min) & np.isclose(x[1], y_c) & np.isclose(x[2], z_c);
            dirichlet_pres_dofs = locate_dofs_geometrical(Q, bnd_fcn_pres_loc);
            bc_pres = dirichletbc(dirichlet_pres_value, dirichlet_pres_dofs, Q);
            
            # Collect Dirichlet boundary conditions
            bc_set = [bc_no_slip, bc_inlet, bc_outlet, bc_pres];
            
            # Adjoint BC
            dirichlet_no_slip_valuea = np.zeros(mesh_struct.geometry.dim, dtype=PETSc.ScalarType);
            dirichlet_no_slip_dofsa = locate_dofs_geometrical(V, bnd_fcn_no_slip_loc);
            bc_no_slipa = dirichletbc(dirichlet_no_slip_valuea, dirichlet_no_slip_dofsa, V);
            bc_seta = [bc_no_slipa, bc_pres];
            
            # Force passivation of initially killed parts (none for this)
            dof_passive_other = np.array([]);
            
            # Create a passivation list
            dof_passive = np.sort(np.unique(np.concatenate( (dof_IO, dof_passive_other) )));
            
            # Find the element IDs associated with IO Dirichlet conditions (for passivation)
            dofmap = V.dofmap;
            #dof_coords = V.tabulate_dof_coordinates();
            num_cells_local = mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local;
            # Create storage for element IDs
            elem_passive = -np.ones((num_cells_local,1)); elem_idx_flag = np.zeros((num_cells_local,1));
            # Loop over elements
            for cell_index in range(num_cells_local):
                # Get element DOFs
                cell_dofs = dofmap.cell_dofs(cell_index);
                # If the element DOFs are in the IO Dirichlet DOF set, note the element
                dof_inter_temp = np.intersect1d(cell_dofs, dof_passive);
                if len(dof_inter_temp) > 0:
                    elem_passive[cell_index] = cell_index; elem_idx_flag[cell_index] = 1;
            # Clean the data
            elem_passive = np.sort(np.unique(elem_passive)); elem_passive = elem_passive[1:].astype(int);#https://github.com/numpy/numpy/issues/29583
            elem_active = np.sort(np.unique(np.setdiff1d(range(num_cells_local), elem_passive)));
        case _:
            raise ValueError("Not a test case")
        
    ## End the initial domain setup
    return bc_set, dof_IO, dof_passive, elem_passive, elem_active, bc_seta


####################################################################################################
## Solver
####################################################################################################
def solver_fnc():
    # Assembly timer start
    print(f"------Solver::primal: assemble"); time_solve_ass_ini = time.time();
    
    # Define the discretized generalized Stokes system in a mixed matrix form
    dx = ufl.dx(metadata={"quadrature_degree": Quad_Deg});
    a_ufl = [ [(ufl.inner(alpha*u, v) + nu*ufl.inner(ufl.grad(u), ufl.grad(v)))*dx, (-ufl.inner(p, ufl.div(v)))*dx],
              [                                      (ufl.inner(ufl.div(u), q))*dx,                   ((p-p)*q)*dx] ];
    a = form(a_ufl, jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]}); # Bilinear
    l_ufl = [(ufl.inner(f, v))*dx, ufl.ZeroBaseForm((q,))];
    l = form(l_ufl, jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]}); # Linear
    
    # Assemble A
    A = assemble_matrix(a, bcs=bc_set); A.assemble();
    # Assemble L
    L = assemble_vector(l, kind=PETSc.Vec.Type.MPI);
    # Apply boundary conditions
    bcs1 = bcs_by_block(extract_function_spaces(a, 1), bc_set);
    apply_lifting(L, a, bcs=bcs1);
    L.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE);
    bcs0 = bcs_by_block(extract_function_spaces(l), bc_set);
    set_bc(L, bcs0);
    
    # Assembly timer end
    time_solve_ass_end = time.time(); print(f"------Solver::primal: assemble completed in {time_solve_ass_end - time_solve_ass_ini} s");
    
    # Solver timer start
    print(f"------Solver::primal: solve"); time_solve_solve_ini = time.time();
    
    # Create a solver
    ksp = PETSc.KSP().create(mesh_struct.comm); pc = ksp.getPC();
    if (solver_type == 1):
        # Set solver operator
        ksp.setOperators(A);
        
        # Direct solvers
        pc.setType("lu"); pc.setFactorSolverType("mumps"); # Set solver to MUMPS LU
        #pc.setFactorSolverType("superlu_dist");
        #pc.setFactorSolverType("superlu");
    elif (solver_type == 2):
        # Preconditioner
        alp = 0.25; # 0.25 (BCGS)
        bet = 1.0 - alp;
        dx = ufl.dx(metadata={"quadrature_degree": Quad_Deg});
        a_p = form([[(ufl.inner(alpha*u, v) + nu*ufl.inner(ufl.grad(u), ufl.grad(v)))*dx,                     None],
                    [None,                   (alp*ufl.inner(ufl.grad(p), ufl.grad(q)) + bet*ufl.inner(p, q))*dx]]);
        P = assemble_matrix(a_p, bcs=bc_set); P.assemble();
        
        # Set solver operator with preconditioner
        ksp.setOperators(A, P);
        
        # Iterative solvers (see https://hplgit.github.io/fenics-tutorial/pub/html/._ftut1012.html)
        #ksp.setType("bcgs");
        ksp.setType("gmres");
        
        # Iterative solver tolerances
        ksp.setTolerances(rtol=solver_iter_rtol); ksp.setTolerances(atol=solver_iter_atol);
    
    # Create a solution vector
    x = A.createVecLeft();
    # Solve the system
    ksp.solve(L, x);
    
    # Extract solutions to velocity and pressure variables
    N_vel_dof = V.dofmap.index_map.size_local*V.dofmap.index_map_bs;
    u_soln.x.array[0:N_vel_dof:1] = x.array_r[0:N_vel_dof:1];
    p_soln.x.array[0:(len(x.array_r) - N_vel_dof):1] = x.array_r[N_vel_dof::1];
    
    # Solver timer end
    time_solve_solve_end = time.time(); print(f"------Solver::primal: solve completed in {time_solve_solve_end - time_solve_solve_ini} s");
        
    # Free the memory
    A.destroy(); L.destroy(); ksp.destroy(); pc.destroy(); x.destroy();
    return u_soln, p_soln;


####################################################################################################
## Adjoint Solver
####################################################################################################
def solvera_fnc():
    # Assembly timer start
    print(f"------Solver::adjoint: assemble"); time_solve_ass_ini = time.time();
    
    # Define the discretized generalized Stokes system in a mixed matrix form
    dx = ufl.dx(metadata={"quadrature_degree": Quad_Deg});
    a_ufl = [ [(ufl.inner(alpha*ua, v) + nu*ufl.inner(ufl.grad(ua), ufl.grad(v)))*dx, (-ufl.inner(pa, ufl.div(v)))*dx],
              [                                       (ufl.inner(ufl.div(ua), q))*dx,                  ((pa-pa)*q)*dx] ];
    a = form(a_ufl, jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]}); # Bilinear
    l_ufl = [(ufl.inner(fa, v) - 2*alpha*ufl.inner(u_soln, v) - 2*nu*ufl.inner(ufl.grad(u_soln), ufl.grad(v)))*dx, ufl.ZeroBaseForm((q,))];
    l = form(l_ufl, jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]}); # Linear
    
    # Assemble A
    A = assemble_matrix(a, bcs=bc_seta); A.assemble();
    # Assemble L
    L = assemble_vector(l, kind=PETSc.Vec.Type.MPI);
    # Apply boundary conditions
    bcs1 = bcs_by_block(extract_function_spaces(a, 1), bc_seta);
    apply_lifting(L, a, bcs=bcs1);
    L.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE);
    bcs0 = bcs_by_block(extract_function_spaces(l), bc_seta);
    set_bc(L, bcs0);
    
    # Assembly timer end
    time_solve_ass_end = time.time(); print(f"------Solver::adjoint: assemble completed in {time_solve_ass_end - time_solve_ass_ini} s");
    
    # Solver timer start
    print(f"------Solver::adjoint: solve"); time_solve_solve_ini = time.time();
    
    # Create a solver
    ksp = PETSc.KSP().create(mesh_struct.comm); pc = ksp.getPC();
    if (solver_type == 1):
        # Set solver operator
        ksp.setOperators(A);
        
        # Direct solvers
        pc.setType("lu"); pc.setFactorSolverType("mumps"); # Set solver to MUMPS LU
        #pc.setFactorSolverType("superlu_dist");
        #pc.setFactorSolverType("superlu");
    elif (solver_type == 2):
        # Preconditioner
        alp = 0.25; # 0.25 (BCGS)
        bet = 1.0 - alp;
        dx = ufl.dx(metadata={"quadrature_degree": Quad_Deg});
        a_p = form([[(ufl.inner(alpha*ua, v) + nu*ufl.inner(ufl.grad(ua), ufl.grad(v)))*dx,                     None],
                    [None,                   (alp*ufl.inner(ufl.grad(pa), ufl.grad(q)) + bet*ufl.inner(pa, q))*dx]]);
        P = assemble_matrix(a_p, bcs=bc_seta); P.assemble();
        
        # Set solver operator with preconditioner
        ksp.setOperators(A, P);
        
        # Iterative solvers (see https://hplgit.github.io/fenics-tutorial/pub/html/._ftut1012.html)
        #ksp.setType("bcgs");
        ksp.setType("gmres");
        
        # Iterative solver tolerances
        ksp.setTolerances(rtol=solver_iter_rtol); ksp.setTolerances(atol=solver_iter_atol);
    # Create a solution vector
    x = A.createVecLeft();
    # Solve the system
    ksp.solve(L, x);
    
    # Extract solutions to velocity and pressure variables
    N_vel_dof = V.dofmap.index_map.size_local*V.dofmap.index_map_bs;
    ua_soln.x.array[0:N_vel_dof:1] = x.array_r[0:N_vel_dof:1];
    pa_soln.x.array[0:(len(x.array_r) - N_vel_dof):1] = x.array_r[N_vel_dof::1];
    
    # Solver timer end
    time_solve_solve_end = time.time(); print(f"------Solver::adjoint: solve completed in {time_solve_solve_end - time_solve_solve_ini} s");
    
    # Free the memory
    A.destroy(); L.destroy(); ksp.destroy(); pc.destroy(); x.destroy();
    return ua_soln, pa_soln;


####################################################################################################
## Compute the topological sensitivity
####################################################################################################
def compute_TS():
    # Extract the mixed component velocity vector to a matrix
    u_soln_mtx = np.zeros((int(len(u_soln.x.array)/len(u_soln)), len(u_soln)), dtype=np.float64);
    u_soln_mtx[:,:] = u_soln.x.array.real.reshape((int(len(u_soln.x.array)/len(u_soln)), len(u_soln)));
    if use_adjoint:
        ua_soln_mtx = np.zeros((int(len(ua_soln.x.array)/len(ua_soln)), len(ua_soln)), dtype=np.float64);
        ua_soln_mtx[:,:] = ua_soln.x.array.real.reshape((int(len(ua_soln.x.array)/len(ua_soln)), len(ua_soln)));
    # Create a dot product vector in a scalar space of V
    if use_adjoint:
        u_soln_dot.x.array[:] = np.sum(np.multiply(u_soln_mtx,(u_soln_mtx+ua_soln_mtx)), axis=1);
    else:
        u_soln_dot.x.array[:] = np.sum(np.multiply(u_soln_mtx,u_soln_mtx), axis=1);
    # Interpolate into W
    u_soln_dot_W.interpolate(u_soln_dot);
    # Create the TS
    dj.x.array[:] = np.multiply((2*np.floor(alpha.x.array/alpha_max.value)-1)*(alpha_min.value-alpha_max.value), u_soln_dot_W.x.array);
    dj.x.array[:] = dj.x.array[:]/np.max(np.abs(dj.x.array[:]));
    return dj


####################################################################################################
## Update the topology
####################################################################################################
def update_topo(vf, dj, alpha):
    # Perturb the TS
    if TS_perturb_type == 1:
        # Convolution perturbation
        dj_perturb = convolve_operator*dj.x.array;
    elif TS_perturb_type == 2:
        # Helmholtz-type filter perturbation
        dj_perturb = Helmholtz_filter(dj);
    elif TS_perturb_type == 0:
        # No perturbation
        dj_perturb = dj.x.array;
    
    # Passivate dj
    dj_passive = dj_perturb[elem_active];
    # Passivate element volume set
    vol_elem_passive = vol_elem.x.array[elem_active];
    
    # Level-set cutting manifold; a binary search works as well: np.searchsorted
    # Sort the dj values to find smallest
    dj_sort_idx = np.argsort(dj_passive);
    # Sort the element volume set according to dj
    vol_elem_sorted = vol_elem_passive[dj_sort_idx];
    # cumulative sum the volumes for fast find
    vol_elem_sorted_cumsum = np.cumsum(vol_elem_sorted);
    # Approx. find of vf IDX
    idx_near_vf = np.argmin(np.abs(vol_elem_sorted_cumsum/vol_tot - (1.0 - (vf + vf_passive_kill) )));
    
    # Update the topology controlling alpha
    alpha.x.array[elem_active] = alpha_min.value; # Flush current alpha values
    alpha.x.array[elem_active[dj_sort_idx[0:idx_near_vf]]] = alpha_max.value; # Update step amount of alpha
    return alpha


####################################################################################################
## Convolution
####################################################################################################
def convolve_operator_fnc(r_conv):
    # Compute midpoints for all cells on process
    cell_set = np.arange(mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local, dtype=np.int64);
    cell_midpoints = compute_midpoints(mesh_struct, mesh_struct.topology.dim, cell_set);
    #print(f"cell_midpoints={cell_midpoints};");
    
    # Storage preallocation amount, 500 is okay
    N_alloc = 500;
    # Number of points in the system
    N_pnts = len(cell_midpoints);
    # Dimension of the points
    N_dim = np.size(cell_midpoints,axis=1);
        
    # Method type: 1 = simple and slow, 2 = active triangulation binning and faster
    conv_method = 2;
    # Boolean dictating whether or not to use parallel processing
    conv_parallel = True;
    # Number of outer loops (processes) to create (conv_parallel == True) (40 is a good number)
    N_outer_loops = 40;
    
    # Active triangulation binning method needs testing point locations and sundry information defined
    if conv_method == 2:
        # test_pnts = np.array([
                       # [np.min(cell_midpoints[:,0]), np.min(cell_midpoints[:,1]), np.min(cell_midpoints[:,2])],
                       # [np.max(cell_midpoints[:,0]), np.max(cell_midpoints[:,1]), np.max(cell_midpoints[:,2])],
                       # [np.max(cell_midpoints[:,0]), np.min(cell_midpoints[:,1]), np.max(cell_midpoints[:,2])],
                       # [np.min(cell_midpoints[:,0]), np.max(cell_midpoints[:,1]), np.min(cell_midpoints[:,2])]
                       # ]);
        test_pnts = np.array([
                       [np.min(cell_midpoints[:,0]), np.min(cell_midpoints[:,1]), np.min(cell_midpoints[:,2])],
                       [np.max(cell_midpoints[:,0]), np.max(cell_midpoints[:,1]), np.max(cell_midpoints[:,2])],
                       [np.min(cell_midpoints[:,0]), np.max(cell_midpoints[:,1]), np.min(cell_midpoints[:,2])]
                       ]);
        N_test_pnts = np.size(test_pnts, axis=0);
        # Initialize variables for a test matrix, its sorted variant, and matrices used to convert the between their indices
        test_mtx = np.zeros((N_pnts, N_test_pnts),dtype=float);
        test_mtx_sorted = np.zeros((N_pnts, N_test_pnts),dtype=float);
        s2t_idx = np.zeros((N_pnts, N_test_pnts),dtype=int);
        t2s_idx = np.zeros((N_pnts, N_test_pnts),dtype=int);
        # Loop over each test point
        for pnt_idx in np.linspace(0,N_test_pnts-1,N_test_pnts).astype(int):
            # Create a column vector of L^2 norms of the test point to each position and store in the test point's column of the test matrix
            test_mtx[:,pnt_idx] = np.sqrt(np.sum( np.multiply((cell_midpoints-test_pnts[pnt_idx,:]), (cell_midpoints-test_pnts[pnt_idx,:])), axis=1));
            # Sort the set of L^2 norms of the test point to the positions and save them to the sorted test matrix variable and keep the
            #   reconstruction indices used to convert from the sorted indices to the test indices
            s2t_idx[:,pnt_idx] = np.argsort(test_mtx[:,pnt_idx]);
            test_mtx_sorted[:,pnt_idx] = test_mtx[s2t_idx[:,pnt_idx],pnt_idx];
            # Sort the s2t indices to create an inverse mapping
            t2s_idx[:,pnt_idx] = np.argsort(s2t_idx[:,pnt_idx]);
    
    if conv_parallel:
        #### ------------------------------------------------------------------------------------------------
        ####   Parallel START
        #### ------------------------------------------------------------------------------------------------
        row_sp = np.array([]);
        col_sp = np.array([]);
        val_sp = np.array([]);
        
        # Worker function for the parallel operations
        def WORKER(outer_loop, row_sp_list, col_sp_list, val_sp_list, proc_lock):
            # Initialize row, column, and value vectors for fast sparse matrix construction local to the outer loop
            row_sp_p1 = np.zeros(N_pnts*N_alloc);
            col_sp_p1 = np.zeros(N_pnts*N_alloc);
            val_sp_p1 = np.zeros(N_pnts*N_alloc);
            
            # Initialize a counter for the row/col/val position
            cntr = 0;
            # Initialize index set storage for indicies in range
            idx_set = np.zeros((N_pnts, N_test_pnts)).astype(int);
            
            # Create a lower and upper bound to loop the primary points over in this outer loop
            p1_LB = int(((outer_loop-1)*np.ceil(N_pnts/N_outer_loops)) + 1 - 1);
            p1_UB = int(np.min( (((outer_loop-0)*np.ceil(N_pnts/N_outer_loops)), N_pnts) ) - 1);
            
            # Loop over all position indices, this index represents the primary point
            for pos_1_idx in range(p1_LB, p1_UB+1, 1):#range(len(cell_midpoints)):
                p1_idx = pos_1_idx;
                pos_1 = cell_midpoints[pos_1_idx];
                
                if conv_method == 1:
                    test_rad_sqr_set = np.sum(np.multiply(cell_midpoints - pos_1, cell_midpoints - pos_1), axis=1);
                    #print(f"test_rad_sqr_set={test_rad_sqr_set};")
                    test_sort_idx = np.argsort(test_rad_sqr_set);
                    #print(f"test_sort_idx={test_sort_idx};")
                    #print(f"test_rad_sqr_set[test_sort_idx] - (test_rad)**2={np.abs(test_rad_sqr_set[test_sort_idx] - (1.01*r_conv)**2)};")
                    test_sort_cutoff_idx = np.argmin(np.abs(test_rad_sqr_set[test_sort_idx] - (1.01*r_conv)**2), keepdims=True);
                    #print(f"test_sort_cutoff_idx={test_sort_cutoff_idx};")
                    test_sort_cutoff_idx = test_sort_cutoff_idx[-1]+1; # Inclusive find
                    #print(f"test_sort_cutoff_idx={test_sort_cutoff_idx};")
                    #print(f"{test_sort_idx[0:test_sort_cutoff_idx]};")
                    idx_set_all = test_sort_idx[0:test_sort_cutoff_idx];
                elif conv_method == 2:
                    # Initialize index set storage for indicies in range
                    idx_set = np.zeros((N_pnts, N_test_pnts)).astype(int);
                    # Initialize index set storage counter
                    pnt_cntr = np.zeros(N_test_pnts).astype(int);
                    # Initialize index set storage for indicies in range for all points
                    idx_set_all = [];
                    
                    # Loop over all test points
                    for pnt_idx in np.linspace(0,N_test_pnts-1,N_test_pnts).astype(int):
                        #  Set a numerical tolerance
                        tol = 1e-12;
                        # Jump size
                        jump_ini = 50;
                        
                        # Find the radius of the primary point 
                        test_val = test_mtx_sorted[t2s_idx[pos_1_idx,pnt_idx], pnt_idx];
                        # Get lower and upper bounds of group radius
                        test_val_LB = test_val - r_conv - tol;
                        test_val_UB = test_val + r_conv + tol;
                        # Save the primary point as the initial point in the set
                        idx_set[pnt_cntr[pnt_idx], pnt_idx] = pos_1_idx;
                        # Increment the count of points stored in the set
                        pnt_cntr[pnt_idx] = pnt_cntr[pnt_idx] + 1;
                        
                        # Search in two directions
                        for dir in [-1,+1]:
                            # Jump
                            jump = jump_ini;
                            # Initialize the index in the sorted test space
                            idx = t2s_idx[pos_1_idx, pnt_idx];
                            idx_ini = idx;
                            # Initialize a loop boolean
                            do_loop = 1;
                            # While loop to loop backwards down the list of sorted test values
                            while do_loop:
                                idx_t = idx;
                                # Increment the sorted space index
                                if dir == +1:
                                    idx = np.min([idx+jump, N_pnts-1]);
                                else:
                                    idx = np.max([idx-jump, 0]);
                                # Check if the updated sorted space index is in the storage index range allowed and if it is in the radius allowed
                                if (((idx_t+dir*jump) < 0) | ((idx_t+dir*jump) > N_pnts-1) | (test_mtx_sorted[idx, pnt_idx] < test_val_LB) | (test_mtx_sorted[idx, pnt_idx] > test_val_UB)):
                                    if jump > 1:
                                        idx = idx_t;
                                        jump = 1;
                                    else:
                                        # If the index was not in the radius or allowed storage domain, undo the increment
                                        idx = idx_t;
                                        # Terminate the while loop
                                        do_loop = 0;
                            # Number of indices found
                            N_idx = abs(idx - idx_ini);
                            # Save the current points
                            if dir == +1:
                                if idx_ini < N_pnts-1:
                                    idx_set[(pnt_cntr[pnt_idx]):(pnt_cntr[pnt_idx]+N_idx), pnt_idx] = s2t_idx[(idx_ini+1):(idx_ini+1+N_idx), pnt_idx];
                            else:
                                if idx >= 0:
                                    idx_set[(pnt_cntr[pnt_idx]):(pnt_cntr[pnt_idx]+N_idx), pnt_idx] = s2t_idx[(idx):(idx+N_idx), pnt_idx];
                            # Increment the count of points stored in the set
                            pnt_cntr[pnt_idx] = pnt_cntr[pnt_idx] + N_idx;
                        # If this is the first test point, just save the index set
                        if pnt_idx == 0:
                            idx_set_all = idx_set[0:(pnt_cntr[pnt_idx]), pnt_idx];
                        # If this is not the first test point, an intersect is needed
                        else:
                            idx_set_all = np.intersect1d(idx_set_all, idx_set[0:(pnt_cntr[pnt_idx]), pnt_idx]);
                    idx_set_all = np.unique(idx_set_all).astype(int);
                
                
                for pos_2_idx in idx_set_all:
                    pos_2 = cell_midpoints[pos_2_idx];
                    r_diff = np.linalg.norm(pos_2-pos_1, ord=2);
                    val = np.max([r_conv-r_diff, 0]);
                    # Only if the convolution value is nonzero
                    if val != 0:
                        # Reallocation of storage, if needed
                        if cntr >= len(row_sp_p1):
                            print(f"Reallocating in convolve_operator_fnc");
                            row_sp_p1 = np.concatenate( (row_sp_p1, np.zeros(N_pnts*N_alloc)) );
                            col_sp_p1 = np.concatenate( (col_sp_p1, np.zeros(N_pnts*N_alloc)) );
                            val_sp_p1 = np.concatenate( (val_sp_p1, np.zeros(N_pnts*N_alloc)) );
                        # Store the current row/col/val
                        row_sp_p1[cntr] = pos_1_idx;
                        col_sp_p1[cntr] = pos_2_idx;
                        val_sp_p1[cntr] = val;
                        # Increment storage position counter
                        cntr = cntr + 1;
            # Truncate overallocation of row/col/val
            if cntr == 0:
                cntr = 1;
            row_sp_p1 = row_sp_p1[:cntr];
            col_sp_p1 = col_sp_p1[:cntr];
            val_sp_p1 = val_sp_p1[:cntr];
            
            with proc_lock:
                row_sp_list.append(row_sp_p1);
                col_sp_list.append(col_sp_p1);
                val_sp_list.append(val_sp_p1);
            return
        
        job_list = [];
        manager = mp.Manager();
        proc_lock = mp.Lock();
        row_sp_list = manager.list();
        col_sp_list = manager.list();
        val_sp_list = manager.list();
        # Create an outer loop to use parallel processing
        for outer_loop in range(1, N_outer_loops+1, 1):
            proc_hndl = mp.Process(target=WORKER, args=(outer_loop, row_sp_list, col_sp_list, val_sp_list, proc_lock));
            job_list.append(proc_hndl);
            proc_hndl.start();
        # Stop the processes
        for proc_hndl in job_list:
            proc_hndl.join();
        # Merge the results
        for outer_loop in range(1, N_outer_loops+1, 1):
            row_sp = np.concatenate( (row_sp, row_sp_list[outer_loop-1]) );
            col_sp = np.concatenate( (col_sp, col_sp_list[outer_loop-1]) );
            val_sp = np.concatenate( (val_sp, val_sp_list[outer_loop-1]) );
        #### ------------------------------------------------------------------------------------------------
        ####   Parallel END
        #### ------------------------------------------------------------------------------------------------
    else:
        #### ------------------------------------------------------------------------------------------------
        ####   Serial START
        #### ------------------------------------------------------------------------------------------------
        row_sp = np.zeros(N_pnts*N_alloc);
        col_sp = np.zeros(N_pnts*N_alloc);
        val_sp = np.zeros(N_pnts*N_alloc);
        # Initialize a counter for the row/col/val position
        cntr = 0;
        for pos_1_idx in range(len(cell_midpoints)):
            p1_idx = pos_1_idx;
            pos_1 = cell_midpoints[pos_1_idx];
            
            if conv_method == 1:
                test_rad_sqr_set = np.sum(np.multiply(cell_midpoints - pos_1, cell_midpoints - pos_1), axis=1);
                #print(f"test_rad_sqr_set={test_rad_sqr_set};")
                test_sort_idx = np.argsort(test_rad_sqr_set);
                #print(f"test_sort_idx={test_sort_idx};")
                #print(f"test_rad_sqr_set[test_sort_idx] - (test_rad)**2={np.abs(test_rad_sqr_set[test_sort_idx] - (1.01*r_conv)**2)};")
                test_sort_cutoff_idx = np.argmin(np.abs(test_rad_sqr_set[test_sort_idx] - (1.01*r_conv)**2), keepdims=True);
                #print(f"test_sort_cutoff_idx={test_sort_cutoff_idx};")
                test_sort_cutoff_idx = test_sort_cutoff_idx[-1]+1; # Inclusive find
                #print(f"test_sort_cutoff_idx={test_sort_cutoff_idx};")
                #print(f"{test_sort_idx[0:test_sort_cutoff_idx]};")
                idx_set_all = test_sort_idx[0:test_sort_cutoff_idx];
            elif conv_method == 2:
                # Initialize index set storage for indicies in range
                idx_set = np.zeros((N_pnts, N_test_pnts)).astype(int);
                # Initialize index set storage counter
                pnt_cntr = np.zeros(N_test_pnts).astype(int);
                # Initialize index set storage for indicies in range for all points
                idx_set_all = [];
                
                # Loop over all test points
                for pnt_idx in np.linspace(0,N_test_pnts-1,N_test_pnts).astype(int):
                    #  Set a numerical tolerance
                    tol = 1e-12;
                    # Jump size
                    jump_ini = 50;
                    
                    # Find the radius of the primary point 
                    test_val = test_mtx_sorted[t2s_idx[pos_1_idx,pnt_idx], pnt_idx];
                    # Get lower and upper bounds of group radius
                    test_val_LB = test_val - r_conv - tol;
                    test_val_UB = test_val + r_conv + tol;
                    # Save the primary point as the initial point in the set
                    idx_set[pnt_cntr[pnt_idx], pnt_idx] = pos_1_idx;
                    # Increment the count of points stored in the set
                    pnt_cntr[pnt_idx] = pnt_cntr[pnt_idx] + 1;
                    
                    # Search in two directions
                    for dir in [-1,+1]:
                        # Jump
                        jump = jump_ini;
                        # Initialize the index in the sorted test space
                        idx = t2s_idx[pos_1_idx, pnt_idx];
                        idx_ini = idx;
                        # Initialize a loop boolean
                        do_loop = 1;
                        # While loop to loop backwards down the list of sorted test values
                        while do_loop:
                            idx_t = idx;
                            # Increment the sorted space index
                            if dir == +1:
                                idx = np.min([idx+jump, N_pnts-1]);
                            else:
                                idx = np.max([idx-jump, 0]);
                            # Check if the updated sorted space index is in the storage index range allowed and if it is in the radius allowed
                            if (((idx_t+dir*jump) < 0) | ((idx_t+dir*jump) > N_pnts-1) | (test_mtx_sorted[idx, pnt_idx] < test_val_LB) | (test_mtx_sorted[idx, pnt_idx] > test_val_UB)):
                                if jump > 1:
                                    idx = idx_t;
                                    jump = 1;
                                else:
                                    # If the index was not in the radius or allowed storage domain, undo the increment
                                    idx = idx_t;
                                    # Terminate the while loop
                                    do_loop = 0;
                        # Number of indices found
                        N_idx = abs(idx - idx_ini);
                        # Save the current points
                        if dir == +1:
                            if idx_ini < N_pnts-1:
                                idx_set[(pnt_cntr[pnt_idx]):(pnt_cntr[pnt_idx]+N_idx), pnt_idx] = s2t_idx[(idx_ini+1):(idx_ini+1+N_idx), pnt_idx];
                        else:
                            if idx >= 0:
                                idx_set[(pnt_cntr[pnt_idx]):(pnt_cntr[pnt_idx]+N_idx), pnt_idx] = s2t_idx[(idx):(idx+N_idx), pnt_idx];
                        # Increment the count of points stored in the set
                        pnt_cntr[pnt_idx] = pnt_cntr[pnt_idx] + N_idx;
                    # If this is the first test point, just save the index set
                    if pnt_idx == 0:
                        idx_set_all = idx_set[0:(pnt_cntr[pnt_idx]), pnt_idx];
                    # If this is not the first test point, an intersect is needed
                    else:
                        idx_set_all = np.intersect1d(idx_set_all, idx_set[0:(pnt_cntr[pnt_idx]), pnt_idx]);
                idx_set_all = np.unique(idx_set_all).astype(int);
            
            
            for pos_2_idx in idx_set_all:
                pos_2 = cell_midpoints[pos_2_idx];
                r_diff = np.linalg.norm(pos_2-pos_1, ord=2);
                val = np.max([r_conv-r_diff, 0]);
                # Only if the convolution value is nonzero
                if val != 0:
                    # Reallocation of storage, if needed
                    if cntr >= len(row_sp):
                        print(f"Reallocating in convolve_operator_fnc");
                        row_sp = np.concatenate( (row_sp, np.zeros(N_pnts*N_alloc)) );
                        col_sp = np.concatenate( (col_sp, np.zeros(N_pnts*N_alloc)) );
                        val_sp = np.concatenate( (val_sp, np.zeros(N_pnts*N_alloc)) );
                    # Store the current row/col/val
                    row_sp[cntr] = pos_1_idx;
                    col_sp[cntr] = pos_2_idx;
                    val_sp[cntr] = val;
                    # Increment storage position counter
                    cntr = cntr + 1;
        # Truncate overallocation of row/col/val
        if cntr == 0:
            cntr = 1;
        row_sp = row_sp[:cntr];
        col_sp = col_sp[:cntr];
        val_sp = val_sp[:cntr];
        #### ------------------------------------------------------------------------------------------------
        ####   Serial END
        #### ------------------------------------------------------------------------------------------------
    
    # Create the convolution operator (matrix)
    convolve_operator = sp.sparse.csr_matrix((val_sp, (row_sp, col_sp)), shape=(N_pnts, N_pnts));
    # Sum the rows of the the convolution operator to get values to normalize to
    normalize_convolve = np.squeeze(np.asarray(1/np.sum(convolve_operator, axis=1)));
    # Index list of the diagonals
    idx_set = np.linspace(0,N_pnts-1,N_pnts);
    # Normalization matrix for the convolution operator (matrix)
    normalize_convolve_mtx = sp.sparse.csr_matrix((normalize_convolve, (idx_set, idx_set)), shape=(N_pnts, N_pnts));
    # Normalize (scale) each row
    convolve_operator = normalize_convolve_mtx*convolve_operator;
    
    return convolve_operator;


####################################################################################################
## Helmholtz-type PDE Filter for the TS
####################################################################################################
def Helmholtz_filter(dj):
    # Trial and test functions
    dj_trial = ufl.TrialFunction(Vs); s_test = ufl.TestFunction(Vs);
    # Differential element
    dx_H = ufl.dx(metadata={"quadrature_degree": Quad_Deg_HF});
    
    # Define a sign function for the TS to use in the linear form
    k_H = Function(W);
    k_H.x.array[:] = (2*np.floor(alpha.x.array/alpha_max.value)-1)*(alpha_min.value-alpha_max.value);
    
    # Bilinear form
    a_H = form( (r_Helmholtz**2*ufl.dot(ufl.grad(dj_trial), ufl.grad(s_test)) + ufl.inner(dj_trial, s_test))*dx_H ,
               jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]});
    # Linear form
    l_H = form( ((k_H*ufl.inner(u_soln,u_soln))*s_test)*dx_H ,
               jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]});
    # Assemble the bilinear term (with homogenous Neumann conditions)
    A_H = assemble_matrix(a_H, bcs=[]); A_H.assemble();
    # Assemble the linear term
    L_H = assemble_vector(l_H, kind=PETSc.Vec.Type.MPI);
    # Specify the solver and settings
    ksp_H = PETSc.KSP().create(mesh_struct.comm);
    pc_H = ksp_H.getPC(); pc_H.setType("lu"); pc_H.setFactorSolverType("mumps");
    ksp_H.setOperators(A_H); dj_p = A_H.createVecLeft();
    # Solve the system
    ksp_H.solve(L_H, dj_p);
    
    # Convert the perturbed answer to a function in a scalar CG space (Vs) and normalize it
    dj_p_Vs = Function(Vs);
    dj_p_Vs.x.array[:] = dj_p.array_r[:]/np.max(np.abs(dj_p.array_r[:]));
    # Convert the perturbed dj to a DG space (W), i.e., per element
    dj_p_W = Function(W);
    dj_p_W.interpolate(dj_p_Vs);
    
    # Free the memory
    A_H.destroy(); L_H.destroy(); ksp_H.destroy(); pc_H.destroy(); dj_p.destroy();
    
    # Return just an array of the perturbed TS in a DG space (W)
    return dj_p_W.x.array[:];


####################################################################################################
## Plot
####################################################################################################
def plot_fnc(plot_output):
    # Relaxation plot type: 1 = k, 2 = alpha
    plot_relax_type = 2;
    
    # Get information on the V mesh
    topology_V, cell_types_V, geometry_V = vtk_mesh(V);
    unstruct_grid_V = pyvista.UnstructuredGrid(topology_V, cell_types_V, geometry_V);
    nodes_V = pyvista.PointSet(geometry_V);
    # Extract the velocity values from a vector of u_soln to a matrix
    u_soln_mtx = np.zeros((int(len(u_soln.x.array)/len(u_soln)), 3), dtype=np.float64);
    u_soln_mtx[:,:len(u_soln)] = u_soln.x.array.real.reshape((int(len(u_soln.x.array)/len(u_soln)), len(u_soln)));
    unstruct_grid_V["u"] = u_soln_mtx;
    vel_glyphs = unstruct_grid_V.glyph(orient="u", factor=glyph_factor);

    # Get information on the Q mesh
    topology_Q, cell_types_Q, geometry_Q = vtk_mesh(Q);
    unstruct_grid_Q = pyvista.UnstructuredGrid(topology_Q, cell_types_Q, geometry_Q);
    # p solution
    nodes_pres_Q = unstruct_grid_Q.cast_to_poly_points();
    nodes_pres_Q["scalar_values"] = p_soln.x.array;
    
    # k values
    centers_p_Q = unstruct_grid_Q.cell_centers();
    centers_p_Q["scalar_values"] = +(2*np.floor(alpha.x.array/alpha_max.value)-1);
    # alpha
    centers_alpha_Q = unstruct_grid_Q.cell_centers();
    centers_alpha_Q["scalar_values"] = alpha.x.array[:];
    # dj values
    centers_dj_Q = unstruct_grid_Q.cell_centers();
    centers_dj_Q["scalar_values"] = dj.x.array;
    
    # quadrilateral and hexahedron need a fix otherwise they plot extra facets
    surface = unstruct_grid_V.separate_cells().extract_surface(nonlinear_subdivision=0);
    edges = surface.extract_feature_edges();
    centers = surface.cell_centers();
    # Compute midpoints for all cells on process
    cells_local = np.arange(mesh_struct.topology.index_map(mesh_struct.topology.dim).size_local, dtype=np.int64);
    midpoints = compute_midpoints(mesh_struct, mesh_struct.topology.dim, cells_local);

    # Create plotter
    if use_adjoint:
        N_plot_rows = 3;
    else:
        N_plot_rows = 2;
    N_plot_col = 2;
    if (plot_output == 1):
        plotter = pyvista.Plotter(shape=(N_plot_rows, N_plot_col));
    elif (plot_output == 2):
        plotter = pyvista.Plotter(shape=(N_plot_rows, N_plot_col), off_screen=True);
    pyvista.global_theme.allow_empty_mesh = True;
    
    # 3D Clipping
    bnds_1 = [x_min-tol_b2, x_max+tol_b2, y_min-tol_b2, y_max+tol_b2, clp_end+tol_b, z_max+tol_b2];
    bnds_2 = [x_min-tol_b2, x_max+tol_b2, y_min-tol_b2, y_max+tol_b2, z_min-tol_b2, clp_strt-tol_b];
    if (N_dim == 2) | (not use_clipping):
        bnds_1[4] = z_max+tol_b2;
        bnds_2[5] = z_min-tol_b2;
    
    # Create structures for storing data for smooth plots
    if not plot_as_points:
        unstruct_grid_V_k = pyvista.UnstructuredGrid(topology_V, cell_types_V, geometry_V);
        unstruct_grid_V_k.cell_data["k"] = +(2*np.floor(alpha.x.array/alpha_max.value)-1);
        unstruct_grid_V_k.set_active_scalars("k");
        surface_k = unstruct_grid_V_k.separate_cells().extract_surface(nonlinear_subdivision=0);
        
        unstruct_grid_V_alpha = pyvista.UnstructuredGrid(topology_V, cell_types_V, geometry_V);
        unstruct_grid_V_alpha.cell_data["alpha"] = alpha.x.array[:];
        unstruct_grid_V_alpha.set_active_scalars("alpha");
        surface_alpha = unstruct_grid_V_alpha.separate_cells().extract_surface(nonlinear_subdivision=0);
        
        unstruct_grid_Q_p = pyvista.UnstructuredGrid(topology_Q, cell_types_Q, geometry_Q);
        unstruct_grid_Q_p.point_data["p"] = p_soln.x.array;
        unstruct_grid_Q_p.set_active_scalars("p");
        surface_p = unstruct_grid_Q_p.separate_cells().extract_surface(nonlinear_subdivision=0);
        
        unstruct_grid_V_dj = pyvista.UnstructuredGrid(topology_V, cell_types_V, geometry_V);
        unstruct_grid_V_dj.cell_data["dj"] = dj.x.array;
        unstruct_grid_V_dj.set_active_scalars("dj");
        surface_dj = unstruct_grid_V_dj.separate_cells().extract_surface(nonlinear_subdivision=0);
    
    if N_dim == 2:
        cmap_cust_opacity = [0.01, 0.90];
        plot_opacity = 0.8;
    elif N_dim == 3:
        cmap_cust_opacity = [0.05, 0.40];
        plot_opacity = 0.6;
    # Custom color map:               white -> black               [white opacity, black opacity]
    cmap_cust = pyvista.LookupTable(cmap='binary'); cmap_cust.apply_opacity(cmap_cust_opacity);
    cmap_cust.scalar_range = (np.min(+(2*np.floor(alpha.x.array/alpha_max.value)-1)), np.max(+(2*np.floor(alpha.x.array/alpha_max.value)-1)));
    
    cmap_cust_alpha = pyvista.LookupTable(cmap='binary'); cmap_cust_alpha.apply_opacity(cmap_cust_opacity);
    cmap_cust_alpha.scalar_range = (alpha_min.value, alpha_max.value);
    
    # Velocity plot
    plotter.subplot(0, 0);
    # Mesh
    plotter.add_mesh(edges.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style="wireframe", color="black", line_width=1, scalar_bar_args={'title': 'Velocity Mesh'});
    # Velocity field
    plotter.add_mesh(vel_glyphs.clip_box(bnds_1).clip_box(bnds_2), scalar_bar_args={'title': 'Velocity Solution'});
    # alpha
    if plot_as_points:
        if (plot_relax_type == 1):
            plotter.add_mesh(centers_p_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), n_colors=2, opacity='linear', cmap=['white','black'], point_size=pnt_size_k, scalar_bar_args={'title': 'k'}); # Box at midpoints
        else:
            plotter.add_mesh(centers_alpha_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), n_colors=2, opacity='linear', cmap=['white','black'], point_size=pnt_size_k, scalar_bar_args={'title': 'alpha'}); # Box at midpoints
    else:
        #plotter.add_mesh(unstruct_grid_V_dj, show_edges=False, show_scalar_bar=True, scalars=+(2*np.floor(alpha.x.array/alpha_max.value)-1), opacity='linear', n_colors=2, cmap=['white','black'], scalar_bar_args={'title': 'k'});
        #plotter.add_mesh(surface_k.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, opacity='linear', n_colors=2, cmap=['white','black'], scalar_bar_args={'title': 'k'});
        if (plot_relax_type == 1):
            plotter.add_mesh(surface_k.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, n_colors=2, cmap=cmap_cust, scalar_bar_args={'title': 'k'});
        else:
            plotter.add_mesh(surface_alpha.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, n_colors=2, cmap=cmap_cust_alpha, scalar_bar_args={'title': 'alpha'});
    # View 2D version of plot
    plotter.view_xy();

    # Pressure plot
    plotter.subplot(0, 1);
    # Mesh
    plotter.add_mesh(edges.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style="wireframe", color="black", line_width=1, scalar_bar_args={'title': 'Pressure Mesh'});
    # Pressure nodes
    if plot_as_points:
        plotter.add_mesh(nodes_pres_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style='points', opacity=1.0, point_size=pnt_size_p, scalar_bar_args={'title': 'Pressure'});
    else:
        plotter.add_mesh(surface_p.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), opacity=plot_opacity, scalar_bar_args={'title': 'Pressure'});
    # View 2D version of plot
    plotter.view_xy();

    # Topological sensitivity plot
    plotter.subplot(1, 0);
    # Mesh
    plotter.add_mesh(edges.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style="wireframe", color="black", line_width=1, scalar_bar_args={'title': 'Mesh'});
    # dj
    if plot_as_points:
        plotter.add_mesh(centers_dj_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), opacity=1.0, point_size=pnt_size_dj, scalar_bar_args={'title': 'Topological Sensitivity'});
    else:
        #plotter.add_mesh(unstruct_grid_V_dj, show_edges=False, show_scalar_bar=True, scalars=(dj.x.array), scalar_bar_args={'title': 'Topological Sensitivity'});
        plotter.add_mesh(surface_dj.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, opacity=plot_opacity, scalar_bar_args={'title': 'Topological Sensitivity'});
    # View 2D version of plot
    plotter.view_xy();
    
    # Geometry
    plotter.subplot(1, 1);
    # Mesh
    plotter.add_mesh(edges.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style="wireframe", color="black", line_width=1, scalar_bar_args={'title': 'Velocity Mesh'});
    # alpha
    if plot_as_points:
        if (plot_relax_type == 1):
            plotter.add_mesh(centers_p_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), n_colors=2, opacity='linear', cmap=['white','black'], point_size=pnt_size_k, scalar_bar_args={'title': 'k'}); # Box at midpoints
        else:
            plotter.add_mesh(centers_alpha_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), n_colors=2, opacity='linear', cmap=['white','black'], point_size=pnt_size_k, scalar_bar_args={'title': 'alpha'}); # Box at midpoints
    else:
        #plotter.add_mesh(unstruct_grid_V_dj, show_edges=False, show_scalar_bar=True, scalars=+(2*np.floor(alpha.x.array/alpha_max.value)-1), opacity='linear', n_colors=2, cmap=['white','black'], scalar_bar_args={'title': 'k'});
        #plotter.add_mesh(surface_k.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, opacity='linear', n_colors=2, cmap=['white','black'], scalar_bar_args={'title': 'k'});
        if (plot_relax_type == 1):
            plotter.add_mesh(surface_k.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, n_colors=2, cmap=cmap_cust, scalar_bar_args={'title': 'k'});
        else:
            plotter.add_mesh(surface_alpha.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, n_colors=2, cmap=cmap_cust_alpha, scalar_bar_args={'title': 'alpha'});
    # View 2D version of plot
    plotter.view_xy();
    
    # Get information on the V mesh
    topology_Va, cell_types_Va, geometry_Va = vtk_mesh(V);
    unstruct_grid_Va = pyvista.UnstructuredGrid(topology_Va, cell_types_Va, geometry_Va);
    nodes_Va = pyvista.PointSet(geometry_Va);
    # Extract the velocity values from a vector of ua_soln to a matrix
    u_soln_mtx = np.zeros((int(len(ua_soln.x.array)/len(ua_soln)), 3), dtype=np.float64);
    u_soln_mtx[:,:len(ua_soln)] = ua_soln.x.array.real.reshape((int(len(ua_soln.x.array)/len(ua_soln)), len(ua_soln)));
    unstruct_grid_Va["ua"] = u_soln_mtx;
    vela_glyphs = unstruct_grid_Va.glyph(orient="ua", factor=glyph_factor);
    
    # Get information on the Q mesh
    topology_Qa, cell_types_Qa, geometry_Qa = vtk_mesh(Q);
    unstruct_grid_Qa = pyvista.UnstructuredGrid(topology_Qa, cell_types_Qa, geometry_Qa);
    # p solution
    nodes_pres_Qa = unstruct_grid_Qa.cast_to_poly_points();
    nodes_pres_Qa["scalar_values"] = pa_soln.x.array;
    unstruct_grid_Q_pa = pyvista.UnstructuredGrid(topology_Qa, cell_types_Qa, geometry_Qa);
    unstruct_grid_Q_pa.point_data["pa"] = pa_soln.x.array;
    unstruct_grid_Q_pa.set_active_scalars("pa");
    surface_pa = unstruct_grid_Q_pa.separate_cells().extract_surface(nonlinear_subdivision=0);
    
    if use_adjoint:
        # Adjoint Velocity plot
        plotter.subplot(2, 0);
        # Mesh
        plotter.add_mesh(edges.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style="wireframe", color="black", line_width=1, scalar_bar_args={'title': 'Adjoint Velocity Mesh'});
        # Velocity field
        plotter.add_mesh(vela_glyphs.clip_box(bnds_1).clip_box(bnds_2), scalar_bar_args={'title': 'Adjoint Velocity Solution'});
        # alpha
        if plot_as_points:
            if (plot_relax_type == 1):
                plotter.add_mesh(centers_p_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), n_colors=2, opacity='linear', cmap=['white','black'], point_size=pnt_size_k, scalar_bar_args={'title': 'k'}); # Box at midpoints
            else:
                plotter.add_mesh(centers_alpha_Q.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), n_colors=2, opacity='linear', cmap=['white','black'], point_size=pnt_size_k, scalar_bar_args={'title': 'alpha'}); # Box at midpoints
        else:
            #plotter.add_mesh(unstruct_grid_V_dj, show_edges=False, show_scalar_bar=True, scalars=+(2*np.floor(alpha.x.array/alpha_max.value)-1), opacity='linear', n_colors=2, cmap=['white','black'], scalar_bar_args={'title': 'k'});
            #plotter.add_mesh(surface_k.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, opacity='linear', n_colors=2, cmap=['white','black'], scalar_bar_args={'title': 'k'});
            if (plot_relax_type == 1):
                plotter.add_mesh(surface_k.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, n_colors=2, cmap=cmap_cust, scalar_bar_args={'title': 'k'});
            else:
                plotter.add_mesh(surface_alpha.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), show_edges=False, show_scalar_bar=True, n_colors=2, cmap=cmap_cust_alpha, scalar_bar_args={'title': 'alpha'});
            
        # View 2D version of plot
        plotter.view_xy();

        # Adjoint Pressure plot
        plotter.subplot(2, 1);
        # Mesh
        plotter.add_mesh(edges.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style="wireframe", color="black", line_width=1, scalar_bar_args={'title': 'Adjoint Pressure Mesh'});
        # Pressure nodes
        if plot_as_points:
            plotter.add_mesh(nodes_pres_Qa.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), style='points', opacity=1.0, point_size=pnt_size_p, scalar_bar_args={'title': 'Adjoint Pressure'});
        else:
            plotter.add_mesh(surface_pa.clip_box(bnds_1, crinkle=use_crinkle).clip_box(bnds_2, crinkle=use_crinkle), opacity=plot_opacity, scalar_bar_args={'title': 'Adjoint Pressure'});
        # View 2D version of plot
        plotter.view_xy();
    
    # Show the plots
    if (plot_output == 1):
        plotter.show(window_size=(1920,1080));
    elif (plot_output == 2):
        output_filename = "./output/Plot_iter=" + str(cntr_tot).rjust(3, '0') + "_i=" + str(i).rjust(3, '0') + "_l=" + str(k).rjust(3, '0') + "_.png";
        plotted_image = plotter.screenshot(filename=output_filename, transparent_background=False, return_img=True, window_size=(3840,2160), scale=plot_out_scale);
    
    # Close the plotter
    plotter.close()

    return


####################################################################################################
## Prepare saving locations
####################################################################################################
# Create an output folder
if (((plot_output_option == 2) | (plot_output_option == 3)) | (save_output) | (save_data)):
    if not os.path.isdir("./output"):
        os.makedirs("./output");
    else:
        shutil.rmtree("./output");
        os.makedirs("./output");
if (save_data):
    XDMFFile(MPI.COMM_WORLD, "./output/mesh_struct.xdmf", "w").write_mesh(mesh_struct);
    u_soln.name = "Primal Velocity";
    p_soln.name = "Primal Pressure";
    alpha.name = "alpha";
    dj.name = "dj";
    results_folder = Path("./output/results");
    results_folder.mkdir(exist_ok=True, parents=True);
    vtx_u_soln = VTXWriter(MPI.COMM_WORLD, str(results_folder) + "/primal_velocity.bp", [u_soln], engine="BP4");
    vtx_p_soln = VTXWriter(MPI.COMM_WORLD, str(results_folder) + "/primal_pressure.bp", [p_soln], engine="BP4");
    vtx_alpha = VTXWriter(MPI.COMM_WORLD, str(results_folder) + "/alpha.bp", [alpha], engine="BP4");
    vtx_dj = VTXWriter(MPI.COMM_WORLD, str(results_folder) + "/dj.bp", [dj], engine="BP4");
    
# Redirect the stdout to a file, if desired
if (save_output):
    sys.stdout = open('./output/output.txt', 'w');
    print(f"FluTOTS overall starting");


####################################################################################################
## FluTOTS
####################################################################################################
# Create a convolution operator
if TS_perturb_type == 1:
    print(f"Convolution operator creation"); time_solve_conv_op_ini = time.time();
    convolve_operator = convolve_operator_fnc(r_conv);
    time_solve_conv_op_end = time.time(); print(f"Convolution operator creation completed in {time_solve_conv_op_end - time_solve_conv_op_ini} s");
# Initialize the domain
print(f"Initialize domain"); time_ini_domain_ini = time.time();
bc_set, dof_IO, dof_passive, elem_passive, elem_active, bc_seta = InitialDomain(solution_type);
time_ini_domain_end = time.time(); print(f"Initialize domain completed in {time_ini_domain_end - time_ini_domain_ini} s");
# Initialize storage
N_save_prealloc = 100; # Preallocation size
J_vf_val_save = np.zeros(N_save_prealloc); J_vf_val_save_all = []; # J volume fraction continuation data
vf_val_save = np.zeros(N_save_prealloc); vf_val_save_all = []; # Volume fraction continuation data
# Get initial volume fraction
vol_elem = Function(W); vol_elem.x.array[:] = assemble_vector(form(ufl.TestFunction(W)*ufl.dx(metadata={"quadrature_degree": Quad_Deg_Vol}),
                                                                   jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]}), kind=PETSc.Vec.Type.MPI);
vf_val_save[0] = 1.0 - np.sum(np.multiply(np.floor(alpha.x.array/alpha_max.value),vol_elem.x.array))/np.sum(vol_elem.x.array);
# Compute the total volume
vol_tot = np.sum(vol_elem.x.array);
# Compute volumes associated with passivated killed elements
vol_passive_kill = np.sum( np.multiply( np.floor(alpha.x.array[elem_passive]/alpha_max.value)  , vol_elem.x.array[elem_passive] ) );
vf_passive_kill = vol_passive_kill/vol_tot;
# FluTOTS looping timing
print(f"FluTOTS looping"); time_FluTOTS_looping_ini = time.time();
# Initialize counters
cntr_tot = 0; # Initialize total iteration counter
i = 0; # Initialize volume fraction counter
# Volume fraction, vf , continuation
loop_bool_vf_cont = 1; print(f"-VF continuation start");
while (loop_bool_vf_cont):
    print(f"--VF Continuation loop iteration: {i}");
    # Initialize FPI counter
    k = 0
    # Initialize objective functional at a fixed volume fraction
    J_val_save = np.zeros(N_save_prealloc); J_val_save[0] = 1; J_val_save_idx = 0; J_val = 0.0;
    # FPI oscillation catch boolean
    FPI_oscillation_catch = 0;
    # FPI
    loop_bool_FPI = 1; print(f"---FPI loop"); time_FPI_loop_ini = time.time();
    while (loop_bool_FPI):
        print(f"----FPI Loop Iteration: {k}"); time_per_FPI_loop_ini = time.time();
        if ((k > 0) | (i > 0)):
            # Modify the topology
            print("-----Modify the topology"); time_mod_topo_ini = time.time();
            alpha_prev.x.array[:] = alpha.x.array[:]; alpha = update_topo(vf_val_save[i], dj, alpha);
            time_mod_topo_end = time.time(); print(f"-----Modify the topology completed in {time_mod_topo_end - time_mod_topo_ini} s");
        # Solve the primal system
        print(f"-----Solving primal"); time_solve_ini = time.time();
        u_soln, p_soln = solver_fnc();
        time_solve_end = time.time(); print(f"-----Solving primal completed in {time_solve_end - time_solve_ini} s");
        # Solve the adjoint system if requested
        if use_adjoint:
            print(f"-----Solving adjoint"); time_solvea_ini = time.time();
            ua_soln, pa_soln = solvera_fnc();
            time_solvea_end = time.time(); print(f"-----Solving adjoint completed in {time_solvea_end - time_solvea_ini} s");
        # Compute the TS
        print(f"-----TS computation"); time_compute_TS_ini = time.time();
        dj = compute_TS();
        time_compute_TS_end = time.time(); print(f"-----TS computation completed in {time_compute_TS_end - time_compute_TS_ini} s");
        # Plotting
        if ((plot_output_option == 1) | (plot_output_option == 2)):
            print(f"-----Plotting"); time_plotting_ini = time.time();
            plot_fnc(plot_output_option);
            time_plotting_end = time.time(); print(f"-----Plotting completed in {time_plotting_end - time_plotting_ini} s");
        # Save data if requested
        if (save_data):
            print(f"-----Saving data"); time_saving_data_ini = time.time();
            vtx_u_soln.write(cntr_tot); vtx_p_soln.write(cntr_tot); vtx_alpha.write(cntr_tot); vtx_dj.write(cntr_tot);
            time_saving_data_end = time.time(); print(f"-----Saving data completed in {time_saving_data_end - time_saving_data_ini} s");
        # Reallocate storage if needed
        if (len(J_val_save) <= k+1):
            J_val_save = np.concatenate((J_val_save, np.zeros(N_save_prealloc)));
            print("-----Reallocating: J_val_save");
        # Compute the objective functional value
        print("-----Compute J"); time_comp_J_ini = time.time();
        J_form = form((ufl.inner(alpha*u_soln, u_soln) + nu*ufl.inner(ufl.grad(u_soln), ufl.grad(u_soln)))*ufl.dx(metadata={"quadrature_degree": Quad_Deg_J}),
                      jit_options={"cffi_extra_compile_args": ["-O3","-march=native"]})
        J_val_save[k+1] = (mesh_struct.comm.allreduce(assemble_scalar(J_form), op=MPI.SUM));
        time_comp_J_end = time.time(); print(f"-----Compute J completed in {time_comp_J_end - time_comp_J_ini} s");
        print(f"-----[Results: i = {i}; k = {k}; iter_tot = {cntr_tot}; vf = {vf_val_save[i]}; J = {J_val_save[k+1]}]");
        # J oscillation catch
        if (k >= (2*N_OC+1)):
            J_OC_C = np.all(np.abs((J_val_save[(k-1):(k-2*N_OC+0):(-2)] - J_val_save[k+1])/J_val_save[k+1]) < tol_OC);
            J_OC_P = np.all(np.abs((J_val_save[(k-2):(k-2*N_OC-1):(-2)] - J_val_save[k+0])/J_val_save[k+0]) < tol_OC);
            if (J_OC_C) & (J_OC_P) & (J_val_save[k+1] <= J_val_save[k+0]):
                print(f"-----(!) Oscillation catch engaged: FPI stopped at lower J after {N_OC} repetitions");
                FPI_oscillation_catch = 1;
        # Increment the FPI counter
        k = k + 1; cntr_tot = cntr_tot + 1;
        time_per_FPI_loop_end = time.time(); print(f"----FPI Loop Iteration: {k-1} completed in {time_per_FPI_loop_end - time_per_FPI_loop_ini} s");
        # FPI termination criteria
        if (( ((np.abs((J_val_save[k]-J_val_save[k-1])/(J_val_save[k-1])) <= eps_J) & (k > 1)) | FPI_oscillation_catch ) | (not use_FPI)):
            time_FPI_loop_end = time.time();
            loop_bool_FPI = 0; print(f"---FPI loop stopped after {k} iterations in {time_FPI_loop_end - time_FPI_loop_ini} s");
    # Reallocate storage if needed
    if len(J_vf_val_save) <= i+1:
        J_vf_val_save = np.concatenate((J_vf_val_save, np.zeros(N_save_prealloc)));
        vf_val_save = np.concatenate((vf_val_save, np.zeros(N_save_prealloc)));
        print("--Reallocating: J_val_save, vf_val_save");
    # Save all of the intermediate values
    J_vf_val_save_all = np.concatenate((J_vf_val_save_all, J_val_save[1:k+1]));
    vf_val_save_all = np.concatenate((vf_val_save_all, J_val_save[1:k+1]*0+vf_val_save[i]));
    # Update the objective functional value
    J_vf_val_save[i] = J_val_save[k];
    # Decrement the volume fraction
    vf_val_save[i+1]  = np.max([vf_val_save[i] - vf_step, vf_fin]);
    # Increment the volume fraction loop counter
    i = i + 1;
    # Volume fraction loop termination criteria
    if (np.isclose(vf_val_save[i], vf_val_save[i-1], atol=vf_fin_tol)):
        loop_bool_vf_cont = 0; print(f"--VF Continuation stopped after {i} iterations");
print(f"-VF continuation end");
# FluTOTS looping time
time_FluTOTS_looping_end = time.time(); print(f"FluTOTS looping completed in {time_FluTOTS_looping_end - time_FluTOTS_looping_ini} s");
# Truncate over-allocation
J_vf_val_save = J_vf_val_save[0:i]; vf_val_save = vf_val_save[0:i];
# Print volume fraction continuation data
print(f"J_vf_val_save = {J_vf_val_save}");
print(f"vf_val_save = {vf_val_save}");
# Print all volume fraction continuation and fixed-point iteration data
print(f"J_vf_val_save_all = {J_vf_val_save_all}");
print(f"vf_val_save_all = {vf_val_save_all}");
# Print final results
print(f"  [[Results: iterations = {cntr_tot}; vf = {vf_val_save[-1]}; J = {J_vf_val_save[-1]}]]");
# FluTOTS total time
time_FluTOTS_overall_end = time.time(); print(f"FluTOTS overall completed in {time_FluTOTS_overall_end - time_FluTOTS_overall_ini} s");


####################################################################################################
## Save the results
####################################################################################################
if (plot_output_option == 3):
    print(f"----Plotting"); time_plotting_ini = time.time();
    plot_fnc(2);
    time_plotting_end = time.time(); print(f"----Plotting completed in {time_plotting_end - time_plotting_ini} s");

if (save_output):
    sys.stdout.close()

if (save_data):
    file_hndl = open('./output/results.txt', 'w');
    file_hndl.write(f"J_vf_val_save = {J_vf_val_save}\n");
    file_hndl.write(f"vf_val_save = {vf_val_save}\n");
    file_hndl.write(f"J_vf_val_save_all = {J_vf_val_save_all}\n");
    file_hndl.write(f"vf_val_save_all = {vf_val_save_all}\n");
    file_hndl.write(f"cntr_tot_set = {np.linspace(0,cntr_tot-1, cntr_tot)}\n");
    file_hndl.write(f"  [[Results: iterations = {cntr_tot}; vf = {vf_val_save[-1]}; J = {J_vf_val_save[-1]}]]\n");
    file_hndl.write(f"Looping completed in {time_FluTOTS_looping_end - time_FluTOTS_looping_ini} s\n");
    file_hndl.write(f"Overall completed in {time_FluTOTS_overall_end - time_FluTOTS_overall_ini} s\n");
    file_hndl.close();