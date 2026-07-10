# Fluid Topology Optimization with Topological Sensitivities (FluTOTS)
This program performs fluid topology optimization using topological sensitivities under the minimization of energy dissipation. The algorithm finds an optimal topology per target volume fraction of a design domain. Accelerated fluid volume fraction and energy dissipation minimization Pareto frontiers can be generated with this method. Generalized Stokes equations govern the physics, and an optional adjoint is included.

## Code Overview
The code uses Python (Rossum 1995) (tested in version 3.12.3) and leverages FEniCSx (version 0.9.0) with DOLFINx (Baratta et al. 2023) for the finite element method (FEM) solutions. Basix (Scroggs et al. 2022b,a) handles FEM definitions, Unified Form Language (UFL) (Alnæs et al. 2014) helps define the variational problem, petsc4py (Dalcin et al. 2011) connects to the Portable, Extensible Toolkit for Scientific Computation (PETSc) (Balay et al. 2019), FEniCSx Form Compiler (FFCx) generates C FEM matrix assembly code, and Python’s C Foreign Function Interface (CFFI) (Baratta et al. 2023) compiles the FEM matrix assembly code. This code does not utilize the Message Passing Interface (MPI) (Forum 1994) parallel processing paradigm associated with FEniCSx.

## References
- Rossum G (1995) Python reference manual. Technical Report, CWI (Centre for Mathematics and Computer Science), NLD  
- Baratta IA, Dean JP, Dokken JS, et al (2023) DOLFINx: The next generation FEniCS problem solving environment. https://doi.org/10.5281/ZENODO.10447666  
- Scroggs MW, Baratta IA, Richardson CN, et al (2022a) Basix: A runtime finite element basis evaluationlibrary. J Open Source Softw 7(73):3982. https://doi.org/10.21105/joss.03982  
- Scroggs MW, Dokken JS, Richardson CN, et al (2022b) Construction of Arbitrary Order Finite Element Degree-of-Freedom Maps on Polygonal and Polyhedral Cell Meshes. ACM Trans Math Softw 48(2):1–23. https://doi.org/10.1145/3524456  
- Alnæs MS, Logg A, Ølgaard KB, et al (2014) Unified form language: A domain-specific language for weak formulations of partial differential equations. ACM Trans Math Softw 40(2):1–37. https://doi.org/10.1145/2566630  
- Dalcin LD, Paz RR, Kler PA, et al (2011) Parallel distributed computing using Python. Adv Water Resour 34(9):1124–1139. https://doi.org/10.1016/j.advwatres.2011.04.013  
- Forum MP (1994) MPI: A Message-Passing Interface Standard. Technical Report, University of Tennessee, USA  
