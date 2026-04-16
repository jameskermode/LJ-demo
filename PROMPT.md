Plan then implement a Lennard-Jones pair potential in Python. It should compute
energy and forces for an array of pairwise distances. Write a test that checks
the force is the negative gradient of the energy using finite differences, to
a tolerance of 1e-6. Once validated, interface to ASE Atoms and the matscipy
neigbour list, which allows for efficient vectorised operations rather than a
quadratic-scaling double loop. Use uv to setup a new venv and manage deps via
pyproject.toml. Use red/green TDD with pytest. Ask any clarifications first.
