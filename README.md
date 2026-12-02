# Perturbation theory and Monte Carlo simulation ($^{238}\text{U}$ in fast spectrum)

Comparison between first-order perturbation theory (FOPT) and Monte Carlo simulations (OpenMC) in an infinite homogeneous $^{235}\text{U}/^{238}\text{U}$ medium.

The entire methodology, mathematical formulation, and analysis of results are detailed in the report **`projet_perturbations.pdf`**.

## Repository files

- `model.py`: definition of the 0D reflective geometry, materials, and OpenMC tallies.
- `physics.py`: two-group condensation, adjoint flux computation, and FOPT sensitivity slope.
- `main.py`: search for the critical ratio by bisection, reference calculation, and plotting of figures.
- `run_simulation.py`: execution of simulations across all perturbations $\delta$.
- `projet_perturbations.pdf`: full study report.
- `*.png`: generated result plots.
