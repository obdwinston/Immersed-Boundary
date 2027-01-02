<a href="https://youtu.be/c8wVPbRtkVw"><img src="docs/eel.gif" alt="Eel swimming"></a>

## Setup

```bash
brew install ffmpeg python
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python tools/settings.py
caffeinate -i .venv/bin/python main.py
.venv/bin/python tools/animate.py --dpi 320 --zen
```

## Code

| File                                           | Purpose                                                        |
| ---------------------------------------------- | -------------------------------------------------------------- |
| [`main.py`](main.py)                           | Command line                                                   |
| [`solver/simulation.py`](solver/simulation.py) | Main loop                                                      |
| [`solver/timestep.py`](solver/timestep.py)     | One time step, in the order of the algorithm below             |
| [`solver/fluid.py`](solver/fluid.py)           | Advection, viscosity and pressure of the fluid                 |
| [`solver/refined.py`](solver/refined.py)       | Fluid on the base grid and the refined boxes around the eel    |
| [`solver/placement.py`](solver/placement.py)   | Size and position of the boxes                                 |
| [`solver/group.py`](solver/group.py)           | Grouping of marked cells into boxes                            |
| [`solver/level.py`](solver/level.py)           | All boxes of one level, and the exchange between them          |
| [`solver/box.py`](solver/box.py)               | One grid, either the base grid or a box                        |
| [`solver/transfer.py`](solver/transfer.py)     | Copying, mirroring, interpolation and averaging between grids  |
| [`solver/staggered.py`](solver/staggered.py)   | Operations on one grid                                         |
| [`solver/poisson.py`](solver/poisson.py)       | Pressure solve on one grid                                     |
| [`solver/operators.py`](solver/operators.py)   | Grid operations, each merged into one pass on a GPU            |
| [`solver/fft.py`](solver/fft.py)               | Fourier transforms                                             |
| [`solver/eel.py`](solver/eel.py)               | Shape, deformation and steering of the eel                     |
| [`solver/profiles.py`](solver/profiles.py)     | Thickness and curvature along the body, shared with the tools  |
| [`solver/stencil.py`](solver/stencil.py)       | Interpolation and force spreading between the eel and the grid |
| [`solver/config.py`](solver/config.py)         | Settings                                                       |
| [`solver/output.py`](solver/output.py)         | Saved results, summary and progress table                      |
| [`solver/checkpoint.py`](solver/checkpoint.py) | Checkpoints                                                    |
| [`tools/settings.py`](tools/settings.py)       | Settings editor                                                |
| [`tools/settings.html`](tools/settings.html)   | Page of the settings editor                                    |
| [`tools/animate.py`](tools/animate.py)         | Animation, which draws the frames and writes the video         |
| [`tools/results.py`](tools/results.py)         | Saved results, read for the animation                          |
| [`tools/frame.py`](tools/frame.py)             | Drawing of one frame                                           |
| [`tools/surfaces.py`](tools/surfaces.py)       | 3D surfaces of the vortices and the eel                        |

## Algorithm

For additional details, see [Mesh Refinement](docs/refinement.png), [Deformation](docs/deformation.png), [Kinematics](docs/kinematics.png) and [Notation](docs/notation.png).

![Algorithm](docs/algorithm.png)

## Verification

This comparison uses the body shape and movement of Kern and Koumoutsakos (2006), and one box on each level.

![Wake](docs/wake.gif)

![Grid](docs/grid.png)

| Setting                   | Current                                      | Kern and Koumoutsakos (2006)                      |
| ------------------------- | -------------------------------------------- | ------------------------------------------------- |
| Eel length                | 1                                            | 1                                                 |
| Tail-beat frequency       | 1                                            | 1                                                 |
| Fluid and body density    | 1                                            | 1                                                 |
| Dynamic viscosity         | 0.00014                                      | 0.00014                                           |
| Nominal Reynolds number   | 7,143                                        | 7,143                                             |
| Time step                 | 0.0005                                       | 0.0005                                            |
| Ramp                      | 1 beat                                       | 1 beat                                            |
| Duration                  | 12 beats                                     | 12 beats                                          |
| Speed in the coefficients | 0.40                                         | 0.40                                              |
| Method                    | Immersed boundary, finite difference         | Body fitted, finite volume (STAR-CD)              |
| Grid                      | Refined around the body and moves with it    | Moves and deforms with the body                   |
| Number of cells           | 24,500,000 (12,300,000 solved with symmetry) | 301,000 (157 × 47 × 41)                           |
| Cells along the body      | 560                                          | 60                                                |
| Cell size at the surface  | 0.0018                                       | 0.0018 at the head, 0.0029 at the tail            |
| Domain                    | Cuboid, 8 × 4 × 4                            | Cylinder with a rounded front, length 8, radius 2 |
| Outer boundary            | Periodic                                     | Constant pressure                                 |

![Motion and forces](docs/verification.png)

| Quantity                               | Current | Kern and Koumoutsakos (2006) | Difference |
| -------------------------------------- | ------- | ---------------------------- | ---------- |
| Forward speed, average                 | 0.379   | 0.403                        | −6%        |
| Sideways speed, half range             | 0.031   | 0.034                        | −9%        |
| Tail swing, half range                 | 0.149   | 0.150 (at final speed)       | −1%        |
| Forward force coefficient, half range  | 0.037   | 0.038                        | −2%        |
| Sideways force coefficient, half range | 0.052   | 0.056                        | −9%        |
| Turning moment coefficient, half range | 0.032   | 0.034                        | −4%        |
| Power, average                         | 0.00167 | 0.00157 (at final speed)     | +7%        |

## References

[1] Peskin (2002). _The Immersed Boundary Method_.  
[2] Shirgaonkar et al. (2009). _A New Mathematical Formulation and Fast Algorithm for Fully Resolved Simulation of Self-Propulsion_.  
[3] Kern and Koumoutsakos (2006). _Simulations of Optimized Anguilliform Swimming_.  
[4] Bao et al. (2016). _A Gaussian-Like Immersed-Boundary Kernel with Three Continuous Derivatives and Improved Translational Invariance_.  
