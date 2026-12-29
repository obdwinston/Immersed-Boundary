<a href="https://youtu.be/c8wVPbRtkVw"><img src="docs/eel.gif" alt="Eel swimming"></a>

## Setup

```bash
brew install ffmpeg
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
| [`solver/refined.py`](solver/refined.py)       | Fluid on nested boxes of smaller cells around the eel          |
| [`solver/placement.py`](solver/placement.py)   | Size and position of the boxes                                 |
| [`solver/box.py`](solver/box.py)               | One box of cells                                               |
| [`solver/transfer.py`](solver/transfer.py)     | Exchange between two boxes                                     |
| [`solver/staggered.py`](solver/staggered.py)   | Grid operations on one box                                     |
| [`solver/poisson.py`](solver/poisson.py)       | Pressure solve on one box                                      |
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

![Wake](docs/wake.gif)

| Setting                   | Current                              | Kern et al. (2006)                                |
| ------------------------- | ------------------------------------ | ------------------------------------------------- |
| Eel length                | 1                                    | 1                                                 |
| Tail-beat frequency       | 1                                    | 1                                                 |
| Fluid and body density    | 1                                    | 1                                                 |
| Dynamic viscosity         | 0.00014                              | 0.00014                                           |
| Nominal Reynolds number   | 7,143                                | 7,143                                             |
| Time step                 | 0.0005                               | 0.0005                                            |
| Ramp                      | 1 beat                               | 1 beat                                            |
| Duration                  | 8 beats                              | 12 beats                                          |
| Speed in the coefficients | 0.40                                 | 0.40                                              |
| Method                    | Immersed boundary, finite difference | Body fitted, finite volume (STAR-CD)              |
| Grid                      | Fixed and uniform                    | Moves and deforms with the body                   |
| Number of cells           | 1,024,000,000 (1600 × 800 × 800)     | 301,000 (157 × 47 × 41)                           |
| Cells along the body      | 200                                  | 60                                                |
| Cell size at the surface  | 0.005                                | 0.0018 at the head, 0.0029 at the tail            |
| Domain                    | Box, 8 × 4 × 4                       | Cylinder with a rounded front, length 8, radius 2 |
| Outer boundary            | Periodic                             | Constant pressure                                 |

![Motion and forces](docs/verification.png)

| Quantity                               | Current | Kern et al. (2006)       | Difference |
| -------------------------------------- | ------- | ------------------------ | ---------- |
| Forward speed, average                 | 0.351   | 0.397                    | −12%       |
| Sideways speed, half range             | 0.028   | 0.034                    | −19%       |
| Tail swing, half range                 | 0.148   | 0.150 (at final speed)   | −1%        |
| Forward force coefficient, half range  | 0.040   | 0.038                    | +7%        |
| Sideways force coefficient, half range | 0.045   | 0.057                    | −21%       |
| Turning moment coefficient, half range | 0.031   | 0.034                    | −8%        |
| Power, average                         | 0.00182 | 0.00157 (at final speed) | +16%       |

## References

\[1\] C. S. Peskin, "The immersed boundary method," _Acta Numerica_, vol. 11, pp. 479–517, 2002.

\[2\] A. A. Shirgaonkar, M. A. MacIver, and N. A. Patankar, "A new mathematical formulation and fast algorithm for fully resolved simulation of self-propulsion," _Journal of Computational Physics_, vol. 228, no. 7, pp. 2366–2390, 2009.

\[3\] S. Kern and P. Koumoutsakos, "Simulations of optimized anguilliform swimming," _Journal of Experimental Biology_, vol. 209, no. 24, pp. 4841–4857, 2006.

\[4\] Y. Bao, J. Kaye, and C. S. Peskin, "A Gaussian-like immersed-boundary kernel with three continuous derivatives and improved translational invariance," _Journal of Computational Physics_, vol. 316, pp. 139–144, 2016.
