<a href="https://youtu.be/aIDrdVEt3uU"><img src="docs/eel.gif" alt="Eel swimming"></a>

## Setup

Python 3.11 or newer.

```bash
brew install ffmpeg
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

The settings are in `input.toml`. The solver uses the GPU if there is one. An NVIDIA GPU also needs a C compiler, such as `gcc`.

To edit the settings in the browser, with a live view of the eel:

```bash
.venv/bin/python tools/settings.py
```

To run the solver and make the video:

```bash
caffeinate -i .venv/bin/python main.py
.venv/bin/python tools/animate.py --dpi 320 --zen
```

To continue a stopped run from its last checkpoint, add `--restart`.

The flow is solved in 32-bit on a Mac GPU and in 64-bit elsewhere. To use 32-bit on any device, add `--precision 32`.

## Code

| File                   | Purpose                                                        |
| ---------------------- | -------------------------------------------------------------- |
| `main.py`              | Command line                                                   |
| `solver/simulation.py` | Main loop                                                      |
| `solver/timestep.py`   | One time step, in the order of the algorithm below             |
| `solver/fluid.py`      | Fluid: advection, viscosity and pressure                       |
| `solver/operators.py`  | Grid operations, each merged into one pass on a GPU            |
| `solver/fft.py`        | Fourier transforms                                             |
| `solver/eel.py`        | Eel: shape and deformation                                     |
| `solver/stencil.py`    | Interpolation and force spreading between the eel and the grid |
| `solver/config.py`     | Settings                                                       |
| `solver/output.py`     | Saved results and progress table                               |
| `solver/checkpoint.py` | Checkpoints                                                    |
| `tools/settings.py`    | Settings editor                                                |
| `tools/settings.html`  | Page of the settings editor                                    |
| `tools/animate.py`     | Animation: reads the results and writes the video              |
| `tools/frame.py`       | Drawing of one frame                                           |
| `tools/surfaces.py`    | 3D surfaces of the vortices and the eel                        |
| `test_solver.py`       | Checks on a coarse grid                                        |

## Algorithm

For a review on the kinematics, see [this](docs/kinematics.png).

![Algorithm](docs/algorithm.png)

![Body shape](docs/deformation.png)

### Steering

The eel holds its course when `steer_gain` is greater than 0. At the end of each beat, the direction of travel over that beat is compared with `heading`. A constant curvature $`\kappa_0`$ is then added along the whole body, which turns the eel back towards its course.

```math
\kappa(s, t) = \mathrm{ramp}(t)\,A(s)\,\sin\left(2\pi\left(\frac{ks}{\ell} - ft\right) + \phi_0\right) + \kappa_0, \qquad \kappa_0 = K \beta
```

The change in $`\kappa_0`$ is spread smoothly over the next beat, so that the body never moves suddenly. Steering starts one beat after the ramp ends. A value of 3 is recommended for `steer_gain`.

## Notation

Units are given in terms of length $`\mathrm{L}`$, mass $`\mathrm{M}`$ and time $`\mathrm{T}`$.

| Symbol                                     | Description                                                         | Units                          |
| ------------------------------------------ | ------------------------------------------------------------------- | ------------------------------ |
| $`t`$                                      | Time                                                                | $`\mathrm{T}`$                 |
| $`\Delta t`$                               | Time step                                                           | $`\mathrm{T}`$                 |
| $`\mathbf{x}`$                             | Position on the fluid grid                                          | $`\mathrm{L}`$                 |
| $`l_x`$, $`l_y`$, $`l_z`$                  | Box lengths                                                         | $`\mathrm{L}`$                 |
| $`n_x`$, $`n_y`$, $`n_z`$                  | Numbers of grid cells                                               | —                              |
| $`h`$                                      | Grid spacing, $`l_x/n_x`$                                           | $`\mathrm{L}`$                 |
| $`\mathbf{u}`$                             | Fluid velocity                                                      | $`\mathrm{L\,T^{-1}}`$         |
| $`p`$                                      | Pressure                                                            | $`\mathrm{M\,L^{-1}\,T^{-2}}`$ |
| $`\boldsymbol{\omega}`$                    | Vorticity                                                           | $`\mathrm{T^{-1}}`$            |
| $`Q`$                                      | Q-criterion, positive where rotation exceeds strain                 | $`\mathrm{T^{-2}}`$            |
| $`\rho`$                                   | Fluid density                                                       | $`\mathrm{M\,L^{-3}}`$         |
| $`\mu`$                                    | Dynamic viscosity                                                   | $`\mathrm{M\,L^{-1}\,T^{-1}}`$ |
| $`\kappa`$                                 | Preferred curvature of the midline                                  | $`\mathrm{L^{-1}}`$            |
| $`A(s)`$                                   | Curvature amplitude, growing from head to tail                      | $`\mathrm{L^{-1}}`$            |
| $`\kappa_0`$                               | Curvature added along the whole body to steer the eel               | $`\mathrm{L^{-1}}`$            |
| $`K`$                                      | Steering strength, given as `steer_gain`                            | $`\mathrm{L^{-1}}`$            |
| $`\beta`$                                  | Angle from `heading` to the direction of travel, anticlockwise      | $`\mathrm{rad}`$               |
| $`k`$                                      | Number of waves along the body                                      | —                              |
| $`f`$                                      | Tail-beat frequency                                                 | $`\mathrm{T^{-1}}`$            |
| $`\phi_0`$                                 | Phase of the wave at $`t = 0`$, given in degrees as `phase0`        | $`\mathrm{rad}`$               |
| $`\mathrm{ramp}(t)`$                       | Start-up ramp of the amplitude, from 0 to 1                         | —                              |
| $`T_\mathrm{ramp}`$                        | Duration of the ramp, in beats                                      | —                              |
| $`t_\mathrm{r}`$                           | Fraction of the ramp completed, from 0 to 1                         | —                              |
| $`\ell`$                                   | Eel length                                                          | $`\mathrm{L}`$                 |
| $`s`$                                      | Arc length along the midline from the head                          | $`\mathrm{L}`$                 |
| $`n`$                                      | Distance across the midline                                         | $`\mathrm{L}`$                 |
| $`z`$                                      | Height above the mid-plane                                          | $`\mathrm{L}`$                 |
| $`\psi`$                                   | Midline angle in the body frame                                     | $`\mathrm{rad}`$               |
| $`\mathbf{m}`$                             | Midline position in the body frame, from the head                   | $`\mathrm{L}`$                 |
| $`\mathbf{r}_\mathrm{d}`$                  | Body point position in the body frame, from the centroid            | $`\mathrm{L}`$                 |
| $`B`$                                      | Body region in $`(s, n, z)`$                                        | —                              |
| $`\lvert B \rvert`$                        | Body volume                                                         | $`\mathrm{L^3}`$               |
| $`\mathrm{d}V`$                            | Volume element, $`\mathrm{d}n\,\mathrm{d}z\,\mathrm{d}s`$           | $`\mathrm{L^3}`$               |
| $`F`$                                      | Lab frame                                                           | —                              |
| $`C`$                                      | Centroid                                                            | —                              |
| $`\mathbf{i}`$, $`\mathbf{j}`$, $`\mathbf{k}`$ | Lab frame axes                                                      | —                              |
| $`\hat{\mathbf{i}}`$, $`\hat{\mathbf{j}}`$, $`\hat{\mathbf{k}}`$ | Body frame axes, fixed at the centroid, $`\hat{\mathbf{k}}`$ normal to the swimming plane | —                              |
| $`\theta`$                                 | Angle of the body frame from the lab frame                          | $`\mathrm{rad}`$               |
| $`\mathbf{R}(\theta)`$                     | Rotation matrix from the body frame to the lab frame                | —                              |
| $`\mathbf{r}`$                             | Body point position in the lab frame, from the centroid             | $`\mathrm{L}`$                 |
| $`\mathbf{x}_\mathrm{c}`$                  | Centroid position in the lab frame                                  | $`\mathrm{L}`$                 |
| $`\mathbf{x}_\mathrm{p}`$                  | Body point position in the lab frame                                | $`\mathrm{L}`$                 |
| $`\mathbf{u}_\mathrm{d}`$                  | Velocity of the pure deformation, with zero net momentum            | $`\mathrm{L\,T^{-1}}`$         |
| $`\boldsymbol{\omega}_\mathrm{d}`$         | Net rotation of the prescribed deformation                          | $`\mathrm{rad\,T^{-1}}`$       |
| $`\mathbf{v}_\mathrm{d}`$                  | Net translation of the prescribed deformation, which is zero        | $`\mathrm{L\,T^{-1}}`$         |
| $`\boldsymbol{\omega}_\mathrm{c}`$         | Angular velocity of the body frame                                  | $`\mathrm{rad\,T^{-1}}`$       |
| $`\mathbf{J}`$                             | Second moment of the body volume about the centroid                 | $`\mathrm{L^5}`$               |
| $`\mathbf{I}`$                             | Identity matrix                                                     | —                              |
| $`\delta`$                                 | Smoothed 3D delta function                                          | $`\mathrm{L^{-3}}`$            |
| $`\mathbf{u}_\mathrm{p}`$                  | Fluid velocity interpolated to the body points                      | $`\mathrm{L\,T^{-1}}`$         |
| $`\mathbf{u}_\mathrm{c}`$                  | Centroid velocity                                                   | $`\mathrm{L\,T^{-1}}`$         |
| $`\boldsymbol{\omega}_\mathrm{b}`$         | Angular velocity of the body                                        | $`\mathrm{rad\,T^{-1}}`$       |
| $`\mathbf{u}_\mathrm{b}`$                  | Body velocity at the body points                                    | $`\mathrm{L\,T^{-1}}`$         |
| $`\mathbf{f}_\mathrm{p}`$                  | Force density at the body points                                    | $`\mathrm{M\,L^{-2}\,T^{-2}}`$ |
| $`\mathbf{f}`$                             | Force density on the fluid grid                                     | $`\mathrm{M\,L^{-2}\,T^{-2}}`$ |

## References

\[1\] C. S. Peskin, "The immersed boundary method," _Acta Numerica_, vol. 11, pp. 479–517, 2002.

\[2\] A. A. Shirgaonkar, M. A. MacIver, and N. A. Patankar, "A new mathematical formulation and fast algorithm for fully resolved simulation of self-propulsion," _Journal of Computational Physics_, vol. 228, no. 7, pp. 2366–2390, 2009.

\[3\] S. Kern and P. Koumoutsakos, "Simulations of optimized anguilliform swimming," _Journal of Experimental Biology_, vol. 209, no. 24, pp. 4841–4857, 2006.

\[4\] Y. Bao, J. Kaye, and C. S. Peskin, "A Gaussian-like immersed-boundary kernel with three continuous derivatives and improved translational invariance," _Journal of Computational Physics_, vol. 316, pp. 139–144, 2016.
