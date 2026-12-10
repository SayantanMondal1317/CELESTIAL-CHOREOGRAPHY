# Celestial Choreography

**Computational Orbital Mechanics: CR3BP, Lagrange Points, Effective Potential Topology, 3D $N$-Body Simulation & BR4BP Analysis**

*Winter Project (December 2025) — Astronomy Club, IIT Kanpur (IITK)*

---

## Overview

**Celestial Choreography** bridges analytical classical mechanics and computational astrodynamics to study how multi-body gravitational interactions produce both delicate equilibrium configurations and chaotic orbital trajectories.

Starting from the integrable gravitational two-body problem and non-inertial rotating reference frames, the project investigates the **Circular Restricted Three-Body Problem (CR3BP)**, derives the **Jacobi integral** and **effective potential** $\Omega(x, y, z)$, computes the five **Lagrange points** ($L_1$ - $L_5$), analyzes their linear stability via **Routh's criterion** ($\mu_c \approx 0.03852$), and extends into general **3D $N$-body numerical integration** as well as the **Bicircular Restricted Four-Body Problem (BR4BP)**.

---

## Key Components & Contributions

- **Planar Lagrange Point Solver ([`notebooks/Lagrange_Plotting.ipynb`](notebooks/Lagrange_Plotting.ipynb))**
  - Solves the collinear equilibrium condition $\partial \Omega / \partial x = 0$ along $y = z = 0$ to $10^{-14}$ tolerance using Newton's method with Hill-sphere asymptotic initial guesses.
  - Computes triangular equilibrium points $(L_4, L_5) = (0.5 - \mu, \pm\sqrt{3}/2)$ and transforms coordinates between non-dimensional barycentric units and physical distances (km) via `astropy.constants` and `astropy.units` for **Earth–Moon** and **Sun–Earth** systems.
- **CR3BP Effective Potential Visualizer ([`src/cr3bp_effective_potential.py`](src/cr3bp_effective_potential.py))**
  - Evaluates the softened rotating-frame effective potential $\Omega(x^\ast, y^\ast) = \frac{1}{2}(x^{\ast 2} + y^{\ast 2}) + \frac{1 - \mu}{r_1} + \frac{\mu}{r_2}$ over a $1500 \times 1500$ masked grid.
  - Generates three-panel visualizations (**equipotential contours**, **global power-normalized color height map**, and **3D potential surface**) across three mass-ratio regimes:
    - Small mass ratio ($\mu = 0.001$, $L_4/L_5$ stable)
    - Earth–Moon system ($\mu \approx 0.01215366$, $L_4/L_5$ stable)
    - Large mass ratio ($\mu = 0.100 > \mu_{\text{crit}} \approx 0.03852$, $L_4/L_5$ unstable)
- **3D $N$-Body & CR3BP Simulator ([`src/nbody_cr3bp_simulator.py`](src/nbody_cr3bp_simulator.py))**
  - Vectorized 3D gravitational ODE integrator built on `scipy.integrate.solve_ivp` (`RK45`, `rtol=1e-9`, `atol=1e-12`) supporting `regular`, `massless`, and `infinite` body types.
  - Supports three simulation scenarios:
    1. `cr3bp_lpoint`: Verifies saddle-point instability near $L_1$ vs. Lyapunov stability near $L_4$ ($\mu = 0.02 < \mu_c$).
    2. `cr3bp_random`: Integrates arbitrary or randomized test-particle states in the CR3BP rotating frame.
    3. `manual`: Arbitrary $N$-body setups (demonstrated with a chaotic 4-body system).
- **Individual Subtask Report — BR4BP ([`docs/BR4BP_Sayantan_Mondal.pdf`](docs/BR4BP_Sayantan_Mondal.pdf))**
  - Authored by **Sayantan Mondal** as the individual multi-body literature & theory subtask.
  - Presents a self-contained derivation of the **Planar Bicircular Restricted Four-Body Problem (Earth–Moon–Sun–Spacecraft)**, including:
    - Nondimensionalization in the Earth–Moon rotating frame ($L = 389.17$, $Gm_S \approx 3.289 \times 10^5$, retrograde solar angular velocity $\omega_S \approx -0.9253$).
    - Tidal-corrected solar gravitational potential $\Omega_S(x, y, t) = \frac{Gm_S}{r_3(t)} - \frac{Gm_S}{L^2}(x\cos\theta_S(t) + y\sin\theta_S(t))$.
    - Loss of Jacobi-constant conservation in the non-autonomous $2\pi/|\omega_S|$-periodic model and replacement of stationary Lagrange points by periodic orbits.
    - **Region of Prevalence (RoP)** elliptical boundary $\frac{(x+c)^2}{a^2} + \frac{y^2}{b^2} = 1$ ($a \approx 1.44, b \approx 1.05, c \approx -0.25$) bridging CR3BP and BR4BP regimes for Sun-assisted lunar transfers (based on Tselousova et al., 2023).
- **Project Report & Presentation ([`docs/`](docs/))**
  - [`Celestial_Choreography_Project_Report.pdf`](docs/Celestial_Choreography_Project_Report.pdf): Full 61-page LaTeX technical report covering orbital mechanics foundations, CR3BP derivations, linear stability eigenvalue analysis, $N$-body numerical methods, simulation code & results, space mission applications (SOHO, JWST, DSCOVR, Lunar Gateway NRHO), and natural phenomena (Trojan asteroids, co-orbital moons, Kordylewski clouds).
  - [`Celestial_Choreography_Presentation.pdf`](docs/Celestial_Choreography_Presentation.pdf): 34-slide project presentation deck (image-optimized for GitHub without loss of slide legibility).

---

## Simulation Results

### 1. Lagrange Point Locations (`notebooks/Lagrange_Plotting.ipynb`)

| Earth–Moon System (Non-dimensional) | Sun–Earth System (Non-dimensional, AU) |
| :---: | :---: |
| ![Earth-Moon Lagrange Points](figures/lagrange_points_earth_moon_nd.png) | ![Sun-Earth Lagrange Points](figures/lagrange_points_sun_earth_nd.png) |

### 2. CR3BP Effective Potential & Routh Stability Transition (`src/cr3bp_effective_potential.py`)

**Small Mass Ratio ($\mu = 0.001$ — $L_4/L_5$ Stable):**
![Effective Potential Small Mu](figures/effective_potential_small_mu.png)

**Earth–Moon System ($\mu \approx 0.01215366$ — $L_4/L_5$ Stable):**
![Effective Potential Earth-Moon](figures/effective_potential_earth_moon.png)

**Large Mass Ratio ($\mu = 0.100 > \mu_{\text{crit}}$ — $L_4/L_5$ Unstable):**
![Effective Potential Large Mu](figures/effective_potential_large_mu.png)

### 3. Trajectory Stability & Chaotic $N$-Body Dynamics (`src/nbody_cr3bp_simulator.py`)

| Collinear Saddle Instability ($L_1$, $\mu = 0.02$) | Triangular Lyapunov Stability ($L_4$, $\mu = 0.02$) | Chaotic 4-Body System (`manual` mode) |
| :---: | :---: | :---: |
| ![CR3BP L1 Unstable](figures/cr3bp_l1_unstable.png) | ![CR3BP L4 Stable](figures/cr3bp_l4_stable.png) | ![Chaotic 4-Body](figures/nbody_chaotic_4body.png) |

---

## Repository Structure

```text
celestial-choreography/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   ├── Celestial_Choreography_Project_Report.pdf   # 61-page LaTeX project report
│   ├── Celestial_Choreography_Presentation.pdf     # 34-slide project presentation
│   └── BR4BP_Sayantan_Mondal.pdf                   # Individual BR4BP theory subtask report
├── notebooks/
│   └── Lagrange_Plotting.ipynb                     # Newton solver & planar Lagrange point plots
├── src/
│   ├── cr3bp_effective_potential.py                # Effective potential contours, heatmaps & 3D surfaces
│   └── nbody_cr3bp_simulator.py                    # 3D CR3BP & general N-body RK45 simulator
├── figures/                                        # Pre-rendered simulation plots
│   ├── lagrange_points_earth_moon_nd.png
│   ├── lagrange_points_earth_moon_km.png
│   ├── lagrange_points_sun_earth_nd.png
│   ├── effective_potential_small_mu.png
│   ├── effective_potential_earth_moon.png
│   ├── effective_potential_large_mu.png
│   ├── cr3bp_l1_unstable.png
│   ├── cr3bp_l4_stable.png
│   └── nbody_chaotic_4body.png
└── resources/                                      # Mentor lecture handouts, guides & papers
    ├── README.md
    ├── Orbital_Mechanics-1.pdf
    ├── Mechanics_Handout_1.pdf
    ├── N_Body_1-1.pdf
    ├── numerical_methods.pdf
    ├── Python_Resources.pdf
    ├── submission_guide.pdf
    ├── Frnka_2010.pdf
    └── 2409.14135v1.pdf
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Lagrange Point Notebook

```bash
jupyter notebook notebooks/Lagrange_Plotting.ipynb
```

### 3. Generate CR3BP Effective Potential Plots

```bash
# Interactive display (or pass --save-dir figures --no-show to regenerate PNGs)
python src/cr3bp_effective_potential.py --save-dir figures --no-show
```

### 4. Run 3D CR3BP & $N$-Body Trajectory Simulations

```bash
# Simulate test particle near L1 (unstable)
python src/nbody_cr3bp_simulator.py --scenario cr3bp_lpoint --mu 0.02 --lpoint L1

# Simulate test particle near L4 (stable)
python src/nbody_cr3bp_simulator.py --scenario cr3bp_lpoint --mu 0.02 --lpoint L4 --offset 1e-6

# Simulate the 4-body chaotic manual system
python src/nbody_cr3bp_simulator.py --scenario manual --runtime 26

# Regenerate all three showcase plots in figures/
python src/nbody_cr3bp_simulator.py --save-all figures --no-show
```

---

## Project Team & Acknowledgments

- **Club:** Astronomy Club, IIT Kanpur
- **Mentors:** Harpuneet Singh, Mahi Mittal, Shresth Gupta, Saket Garg
- **Mentees:** Rushil Kumar, Sayantan Mondal, Siddhesh Mande, Hussain Vora, Raghav Jaggi, Shaoni Mukherjee, Chethana Kotla, Mohith Sepur, Sai Krish K, Amogh Bansal, Furzaan S. Ullah, Dhairya Garg, Abhiraj Roy, Rashi Bhadauria, Kartik Gupta

### Key References

1. A. Tselousova, S. Trofimov, M. Shirobokov, and M. Ovchinnikov, *"Geometric Analysis of Sun-Assisted Lunar Transfer Trajectories in the Planar Bicircular Four-Body Model,"* Applied Sciences, 13(8), 2023.
2. R. Frnka, *The Circular Restricted Three-Body Problem*, 2010 ([`resources/Frnka_2010.pdf`](resources/Frnka_2010.pdf)).
3. L. S. Simeonov, *Intuitive Derivation of the Coriolis Force*, `arXiv:2409.14135v1`, 2024 ([`resources/2409.14135v1.pdf`](resources/2409.14135v1.pdf)).
4. V. Szebehely, *Theory of Orbits: The Restricted Problem of Three Bodies*, Academic Press, 1967.
5. H. Goldstein, C. P. Poole, and J. L. Safko, *Classical Mechanics*, 3rd ed., Pearson, 2002.
