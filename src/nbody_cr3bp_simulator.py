"""
N-Body / CR3BP 3D Gravitational Simulator
=========================================

Reconstructed from Section 9.4 ("code2") of the Celestial Choreography Project Report
(Astronomy Club, IIT Kanpur — Winter Project, December 2025).

Integrates 3D gravitational N-body dynamics using scipy.integrate.solve_ivp (RK45)
with support for three body types:
  - "regular"  : exerts gravity and feels gravity
  - "massless" : feels gravity but does not exert gravity
  - "infinite" : exerts gravity but does not feel gravity (acceleration = 0)

Built-in scenarios:
  - "cr3bp_lpoint" : 2 primaries + 1 massless test particle started near L1..L5
  - "cr3bp_random" : 2 primaries + 1 massless test particle at a random/user state
  - "manual"       : arbitrary N-body initial conditions (e.g., chaotic 4-body system)

Usage:
  python src/nbody_cr3bp_simulator.py
  python src/nbody_cr3bp_simulator.py --scenario cr3bp_lpoint --mu 0.02 --lpoint L1
  python src/nbody_cr3bp_simulator.py --scenario cr3bp_lpoint --mu 0.02 --lpoint L4 --offset 1e-6
  python src/nbody_cr3bp_simulator.py --scenario manual
  python src/nbody_cr3bp_simulator.py --save-all figures --no-show
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


# ============================================================
# 0) Runtime and solver settings
# ============================================================

DEFAULT_MAX_RUNTIME = 40.0
MIN_OUTPUT_POINTS = 800
MAX_OUTPUT_POINTS = 6000
TARGET_DT_OUTPUT = 0.02

SOLVE_IVP_METHOD = "RK45"
RTOL = 1e-9
ATOL = 1e-12
MAX_STEP_FACTOR = 1.0

G = 1.0
SOFTENING = 1e-6

PLOT_STRIDE = 1
SHOW_INITIAL_MARKERS = True
MASSLESS_BODY_LINEWIDTH = 2.5


# ============================================================
# 1) Default scenario selection + inputs
# ============================================================

DEFAULT_SCENARIO_TYPE = "cr3bp_lpoint"  # "cr3bp_lpoint", "cr3bp_random", "manual"

# --- CR3BP parameters (only used when scenario_type starts with "cr3bp_") ---
DEFAULT_CR3BP_MU = 0.02
DEFAULT_CR3BP_LPOINT_LABEL = "L4"       # "L1", "L2", "L3", "L4", "L5"
DEFAULT_CR3BP_LPOINT_OFFSET_RADIUS = 1e-6
SEED_OFFSET = 1

CR3BP_RANDOM_USE_RANDOM = True
CR3BP_RANDOM_POSITION_BOX = (-1.5, 1.5)  # uniform x, y range
CR3BP_RANDOM_VELOCITY_SCALE = 0.3        # Gaussian std for rotating-frame velocity
SEED_RANDOM = 42
CR3BP_RANDOM_USER_STATE = (0.2, 0.1, 0.0, 0.0, 0.25, 0.0)  # rotating-frame state

# --- Manual-mode recommended bounds (enforced only in manual mode) ---
MANUAL_MASS_RANGE = (1e-6, 1e3)      # for regular/infinite
MANUAL_POS_RANGE = (-10.0, 10.0)     # for each position component
MANUAL_VEL_RANGE = (-10.0, 10.0)     # for each velocity component

DEFAULT_BODIES_SETUP = [
    {"name": "Body0", "kind": "regular",  "mass": 1.0,   "state": (0.0, 0.0, 0.0,  0.0,  0.25, 0.0)},
    {"name": "Body1", "kind": "regular",  "mass": 0.5,   "state": (1.0, 0.0, 0.0,  0.0, -0.30, 0.0)},
    {"name": "Body2", "kind": "massless", "mass": 1.0,   "state": (0.5, 0.5, 0.0,  0.1,  0.00, 0.0)},
    {"name": "Body3", "kind": "infinite", "mass": 100.0, "state": (0.0, 2.0, 0.0, -0.2,  0.00, 0.0)},
]


# ============================================================
# 2) Utilities: validation and packing
# ============================================================

def validate_bodies(
    bodies,
    *,
    enforce_manual_bounds=False,
    manual_mass_range=MANUAL_MASS_RANGE,
    manual_pos_range=MANUAL_POS_RANGE,
    manual_vel_range=MANUAL_VEL_RANGE,
):
    """Validate body definitions, kinds, masses, and 6D state vectors."""
    if not isinstance(bodies, (list, tuple)) or len(bodies) == 0:
        raise ValueError("bodies must be a non-empty list of dicts.")

    allowed_kinds = {"regular", "massless", "infinite"}
    infinite_count = sum(1 for b in bodies if b.get("kind") == "infinite")
    if infinite_count > 1:
        raise ValueError("Only one body may have kind='infinite' at a time.")

    m_min, m_max = manual_mass_range
    p_min, p_max = manual_pos_range
    v_min, v_max = manual_vel_range

    for i, b in enumerate(bodies):
        kind = b.get("kind", None)
        if kind not in allowed_kinds:
            raise ValueError(f"Body {i}: kind must be one of {sorted(allowed_kinds)}.")
        if "mass" not in b:
            raise ValueError(f"Body {i}: missing 'mass'.")
        if "state" not in b or len(b["state"]) != 6:
            raise ValueError(f"Body {i}: state must be (x,y,z,vx,vy,vz).")

        mass = float(b["mass"])
        if not np.isfinite(mass) or mass < 0:
            raise ValueError(f"Body {i}: mass must be finite and >= 0.")

        state = np.array(b["state"], dtype=float)
        if not np.all(np.isfinite(state)):
            raise ValueError(f"Body {i}: state contains NaN/Inf.")

        if enforce_manual_bounds:
            x, y, z, vx, vy, vz = state
            if kind in ("regular", "infinite"):
                if not (m_min <= mass <= m_max):
                    raise ValueError(
                        f"Body {i}: mass {mass} outside [{m_min}, {m_max}] for kind='{kind}'."
                    )
            if not (p_min <= x <= p_max and p_min <= y <= p_max and p_min <= z <= p_max):
                raise ValueError(
                    f"Body {i}: position components must lie in [{p_min}, {p_max}] in manual mode."
                )
            if not (v_min <= vx <= v_max and v_min <= vy <= v_max and v_min <= vz <= v_max):
                raise ValueError(
                    f"Body {i}: velocity components must lie in [{v_min}, {v_max}] in manual mode."
                )


def bodies_to_arrays(bodies):
    """Convert body dictionaries into aligned NumPy arrays of masses and states."""
    masses = np.array([float(b["mass"]) for b in bodies], dtype=float)
    kinds = np.array([b["kind"] for b in bodies], dtype=object)
    names = [b.get("name", f"Body {i}") for i, b in enumerate(bodies)]
    state_matrix = np.array([b["state"] for b in bodies], dtype=float)  # (N, 6)
    positions0 = state_matrix[:, 0:3]
    velocities0 = state_matrix[:, 3:6]
    return names, kinds, masses, positions0, velocities0


def pack_state(positions, velocities):
    """Flatten (N, 3) positions and velocities into a 6N state vector."""
    return np.hstack([positions.ravel(), velocities.ravel()])


def unpack_state(y, N):
    """Reshape a 6N state vector back into (N, 3) position and velocity arrays."""
    positions = y[: 3 * N].reshape(N, 3)
    velocities = y[3 * N :].reshape(N, 3)
    return positions, velocities


# ============================================================
# 3) CR3BP helpers (L points)
# ============================================================

def cr3bp_L_points(mu):
    """Compute the five planar Lagrange points (L1..L5) for mass parameter mu."""
    x_primary = -mu
    x_secondary = 1.0 - mu

    def dOmega_dx_on_xaxis(x):
        r1 = abs(x - x_primary)
        r2 = abs(x - x_secondary)
        if r1 == 0.0 or r2 == 0.0:
            return np.inf
        return x - (1.0 - mu) * (x - x_primary) / r1 ** 3 - mu * (x - x_secondary) / r2 ** 3

    def d2Omega_dx2_numeric(x, h=1e-8):
        return (dOmega_dx_on_xaxis(x + h) - dOmega_dx_on_xaxis(x - h)) / (2.0 * h)

    def newton_solve_for_L(x0, tol=1e-14, max_iter=80):
        x = x0
        for _ in range(max_iter):
            fx = dOmega_dx_on_xaxis(x)
            dfx = d2Omega_dx2_numeric(x)
            if (not np.isfinite(fx)) or (not np.isfinite(dfx)) or dfx == 0.0:
                break
            x_new = x - fx / dfx
            if abs(x_new - x) < tol:
                return x_new
            x = x_new
        raise RuntimeError("Newton solve failed for a collinear Lagrange point.")

    gamma0 = (mu / 3.0) ** (1.0 / 3.0)
    xL1 = newton_solve_for_L((1.0 - mu) - gamma0)
    xL2 = newton_solve_for_L((1.0 - mu) + gamma0)
    xL3 = newton_solve_for_L(-1.0 - 5.0 * mu / 12.0)

    xL4 = 0.5 - mu
    yL4 = np.sqrt(3.0) / 2.0
    xL5 = xL4
    yL5 = -yL4

    return {
        "L1": np.array([xL1, 0.0]),
        "L2": np.array([xL2, 0.0]),
        "L3": np.array([xL3, 0.0]),
        "L4": np.array([xL4, yL4]),
        "L5": np.array([xL5, yL5]),
    }


# ============================================================
# 4) Initial conditions (scenario builder)
# ============================================================

def initial_conditions(
    scenario_type=DEFAULT_SCENARIO_TYPE,
    cr3bp_mu=DEFAULT_CR3BP_MU,
    cr3bp_lpoint_label=DEFAULT_CR3BP_LPOINT_LABEL,
    cr3bp_lpoint_offset_radius=DEFAULT_CR3BP_LPOINT_OFFSET_RADIUS,
    seed_offset=SEED_OFFSET,
    cr3bp_random_use_random=CR3BP_RANDOM_USE_RANDOM,
    cr3bp_random_position_box=CR3BP_RANDOM_POSITION_BOX,
    cr3bp_random_velocity_scale=CR3BP_RANDOM_VELOCITY_SCALE,
    seed_random=SEED_RANDOM,
    cr3bp_random_user_state=CR3BP_RANDOM_USER_STATE,
    bodies_setup=None,
):
    """Build initial body states and plot description for the selected scenario."""
    if scenario_type in ("cr3bp_lpoint", "cr3bp_random"):
        mu = cr3bp_mu
        m_primary = 1.0 - mu
        m_secondary = mu

        r_primary = np.array([-mu, 0.0, 0.0])
        r_secondary = np.array([1.0 - mu, 0.0, 0.0])

        omega = np.array([0.0, 0.0, 1.0])
        v_primary = np.cross(omega, r_primary)
        v_secondary = np.cross(omega, r_secondary)

        bodies = [
            {
                "name": "Primary",
                "kind": "regular",
                "mass": m_primary,
                "state": (
                    r_primary[0], r_primary[1], r_primary[2],
                    v_primary[0], v_primary[1], v_primary[2],
                ),
            },
            {
                "name": "Secondary",
                "kind": "regular",
                "mass": m_secondary,
                "state": (
                    r_secondary[0], r_secondary[1], r_secondary[2],
                    v_secondary[0], v_secondary[1], v_secondary[2],
                ),
            },
        ]

        if scenario_type == "cr3bp_lpoint":
            L = cr3bp_L_points(mu)
            if cr3bp_lpoint_label not in L:
                raise ValueError("cr3bp_lpoint_label must be one of 'L1'..'L5'.")

            base_xy = L[cr3bp_lpoint_label]
            rng = np.random.default_rng(seed_offset)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            offset_xy = cr3bp_lpoint_offset_radius * np.array([np.cos(angle), np.sin(angle)])

            r_test = np.array([base_xy[0] + offset_xy[0], base_xy[1] + offset_xy[1], 0.0])
            v_test = np.cross(omega, r_test)

            bodies.append(
                {
                    "name": "TestBody",
                    "kind": "massless",
                    "mass": 1.0,
                    "state": (
                        r_test[0], r_test[1], r_test[2],
                        v_test[0], v_test[1], v_test[2],
                    ),
                }
            )
            description = (
                f"Starting from {cr3bp_lpoint_label} with offset={cr3bp_lpoint_offset_radius:g}"
            )
            return bodies, description

        # scenario_type == "cr3bp_random"
        rng = np.random.default_rng(seed_random)
        if cr3bp_random_use_random:
            x_min, x_max = cr3bp_random_position_box
            rx = rng.uniform(x_min, x_max)
            ry = rng.uniform(x_min, x_max)
            rz = 0.0
            vx_rot = rng.normal(scale=cr3bp_random_velocity_scale)
            vy_rot = rng.normal(scale=cr3bp_random_velocity_scale)
            vz_rot = 0.0
        else:
            rx, ry, rz, vx_rot, vy_rot, vz_rot = cr3bp_random_user_state

        r_test = np.array([rx, ry, rz])
        v_rot = np.array([vx_rot, vy_rot, vz_rot])
        v_test = np.cross(omega, r_test) + v_rot

        bodies.append(
            {
                "name": "TestBody",
                "kind": "massless",
                "mass": 1.0,
                "state": (
                    r_test[0], r_test[1], r_test[2],
                    v_test[0], v_test[1], v_test[2],
                ),
            }
        )
        description = (
            f"Starting from ({rx:.3g}, {ry:.3g}, {rz:.3g}) "
            f"with velocity ({v_test[0]:.3g}, {v_test[1]:.3g}, {v_test[2]:.3g})"
        )
        return bodies, description

    if scenario_type == "manual":
        setup = DEFAULT_BODIES_SETUP if bodies_setup is None else bodies_setup
        return setup, "Manual N-body initial conditions"

    raise ValueError("scenario_type must be 'cr3bp_lpoint', 'cr3bp_random', or 'manual'.")


# ============================================================
# 5) Dynamics: N-body RHS with kind rules
# ============================================================

def compute_accelerations(positions, masses, kinds, G_value=1.0, eps=0.0):
    """Compute pairwise softened Newtonian gravitational accelerations for all N bodies."""
    source_masses = masses.copy()
    source_masses[kinds == "massless"] = 0.0

    rij = positions[None, :, :] - positions[:, None, :]  # r_j - r_i
    dist2 = np.sum(rij * rij, axis=2) + eps ** 2
    inv_dist3 = dist2 ** (-1.5)
    np.fill_diagonal(inv_dist3, 0.0)

    accelerations = G_value * np.sum(
        rij * inv_dist3[:, :, None] * source_masses[None, :, None],
        axis=1,
    )
    accelerations[kinds == "infinite"] = 0.0
    return accelerations


def nbody_rhs(t, y, masses, kinds, G_value, eps):
    """Right-hand side dy/dt = [velocities, accelerations] for solve_ivp."""
    N = masses.size
    positions, velocities = unpack_state(y, N)
    accelerations = compute_accelerations(positions, masses, kinds, G_value, eps)
    return pack_state(velocities, accelerations)


# ============================================================
# 6) Output time grid
# ============================================================

def make_time_grid(total_time, preferred_dt, min_points, max_points):
    """Construct uniformly spaced evaluation times within clamped point bounds."""
    if total_time <= 0:
        raise ValueError("total_time must be > 0.")
    n_ideal = int(np.ceil(total_time / preferred_dt)) + 1
    n_points = int(np.clip(n_ideal, min_points, max_points))
    t_eval = np.linspace(0.0, total_time, n_points)
    dt = t_eval[1] - t_eval[0] if n_points > 1 else total_time
    return t_eval, dt


# ============================================================
# 7) Run + plot
# ============================================================

def run_simulation(bodies, scenario_type=DEFAULT_SCENARIO_TYPE, max_runtime=DEFAULT_MAX_RUNTIME):
    """Validate initial conditions and integrate the 6N-dimensional ODE system."""
    enforce_bounds = scenario_type == "manual"
    validate_bodies(
        bodies,
        enforce_manual_bounds=enforce_bounds,
        manual_mass_range=MANUAL_MASS_RANGE,
        manual_pos_range=MANUAL_POS_RANGE,
        manual_vel_range=MANUAL_VEL_RANGE,
    )
    names, kinds, masses, positions0, velocities0 = bodies_to_arrays(bodies)
    y0 = pack_state(positions0, velocities0)

    t_eval, dt_output = make_time_grid(
        max_runtime, TARGET_DT_OUTPUT, MIN_OUTPUT_POINTS, MAX_OUTPUT_POINTS
    )
    max_step = MAX_STEP_FACTOR * dt_output

    sol = solve_ivp(
        fun=lambda t, y: nbody_rhs(t, y, masses, kinds, G, SOFTENING),
        t_span=(t_eval[0], t_eval[-1]),
        y0=y0,
        t_eval=t_eval,
        method=SOLVE_IVP_METHOD,
        rtol=RTOL,
        atol=ATOL,
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    Y = sol.y.T
    N = masses.size
    positions_traj = Y[:, : 3 * N].reshape(-1, N, 3)
    return sol, names, kinds, masses, positions_traj, dt_output


def plot_trajectories(names, kinds, positions_traj, description, save_path=None, show=True):
    """Render 3D trajectories and starting positions for all simulated bodies."""
    idx = slice(None, None, PLOT_STRIDE)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    for i, name in enumerate(names):
        lw = MASSLESS_BODY_LINEWIDTH if kinds[i] == "massless" else 1.5
        ax.plot(
            positions_traj[idx, i, 0],
            positions_traj[idx, i, 1],
            positions_traj[idx, i, 2],
            lw=lw,
            label=f"{name} ({kinds[i]})",
        )
        if SHOW_INITIAL_MARKERS:
            ax.scatter(
                positions_traj[0, i, 0],
                positions_traj[0, i, 1],
                positions_traj[0, i, 2],
                s=35,
            )

    ax.set_title(f"N-body / CR3BP trajectories\n{description}", fontsize=12)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
        print(f"Saved: {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def run_and_report(
    scenario_type,
    cr3bp_mu=DEFAULT_CR3BP_MU,
    lpoint="L4",
    offset=0.0,
    max_runtime=DEFAULT_MAX_RUNTIME,
    save_path=None,
    show=True,
):
    """Execute a complete scenario run, plot trajectories, and print solver telemetry."""
    bodies, description = initial_conditions(
        scenario_type=scenario_type,
        cr3bp_mu=cr3bp_mu,
        cr3bp_lpoint_label=lpoint,
        cr3bp_lpoint_offset_radius=offset,
    )
    sol, names, kinds, masses, positions_traj, dt_used = run_simulation(
        bodies, scenario_type=scenario_type, max_runtime=max_runtime
    )
    plot_trajectories(
        names, kinds, positions_traj, description, save_path=save_path, show=show
    )
    print(
        f"Done. scenario_type={scenario_type}, N={len(bodies)}, "
        f"outputs={sol.t.size}, dt_output={dt_used:g}, nfev={sol.nfev}, status={sol.status}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run 3D N-body and CR3BP Lagrange-point trajectory simulations."
    )
    parser.add_argument(
        "--scenario",
        choices=["cr3bp_lpoint", "cr3bp_random", "manual"],
        default=DEFAULT_SCENARIO_TYPE,
        help=f"Simulation scenario (default: {DEFAULT_SCENARIO_TYPE}).",
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=DEFAULT_CR3BP_MU,
        help=f"CR3BP mass parameter mu (default: {DEFAULT_CR3BP_MU}).",
    )
    parser.add_argument(
        "--lpoint",
        choices=["L1", "L2", "L3", "L4", "L5"],
        default=DEFAULT_CR3BP_LPOINT_LABEL,
        help=f"Lagrange point for cr3bp_lpoint scenario (default: {DEFAULT_CR3BP_LPOINT_LABEL}).",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=DEFAULT_CR3BP_LPOINT_OFFSET_RADIUS,
        help=f"Initial radial perturbation near the Lagrange point (default: {DEFAULT_CR3BP_LPOINT_OFFSET_RADIUS}).",
    )
    parser.add_argument(
        "--runtime",
        type=float,
        default=DEFAULT_MAX_RUNTIME,
        help=f"Total simulation runtime in dimensionless units (default: {DEFAULT_MAX_RUNTIME}).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Optional output PNG path for a single scenario run.",
    )
    parser.add_argument(
        "--save-all",
        type=str,
        default=None,
        help="Generate all 3 showcase figures (L1 unstable, L4 stable, manual chaotic) into this directory.",
    )
    parser.add_argument(
        "--manual-runtime",
        type=float,
        default=26.0,
        help="Runtime used for the manual chaotic 4-body showcase in --save-all (default: 26.0).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Suppress interactive matplotlib display windows.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    show_plots = not args.no_show

    if args.save_all is not None:
        out_dir = Path(args.save_all)
        run_and_report(
            "cr3bp_lpoint",
            cr3bp_mu=args.mu,
            lpoint="L1",
            offset=0.0,
            max_runtime=args.runtime,
            save_path=out_dir / "cr3bp_l1_unstable.png",
            show=show_plots,
        )
        run_and_report(
            "cr3bp_lpoint",
            cr3bp_mu=args.mu,
            lpoint="L4",
            offset=1e-6,
            max_runtime=args.runtime,
            save_path=out_dir / "cr3bp_l4_stable.png",
            show=show_plots,
        )
        run_and_report(
            "manual",
            max_runtime=args.manual_runtime,
            save_path=out_dir / "nbody_chaotic_4body.png",
            show=show_plots,
        )
    else:
        run_and_report(
            args.scenario,
            cr3bp_mu=args.mu,
            lpoint=args.lpoint,
            offset=args.offset,
            max_runtime=args.runtime,
            save_path=args.save_path,
            show=show_plots,
        )
