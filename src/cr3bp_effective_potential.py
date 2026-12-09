"""
CR3BP Effective Potential & Lagrange Point Visualization
=========================================================

Reconstructed from Section 9.2 ("code1") of the Celestial Choreography Project Report
(Astronomy Club, IIT Kanpur — Winter Project, December 2025).

Computes all five Lagrange points (L1–L5) in the rotating Circular Restricted
Three-Body Problem (CR3BP) frame using Newton's method for the collinear points
and equilateral geometry for the triangular points, then renders three-panel
visualizations across three mass-ratio regimes:
  1. Small mu (mu = 0.001, L4/L5 linearly stable)
  2. Earth–Moon system (mu ≈ 0.01215366, L4/L5 linearly stable)
  3. Large mu (mu = 0.100 > mu_crit ≈ 0.03852, L4/L5 linearly unstable)

Each figure includes:
  (A) Equipotential contours of Omega(x*, y*)
  (B) Global-normalized color height map of Omega(x*, y*)
  (C) 3D surface plot of Omega(x*, y*)

Usage:
  python src/cr3bp_effective_potential.py
  python src/cr3bp_effective_potential.py --save-dir figures --no-show
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as const
from astropy import units as u
from matplotlib.colors import PowerNorm


# ============================================================
# User settings
# ============================================================

# Given case labels
GIVEN_PRIMARY_NAME = "Earth"
GIVEN_SECONDARY_NAME = "Moon"

# Masses used to compute the CR3BP mass parameter mu
M1 = const.M_earth
M2 = 7.34767309e22 * u.kg
MU_PHYS = (M2 / (M1 + M2)).decompose().value

# Demo case labels
DEFAULT_PRIMARY_NAME = "Primary"
DEFAULT_SECONDARY_NAME = "Secondary"

# Threshold used to label L4/L5 as stable/unstable (Routh's criterion)
MU_CRIT = 0.038520896504551

# Cases
MU_VALUES = [0.001, MU_PHYS, 0.100]
CASE_NAMES = [
    "Small μ",
    f"Given μ ({GIVEN_PRIMARY_NAME}–{GIVEN_SECONDARY_NAME} system)",
    "Large μ",
]
CASE_FILE_SLUGS = [
    "effective_potential_small_mu.png",
    "effective_potential_earth_moon.png",
    "effective_potential_large_mu.png",
]

# Plot domain and grid resolution
X_MIN, X_MAX = -1.5, 1.5
Y_MIN, Y_MAX = -1.5, 1.5
NX, NY = 1500, 1500

# Numerical handling near primaries
R_CUT = 0.02       # Mask radius around each primary (values set to NaN inside)
EPS_SOFT = 1e-6    # Softening used in distance r = sqrt(r^2 + eps_soft^2)

# Colormap and normalization (global, shared across all cases)
CMAP_N = 4096
GAMMA = 0.5
NORM_LOW_POINT = 0.0    # Percentile for global normalization low end
NORM_HIGH_POINT = 99.0  # Percentile for global normalization high end

# Contours
N_CONTOUR_LEVELS = 20
CONTOUR_LOW_PCT = 0.0
CONTOUR_HIGH_PCT = 99.0
CONTOUR_LOW_EMPHASIS_POWER = 2.2

# 3D surface display
SURFACE_STRIDE = 1
Z_CLIP_PERCENTILES = (0.00, 98.50)
VIEW_ELEV, VIEW_AZIM = 40, -70

# Colormap
CMAP = plt.get_cmap("nipy_spectral", CMAP_N)


# ============================================================
# CR3BP effective potential Omega(x, y)
# ============================================================

def Omega(x, y, mu, eps=1e-3):
    """
    Effective potential Omega on the rotating CR3BP plane (z=0), using a
    softened distance to avoid numerical blow-ups close to the primaries.
    """
    x1 = -mu
    x2 = 1.0 - mu
    r1 = np.sqrt((x - x1) ** 2 + y ** 2 + eps ** 2)
    r2 = np.sqrt((x - x2) ** 2 + y ** 2 + eps ** 2)
    return 0.5 * (x ** 2 + y ** 2) + (1.0 - mu) / r1 + mu / r2


# ============================================================
# Lagrange points (L1/L2/L3 via Newton method)
# ============================================================

def Omega_x_axis(x, mu):
    """Evaluate dOmega/dx along the collinear axis y = z = 0."""
    x1 = -mu
    x2 = 1.0 - mu
    r1 = np.abs(x - x1)
    r2 = np.abs(x - x2)
    if r1 == 0.0 or r2 == 0.0:
        return np.inf
    return x - (1.0 - mu) * (x - x1) / r1 ** 3 - mu * (x - x2) / r2 ** 3


def dOmega_x_dx_numeric(x, mu, h=1e-6):
    """Central-difference approximation to d^2Omega/dx^2 along y = z = 0."""
    return (Omega_x_axis(x + h, mu) - Omega_x_axis(x - h, mu)) / (2.0 * h)


def newton_solve_Omega_x(mu, x0, tol=1e-14, max_iter=100):
    """Find a collinear equilibrium root of dOmega/dx = 0 using Newton's method."""
    x = x0
    for _ in range(max_iter):
        fx = Omega_x_axis(x, mu)
        dfx = dOmega_x_dx_numeric(x, mu)
        if not np.isfinite(fx) or not np.isfinite(dfx) or dfx == 0.0:
            break
        x_new = x - fx / dfx
        if abs(x_new - x) < tol:
            return x_new
        x = x_new
    raise RuntimeError("Newton method did not converge for a collinear point.")


def initial_guesses_collinear(mu):
    """Asymptotic Hill-sphere initial guesses for L1, L2, and L3."""
    gamma0 = (mu / 3.0) ** (1.0 / 3.0)
    xL1_0 = (1.0 - mu) - gamma0
    xL2_0 = (1.0 - mu) + gamma0
    xL3_0 = -1.0 - 5.0 * mu / 12.0
    return xL1_0, xL2_0, xL3_0


def triangular_points(mu):
    """Exact equilateral coordinates for L4 and L5 in rotating barycentric units."""
    xL = 0.5 - mu
    yL = np.sqrt(3.0) / 2.0
    return (xL, +yL), (xL, -yL)


def find_L_points(mu):
    """Return coordinates of all five Lagrange points (L1..L5) for a given mu."""
    xL1_0, xL2_0, xL3_0 = initial_guesses_collinear(mu)
    xL1 = newton_solve_Omega_x(mu, xL1_0)
    xL2 = newton_solve_Omega_x(mu, xL2_0)
    xL3 = newton_solve_Omega_x(mu, xL3_0)
    (xL4, yL4), (xL5, yL5) = triangular_points(mu)
    return {
        "L1": (xL1, 0.0),
        "L2": (xL2, 0.0),
        "L3": (xL3, 0.0),
        "L4": (xL4, yL4),
        "L5": (xL5, yL5),
    }


# ============================================================
# Grid and masked computation
# ============================================================

def masked_Omega_grid(X, Y, mu, eps=1e-3, r_cut=0.05):
    """
    Compute Omega on the full grid and mask out a disk of radius r_cut around
    each primary to avoid plotting the singular cores.
    """
    Om = Omega(X, Y, mu, eps=eps)
    x1, y1 = -mu, 0.0
    x2, y2 = 1.0 - mu, 0.0
    r1 = np.sqrt((X - x1) ** 2 + (Y - y1) ** 2)
    r2 = np.sqrt((X - x2) ** 2 + (Y - y2) ** 2)
    mask = (r1 > r_cut) & (r2 > r_cut)
    Om_masked = np.where(mask, Om, np.nan)
    return Om_masked, (x1, y1), (x2, y2)


def generate_plots(save_dir=None, show=True, grid_size=NX, surface_stride=SURFACE_STRIDE):
    """Compute effective potentials across all mu regimes and plot/save 3-panel figures."""
    x = np.linspace(X_MIN, X_MAX, grid_size)
    y = np.linspace(Y_MIN, Y_MAX, grid_size)
    X, Y = np.meshgrid(x, y)

    case_data = []
    for mu in MU_VALUES:
        Om_m, p1, p2 = masked_Omega_grid(X, Y, mu, eps=EPS_SOFT, r_cut=R_CUT)
        L = find_L_points(mu)
        case_data.append((mu, Om_m, p1, p2, L))

    # Global normalization for consistent colors across cases
    all_vals = np.concatenate(
        [Om_m[np.isfinite(Om_m)].ravel() for (_, Om_m, _, _, _) in case_data]
    )
    vmin_global, vmax_global = np.percentile(all_vals, [NORM_LOW_POINT, NORM_HIGH_POINT])
    norm_global = PowerNorm(gamma=GAMMA, vmin=vmin_global, vmax=vmax_global)

    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
    else:
        save_path = None

    for idx, (mu, Om_m, (x1p, y1p), (x2p, y2p), L) in enumerate(case_data):
        stable_L45 = mu < MU_CRIT

        if idx == 1:
            primary_label = GIVEN_PRIMARY_NAME
            secondary_label = GIVEN_SECONDARY_NAME
        else:
            primary_label = DEFAULT_PRIMARY_NAME
            secondary_label = DEFAULT_SECONDARY_NAME

        col_unstable = "red"
        col_stable = "green"
        col_L45 = col_stable if stable_L45 else col_unstable

        # Contour settings
        vmin_case, vmax_case = np.nanpercentile(Om_m, [CONTOUR_LOW_PCT, CONTOUR_HIGH_PCT])
        t = np.linspace(0.0, 1.0, N_CONTOUR_LEVELS)
        contour_levels = vmin_case + (vmax_case - vmin_case) * (t ** CONTOUR_LOW_EMPHASIS_POWER)

        # 3D surface display clipping
        zlo, zhi = np.nanpercentile(Om_m, Z_CLIP_PERCENTILES)
        Om_3d = np.clip(Om_m, zlo, zhi)

        # One figure with three equal-sized panels
        fig = plt.figure(figsize=(22, 7))
        fig.suptitle(
            f"CR3BP Effective Potential Ω(x*,y*) : {CASE_NAMES[idx]}\n"
            f"μ = {mu:.8f} | L4/L5 stable: {stable_L45}",
            fontsize=14,
        )

        # (A) Contours
        ax1 = fig.add_subplot(1, 3, 1)
        cs = ax1.contour(X, Y, Om_m, levels=contour_levels, cmap=CMAP, norm=norm_global)
        ax1.clabel(cs, inline=True, fontsize=6)

        ax1.scatter([x1p], [y1p], c="black", s=100, label=primary_label)
        ax1.scatter([x2p], [y2p], c="gray", s=80, label=secondary_label)
        ax1.scatter(
            [L["L1"][0], L["L2"][0], L["L3"][0]],
            [L["L1"][1], L["L2"][1], L["L3"][1]],
            c=col_unstable,
            marker="x",
            s=100,
            linewidths=2.0,
            label="Unstable L points (L1/L2/L3)",
        )
        ax1.scatter(
            [L["L4"][0], L["L5"][0]],
            [L["L4"][1], L["L5"][1]],
            c=col_L45,
            marker="x",
            s=100,
            linewidths=2.0,
            label="Stable L points (L4/L5)" if stable_L45 else "Unstable L points (L4/L5)",
        )

        ax1.set_aspect("equal", "box")
        ax1.set_xlim(X_MIN, X_MAX)
        ax1.set_ylim(Y_MIN, Y_MAX)
        ax1.set_xlabel("x*")
        ax1.set_ylabel("y*")
        ax1.set_title("Equipotential contours of Ω")
        ax1.grid(True)
        ax1.legend(loc="upper right")

        # (B) Colormap
        ax2 = fig.add_subplot(1, 3, 2)
        ax2.imshow(
            Om_m,
            extent=[X_MIN, X_MAX, Y_MIN, Y_MAX],
            origin="lower",
            cmap=CMAP,
            norm=norm_global,
            aspect="equal",
            interpolation="nearest",
        )
        ax2.scatter([x1p], [y1p], c="black", s=100, label=primary_label)
        ax2.scatter([x2p], [y2p], c="gray", s=80, label=secondary_label)
        ax2.scatter(
            [L["L1"][0], L["L2"][0], L["L3"][0]],
            [L["L1"][1], L["L2"][1], L["L3"][1]],
            c=col_unstable,
            marker="x",
            s=100,
            linewidths=2.0,
        )
        ax2.scatter(
            [L["L4"][0], L["L5"][0]],
            [L["L4"][1], L["L5"][1]],
            c=col_L45,
            marker="x",
            s=100,
            linewidths=2.0,
        )

        ax2.set_xlim(X_MIN, X_MAX)
        ax2.set_ylim(Y_MIN, Y_MAX)
        ax2.set_xlabel("x*")
        ax2.set_ylabel("y*")
        ax2.set_title("Color map of Ω")
        ax2.grid(True)

        # (C) 3D surface
        ax3 = fig.add_subplot(1, 3, 3, projection="3d")
        surf = ax3.plot_surface(
            X[::surface_stride, ::surface_stride],
            Y[::surface_stride, ::surface_stride],
            Om_3d[::surface_stride, ::surface_stride],
            cmap=CMAP,
            norm=norm_global,
            linewidth=0,
            antialiased=True,
        )
        ax3.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
        ax3.set_box_aspect((1.0, 1.0, 0.55))
        ax3.set_zlim(zlo, zhi)
        ax3.set_xlabel("x*")
        ax3.set_ylabel("y*")
        ax3.set_zlabel("Ω(x*,y*)")
        ax3.set_title("3D surface of Ω")

        # Colorbar
        cbar = fig.colorbar(surf, ax=ax3, shrink=0.85, pad=0.08)
        cbar.set_label("Ω(x*,y*) (global scale)")

        plt.tight_layout(rect=[0, 0, 1, 0.93])

        if save_path is not None:
            out_file = save_path / CASE_FILE_SLUGS[idx]
            fig.savefig(out_file, dpi=180, bbox_inches="tight")
            print(f"Saved: {out_file}")

        if show:
            plt.show()
        else:
            plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot CR3BP effective potential contours, height maps, and 3D surfaces."
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Optional directory to save generated PNG figures.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Suppress interactive matplotlib display windows.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=NX,
        help=f"Grid resolution per axis (default: {NX}).",
    )
    parser.add_argument(
        "--surface-stride",
        type=int,
        default=SURFACE_STRIDE,
        help=f"Stride for 3D surface mesh sampling (default: {SURFACE_STRIDE}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_plots(
        save_dir=args.save_dir,
        show=not args.no_show,
        grid_size=args.grid_size,
        surface_stride=args.surface_stride,
    )
