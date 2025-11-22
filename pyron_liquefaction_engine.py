"""
PyRön Engine: Probabilistic Liquefaction Analysis with 3D GRFs and Performance-Based Metrics
-------------------------------------------------------------------------------------------

This script provides a complete, reproducible implementation of the probabilistic
liquefaction framework described in the manuscript. It includes:

1. Generation of spatially correlated soil property fields using 3D Gaussian Random Fields (GRFs).
2. Monte Carlo simulation of the Liquefaction Potential Index (LPI) on a 3D grid for a given PGA.
3. Computation of mean LPI, LPI variance, LPI percentiles, probability of liquefaction P(Liq),
   and Damage Severity Index (DSI) classes over the study area.
4. Comparison of liquefaction hazard indicators between two design PGA levels (e.g. DD-3 and DD-2),
   including spatial maps and a DSI-transition matrix.
5. Empirical fragility curve construction based on GRF–Monte Carlo simulations for multiple LPI thresholds.
6. Seismic risk density calculation by convolving fragility with a given seismic hazard curve.

The code is written in pure Python and relies only on widely used open-source libraries:
NumPy, Matplotlib, and GSTools.

The script is intended as a supplementary computational tool for practitioners and researchers
to fully reproduce and apply the proposed method to other sites.
"""

# =============================================================================
# IMPORTANT NOTE ON FORMULATION CONSISTENCY (APPENDIX A REPRODUCTION)
# =============================================================================
# This script implements, exactly and reproducibly, the liquefaction triggering
# procedure summarized in Appendix A of the manuscript. All equations are directly
# coded from their analytical definitions:
#
# (1) Seed & Idriss (1982) CRR for M=7.5:
#     Eq. (A1):
#     CRR = 1/(34 − N1,60f) + N1,60f/135 + (50/(10 N1,60f + 45))^2 − 1/200
#
# (2) N1,60f is assumed to be provided as input (fines-corrected SPT resistance),
#     calculated externally using Eq. (A2): N1,60f = α + β (N1,60).
#
# (3) Magnitude Scaling Factor follows Seed & Idriss (1982):
#     Eq. (A3):  C_M = 10^2.24 / Mw^2.56
#
# (4) Cyclic resistance:
#     Eq. (A4):  τ_R = CRR_7.5 × C_M × σ′_v
#
# (5) Depth-reduction coefficient r_d(z) follows Liao & Whitman (1986):
#     Eq. (A5): piecewise depth-dependent formulation implemented exactly below.
#
# (6) Cyclic shear stress demand:
#     Eq. (A6): τ_eq = 0.65 × σ_v × PGA × r_d
#     where PGA = (0.4 × S_DS) per national code.
#
# (7) Factor of Safety:
#     Eq. (A7): FS = τ_R / τ_eq
#
# (8) LPI (Liquefaction Potential Index) is computed using the Iwasaki et al. (1982)
#     definition: LPI = ∫ F(z)W(z)dz, with:
#         F(z) = max(0, 1 − FS),
#         W(z) = 10 − 0.5 z.
#
# These steps ensure that this script is a direct and replicable numerical
# implementation of Appendix A, consistent with Seed & Idriss (1982), Liao &
# Whitman (1986), Iwasaki et al. (1982), and the methodology endorsed by
# Youd et al. (2001).
# =============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import gstools as gs
from matplotlib.colors import ListedColormap, BoundaryNorm

# =============================================================================
# 1. GLOBAL PARAMETERS
# =============================================================================

# --- Earthquake and soil parameters ---
Mw = 6.5           # Moment magnitude used in the LPI formulation
GWT = 1.5          # Groundwater table depth (m)
gamma_soil = 18.0  # Total unit weight of soil (kN/m^3)
gamma_w = 9.81     # Unit weight of water (kN/m^3)

# --- Vertical discretization for LPI integration ---
dz = 0.5
z_vals = np.arange(0.0, 20.0, dz)   # Depth range (m)
nz = len(z_vals)

# --- GRF parameters for N1,60 (SPT-based soil resistance index) ---
MU_N160 = 19.10     # Mean N1,60f value
SIGMA_N160 = 10.40  # Standard deviation of N1,60f
QH = 100.0          # Horizontal correlation length (m)
QV = 6.39           # Vertical correlation length (m)

# --- Spatial grid in projected coordinates (e.g., UTM) ---
x_vals = np.arange(503000, 512100, 100)      # Easting (m)
y_vals = np.arange(4255000, 4262000, 100)    # Northing (m)
nx, ny = len(x_vals), len(y_vals)

# --- Monte Carlo defaults (can be adjusted by the user) ---
N_REAL_FIELD_DEFAULT = 100   # For LPI maps (can be up to 1000)
N_REAL_FRAG_DEFAULT = 100    # For fragility curves per PGA level


# =============================================================================
# 2. SUPPORT FUNCTIONS: rd(z), crr(N1,60f), c_M, LPI
# =============================================================================

def rd_z(z: float) -> float:
    """
    Depth reduction factor rd(z) based on the piecewise formulation of
    Liao & Whitman (1986).

    Parameters
    ----------
    z : float
        Depth (m).

    Returns
    -------
    float
        Depth reduction factor rd.
    """
    if z <= 9.15:
        return 1.0 - 0.00765 * z
    elif z <= 23.0:
        return 1.174 - 0.0267 * z
    elif z <= 30.0:
        return 0.744 - 0.008 * z
    else:
        return 0.50


def crr_m75(n160f: float) -> float:
    """
    Cyclic Resistance Ratio CRR_M=7.5 as a function of corrected N1,60f
    following the Seed & Idriss (1982) empirical clean-sand curve
    (Appendix A, Eq. A1).

    Parameters
    ----------
    n160f : float
        Corrected N1,60f value for the soil layer.

    Returns
    -------
    float
        CRR value at Mw = 7.5. Returns 0 if outside the valid range.
    """
    if n160f >= 34.0 or n160f <= 0.0:
        return 0.0
    return (1.0 / (34.0 - n160f)) + (n160f / 135.0) + \
           (50.0 / (10.0 * n160f + 45.0) ** 2) - 1.0 / 200.0


def cm_factor(mw: float) -> float:
    """
    Magnitude scaling factor C_M used to convert CRR_M=7.5 to other magnitudes
    according to Seed & Idriss (1982) (Appendix A, Eq. A3).

    Parameters
    ----------
    mw : float
        Earthquake moment magnitude.

    Returns
    -------
    float
        Magnitude scaling factor C_M.
    """
    return (10.0 ** 2.24) / (mw ** 2.56)


def compute_lpi_profile(
    n160_profile: np.ndarray,
    PGA: float,
    mw: float = Mw,
    gwt: float = GWT,
    gamma: float = gamma_soil,
    gamma_wat: float = gamma_w,
) -> float:
    """
    Compute the Liquefaction Potential Index (LPI) for a single vertical soil column,
    following Iwasaki et al. (1982) and Appendix A.

    Parameters
    ----------
    n160_profile : np.ndarray
        N1,60f values along depth, aligned with z_vals.
    PGA : float
        Peak ground acceleration (g, dimensionless, PGA = 0.4*S_DS).
    mw : float, optional
        Moment magnitude, by default Mw.
    gwt : float, optional
        Groundwater table depth (m), by default GWT.
    gamma : float, optional
        Soil unit weight (kN/m^3), by default gamma_soil.
    gamma_wat : float, optional
        Water unit weight (kN/m^3), by default gamma_w.

    Returns
    -------
    float
        Liquefaction Potential Index (LPI) for the given profile and PGA.
    """
    lpi = 0.0
    c_m = cm_factor(mw)

    for i, z in enumerate(z_vals):
        sigma_v = gamma * z
        sigma_v_eff = sigma_v - gamma_wat * max(0.0, z - gwt)
        if sigma_v_eff <= 0.0:
            continue

        n160f = float(n160_profile[i])
        crr = crr_m75(n160f)
        if crr == 0.0:
            continue

        tau_r = crr * c_m * sigma_v_eff
        rd = rd_z(z)
        tau_dep = 0.65 * sigma_v * PGA * rd  # Appendix A, Eq. (A6)

        fs = tau_r / tau_dep if tau_dep > 0.0 else 10.0

        fz = 1.0 - fs if fs < 1.0 else 0.0
        wz = 10.0 - 0.5 * z
        lpi += fz * wz * dz

    return lpi


# =============================================================================
# 3. 3D GAUSSIAN RANDOM FIELD GENERATION
# =============================================================================

def generate_grf_field(
    mu: float = MU_N160,
    sigma: float = SIGMA_N160,
    qh: float = QH,
    qv: float = QV,
    seed: int = 0,
) -> np.ndarray:
    """
    Generate a 3D Gaussian Random Field (GRF) for N1,60f over the spatial domain.

    Parameters
    ----------
    mu : float, optional
        Mean of N1,60f, by default MU_N160.
    sigma : float, optional
        Standard deviation of N1,60f, by default SIGMA_N160.
    qh : float, optional
        Horizontal correlation length (m), by default QH.
    qv : float, optional
        Vertical correlation length (m), by default QV.
    seed : int, optional
        Random seed for reproducibility, by default 0.

    Returns
    -------
    np.ndarray
        3D array of shape (nx, ny, nz) representing the N1,60f GRF.
    """
    model = gs.Exponential(dim=3, var=1.0, len_scale=[qh, qh, qv])

    X, Y, Z = np.meshgrid(x_vals, y_vals, z_vals, indexing="ij")
    coords = (X.flatten(), Y.flatten(), Z.flatten())

    srf = gs.SRF(model, seed=seed)
    field = srf(coords).reshape((nx, ny, nz))

    n160_grf = field * sigma + mu
    n160_grf[n160_grf < 0.0] = 0.0
    return n160_grf


# =============================================================================
# 4. MONTE CARLO LPI MAPPING FOR A GIVEN PGA
# =============================================================================

def monte_carlo_lpi_for_pga(
    PGA: float,
    n_real: int = N_REAL_FIELD_DEFAULT,
    outdir: str = "outputs_field_variance",
):
    """
    Perform Monte Carlo simulation of LPI on the full 3D domain for a single PGA.

    For each realization:
      - Generate a 3D GRF for N1,60f
      - Compute LPI at each horizontal grid node
      - Classify liquefaction occurrence based on LPI > 0

    After all realizations, compute spatial maps of:
      - Mean LPI
      - Variance of LPI
      - 10th, 50th, 90th percentiles of LPI
      - Mean probability of liquefaction P(Liq) = P(LPI > 0)
      - DSI class map derived from mean LPI.

    Results are saved as NumPy arrays in the specified output directory.
    """
    os.makedirs(outdir, exist_ok=True)

    lpi_all = np.zeros((n_real, nx, ny), dtype=float)
    pliq_all = np.zeros((n_real, nx, ny), dtype=float)

    for r in range(n_real):
        print(f"[PGA={PGA:.3f} g] Realization {r + 1}/{n_real}")
        n160_grf = generate_grf_field(seed=r)

        for i in range(nx):
            for j in range(ny):
                profile = n160_grf[i, j, :]
                lpi_val = compute_lpi_profile(profile, PGA=PGA)
                lpi_all[r, i, j] = lpi_val
                pliq_all[r, i, j] = 1.0 if lpi_val > 0.0 else 0.0

    lpi_mean = np.mean(lpi_all, axis=0)
    lpi_var = np.var(lpi_all, axis=0, ddof=1)
    lpi_p10 = np.percentile(lpi_all, 10, axis=0)
    lpi_p50 = np.percentile(lpi_all, 50, axis=0)
    lpi_p90 = np.percentile(lpi_all, 90, axis=0)
    pliq_mean = np.mean(pliq_all, axis=0)

    # DSI classes (Juang et al. 2005 thresholds)
    dsi_map = np.where(lpi_mean <= 5, 1,
                       np.where(lpi_mean <= 12, 2, 3))

    tag = f"PGA_{str(PGA).replace('.', '_')}"

    np.save(os.path.join(outdir, f"lpi_mean_{tag}.npy"), lpi_mean)
    np.save(os.path.join(outdir, f"lpi_var_{tag}.npy"), lpi_var)
    np.save(os.path.join(outdir, f"lpi_p10_{tag}.npy"), lpi_p10)
    np.save(os.path.join(outdir, f"lpi_p50_{tag}.npy"), lpi_p50)
    np.save(os.path.join(outdir, f"lpi_p90_{tag}.npy"), lpi_p90)
    np.save(os.path.join(outdir, f"pliq_mean_{tag}.npy"), pliq_mean)
    np.save(os.path.join(outdir, f"dsi_class_{tag}.npy"), dsi_map)

    print(f"✅ Monte Carlo LPI mapping completed for PGA={PGA:.3f} g.")


# =============================================================================
# 5. COMPARISON OF TWO PGA LEVELS (DD-3 vs DD-2)
# =============================================================================

def compare_two_pga_levels(
    PGA1: float,
    PGA2: float,
    outdir_base: str = "outputs_field_variance",
    outdir_cmp: str = "comparison_outputs",
):
    """
    Compare liquefaction hazard indicators between two PGA levels (PGA1 and PGA2).

    Loads previously saved maps for each PGA level and computes:
      - Difference in mean LPI
      - Difference in LPI variance
      - Difference in P(Liq)
      - DSI class transition matrix and class percentages.

    Outputs:
      - PNG maps of differences
      - NumPy arrays of differences
      - Text file summarizing DSI class transitions.
    """
    os.makedirs(outdir_cmp, exist_ok=True)

    tag1 = f"PGA_{str(PGA1).replace('.', '_')}"
    tag2 = f"PGA_{str(PGA2).replace('.', '_')}"

    lpi_mean_1 = np.load(os.path.join(outdir_base, f"lpi_mean_{tag1}.npy"))
    lpi_mean_2 = np.load(os.path.join(outdir_base, f"lpi_mean_{tag2}.npy"))
    lpi_var_1 = np.load(os.path.join(outdir_base, f"lpi_var_{tag1}.npy"))
    lpi_var_2 = np.load(os.path.join(outdir_base, f"lpi_var_{tag2}.npy"))
    pliq_1 = np.load(os.path.join(outdir_base, f"pliq_mean_{tag1}.npy"))
    pliq_2 = np.load(os.path.join(outdir_base, f"pliq_mean_{tag2}.npy"))
    dsi_1 = np.load(os.path.join(outdir_base, f"dsi_class_{tag1}.npy"))
    dsi_2 = np.load(os.path.join(outdir_base, f"dsi_class_{tag2}.npy"))

    diff_lpi = lpi_mean_2 - lpi_mean_1
    diff_var = lpi_var_2 - lpi_var_1
    diff_pliq = pliq_2 - pliq_1

    def plot_diff(data, title, fname, cmap="coolwarm", vmin=None, vmax=None):
        plt.figure(figsize=(7.6, 5.8), dpi=300)
        plt.contourf(x_vals, y_vals, data.T, cmap=cmap, levels=20, vmin=vmin, vmax=vmax)
        plt.colorbar(label=title)
        plt.xlabel("Easting [m]")
        plt.ylabel("Northing [m]")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir_cmp, fname), dpi=300)
        plt.close()

    plot_diff(diff_lpi,
              f"Change in Mean LPI ({PGA2:.3f} g - {PGA1:.3f} g)",
              "delta_lpi_mean.png",
              cmap="viridis")
    plot_diff(diff_var,
              "Change in LPI Variance",
              "delta_lpi_variance.png",
              cmap="coolwarm")
    plot_diff(diff_pliq,
              "Change in P[Liq]",
              "delta_pliq.png",
              cmap="YlOrRd",
              vmin=0.0,
              vmax=None)

    # DSI transition matrix
    transition_matrix = np.zeros((3, 3), dtype=int)
    for i in range(dsi_1.shape[0]):
        for j in range(dsi_1.shape[1]):
            from_class = int(dsi_1[i, j]) - 1
            to_class = int(dsi_2[i, j]) - 1
            if 0 <= from_class < 3 and 0 <= to_class < 3:
                transition_matrix[from_class, to_class] += 1

    def class_percent(dsi_map, class_id):
        return np.sum(dsi_map == class_id) / dsi_map.size * 100.0

    percent_table = []
    for c in [1, 2, 3]:
        pct_1 = class_percent(dsi_1, c)
        pct_2 = class_percent(dsi_2, c)
        percent_table.append((c, pct_1, pct_2, pct_2 - pct_1))

    np.save(os.path.join(outdir_cmp, "delta_lpi_mean.npy"), diff_lpi)
    np.save(os.path.join(outdir_cmp, "delta_lpi_var.npy"), diff_var)
    np.save(os.path.join(outdir_cmp, "delta_pliq.npy"), diff_pliq)
    np.save(os.path.join(outdir_cmp, "transition_matrix.npy"), transition_matrix)

    with open(os.path.join(outdir_cmp, "dsi_percent_change.txt"), "w") as f:
        f.write(f"DSI class transition from PGA={PGA1:.3f} g to {PGA2:.3f} g\n")
        f.write("Class | PGA1 (%) | PGA2 (%) | Change (%)\n")
        for row in percent_table:
            f.write(f"  {row[0]}    |   {row[1]:6.2f}   |   {row[2]:6.2f}   |  {row[3]:+6.2f}\n")

    print("✅ Comparison between the two PGA levels completed.")


# =============================================================================
# 6. EMPIRICAL FRAGILITY CURVES (GRF + MONTE CARLO)
# =============================================================================

def monte_carlo_fragility(
    PGA_levels,
    thresholds=(0.0, 5.0, 15.0, 30.0),
    n_real: int = N_REAL_FRAG_DEFAULT,
):
    """
    Construct empirical fragility curves for multiple LPI thresholds using
    GRF–Monte Carlo simulations.

    For each PGA level:
      - Generate n_real GRF realizations of N1,60f.
      - Compute LPI at all grid points.
      - Count exceedances for each LPI threshold.

    The fragility probability is defined as:
        P[LPI > threshold | PGA] = (# of exceedances) / (total number of grid points across all realizations)

    Returns
    -------
    np.ndarray
        Array of PGA levels (g).
    dict
        Mapping threshold -> exceedance probabilities for each PGA.
    """
    PGA_levels = np.asarray(PGA_levels, dtype=float)
    pliq_results = {th: [] for th in thresholds}

    for PGA in PGA_levels:
        print(f"🎯 Fragility analysis at PGA = {PGA:.3f} g")
        lpi_exceed_counts = {th: 0 for th in thresholds}
        total_points = nx * ny * n_real

        for r in range(n_real):
            n160_grf = generate_grf_field(seed=r)
            for i in range(nx):
                for j in range(ny):
                    profile = n160_grf[i, j, :]
                    lpi_val = compute_lpi_profile(profile, PGA=PGA)
                    for th in thresholds:
                        if lpi_val > th:
                            lpi_exceed_counts[th] += 1

        for th in thresholds:
            pliq = lpi_exceed_counts[th] / total_points
            pliq_results[th].append(pliq)
            print(f"    → P(LPI > {th:.0f}) = {pliq:.4f}")

    return PGA_levels, pliq_results


def plot_fragility_curves(
    PGA_levels,
    pliq_results,
    fname="fragility_thresholds_pyron.png",
):
    """
    Plot empirical fragility curves for multiple LPI thresholds.
    """
    PGA_levels = np.asarray(PGA_levels, dtype=float)
    plt.figure(figsize=(8, 6), dpi=300)
    for th, vals in pliq_results.items():
        plt.plot(PGA_levels, vals, marker="o", label=f"LPI > {th:g}")
    plt.xlabel("PGA (g)")
    plt.ylabel("Exceedance Probability")
    plt.title("Monte Carlo–GRF Based Fragility Curves")
    plt.grid(True, alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"✅ Fragility curves saved as: {fname}")


# =============================================================================
# 7. RISK DENSITY: FRAGILITY × SEISMIC HAZARD
# =============================================================================

def compute_risk_density(
    PGA_levels,
    pliq_for_threshold,
    lambda_pga,
    threshold_label="LPI > 15",
    fname="risk_density_pyron.png",
):
    """
    Compute and plot seismic risk density for a given LPI threshold:

        R(PGA) = P[Liq | PGA] · λ(PGA)

    where:
      - P[Liq | PGA] is the fragility-based exceedance probability for the chosen threshold.
      - λ(PGA) is the annual rate of exceedance from the seismic hazard curve.
    """
    PGA_levels = np.asarray(PGA_levels, dtype=float)
    pliq_for_threshold = np.asarray(pliq_for_threshold, dtype=float)
    lambda_pga = np.asarray(lambda_pga, dtype=float)

    risk_density = pliq_for_threshold * lambda_pga

    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(PGA_levels, risk_density, marker="o")
    plt.xlabel("PGA (g)")
    plt.ylabel("Risk Density R(PGA)")
    plt.title(f"Seismic Risk Density for {threshold_label}")
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

    print(f"✅ Risk density plot saved as: {fname}")
    return risk_density


# =============================================================================
# 8. EXAMPLE USAGE (CAN BE COMMENTED OUT IF NOT NEEDED)
# =============================================================================

if __name__ == "__main__":
    """
    Example workflow (can be adapted or commented out).
    The following steps illustrate how the engine can be used to reproduce
    the main analyses in the manuscript:

    1. Generate LPI and P(Liq) maps for two design PGA levels (DD-3 and DD-2).
    2. Compare these two levels and compute DSI class transitions.
    3. Compute empirical fragility curves for multiple LPI thresholds.
    4. (Optional) Combine fragility with a user-provided hazard curve to obtain risk density.
    """

    # Design PGA levels (example: DD-3 and DD-2)
    PGA_DD3 = 0.174
    PGA_DD2 = 0.453

    # 1) Monte Carlo LPI mapping for DD-3 and DD-2
    monte_carlo_lpi_for_pga(PGA=PGA_DD3, n_real=50,
                             outdir="outputs_field_variance")
    monte_carlo_lpi_for_pga(PGA=PGA_DD2, n_real=50,
                             outdir="outputs_field_variance")

    # 2) Compare the two PGA levels (produces difference maps and DSI transitions)
    compare_two_pga_levels(PGA1=PGA_DD3, PGA2=PGA_DD2,
                           outdir_base="outputs_field_variance",
                           outdir_cmp="comparison_outputs")

    # 3) Example fragility analysis for a set of PGA values
    PGA_levels_example = np.linspace(0.10, 0.50, 10)
    thresholds_example = (0.0, 5.0, 15.0, 30.0)
    PGA_levels_example, pliq_results_example = monte_carlo_fragility(
        PGA_levels_example,
        thresholds=thresholds_example,
        n_real=20
    )
    plot_fragility_curves(PGA_levels_example, pliq_results_example,
                          fname="fragility_thresholds_pyron.png")

    # 4) Example risk density calculation (hazard curve must be provided by the user)
    # lambda_dummy = 1e-3 * np.exp(-PGA_levels_example / 0.2)  # placeholder
    # risk = compute_risk_density(
    #     PGA_levels_example,
    #     pliq_for_threshold=pliq_results_example[15.0],
    #     lambda_pga=lambda_dummy,
    #     threshold_label="LPI > 15",
    #     fname="risk_density_pyron.png"
    # )

    print("✅ Example run of the PyRön engine completed.")  
