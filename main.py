from model import run_case
import numpy as np
import matplotlib.pyplot as plt
from physics import compute_fopt_slope, compute_snr_threshold, mc_delta_rho


def step1_bisection():
    r_min = 10.0
    r_max = 30.0
    k = 0.0
    u_k = 0.0

    while abs(k - 1.0) > u_k : #stop when k_infinity is within one standard deviation of 1
        r_mid = (r_min + r_max) / 2
        k, u_k = run_case(r_mid, with_tallies=False)

        if k > 1.0:
            r_min = r_mid
        else:
            r_max = r_mid

    print("Critical ratio found:", round(r_mid, 4)) 
    return r_mid


def step2_reference(r_c): #computes reference data
    ref_data = run_case(r_c, with_tallies=True)
    res_fopt = compute_fopt_slope(ref_data)
    noise, delta_min = compute_snr_threshold(ref_data["u_k"], ref_data["k_eff"], res_fopt["alpha"])

    print("reference data computed")
    print("k_eff(0) =", round(ref_data["k_eff"], 5), "+/-", round(ref_data["u_k"], 5))
    print("Adjoint flux =", np.round(res_fopt["phi_adj"], 3))
    print("Threshold delta_min =", round(delta_min, 6))
    return ref_data, res_fopt


def step3_sweep(r_c, ref_data, res_fopt):
    print("start of sweep:")
    # 30 delta values on a logarithmic scale from 1e-4 to 1.0
    deltas = np.logspace(-4, 0, 30)

    k_ref = ref_data["k_eff"]
    u_k_ref = ref_data["u_k"]
    alpha = res_fopt["alpha"]

    drho_mc = []
    u_drho_mc = []
    drho_fopt = []
    snr = []

    for delta in deltas:
        # Perturbation: N_238(delta) = (1 + delta) * N_238(0) -> r(delta) = (1 + delta) * r_c
        r_pert = r_c * (1.0 + delta)
        k_pert, u_k_pert = run_case(r_pert, with_tallies=False)

        # Monte Carlo reactivity and propagated uncertainty (Eq. 10)
        d_mc, u_mc = mc_delta_rho(k_pert, u_k_pert, k_ref, u_k_ref)

        # Linear FOPT prediction (Eq. 8) and signal-to-noise ratio (Eq. 11)
        d_fopt = alpha * delta
        snr_ratio = abs(d_fopt) / u_mc

        drho_mc.append(d_mc)
        u_drho_mc.append(u_mc)
        drho_fopt.append(d_fopt)
        snr.append(snr_ratio)

        print("delta =", round(delta, 5), "| MC =", round(d_mc * 1e5, 1), "+/-", round(u_mc * 1e5, 1), "pcm | FOPT =", round(d_fopt * 1e5, 1), "pcm")

    results = {
        "deltas": deltas,
        "drho_mc": np.array(drho_mc),
        "u_drho_mc": np.array(u_drho_mc),
        "drho_fopt": np.array(drho_fopt),
        "snr": np.array(snr),
    }
    return results


def step4_plots(res, ref_data, res_fopt):
    alpha = res_fopt["alpha"]
    noise, delta_min = compute_snr_threshold(ref_data["u_k"], ref_data["k_eff"], alpha) #threshold defined from the reference configuration

    deltas = res["deltas"]
    drho_mc = np.array(res["drho_mc"]) * 1e5      # in pcm
    u_mc = np.array(res["u_drho_mc"]) * 1e5       # in pcm
    drho_fopt = np.array(res["drho_fopt"]) * 1e5  # in pcm
    rel_err = np.abs(drho_mc - drho_fopt) / np.abs(drho_mc) * 100  # in %
    noise_pcm = noise * 1e5

    m_zoom = deltas <= 2e-2
    m_large = deltas >= 2.5e-3
    m_err = deltas >= 1.3e-3

    # Figure 1: FOPT vs OpenMC comparison (2 subplots)
    plt.figure(figsize=(12, 5))

    # 1. Left: zoom on small perturbations
    plt.subplot(1, 2, 1)
    plt.axhspan(-noise_pcm, noise_pcm, color="gray", alpha=0.2, label="MC noise (±" + str(round(noise_pcm)) + " pcm)")
    plt.axhline(0, color="black", linestyle=":")
    plt.axvline(delta_min, color="green", linestyle=":", label="Threshold SNR = 1")
    plt.semilogx(deltas[m_zoom], drho_fopt[m_zoom], "--", color="red", label="FOPT (1st order)")
    plt.errorbar(deltas[m_zoom], drho_mc[m_zoom], yerr=u_mc[m_zoom], fmt="o", capsize=3, label="OpenMC")
    plt.xlabel("Relative perturbation δ")
    plt.ylabel("Reactivity variation Δρ (pcm)")
    plt.title("Small perturbations (noise floor)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()

    # 2. Right: large perturbations up to delta = 1
    plt.subplot(1, 2, 2)
    plt.semilogx(deltas[m_large], drho_fopt[m_large], "--", color="red", label="FOPT (1st order)")
    plt.errorbar(deltas[m_large], drho_mc[m_large], yerr=u_mc[m_large], fmt="o", capsize=3, label="OpenMC")
    plt.xlabel("Relative perturbation δ")
    plt.ylabel("Reactivity variation Δρ (pcm)")
    plt.title("Large perturbations (non-linear effects)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig("fopt_mc_comparison.png", dpi=300)
    plt.close()

    # Figure 2: Relative difference in % 
    plt.figure(figsize=(8, 5))
    plt.semilogx(deltas[m_err], rel_err[m_err], "s-")
    plt.xlabel("Relative perturbation δ")
    plt.ylabel("Relative difference (%)")
    plt.title("Relative difference between FOPT and OpenMC")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("relative_difference_non_linearity.png", dpi=300)
    plt.close()

    # Figure 3: Physical decomposition of the FOPT slope alpha
    terms = ["Fast fission", "Absorption", "Slowing-down", "Total α"]
    values = [
        res_fopt["alpha_fiss"] * 1e5,
        res_fopt["alpha_abs"] * 1e5,
        res_fopt["alpha_scat"] * 1e5,
        res_fopt["alpha"] * 1e5,
    ]
    colors = ["tab:green", "tab:red", "tab:orange", "#1f4e78"]

    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar(terms, values, color=colors, width=0.55)
    plt.axhline(0, color="black", linewidth=0.9)
    plt.ylabel("Contribution to slope α (pcm)")
    plt.title("Physical decomposition of FOPT sensitivity")
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, values):
        offset = 1800 if val >= 0 else -3800
        plt.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.0f}", ha="center", fontsize=9.5)

    plt.ylim(-63000, 38000)
    plt.tight_layout()
    plt.savefig("alpha_decomposition.png", dpi=300)
    plt.close()