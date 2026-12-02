import numpy as np
import openmc

# 
# Nuclear data configuration
openmc.config["cross_sections"] = (
    "/root/openmc_projects/openmc_data/endfb-viii.1-hdf5/cross_sections.xml"
)

# Physical constants of the reference system
N_U235 = 0.0025  # Constant atomic density of U-235 [at/(b·cm)]
E_CUT = 1.0e6    # Two-group cutoff threshold: 1.0 MeV [eV]

def build_base_model(ratio_r, seed=1):
    """
    Builds the material, the 0D reflective geometry, and the MC settings
    for a given atomic ratio r = N_U238 / N_U235 
    """
    # 1. Homogeneous binary U-235 / U-238 medium at 293.6 K
    fuel = openmc.Material()
    fuel.set_density("sum") #sum of individual densities
    fuel.temperature = 293.6
    fuel.add_nuclide("U235", N_U235)
    fuel.add_nuclide("U238", ratio_r * N_U235)

    # 2. Cubic box surrounded by reflective boundaries (0D infinite medium without leakage)
    box = openmc.model.RectangularParallelepiped(
    -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, boundary_type="reflective")
    cell = openmc.Cell(fill=fuel, region=-box)
    geom = openmc.Geometry([cell])

    # 3. Monte Carlo simulation settings
    settings = openmc.Settings()
    settings.particles = 120000
    settings.inactive = 25
    settings.batches = 150
    settings.seed = seed

    return geom, openmc.Materials([fuel]), settings


def build_tallies():

    tallies = openmc.Tallies()

    # Incoming and outgoing energy filters (bounds in eV) and sorting into two energy groups
    efilt = openmc.EnergyFilter([1e-5, E_CUT, 2.0e7]) #sorting rule on incoming energy
    efilt_out = openmc.EnergyoutFilter([1e-5, E_CUT, 2.0e7]) #sorting rule on outgoing energy

    # 1. Group-integrated flux (Phi_g)
    t_flux = openmc.Tally(name="flux")
    t_flux.filters = [efilt]
    t_flux.scores = ["flux"] #gives flux per incoming energy group

    # 2. Absorption and fission production reaction rates (incoming energy)
    t_rx = openmc.Tally(name="rx")
    t_rx.filters = [efilt]
    t_rx.nuclides = ["U235", "U238"]
    t_rx.scores = ["absorption", "nu-fission"] 

    # 3. Scattering transfer tally (slowing-down matrix g -> g')
    t_scat = openmc.Tally(name="scat")
    t_scat.filters = [efilt, efilt_out]
    t_scat.nuclides = ["U235", "U238"]
    t_scat.scores = ["nu-scatter"]
    """
    Crossing [efilt, efilt_out] generates a 2x2 array per isotope,
    where entry [1, 0] represents the reaction rate
    associated with neutrons that have both
    an incoming energy in the high interval [1 MeV, 20 MeV] (group 1)
    and an outgoing energy in the low interval [1e-5 eV, 1 MeV] (group 2), which
    directly gives the slowing-down rate R_{1->2}^{(i)} when
    divided by the group 1 flux.
    """
    # 4. Fission emission spectrum (outgoing energy only)
    t_chi = openmc.Tally(name="chi")
    t_chi.filters = [efilt_out]
    t_chi.scores = ["nu-fission"] #fission neutron production rate born in each group

    tallies.extend([t_flux, t_rx, t_scat, t_chi])
    return tallies


def run_case(ratio_r, seed=1, with_tallies=False): #keep seed=1 for reproducibility
    """
    Runs an OpenMC simulation for a given atomic ratio r.
    If with_tallies=True, also condenses the 2-group cross-sections
    around Ec = 1.0 MeV according to Equation (2)
    """
    geom, mats, settings = build_base_model(ratio_r, seed=seed)

    if with_tallies:
        model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=build_tallies())
    else:
        model = openmc.Model(geometry=geom, materials=mats, settings=settings)

    sp_path = model.run(output=False) #returns the path to the HDF5 results file

    with openmc.StatePoint(sp_path) as sp: #ensures closure of the HDF5 file after reading
        k_eff = float(sp.keff.nominal_value)
        u_k = float(sp.keff.std_dev)

        if not with_tallies:
            return k_eff, u_k

        # Extraction and reordering (OpenMC: index 0 = low, index 1 = high)
        """
        .mean returns by default a 3D array of shape 
        (total_number_of_bins, number_of_nuclides, number_of_scores)
        """
        flux_raw = sp.get_tally(name="flux").mean.ravel() #retrieves [phi_1,phi_2]
        phi_1, phi_2 = float(flux_raw[1]), float(flux_raw[0]) #re-indexing of indices
        phi = np.array([phi_1, phi_2])

        # Normalized fission spectrum chi_1 + chi_2 = 1
        chi_raw = sp.get_tally(name="chi").mean.ravel()
        chi_1, chi_2 = float(chi_raw[1]), float(chi_raw[0]) 
        chi = np.array([chi_1, chi_2]) / (chi_1 + chi_2) #normalize the fission neutron production rate to obtain the emission spectrum

        # Reaction rates per isotope
        rx_mean = sp.get_tally(name="rx").mean
        # Transfer rates: shape (2 groups in, 2 groups out, 2 isotopes)
        scat_mean = sp.get_tally(name="scat").mean.reshape((2, 2, 2))

        # Condensation into macroscopic cross-sections (Equation 2: Sigma = R / Phi_g)
        data = {
            "k_eff": k_eff,
            "u_k": u_k,
            "phi": phi,
            "chi": chi,
        }

        for idx, nuc in enumerate(["U235", "U238"]): #iterates over nuclide indices and nuclides
            # Energy index: 1 -> Group 1 (> 1 MeV), 0 -> Group 2 (<= 1 MeV)
            # Score: 0 -> "absorption", 1 -> "nu-fission"
           
           # extraction of reaction and transfer rates
            R_a1 = rx_mean[1, idx, 0]
            R_a2 = rx_mean[0, idx, 0]
            R_nuf1 = rx_mean[1, idx, 1]
            R_nuf2 = rx_mean[0, idx, 1]
            R_12 = scat_mean[1, 0, idx]

            #Condensation into macroscopic cross-sections (Sigma = R / Phi_g)
            sig_a1 = R_a1 / phi_1
            sig_a2 = R_a2 / phi_2
            nusig_f1 = R_nuf1 / phi_1
            nusig_f2 = R_nuf2 / phi_2
            sig_12 = R_12 / phi_1

            data[nuc] = {
                "sig_a": np.array([sig_a1, sig_a2]),
                "nusig_f": np.array([nusig_f1, nusig_f2]),
                "sig_12": float(sig_12),
            }

        return data


"""
data = {
    "k_eff": float,                   # Nominal effective multiplication factor
    "u_k": float,                     # Statistical standard deviation on k_eff
    "phi": np.array([phi_1, phi_2]),  # Integrated flux [Group 1 (> 1 MeV), Group 2 (<= 1 MeV)]
    "chi": np.array([chi_1, chi_2]),  # Normalized fission emission spectrum [chi_1, chi_2]
    
    "U235": {
        "sig_a": np.array([sig_a1, sig_a2]),       # Macroscopic absorption cross-section [cm^-1]
        "nusig_f": np.array([nusig_f1, nusig_f2]), # Fission production [cm^-1]
        "sig_12": float,                           # Slowing-down Group 1 -> Group 2 [cm^-1]
    },
    
    "U238": {
        "sig_a": np.array([sig_a1, sig_a2]),       # Macroscopic absorption cross-section [cm^-1]
        "nusig_f": np.array([nusig_f1, nusig_f2]), # Fission production [cm^-1]
        "sig_12": float,                           # Slowing-down Group 1 -> Group 2 [cm^-1]
    },
}
"""