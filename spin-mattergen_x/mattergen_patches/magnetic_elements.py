"""Which elements may carry a spin label. The ONE place to edit this list.

Used by data_pipeline/02 (labels), SpinCrystalDataset (cache check) and SpinGemNetTDenoiser
(the model constraint; the list is also written into the run's config.yaml).
Every element not listed here has p(spin up) = p(spin down) = 0 by construction.
"""

MAGNETIC_ELEMENTS: tuple[int, ...] = (
    22, 23, 24, 25, 26, 27, 28, 29,      # 3d: Ti V Cr Mn Fe Co Ni Cu
    41, 42, 43, 44, 45, 46, 47,          # 4d: Nb Mo Tc Ru Rh Pd Ag
    73, 74, 75, 76, 77, 78,              # 5d: Ta W Re Os Ir Pt
    58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70,  # 4f: Ce .. Yb
    92, 93, 94,                          # 5f: U Np Pu
)
