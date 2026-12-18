"""Contribution of the Au-P pairs to the 100 ps signal of the catalyst-only solution
(Supplementary Fig. 11 and Supplementary Table 1).

Fits the 100 ps qDeltaS curve of the catalyst-only solution with Au-Au and Au-P pair terms and separates the
fitted curve into its Au-Au, Au-P and solvent heating components (saved as a CSV file).
"""
import os
import sys
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from trxl.fit_ligand_contribution import LigandContributionFit

DATA = os.path.join(REPO, "data", "trxl")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

fit = LigandContributionFit()
fit.load_npy_data(DATA, delay="0.1")
fit.F_Au_q_calc()
fit.F_P_q_calc()
fit.fit(save_csv_path=os.path.join(OUT, "suppfig11_au_p_components.csv"))
