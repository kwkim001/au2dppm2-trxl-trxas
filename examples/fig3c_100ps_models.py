"""100 ps structural analysis of the reaction mixture (Fig. 3c and Extended Data Table 2).

Fits the 100 ps qDeltaS curve of the reaction mixture with three structural models and prints the optimized
distances and the reduced chi^2 of each model:
  (a) no preassociation (Au-Au), (b) catalyst-DIPEA (Au-Au-N), (c) catalyst-substrate (Au-Au-Br).
Model (c) gives the lowest reduced chi^2 (Extended Data Table 2).
"""
import os
import sys
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from trxl.fit_100ps import StructureFit100ps

DATA = os.path.join(REPO, "data", "trxl")

fit = StructureFit100ps()
fit.load_npy_data(DATA, sample="reaction_mixture", delay="0.1")
fit.F_Au_q_calc()
fit.F_Br_q_calc()
fit.F_N_q_calc()

fit.fit_model_a()
fit.fit_model_b()
fit.fit_model_c()
