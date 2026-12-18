"""Global fitting analysis of the reaction mixture (Fig. 4, Extended Data Fig. 2, Extended Data Table 3).

Sequential model PC -> I1rxn -> I2rxn -> (decay). The PC and I1rxn structures are fixed at the values from the
100 ps analysis (Extended Data Table 2c); the I2rxn structure (Au-Au-Br framework retained), the two time constants
and the scaling factor are optimized. tau_1 is in ns and tau_2 in microseconds.
Expected result (Extended Data Table 3): I2rxn Au-Au = 2.771 A, Au-Br = 3.04 and 3.15 A, tau_1 = 9.24 ns.
The result can depend on the initial values; the values below start near the reported solution.
"""
import os
import sys
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
import numpy as np
from datetime import datetime
from trxl.global_fit.reaction_mixture.model import GlobalFit

RETAIN_BR = True   # False: Br dissociates from I2rxn (see edfig4_br_dissociation_gfa.py)

DATA = os.path.join(REPO, "data", "trxl")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

start_time = datetime.now()

# time delays in ns (-100 ps and 100 ps - 1 us)
t_delay = [-0.1, 0.1, 0.178, 0.316, 0.562, 1.0, 1.78, 3.16, 5.62, 10.0, 17.8, 31.6, 56.2, 100.0, 178.0, 316.0, 562.0, 1000.0]

c_solv_p_init = [3.00000000e-01, 2.67691001e-01, 3.33524931e-01, 2.41918047e-01,
                 3.01153113e-01, 2.90046087e-01, 2.74116456e-01, 3.50456100e-01,
                 2.10639009e-01, 1.58592793e-01, 1.90703376e-01, 1.32362186e-01,
                 8.83372018e-03, 1.51396454e-08, 7.24906570e-03, 1.84388653e-01,
                 2.69995358e-01, 2.84372248e-01]
c_solv_t_init = [3.00000000e-01, 4.73536538e-02, 4.73219621e-02, 3.54153701e-06,
                 6.15766898e-03, 3.06141561e-08, 5.60483637e-03, 1.53469578e-06,
                 1.62664366e-02, 2.85209147e-05, 2.07593864e-02, 7.79356020e-03,
                 3.98576632e-02, 7.62878176e-02, 1.05273346e-01, 1.05705816e-01,
                 1.59602072e-01, 2.00260969e-01]

exp_dir = os.path.join(DATA, "reaction_mixture") + os.sep
Analysis = GlobalFit(os.path.join(DATA, "q.npy"), t_delay, exp_dir, exp_dir, q_start=2, q_end=8.5)
Analysis.retain_br = RETAIN_BR
Analysis.set_atom("Au1+", "Br")
Analysis.set_heating(os.path.join(DATA, "heating_p.npy"), os.path.join(DATA, "heating_t.npy"))
Analysis.set_plot_time_delay(-3, 1001)

# PC (r1) and I1rxn (r2): fixed at the 100 ps results
Analysis.set_parameters(param_name="r1_Au_Au", init_val=2.91963, left_limit=2.80, right_limit=3.3, is_fixed=True, global_param=True)
Analysis.set_parameters(param_name="r1_Au1_Br", init_val=2.88543, left_limit=2.8, right_limit=3.3, is_fixed=True, global_param=True)
Analysis.set_parameters(param_name="r1_Au2_Br", init_val=3.85206, left_limit=3.7, right_limit=5.0, is_fixed=True, global_param=True)
Analysis.set_parameters(param_name="r2_Au_Au", init_val=2.68768, left_limit=2.65, right_limit=2.75, is_fixed=True, global_param=True)
Analysis.set_parameters(param_name="r2_Au1_Br", init_val=2.70144, left_limit=2.65, right_limit=2.75, is_fixed=True, global_param=True)
Analysis.set_parameters(param_name="r2_Au2_Br", init_val=2.70136, left_limit=2.65, right_limit=2.75, is_fixed=True, global_param=True)
# I2rxn (r3): optimized
Analysis.set_parameters(param_name="r3_Au_Au", init_val=2.76, left_limit=2.65, right_limit=2.85, is_fixed=False, global_param=True)
if RETAIN_BR:
    Analysis.set_parameters(param_name="r3_Au1_Br", init_val=3.11489, left_limit=2.8, right_limit=3.2, is_fixed=False, global_param=True)
    Analysis.set_parameters(param_name="r3_Au2_Br", init_val=3.06541, left_limit=2.8, right_limit=3.2, is_fixed=False, global_param=True)

Analysis.set_parameters(param_name="tau_1", init_val=9.18850, left_limit=1, right_limit=None, is_fixed=False, max_oom=2, min_oom=-2, global_param=True)
Analysis.set_parameters(param_name="tau_2", init_val=5041, left_limit=1, right_limit=None, is_fixed=False, max_oom=2, min_oom=-2, global_param=True)
Analysis.set_parameters(param_name="A_div1E9", init_val=0.356070, left_limit=0, right_limit=None, is_fixed=False, max_oom=1, min_oom=-3, global_param=True)

# local (time-dependent) solvent heating coefficients
Analysis.set_parameters(param_name="c_solv_p", init_val=c_solv_p_init, left_limit=0, right_limit=None, is_fixed=False, max_oom=1, min_oom=-2, global_param=False)
Analysis.set_parameters(param_name="c_solv_t", init_val=c_solv_t_init, left_limit=0, right_limit=None, is_fixed=False, max_oom=1, min_oom=-2, global_param=False)

Analysis.random_initial_fit_2d(random_try_num=1, log_print_per_try=1, plot_min_chi_square=False,
                               plot_fit_results=True, plot_local_params=True, save_chi_sq=True)

print("it took ", datetime.now() - start_time)

tag = "br_retained" if RETAIN_BR else "br_dissociated"
np.savetxt(os.path.join(OUT, f"fig4_reaction_mixture_{tag}_best_fit_qdS.csv"), np.transpose(Analysis.best_qdS_save),
           delimiter=",", fmt="%3.8e", header="rows: q (1/A); columns: time delay (ns), first row/column are axes")
with open(os.path.join(OUT, f"fig4_reaction_mixture_{tag}_params.txt"), "w") as fp:
    fp.write(f"best chi square : {Analysis.best_chi_square_save:.8e}\n")
    for name, val, err in zip(Analysis.global_param_names, Analysis.best_global_params_save, Analysis.best_global_params_error_save):
        fp.write(f"{name}\t{val}\t{err}\n")
