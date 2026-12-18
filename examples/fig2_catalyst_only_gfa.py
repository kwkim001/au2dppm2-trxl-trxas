"""Global fitting analysis of the catalyst-only solution (Fig. 2, Extended Data Fig. 1, Extended Data Table 1).

Model: ground state (Au-Au distance r1) -> excited state (Au-Au distance r2) formed within 100 ps,
which recovers to the ground state with a single time constant tau_1 (ns).
Expected result (Extended Data Table 1): r1 = 2.980 +/- 0.006 A, r2 = 2.709 +/- 0.006 A, tau = 51.4 +/- 1.4 ns.
"""
import os
import sys
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
import numpy as np
from datetime import datetime
from trxl.global_fit.catalyst_only.model import GlobalFit

DATA = os.path.join(REPO, "data", "trxl")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

start_time = datetime.now()

# time delays in ns (100 ps - 1 us)
t_delay = [0.1, 0.178, 0.316, 0.562, 1.0, 1.78, 3.16, 5.62, 10.0, 17.8, 31.6, 56.2, 100.0, 178.0, 316.0, 562.0, 1000.0]

exp_dir = os.path.join(DATA, "catalyst_only") + os.sep
Analysis = GlobalFit(os.path.join(DATA, "q.npy"), t_delay, exp_dir, exp_dir, q_start=2, q_end=8.5)
Analysis.set_atom("Au1+")
Analysis.set_heating(os.path.join(DATA, "heating_p.npy"), os.path.join(DATA, "heating_t.npy"))
Analysis.set_plot_time_delay(-3, 1001)

# global parameters
Analysis.set_parameters(param_name="r1_Au_Au", init_val=2.98, left_limit=2.95, right_limit=3.1, is_fixed=False, global_param=True)
Analysis.set_parameters(param_name="r2_Au_Au", init_val=2.71, left_limit=2.65, right_limit=2.8, is_fixed=False, max_oom=1, min_oom=0, global_param=True)
Analysis.set_parameters(param_name="tau_1", init_val=250, left_limit=20, right_limit=500, is_fixed=False, max_oom=2, min_oom=-2, global_param=True)
Analysis.set_parameters(param_name="A_div1E9", init_val=1.77, left_limit=0, right_limit=None, is_fixed=False, max_oom=1, min_oom=-3, global_param=True)

# local (time-dependent) solvent heating coefficients
Analysis.set_parameters(param_name="c_solv_p", init_val=0.8, left_limit=0, right_limit=None, is_fixed=False, max_oom=1, min_oom=-2, global_param=False)
Analysis.set_parameters(param_name="c_solv_t", init_val=0.4, left_limit=0, right_limit=None, is_fixed=False, max_oom=1, min_oom=-2, global_param=False)

Analysis.random_initial_fit_2d(random_try_num=1, log_print_per_try=1, plot_min_chi_square=False,
                               plot_fit_results=True, plot_local_params=True, save_chi_sq=True)

print("it took ", datetime.now() - start_time)

# best-fit curves: first row = q, first column = time delay (ns)
np.savetxt(os.path.join(OUT, "fig2_catalyst_only_best_fit_qdS.csv"), np.transpose(Analysis.best_qdS_save),
           delimiter=",", fmt="%3.8e", header="rows: q (1/A); columns: time delay (ns), first row/column are axes")
