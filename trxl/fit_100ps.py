"""Structural analysis of the 100 ps difference scattering curve of the reaction mixture (Fig. 3c and
Extended Data Table 2).

Three structural models are compared:
  (a) no preassociation  : Au-Au framework                           -> fit_model_a()
  (b) catalyst-DIPEA     : Au-Au-N framework (N lone pair of DIPEA)  -> fit_model_b()
  (c) catalyst-substrate : Au-Au-Br framework (Br of the substrate)  -> fit_model_c()
In each model the ground-state (r1_*) and excited-state (r2_*) structures are optimized together with the
solute scaling factor and the two solvent heating coefficients.
"""
import os
import numpy as np
from matplotlib import pyplot as plt
from iminuit import Minuit
from iminuit.cost import LeastSquares


class StructureFit100ps:
    q_val = None
    exp_qdSerr = None
    exp_qdS = None
    qdS_cage = None
    qdS_heating_p = None
    qdS_heating_t = None
    qdS_solute = None
    c_sltNcg = None
    c_solvent_p = None
    c_solvent_t = None
    F_Au_q = None
    F_Br_q = None
    F_N_q = None

    def load_npy_data(self, data_dir, sample="reaction_mixture", delay="0.1"):
        """data_dir: path to data/trxl ; delay: time delay label in ns (0.1 = 100 ps)."""
        q_val = np.load(os.path.join(data_dir, "q.npy"))
        exp_dS = np.load(os.path.join(data_dir, sample, f"{delay}_avg_diff.npy"))
        exp_dSerr = np.load(os.path.join(data_dir, sample, f"{delay}_stderr_diff.npy"))
        dS_solvent_p = np.load(os.path.join(data_dir, "heating_p.npy"))
        dS_solvent_t = np.load(os.path.join(data_dir, "heating_t.npy"))

        # Cut over 8.5 \AA^{-1} & under 2 \AA^{-1}
        cut_idx_above = np.where(q_val > 8.5)
        cut_idx_below = np.where(q_val < 2)
        cut_idx = np.append(cut_idx_below, cut_idx_above)
        #####################

        # Setting Values
        self.q_val = np.delete(q_val, cut_idx)
        self.exp_qdS = np.delete(q_val * exp_dS, cut_idx)
        self.exp_qdSerr = np.delete(q_val * exp_dSerr, cut_idx)
        self.qdS_heating_p = np.delete(q_val * dS_solvent_p, cut_idx)
        self.qdS_heating_t = np.delete(q_val * dS_solvent_t, cut_idx)
        self.qdS_cage = np.zeros(len(self.q_val))
        #####################


    def calc_qdS_1(self, q, r1_Au_Au, r2_Au_Au, c_sltNcg, c_solvent_p, c_solvent_t):
        # Model (a): no preassociation, Au-Au framework
        S_i = 0
        S_f = 0

        # Initial Structure
        S_i += self.F_Au_q ** 2 * (np.sin(q * r1_Au_Au) / (q * r1_Au_Au))
        # Final Structure
        S_f += self.F_Au_q ** 2 * (np.sin(q * r2_Au_Au) / (q * r2_Au_Au ))

        self.qdS_solute = q * (S_f - S_i)

        qdS = (c_sltNcg / (10 ** 9)) * (self.qdS_solute + self.qdS_cage) + c_solvent_p * self.qdS_heating_p + c_solvent_t * self.qdS_heating_t

        self.c_sltNcg = c_sltNcg
        self.c_solvent_p = c_solvent_p
        self.c_solvent_t = c_solvent_t

        return qdS

    def calc_qdS_2(self, q, r1_Au_Au, r1_Au1_Br, r1_Au2_Br, r2_Au_Au, r2_Au1_Br, r2_Au2_Br, c_sltNcg, c_solvent_p, c_solvent_t):
        # Model (c): catalyst-substrate preassociation, Au-Au-Br framework
        # Initial Structure
        S_i = self.F_Au_q ** 2 * (2 + np.sin(q * r1_Au_Au) / (q * r1_Au_Au)) + self.F_Au_q * self.F_Br_q * (
                np.sin(q * r1_Au1_Br) / (q * r1_Au1_Br) + np.sin(q * r1_Au2_Br) / (q * r1_Au2_Br)) + self.F_Br_q ** 2

        # Final Structure
        # Au-Au Contribution
        S_f = self.F_Au_q ** 2 * (2 + np.sin(q * r2_Au_Au) / (q * r2_Au_Au)) + self.F_Au_q * self.F_Br_q * (
                np.sin(q * r2_Au1_Br) / (q * r2_Au1_Br) + np.sin(q * r2_Au2_Br) / (q * r2_Au2_Br)) + self.F_Br_q ** 2


        self.qdS_solute = q * (S_f - S_i)

        qdS = (c_sltNcg / 1E9) * (self.qdS_solute + self.qdS_cage) + c_solvent_p * self.qdS_heating_p + c_solvent_t * self.qdS_heating_t

        self.c_sltNcg = c_sltNcg
        self.c_solvent_p = c_solvent_p
        self.c_solvent_t = c_solvent_t

        return qdS

    def calc_qdS_3(self, q, r1_Au_Au, r1_Au1_N, r1_Au2_N, r2_Au_Au, r2_Au1_N, r2_Au2_N, c_sltNcg, c_solvent_p, c_solvent_t):
        # Model (b): catalyst-DIPEA preassociation, Au-Au-N framework
        # Initial Structure
        S_i = self.F_Au_q ** 2 * (2 + np.sin(q * r1_Au_Au) / (q * r1_Au_Au)) + self.F_Au_q * self.F_N_q * (
                np.sin(q * r1_Au1_N) / (q * r1_Au1_N) + np.sin(q * r1_Au2_N) / (q * r1_Au2_N)) + self.F_N_q ** 2

        # Final Structure
        # Au-Au Contribution
        S_f = self.F_Au_q ** 2 * (2 + np.sin(q * r2_Au_Au) / (q * r2_Au_Au)) + self.F_Au_q * self.F_N_q * (
                np.sin(q * r2_Au1_N) / (q * r2_Au1_N) + np.sin(q * r2_Au2_N) / (q * r2_Au2_N)) +self.F_N_q ** 2


        self.qdS_solute = q * (S_f - S_i)

        qdS = (c_sltNcg / 1E8) * (self.qdS_solute + self.qdS_cage) + c_solvent_p * self.qdS_heating_p + c_solvent_t * self.qdS_heating_t

        self.c_sltNcg = c_sltNcg
        self.c_solvent_p = c_solvent_p
        self.c_solvent_t = c_solvent_t

        return qdS

    def F_Au_q_calc(self):
        a = [28.0109, 17.8204, 14.3359, 6.5877]
        b = [1.35321, 7.7395, 0.356752, 26.4043]
        c = 11.2299

        s_val_sq = np.square(self.q_val / (4 * np.pi))

        F_Au_q = np.zeros(len(self.q_val))
        for i in range(4):
            F_Au_q += a[i] * np.exp(-b[i] * s_val_sq)
        F_Au_q += c

        self.F_Au_q = F_Au_q


    def F_Br_q_calc(self):
        a = [17.1819, 5.2358, 5.6377, 3.9851]
        b = [2.1723, 16.5796, 0.2609, 41.4328]
        c = 2.9557

        s_val_sq = np.square(self.q_val / (4 * np.pi))

        F_Br_q = np.zeros(len(self.q_val))
        for i in range(4):
            F_Br_q += a[i] * np.exp(-b[i] * s_val_sq)
        F_Br_q += c

        self.F_Br_q = F_Br_q

    def F_N_q_calc(self):
        a = [11.89378, 3.277479, 1.858092, 0.858927, 0.912985]
        b = [0.000158, 10.232723, 30.34469, 0.656065, 0.217287]
        c = -11.804902

        s_val_sq = np.square(self.q_val / (4 * np.pi))

        F_N_q = np.zeros(len(self.q_val))
        for i in range(5):
            F_N_q += a[i] * np.exp(-b[i] * s_val_sq)
        F_N_q += c

        self.F_N_q = F_N_q

    def _report(self, m, calc, label):
        n_q = len(self.q_val)
        red_chi_sq = m.fval / (n_q - m.nfit - 1)
        print(f"\n=== {label} ===")
        for p, v, e in zip(m.parameters, m.values, m.errors):
            print(f"{p:>12s} = {v:.5f} +/- {e:.5f}")
        print(f"reduced chi^2 = {red_chi_sq:.3f}  (N = {n_q}, free parameters = {m.nfit})")

        fit_curve = calc(self.q_val, *m.values)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(self.q_val, self.exp_qdS, self.exp_qdSerr, fmt=".", color='k', ecolor='k', alpha=0.4, label="experiment (100 ps)")
        ax.plot(self.q_val, fit_curve, color='r', linewidth=2, label="fit")
        offset = 2 * np.max(np.abs(self.exp_qdS))
        ax.plot(self.q_val, self.exp_qdS - fit_curve - offset, color='b', linewidth=1, label="residual (offset)")
        ax.set_xlabel("q (1/Å)")
        ax.set_ylabel(r"q$\Delta$S(q)")
        ax.set_title(f"{label}, reduced $\\chi^2$ = {red_chi_sq:.2f}")
        ax.legend()
        fig.tight_layout()
        plt.show()
        return red_chi_sq

    def fit_model_a(self):
        least_squares = LeastSquares(self.q_val, self.exp_qdS, self.exp_qdSerr, self.calc_qdS_1)

        m = Minuit(least_squares,
                   r1_Au_Au=2.98, r2_Au_Au=2.71,
                   c_sltNcg=3.3, c_solvent_p=0.6, c_solvent_t=0.2)
        m.limits = [(0, None), (0, None),
                    (0, None), (0, None), (0, None)]
        m.fixed = [False, False,
                   False, False, False]

        m.migrad()
        m.hesse()
        self._report(m, self.calc_qdS_1, "(a) no preassociation: Au-Au")
        return m

    def fit_model_b(self):
        least_squares = LeastSquares(self.q_val, self.exp_qdS, self.exp_qdSerr, self.calc_qdS_3)

        m = Minuit(least_squares,
                   r1_Au_Au=2.18513, r1_Au1_N=1.06445, r1_Au2_N=1.06445,
                   r2_Au_Au=2.29401, r2_Au1_N=5.80588, r2_Au2_N=5.80511,
                   c_sltNcg=0.07290, c_solvent_p=8.314581336800464e-12, c_solvent_t=0.07205113143039829)
        m.limits = [(2.0, None), (1.00, None), (1.00, None),
                    (0, None), (1.00, None), (1.00, None),
                    (0, None), (0, None), (0, None)]
        m.fixed = [False, False, False,
                   False, False, False,
                   False, False, False]

        m.migrad()
        m.hesse()
        self._report(m, self.calc_qdS_3, "(b) catalyst-DIPEA: Au-Au-N")
        return m

    def fit_model_c(self):
        least_squares = LeastSquares(self.q_val, self.exp_qdS, self.exp_qdSerr, self.calc_qdS_2)

        m = Minuit(least_squares,
                   r1_Au_Au=2.97, r1_Au1_Br=2.6, r1_Au2_Br=3.29,
                   r2_Au_Au=2.74, r2_Au1_Br=2.52, r2_Au2_Br=5.06,
                   c_sltNcg=0.5, c_solvent_p=0.26769, c_solvent_t=0.047353)
        m.limits = [(2.89, 2.93), (2.0, 5.0), (2.0, 8.0),
                    (2.65, 2.75), (2.0, 5.0), (2.65, 8.0),
                    (0, None), (0, None), (0, None)]
        m.fixed = [False, False, False,
                   False, False, False,
                   False, False, False]

        m.migrad()
        m.hesse()
        self._report(m, self.calc_qdS_2, "(c) catalyst-substrate: Au-Au-Br")
        return m
