"""Fit of the 100 ps difference scattering curve of the catalyst-only solution with the Au-P pair contributions
explicitly included (Supplementary Fig. 11 and Supplementary Table 1).

Simplified model: two Au atoms and four P atoms, coplanar and symmetric about the Au-Au axis. Each P atom is
described by a shorter distance to its coordinated Au atom and a longer distance to the other Au atom.
"""
import os
import numpy as np
from matplotlib import pyplot as plt
from iminuit import Minuit
from iminuit.cost import LeastSquares
import pandas as pd


class LigandContributionFit:
    param_name = []
    fit_values = None
    q_val = None
    exp_qdSerr = None
    exp_qdS = None
    qdS_heating_p = None
    qdS_heating_t = None
    qdS_solute = None
    F_Au_q = None
    F_P_q = None

    def load_npy_data(self, data_dir, delay="0.1"):
        """data_dir: path to data/trxl ; delay: time delay label in ns (0.1 = 100 ps)."""
        q_val = np.load(os.path.join(data_dir, "q.npy"))
        exp_dS = np.load(os.path.join(data_dir, "catalyst_only", f"{delay}_avg_diff.npy"))
        exp_dSerr = np.load(os.path.join(data_dir, "catalyst_only", f"{delay}_stderr_diff.npy"))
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
        #####################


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


    def F_P_q_calc(self):
        a = [6.4345, 4.1797, 1.78, 1.4908]
        b = [1.9067, 27.157, 0.526, 68.1645]
        c = 1.1149

        s_val_sq = np.square(self.q_val / (4 * np.pi))

        F_P_q = np.zeros(len(self.q_val))
        for i in range(4):
            F_P_q += a[i] * np.exp(-b[i] * s_val_sq)
        F_P_q += c

        self.F_P_q = F_P_q

    def _calculate_sinc(self, q, r):
        if r == 0:
            return 1.0
        else:
            qr = q * r
            return np.sin(qr) / qr

    def calc_qdS_lig(self, q, r1_Au_Au, r2_Au_Au, r1_Au1_P, r1_Au2_P, r2_Au1_P, r2_Au2_P, A_div1E9, c_solv_p, c_solv_t):

        sin_qr1_div_qr1 = self._calculate_sinc(q, r1_Au_Au)
        sin_qr2_div_qr2 = self._calculate_sinc(q, r2_Au_Au)

        # Au-P pair terms
        sin_qr3_div_qr3 = 4 * self._calculate_sinc(q, r1_Au1_P)
        sin_qr4_div_qr4 = 4 * self._calculate_sinc(q, r1_Au2_P)
        sin_qr5_div_qr5 = 4 * self._calculate_sinc(q, r2_Au1_P)
        sin_qr6_div_qr6 = 4 * self._calculate_sinc(q, r2_Au2_P)

        S_ES = (self.F_Au_q ** 2) * (1 + 1 + sin_qr2_div_qr2) * 2 + (self.F_Au_q * self.F_P_q) * (sin_qr5_div_qr5 + sin_qr6_div_qr6)
        S_GS = (self.F_Au_q ** 2) * (1 + 1 + sin_qr1_div_qr1) * 2 + (self.F_Au_q * self.F_P_q) * (sin_qr3_div_qr3 + sin_qr4_div_qr4)

        self.qdS_solute = (A_div1E9 / 1E9) * q * (S_ES - S_GS)
        self.qdS = self.qdS_solute + c_solv_p * self.qdS_heating_p + c_solv_t * self.qdS_heating_t
        self.c_solvent_p = c_solv_p
        self.c_solv_t = c_solv_t

        return self.qdS

    def fit(self, save_csv_path=None):
        least_squares = LeastSquares(self.q_val, self.exp_qdS, self.exp_qdSerr, self.calc_qdS_lig)

        m = Minuit(least_squares,
                   r1_Au_Au=2.97, r2_Au_Au=2.71, r1_Au1_P=2.4, r1_Au2_P=2.5, r2_Au1_P=2.5, r2_Au2_P=2.5,
                   A_div1E9=1, c_solv_p=0.6, c_solv_t=0)
        m.limits = [(2.95, 3.03), (2.67, 2.75), (2, None), (3, None), (2, None), (3, None),
                    (0, None), (0, None), (0, None)]
        m.fixed = [False, False, False, False, False, False,
                   False, False, False]

        m.migrad()

        qdS_Au = self.calc_qdS_lig(self.q_val, m.values[0], m.values[1], 0, 0, 0, 0, m.values[6], 0, 0)
        qdS_Au_P = self.calc_qdS_lig(self.q_val, 0, 0, m.values[2], m.values[3], m.values[4], m.values[5], m.values[6], 0, 0)
        qdS_heating = self.calc_qdS_lig(self.q_val, 0, 0, 0, 0, 0, 0, 0, m.values[7], m.values[8])

        plt.errorbar(self.q_val, self.exp_qdS, self.exp_qdSerr, fmt=".", label="data", ecolor='k', color='k', alpha=0.5)
        plt.plot(self.q_val, qdS_Au, label="Au-Au Pairs", color='b', linewidth=3)
        plt.plot(self.q_val, qdS_Au_P, label='Au-P Pairs', color='g', linewidth=3)
        plt.plot(self.q_val, qdS_Au + qdS_Au_P + qdS_heating, label='Fit', color='r', linewidth=5)

        fit_info = [f"$\\chi^2$ / $n_\\mathrm{{dof}}$ = {m.fval:.1f} / {len(self.q_val) - m.nfit}"]
        for p, v, e in zip(m.parameters, m.values, m.errors):
            fit_info.append(f"{p} = ${v:.5f} \\pm {e:.5f}$")

        plt.legend(title="\n".join(fit_info))
        plt.title("qdS fit results")
        # plt.ylim(-0.15, 0.15)
        plt.show()

        for i in range(len(m.parameters)):
            if m.fixed[i]:
                self.param_name.append(m.parameters[i] + " (fixed)")
            else:
                self.param_name.append(m.parameters[i])

        self.fit_values = m.values

        fit_components = {
            'q': self.q_val,
            'qdS_exp': self.exp_qdS,
            'qdS_Au': qdS_Au,
            'qdS_Au_P': qdS_Au_P,
            'qdS_heating': qdS_heating,
            'qdS_total_fit': qdS_Au + qdS_Au_P + qdS_heating
        }

        if save_csv_path is not None:
            pd.DataFrame(fit_components).to_csv(save_csv_path, index=False)
            print(f"Decomposed fit components saved to {save_csv_path}")
