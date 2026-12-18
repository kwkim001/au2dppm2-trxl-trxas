"""Global fitting analysis (GFA) of the reaction mixture.

Sequential kinetic model: photoexcitation of the preassociated complex (PC) forms I1rxn, which converts to I2rxn
(time constant tau_1, in ns); I2rxn decays with time constant tau_2 (in microseconds).
The PC and I1rxn structures are fixed at the values obtained from the 100 ps analysis.

retain_br = True : I2rxn retains the Au-Au-Br framework (model used in the paper)
retain_br = False: the Br atom dissociates from I2rxn, leaving an Au-Au framework (alternative model, Extended Data Fig. 4)
"""
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from iminuit import cost, Minuit
from iminuit.cost import LeastSquares
from . import data as DataClasses


class GlobalFit(DataClasses.CompData):
    retain_br = True
    best_params_save = None
    best_qdS_save = None
    plot_start_t_idx = None
    plot_end_t_idx = None

    best_global_params_save = []
    best_local_params_save = []
    best_chi_square_save = []
    best_global_params_error_save = []
    best_local_params_error_save = []

    @staticmethod
    def make_random_init_dict(param_list):
        rand_init_dict = dict()
        for param in param_list:
            now_init_val = param.init_val
            now_param_name = param.name
            if now_init_val is not None:
                rand_init_dict[f"{now_param_name}"] = now_init_val
                continue

            now_max_oom = param.max_oom
            now_min_oom = param.min_oom
            now_l_lim, now_r_lim = param.limit

            now_param_random_arr = np.random.rand()

            if (now_min_oom is not None) and (now_max_oom is not None):
                # case 1] both oom is given
                random_exponents = now_param_random_arr * (now_max_oom - now_min_oom) + now_min_oom
                now_param_rand_init = np.power(10, random_exponents)
            else:
                # case 2] both oom is not given, but both limit is given
                now_param_rand_init = now_param_random_arr * (now_r_lim - now_l_lim) + now_l_lim

            rand_init_dict[f"{now_param_name}"] = now_param_rand_init

        return rand_init_dict

    def make_arr_for_save(self, result_chi_squares, result_param_values, result_param_errors):
        best_fit_idx = np.nanargmin(result_chi_squares)
        best_chi_square = result_chi_squares[best_fit_idx]
        best_params = result_param_values[best_fit_idx]
        best_global_params, best_local_params = self.separate_glob_loc_params(best_params)
        best_global_params_error, best_local_params_error = self.separate_glob_loc_params(result_param_errors[best_fit_idx])

        self.best_global_params_save = best_global_params
        self.best_local_params_save = best_local_params
        self.best_chi_square_save = best_chi_square
        self.best_global_params_error_save = best_global_params_error
        self.best_local_params_error_save = best_local_params_error

        return best_params

    def separate_glob_loc_params(self, param_list):
        global_params = param_list[:self.global_param_num]
        local_params = np.reshape(param_list[self.global_param_num:], (self.local_param_num, len(self.t_delay)))

        return global_params, local_params

    def random_initial_fit_2d(self, random_try_num=10, log_print_per_try=100, plot_min_chi_square=False, plot_fit_results=False, plot_local_params=False, save_chi_sq=False):
        # assertion if no data is given
        assert len(self.q_val) != 0, "No input q values"
        assert len(self.exp_qdS) != 0, "No input data to analyze"

        result_chi_squares = []
        result_param_values = []
        result_param_errors = []
        fit_result_tracker = []

        param_list = self.global_param_list + self.local_param_list
        param_names = []
        param_limit = []
        param_fixed = []
        for param in param_list:
            param_names.append(param.name)
            param_limit.append(param.limit)
            param_fixed.append(param.is_fixed)

        Q, T = np.meshgrid(self.q_val, self.t_delay)
        q = Q.flatten()     # q는 q1 q2 q3 q4 q5 q1 q2 q3 q4 q5.. t번
        t = T.flatten()     # t는 -t1 -t1 -t1 t0 t0 t0 t1 t1 t1
        q_t = np.transpose([q, t])

        exp_qdS_fl = self.exp_qdS[:len(self.t_delay), :].flatten()
        exp_qdS_err_fl = self.exp_qdSerr[:len(self.t_delay), :].flatten()

        for rand_trial_idx in range(random_try_num):
            global_rand_init = self.make_random_init_dict(self.global_param_list)
            local_rand_init = self.make_random_init_dict(self.local_param_list)

            global_least_squares = LeastSquares(q_t, exp_qdS_fl, exp_qdS_err_fl, self.calc_qdS_q_t)
            now_initials = {**global_rand_init, **local_rand_init}

            m = Minuit(global_least_squares, *now_initials.values())
            m.limits = param_limit
            m.fixed = param_fixed

            # minimization / compute asymptotic errors
            m.migrad()

            # [추가] Fitting 유효성 검사 및 에러 계산 시도
            if not m.valid:
                print(f"[{rand_trial_idx + 1}] Warning: Migrad did not converge completely.")
                # 수렴하지 않았어도 결과는 저장하고 싶다면 아래 진행, 아니면 continue

            # Hesse 실행 (경계에 있으면 실패할 수 있음)
            try:
                m.hesse()
            except Exception as e:
                print(f"[{rand_trial_idx + 1}] Hesse calculation failed: {e}")

            result_chi_squares.append(m.fval)
            result_param_values.append(np.array(m.values))

            # [수정] 에러를 명시적으로 추출 (m.errors는 객체이므로 값만 추출)
            # m.valid가 False면 에러가 무의미할 수 있습니다.
            current_errors = np.array(m.errors)
            result_param_errors.append(current_errors)

            # if not rand_trial_idx:
            #     num_fit_param = m.nfit
            #     param_names = m.parameters

            if rand_trial_idx % log_print_per_try == (log_print_per_try - 1) and plot_min_chi_square:
                min_chi_square_until_now = np.min(result_chi_squares)
                print("now {0} time fitting. min chi square value : {1:3.8e}".format((rand_trial_idx + 1), min_chi_square_until_now))
                fit_result_tracker.append([rand_trial_idx + 1, min_chi_square_until_now])

        self.best_params_save = self.make_arr_for_save(result_chi_squares, result_param_values, result_param_errors)
        best_global_params, best_local_params = self.separate_glob_loc_params(self.best_params_save)

        print(f"Errors : {self.best_global_params_error_save}")

        best_qdS_solute, best_qdS_solvent, best_qdS_cage = self.calc_qdS_q_t_plot(q_t, *self.best_params_save)

        # best_qdS = np.reshape(self.calc_qdS_q_t(q_t, *self.best_params_save), (len(self.t_delay), len(self.q_val)))
        best_qdS_solute = np.reshape(best_qdS_solute, (len(self.t_delay), len(self.q_val)))
        best_qdS_solvent = np.reshape(best_qdS_solvent, (len(self.t_delay), len(self.q_val)))
        best_qdS = best_qdS_solute + best_qdS_solvent

        self.best_qdS_save = np.vstack((np.insert(self.q_val, 0, 0), np.hstack((np.transpose([self.t_delay]), best_qdS))))

        print("best parameters below:")
        for p_name, p_val in zip(self.global_param_names, best_global_params):
            print(f"{p_name}: {p_val}")

        if plot_fit_results:
            plot_limit = np.max(np.abs(self.exp_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :]))
            plot_levels = np.arange(-plot_limit, plot_limit + plot_limit * 2 / 50, plot_limit * 2 / 50)

            plt.contour(self.q_val, self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx],
                        self.exp_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :],
                        cmap="seismic", vmin=-plot_limit, vmax=plot_limit)
            cntr = plt.contourf(self.q_val, self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx],
                                self.exp_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :],
                                levels=plot_levels, cmap="seismic")
            plt.title("exp qdS")
            plt.xlabel("q (1/Å)")
            plt.ylabel("time (ps)")
            plt.colorbar(cntr)
            plt.show()

            plt.contour(self.q_val, self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx],
                        best_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :],
                        cmap="seismic", vmin=-plot_limit, vmax=plot_limit)
            cntr = plt.contourf(self.q_val, self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx],
                                best_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :],
                                levels=plot_levels, cmap="seismic")
            plt.title("best fit qdS")
            plt.xlabel("q (1/Å)")
            plt.ylabel("time (ps)")
            plt.colorbar(cntr)
            plt.show()

            diff_2D_arr = np.subtract(self.exp_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :],
                                      best_qdS[self.plot_start_t_idx:self.plot_end_t_idx, :])
            plt.contour(self.q_val, self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx],
                        diff_2D_arr[self.plot_start_t_idx:self.plot_end_t_idx, :], cmap="seismic", vmin=-plot_limit, vmax=plot_limit)
            cntr = plt.contourf(self.q_val, self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx], diff_2D_arr, levels=plot_levels, cmap="seismic")
            plt.title("exp_qdS - fit_qdS (residuals)")
            plt.xlabel("q (1/Å)")
            plt.ylabel("time (ps)")
            plt.colorbar(cntr)
            plt.show()

            for local_param_idx, local_param_track in enumerate(best_local_params):
                plt.plot(self.t_delay[self.plot_start_t_idx:self.plot_end_t_idx], local_param_track[self.plot_start_t_idx:self.plot_end_t_idx], '-o')
                plt.title(f"{self.local_param_names[local_param_idx]}")
                plt.xscale('log')
                # plt.ylim(-0.5, 2.5)
                plt.show()

            if plot_local_params:
                num_rows = 3
                num_cols = 3
                fig_1, axs_1 = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(num_cols * 4, num_rows * 3))
                fig_1.suptitle("Global Fitting Result")
                fig_2, axs_2 = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(num_cols * 4, num_rows * 3))
                fig_2.suptitle("Global Fitting Result")
                for t_idx in range(len(self.t_delay)):
                    idx_row = t_idx // num_cols
                    idx_col = t_idx % num_cols
                    if idx_row <= 2:
                        now_axs = axs_1[idx_row][idx_col]

                        now_axs.plot(self.q_val, self.exp_qdS[t_idx], color='red', linewidth=1, alpha=0.4)
                        now_axs.plot(self.q_val, best_qdS[t_idx], color='black', linewidth=2, label="theory")
                        now_axs.plot(self.q_val, best_qdS_solute[t_idx], color='lime', linewidth=1.5, label="solute")
                        now_axs.plot(self.q_val, best_qdS_solvent[t_idx], color='aqua', linewidth=1.5, label="solvent")
                        now_axs.errorbar(self.q_val, self.exp_qdS[t_idx], self.exp_qdSerr[t_idx], fmt=".", label="exp_data", ecolor='r',
                                     color='r', alpha=0.2)
                        # dof_times_chi_sq = np.sum(((self.exp_qdS[t_idx] - best_qdS[t_idx]) / self.exp_qdSerr[t_idx]) ** 2)
                        # fit_info = [f"$\\chi^2$ / $n_\\mathrm{{dof}}$ = {dof_times_chi_sq}.3f / {len(self.q_val) - m.nfit}"]
                        # now_axs.legend(title="\n".join(fit_info))
                        now_axs.set_xlim(2, 8.5)
                        now_axs.set_title(f"t={self.t_delay[t_idx]} ns")
                    elif idx_row >= 3:
                        now_axs = axs_2[idx_row - num_rows][idx_col]

                        now_axs.plot(self.q_val, self.exp_qdS[t_idx], color='red', linewidth=0.2, alpha=0.4)
                        now_axs.plot(self.q_val, best_qdS[t_idx], color='black', linewidth=2, label="theory")
                        now_axs.plot(self.q_val, best_qdS_solute[t_idx], color='lime', linewidth=1.5, label="solute")
                        now_axs.plot(self.q_val, best_qdS_solvent[t_idx], color='aqua', linewidth=1.5, label="solvent")
                        now_axs.errorbar(self.q_val, self.exp_qdS[t_idx], self.exp_qdSerr[t_idx], fmt=".", label="exp_data",
                                         ecolor='r', color='r', alpha=0.2)
                        # dof_times_chi_sq = np.sum(((self.exp_qdS[t_idx] - best_qdS[t_idx]) / self.exp_qdSerr[t_idx]) ** 2)
                        # fit_info = [f"$\\chi^2$ / $n_\\mathrm{{dof}}$ = {dof_times_chi_sq}.3f / {len(self.q_val) - m.nfit}"]
                        # now_axs.legend(title="\n".join(fit_info))
                        now_axs.set_xlim(2, 8.5)
                        now_axs.set_title(f"t = {self.t_delay[t_idx]} ns")
                fig_1.set_tight_layout(True)
                fig_1.show()
                fig_2.set_tight_layout(True)
                fig_2.show()

        if plot_min_chi_square:
            fit_result_tracker = np.transpose(np.array(fit_result_tracker))
            plt.plot(fit_result_tracker[0], fit_result_tracker[1])
            plt.title("fit result tracker each {0} fit".format(log_print_per_try))
            plt.xlabel("total fitting try")
            plt.ylabel("min chi square ")
            plt.show()

        if save_chi_sq:
            print("\nχ^2 for each time")
            print(f"DOF {len(self.q_val) - m.nfit - 1}")
            for t_idx, now_t in enumerate(self.t_delay):
                dof_times_chi_sq = np.sum(((self.exp_qdS[t_idx] - best_qdS[t_idx]) / self.exp_qdSerr[t_idx]) ** 2)
                chi_sq = dof_times_chi_sq / (len(self.q_val) - m.nfit - 1)
                print(f"{now_t} {chi_sq}")
            print(f"Total {m.fval}")

    def calc_qdS_q_t(self, q_t, *args):
        q_t = np.transpose(q_t)
        q, t = np.unique(q_t[0]), np.unique(q_t[1])

        global_params, local_params = self.separate_glob_loc_params(args)
        if self.retain_br:
            r1_Au_Au, r1_Au1_Br, r1_Au2_Br, r2_Au_Au, r2_Au1_Br, r2_Au2_Br, r3_Au_Au, r3_Au1_Br, r3_Au2_Br, tau_1, tau_2, A_div1E9 = global_params
        else:
            r1_Au_Au, r1_Au1_Br, r1_Au2_Br, r2_Au_Au, r2_Au1_Br, r2_Au2_Br, r3_Au_Au, tau_1, tau_2, A_div1E9 = global_params
        c_solv_p, c_solv_t = local_params

        f_exc = 1
        A_div1E9 = A_div1E9 / 1E9
        # set terms
        sin_qr1_div_qr1 = np.sin(q * r1_Au_Au) / (q * r1_Au_Au)
        sin_qr11_div_qr11 = np.sin(q * r1_Au1_Br) / (q * r1_Au1_Br)
        sin_qr12_div_qr12 = np.sin(q * r1_Au2_Br) / (q * r1_Au2_Br)
        sin_qr2_div_qr2 = np.sin(q * r2_Au_Au) / (q * r2_Au_Au)
        sin_qr21_div_qr21 = np.sin(q * r2_Au1_Br) / (q * r2_Au1_Br)
        sin_qr22_div_qr22 = np.sin(q * r2_Au2_Br) / (q * r2_Au2_Br)
        sin_qr3_div_qr3 = np.sin(q * r3_Au_Au) / (q * r3_Au_Au)
        if self.retain_br:
            sin_qr31_div_qr31 = np.sin(q * r3_Au1_Br) / (q * r3_Au1_Br)
            sin_qr32_div_qr32 = np.sin(q * r3_Au2_Br) / (q * r3_Au2_Br)

        qdS_q_t = []
        for t_idx, now_t in enumerate(self.t_delay):
            if now_t >= 0:      # TODO: change criteria with t0 and IRF
                S_GS = (self.F_Au ** 2) * (1 + 1 + sin_qr1_div_qr1) + (self.F_Br ** 2) \
                       + self.F_Br * self.F_Au * (sin_qr11_div_qr11 + sin_qr12_div_qr12)
                S_ES1 = (self.F_Au ** 2) * (1 + 1 + sin_qr2_div_qr2) + (self.F_Br ** 2) \
                       + self.F_Br * self.F_Au * (sin_qr21_div_qr21 + sin_qr22_div_qr22)
                S_ES2 = (self.F_Au ** 2) * (1 + 1 + sin_qr3_div_qr3) + (self.F_Br ** 2)
                if self.retain_br:
                    S_ES2 = S_ES2 + self.F_Br * self.F_Au * (sin_qr31_div_qr31 + sin_qr32_div_qr32)

                coeff_1 = A_div1E9 * np.exp(-now_t / tau_1)
                coeff_2 = A_div1E9 * (f_exc / tau_1) * (np.exp(-now_t / tau_1) - np.exp(-now_t / (tau_2 * 1000))) / (1 / (tau_2 * 1000) - 1 / tau_1)

                solute_term = q * coeff_1 * (S_ES1 - S_GS) + q * coeff_2 * (S_ES2 - S_GS)               # solute term

                cage_term = self.qdS_cage           # cage term

                solvent_term = c_solv_p[t_idx] * self.qdS_heating_p + c_solv_t[t_idx] * self.qdS_heating_t      # heating term

            else:                       # In principle, there should be no signal at negative time region.
                solute_term, cage_term, solvent_term = np.zeros(len(q)), np.zeros(len(q)), np.zeros(len(q))

            now_t_qdS_q = solute_term + cage_term + solvent_term
            qdS_q_t.append(now_t_qdS_q)

        qdS_q_t_fl = np.array(qdS_q_t).flatten()

        return qdS_q_t_fl

    def calc_qdS_q_t_plot(self, q_t, *args):
        q_t = np.transpose(q_t)
        q, t = np.unique(q_t[0]), np.unique(q_t[1])

        global_params, local_params = self.separate_glob_loc_params(args)
        if self.retain_br:
            r1_Au_Au, r1_Au1_Br, r1_Au2_Br, r2_Au_Au, r2_Au1_Br, r2_Au2_Br, r3_Au_Au, r3_Au1_Br, r3_Au2_Br, tau_1, tau_2, A_div1E9 = global_params
        else:
            r1_Au_Au, r1_Au1_Br, r1_Au2_Br, r2_Au_Au, r2_Au1_Br, r2_Au2_Br, r3_Au_Au, tau_1, tau_2, A_div1E9 = global_params
        c_solv_p, c_solv_t = local_params

        f_exc = 1
        A_div1E9 = A_div1E9 / 1E9
        # set terms
        sin_qr1_div_qr1 = np.sin(q * r1_Au_Au) / (q * r1_Au_Au)
        sin_qr11_div_qr11 = np.sin(q * r1_Au1_Br) / (q * r1_Au1_Br)
        sin_qr12_div_qr12 = np.sin(q * r1_Au2_Br) / (q * r1_Au2_Br)
        sin_qr2_div_qr2 = np.sin(q * r2_Au_Au) / (q * r2_Au_Au)
        sin_qr21_div_qr21 = np.sin(q * r2_Au1_Br) / (q * r2_Au1_Br)
        sin_qr22_div_qr22 = np.sin(q * r2_Au2_Br) / (q * r2_Au2_Br)
        sin_qr3_div_qr3 = np.sin(q * r3_Au_Au) / (q * r3_Au_Au)
        if self.retain_br:
            sin_qr31_div_qr31 = np.sin(q * r3_Au1_Br) / (q * r3_Au1_Br)
            sin_qr32_div_qr32 = np.sin(q * r3_Au2_Br) / (q * r3_Au2_Br)

        qdS_solute_q_t = []
        qdS_solvent_q_t = []
        qdS_cage_q_t = []
        for t_idx, now_t in enumerate(self.t_delay):
            if now_t >= 0:      # TODO: change criteria with t0 and IRF
                S_GS = (self.F_Au ** 2) * (1 + 1 + sin_qr1_div_qr1) + (self.F_Br ** 2) \
                       + self.F_Br * self.F_Au * (sin_qr11_div_qr11 + sin_qr12_div_qr12)
                S_ES1 = (self.F_Au ** 2) * (1 + 1 + sin_qr2_div_qr2) + (self.F_Br ** 2) \
                       + self.F_Br * self.F_Au * (sin_qr21_div_qr21 + sin_qr22_div_qr22)
                S_ES2 = (self.F_Au ** 2) * (1 + 1 + sin_qr3_div_qr3) + (self.F_Br ** 2)
                if self.retain_br:
                    S_ES2 = S_ES2 + self.F_Br * self.F_Au * (sin_qr31_div_qr31 + sin_qr32_div_qr32)

                coeff_1 = A_div1E9 * np.exp(-now_t / tau_1)
                coeff_2 = A_div1E9 * (f_exc / tau_1) * (np.exp(-now_t / tau_1) - np.exp(-now_t / (tau_2 * 1000))) / (1 / (tau_2 * 1000) - 1 / tau_1)

                solute_term = q * coeff_1 * (S_ES1 - S_GS) + q * coeff_2 * (S_ES2 - S_GS)              # solute term

                cage_term = self.qdS_cage           # cage term

                solvent_term = c_solv_p[t_idx] * self.qdS_heating_p + c_solv_t[t_idx] * self.qdS_heating_t      # heating term

            else:                       # In principle, there should be no signal at negative time region.
                solute_term, cage_term, solvent_term = np.zeros(len(q)), np.zeros(len(q)), np.zeros(len(q))

            qdS_solute_q_t.append(solute_term)
            qdS_solvent_q_t.append(solvent_term)
            qdS_cage_q_t.append(cage_term)

        qdS_solute_q_t_fl = np.array(qdS_solute_q_t).flatten()
        qdS_solvent_q_t_fl = np.array(qdS_solvent_q_t).flatten()
        qdS_cage_q_t_fl = np.array(qdS_cage_q_t).flatten()

        return qdS_solute_q_t_fl, qdS_solvent_q_t_fl, qdS_cage_q_t_fl

    def set_plot_time_delay(self, start_t, end_t):
        t_delay = np.array(self.t_delay)
        self.plot_start_t_idx = np.argwhere(t_delay >= start_t)[0][0]
        self.plot_end_t_idx = np.argwhere(t_delay <= end_t)[-1][0]
