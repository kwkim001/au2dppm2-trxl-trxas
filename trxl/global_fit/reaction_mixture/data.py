"""Data containers and parameter bookkeeping for the global fitting analysis of the reaction mixture."""
import numpy as np
from ...form_factor import Atom


class Param:
    def __init__(self, p_name, init_val, p_limit, p_is_fixed, p_max_oom, p_min_oom, is_global):
        self.name = p_name  # string
        self.init_val = init_val
        self.limit = p_limit  # range a ~ param ~ b -> (a, b)
        self.is_fixed = p_is_fixed
        self.max_oom = p_max_oom
        self.min_oom = p_min_oom
        self.is_global = is_global


class ExpData:
    q_val = None
    t_delay = None
    exp_qdS = None
    exp_qdSerr = None


class CalcData:
    F_Au = None
    F_Br = None
    qdS_heating_p = None
    qdS_heating_t = None
    f_X_arr = None
    qdS_solute = None
#   qdS_cage = None
    qdS_solvent = None


class CompData(ExpData, CalcData, Param):
    global_param_list = []
    global_param_names = []
    local_param_list = []
    local_param_names = []
    global_param_num = 0
    local_param_num = 0

    q_start_idx = 0
    q_end_idx = 0

    def __init__(self, q_val_path, t_delay, exp_dS_dir, exp_dSerr_dir, q_start, q_end):
        # super().__init__()
        self.q_val = np.load(q_val_path)
        q_start_idx = np.argwhere(self.q_val >= q_start)[0][0] - 1
        q_end_idx = np.argwhere(self.q_val < q_end)[-1][0] + 1
        self.q_start_idx = q_start_idx
        self.q_end_idx = q_end_idx
        self.q_val = self.q_val[q_start_idx:q_end_idx]
        self.t_delay = np.array(t_delay)

        exp_dS = []
        exp_dSerr = []
        for i in range(len(t_delay)):
            exp_dS.append(np.load(exp_dS_dir + f"{t_delay[i]}_avg_diff.npy")[q_start_idx:q_end_idx])
            exp_dSerr.append(np.load(exp_dSerr_dir + f"{t_delay[i]}_stderr_diff.npy")[q_start_idx:q_end_idx])
        exp_dS = np.stack(exp_dS, axis=0)
        exp_dSerr = np.stack(exp_dSerr, axis=0)
        self.exp_qdS = self.q_val * exp_dS
        self.exp_qdSerr = self.q_val * exp_dSerr

    def set_atom(self, atom_name_1, atom_name_2):
        atom_1 = Atom(atom_name_1, self.q_val, "solute")
        atom_2 = Atom(atom_name_2, self.q_val, "solute")
        atom_1.calc_atomic_form_factor()
        atom_2.calc_atomic_form_factor()
        self.F_Au = atom_1.atomic_form_factor
        self.F_Br = atom_2.atomic_form_factor

    def set_heating(self, heating_p_path, heating_t_path):
        # Solvent heating signals: temperature rise at constant density (p) and after thermal expansion (t).
        dS_heating_p = np.load(heating_p_path)[self.q_start_idx:self.q_end_idx]
        dS_heating_t = np.load(heating_t_path)[self.q_start_idx:self.q_end_idx]

        # The solute-solvent (cage) term is not included in the model and is set to zero.
        self.qdS_cage = np.zeros(self.q_end_idx-self.q_start_idx)
        self.qdS_heating_p = self.q_val * dS_heating_p
        self.qdS_heating_t = self.q_val * dS_heating_t

    def set_parameters(self, param_name, init_val=None, left_limit=None, right_limit=None, is_fixed=False, max_oom=None, min_oom=None, global_param=None):
        if (max_oom is not None) and (min_oom is None):
            raise ValueError('Need both max_oom and min_oom')
        elif (max_oom is None) and (min_oom is not None):
            raise ValueError('Need both max_oom and min_oom')
        elif (left_limit is None) and (right_limit is None):
            raise ValueError('Need one of "limit range" and "oom range"')

        if global_param:
            NewParam = Param(param_name, init_val, (left_limit, right_limit), is_fixed, max_oom, min_oom, global_param)
            self.global_param_list.append(NewParam)
            self.global_param_num += 1
            self.global_param_names.append(param_name)
        else:
            for t_idx in range(len(self.t_delay)):
                local_param_name = f"{param_name}_{t_idx}"
                NewParam = Param(local_param_name, init_val[t_idx], (left_limit, right_limit), is_fixed, max_oom,min_oom, global_param)
                self.local_param_list.append(NewParam)
            self.local_param_num += 1
            self.local_param_names.append(param_name)
