"""Step 3: merge the shot-wise difference curves of several runs (output of shot_difference.py).

For each delay, the difference curves of all shots from the selected runs are pooled, outliers beyond
cutoff_std_criteria standard deviations are removed, and the mean and standard error (std / sqrt(n)) are computed.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

########## set these for your data ##########
run_series_name = "sample_name"
run_num_list = [1, 2, 3]

show_hist = False
show_each_diff = False
save_stderr = True

cutoff_std_criteria = 3

waxs_plot_range = (0, 8.5)

diff_save_dir = "path/to/each_delay_diff/"        # output of shot_difference.py
multi_avg_save_dir = "path/to/multi_delay_avg/"   # output directory
#############################################
save_name = f"{run_series_name}_{run_num_list[0]}to{run_num_list[-1]}"

now_run_name = f"run{run_num_list[0]:03d}"
now_delay_file_name = f"{diff_save_dir}{now_run_name}/{now_run_name}_pos_delay_list.dat"
pos_delay_list = np.loadtxt(now_delay_file_name)

q_file_name = f"{diff_save_dir}{now_run_name}/{now_run_name}_common_q.npy"
common_q = np.load(q_file_name)

whole_run_each_delay_indiv = [[] for _ in pos_delay_list]
whole_run_neg_indiv = []

for idx_run, run_num in enumerate(run_num_list):
    now_run_name = f"run{run_num:03d}"
    now_run_dir = f"{diff_save_dir}{now_run_name}/"
    now_delay_file_name = f"{now_run_dir}{now_run_name}_pos_delay_list.dat"
    now_pos_delay_list = np.loadtxt(now_delay_file_name)
    assert len(now_pos_delay_list) == len(pos_delay_list), \
        f"different delay len in now({run_num}) and first({run_num_list[0]})\nfirst={pos_delay_list}\nnow={now_pos_delay_list}"
    now_q_file_name = f"{now_run_dir}{now_run_name}_common_q.npy"
    now_q_val = np.load(now_q_file_name)
    q_diff = np.abs(np.sum(common_q - now_q_val))
    assert (q_diff < 1e-5), f"q value of run{run_num} is different from common_q"

    # load negative
    now_delay_file_name = f"{now_run_dir}{now_run_name}_indiv_diff_neg.npy"
    now_neg_indiv_diff = np.load(now_delay_file_name)
    whole_run_neg_indiv.append(now_neg_indiv_diff)

    # load each delay difference
    for idx_delay, delay_val in enumerate(pos_delay_list):
        now_delay_file_name = f"{now_run_dir}/{now_run_name}_indiv_diff_{idx_delay:02d}th_pos.npy"
        now_indiv_diff = np.load(now_delay_file_name)
        whole_run_each_delay_indiv[idx_delay].append(now_indiv_diff)


def outlier_cut(data, std_criteria=3):
    repeat_num = 3
    now_data = data
    cutoff = 0
    for idx_loop in range(repeat_num):
        data_avg = np.mean(now_data)
        data_std = np.std(now_data)
        cutoff = data_avg + std_criteria * data_std
        now_data = now_data[now_data < cutoff]
        # print(f"{idx_loop}-th loop cutoff : ", cutoff)

    return cutoff, now_data

diff_waxs_intg_list = []
diff_int_list_before_cut = []
diff_int_list = []

diff_waxs_intg_list_before_cut = []
for idx_delay, each_delay_indiv in enumerate(whole_run_each_delay_indiv):
    concat_diff = np.concatenate(each_delay_indiv)
    diff_int_list_before_cut.append(concat_diff)
    now_intg_diff = []
    for idx_data, now_diff in enumerate(concat_diff):
        abs_diff = np.sum(np.abs(now_diff))
        now_intg_diff.append(abs_diff)
    diff_waxs_intg_list_before_cut.append(now_intg_diff)

diff_intg_cut = []
for intg_val_list, delay_diff_int_list in zip(diff_waxs_intg_list_before_cut, diff_int_list_before_cut):
    intg_val_list = np.array(intg_val_list)
    delay_diff_int_list = np.array(delay_diff_int_list)
    now_cutoff, _ = outlier_cut(intg_val_list, cutoff_std_criteria)
    diff_intg_cut.append(now_cutoff)
    diff_int_list.append(delay_diff_int_list[intg_val_list < now_cutoff])
    diff_waxs_intg_list.append(intg_val_list[intg_val_list < now_cutoff])

print("*** positive delay cutoff ***\n", diff_intg_cut)

concat_neg_diff = np.concatenate(whole_run_neg_indiv)
neg_diff_waxs_intg_list_before_cut = []
for idx_data, now_diff in enumerate(concat_neg_diff):
    abs_diff = np.sum(np.abs(now_diff))
    neg_diff_waxs_intg_list_before_cut.append(abs_diff)

neg_diff_waxs_intg_list_before_cut = np.array(neg_diff_waxs_intg_list_before_cut)
diff_intg_cut_neg, _ = outlier_cut(neg_diff_waxs_intg_list_before_cut, cutoff_std_criteria)
neg_diff_waxs_intg_list = neg_diff_waxs_intg_list_before_cut[neg_diff_waxs_intg_list_before_cut < diff_intg_cut_neg]
neg_diff_int_list = concat_neg_diff[neg_diff_waxs_intg_list_before_cut < diff_intg_cut_neg]
print("*** negative delay cutoff ***\n", diff_intg_cut_neg)

subplot_witdh = 5
subplot_heigth = 3

hist_row_num = 4 if len(pos_delay_list) > 6 else 2
hist_row_col = 5 if len(pos_delay_list) > 6 else 3

avg_shot_per_each_delay = np.average([len(diff_list) for diff_list in diff_int_list])
sep_fig_num_col = 4 if avg_shot_per_each_delay > 20 else 2
sep_fig_num_row = 4 if avg_shot_per_each_delay > 20 else 2
sep_fig_num_subplot = sep_fig_num_row * sep_fig_num_col

neg_sep_fig_num_col = 5 if len(neg_diff_int_list) > 45 else 3
neg_sep_fig_num_row = 5 if len(neg_diff_int_list) > 45 else 3
neg_sep_fig_num_subplot = neg_sep_fig_num_row * neg_sep_fig_num_col

delay_fig_num_col = 4 if len(pos_delay_list) > 4 else 2
delay_fig_num_row = 5 if len(pos_delay_list) > 4 else 2
delay_fig_num_subplot = delay_fig_num_col * delay_fig_num_row

num_bin = 50
num_plot_in_one_fig = 5

if show_hist:
    neg_hist_fig, neg_axs = plt.subplots(nrows=2, ncols=1, figsize=(1 * subplot_witdh, 2 * subplot_heigth))
    now_delay_text = "neg delay"
    neg_axs[0].set_title("diff hist before cut " + now_delay_text)
    neg_axs[0].hist(neg_diff_waxs_intg_list_before_cut, bins=num_bin)
    neg_axs[0].axvline(x=diff_intg_cut_neg, c='r')
    neg_axs[0].grid(ls=":")

    neg_axs[1].set_title("diff hist after cut " + now_delay_text)
    neg_axs[1].hist(neg_diff_waxs_intg_list, bins=num_bin)
    neg_axs[1].grid(ls=":")

    neg_hist_fig.suptitle("diff hist - cut above criteria")
    neg_hist_fig.set_tight_layout(True)
    neg_hist_fig.show()

if show_each_diff:
    # for negative delay
    diff_indiv_fig, diff_indiv_axs = plt.subplots(nrows=neg_sep_fig_num_col, ncols=neg_sep_fig_num_col, figsize=(neg_sep_fig_num_col * subplot_witdh, neg_sep_fig_num_row * subplot_heigth))
    common_suptitle = f"[negative delay] normalized diff from run {run_num_list} "
    diff_indiv_fig.suptitle(common_suptitle)
    in_fig_idx = 0
    idx_col = 0
    idx_row = 0
    now_axs = diff_indiv_axs[idx_row][idx_col]
    idx_data = 0
    for idx_data, each_shot_diff in enumerate(neg_diff_int_list):
        now_axs.plot(common_q, each_shot_diff)
        if (idx_data % num_plot_in_one_fig) == (num_plot_in_one_fig - 1):
            now_axs.grid(ls=":")
            now_axs.axhline(y=0, c="k")
            in_fig_idx = (in_fig_idx + 1) % neg_sep_fig_num_subplot
            if in_fig_idx == 0:
                diff_indiv_fig.set_tight_layout(True)
                diff_indiv_fig.show()
                diff_indiv_fig, diff_indiv_axs = plt.subplots(nrows=neg_sep_fig_num_col, ncols=neg_sep_fig_num_col, figsize=(neg_sep_fig_num_col * subplot_witdh, neg_sep_fig_num_row * subplot_heigth))
                diff_indiv_fig.suptitle(common_suptitle)
            idx_row = in_fig_idx // neg_sep_fig_num_col
            idx_col = in_fig_idx % neg_sep_fig_num_col
            now_axs = diff_indiv_axs[idx_row][idx_col]
    if (idx_data % num_plot_in_one_fig) != (num_plot_in_one_fig - 1):
        now_axs.grid(ls=":")
        now_axs.axhline(y=0, c="k")
        diff_indiv_fig.set_tight_layout(True)
        diff_indiv_fig.show()
    elif in_fig_idx != 0:
        diff_indiv_fig.set_tight_layout(True)
        diff_indiv_fig.show()

if show_hist:
    diff_hist_fig, diff_axs = plt.subplots(nrows=hist_row_num, ncols=hist_row_col, figsize=(hist_row_col * subplot_witdh, hist_row_num * subplot_heigth))

    for idx_delay, delay_diff_list in enumerate(diff_waxs_intg_list):
        now_start_row_idx = ((idx_delay // hist_row_col) % (hist_row_num // 2)) * 2
        now_col_idx = idx_delay % hist_row_col
        now_delay_text = f" {idx_delay}-th delay ({pos_delay_list[idx_delay]}ns)"

        diff_axs[now_start_row_idx + 0][now_col_idx].set_title("diff hist before cut" + now_delay_text)
        diff_axs[now_start_row_idx + 0][now_col_idx].hist(diff_waxs_intg_list_before_cut[idx_delay], bins=num_bin)
        diff_axs[now_start_row_idx + 0][now_col_idx].axvline(x=diff_intg_cut[idx_delay], c='r')
        diff_axs[now_start_row_idx + 0][now_col_idx].grid(ls=":")

        diff_axs[now_start_row_idx + 1][now_col_idx].set_title("diff hist after cut" + now_delay_text)
        diff_axs[now_start_row_idx + 1][now_col_idx].hist(diff_waxs_intg_list[idx_delay], bins=num_bin)
        diff_axs[now_start_row_idx + 1][now_col_idx].grid(ls=":")

        if (now_start_row_idx == hist_row_num - 2) and (now_col_idx == (hist_row_col - 1)):
            diff_hist_fig.suptitle("diff hist - cut above criteria")
            diff_hist_fig.set_tight_layout(True)
            diff_hist_fig.show()
            diff_hist_fig, diff_axs = plt.subplots(nrows=hist_row_num, ncols=hist_row_col, figsize=(hist_row_col * subplot_witdh, hist_row_num * subplot_heigth))
    if (now_start_row_idx < hist_row_num - 2) or now_col_idx != (hist_row_col - 1):
        diff_hist_fig.suptitle("diff hist - cut above criteria")
        diff_hist_fig.set_tight_layout(True)
        diff_hist_fig.show()

if show_each_diff:
    # for positive delays
    for idx_delay, delay_diff_list in enumerate(diff_int_list):
        diff_indiv_fig, diff_indiv_axs = plt.subplots(nrows=sep_fig_num_row, ncols=sep_fig_num_col, figsize=(sep_fig_num_col * subplot_witdh, sep_fig_num_row * subplot_heigth))
        common_suptitle = f"[{idx_delay}-th delay : {pos_delay_list[idx_delay]}ns] normalized diff from {save_name}"
        diff_indiv_fig.suptitle(common_suptitle)
        in_fig_idx = 0
        idx_col = 0
        idx_row = 0
        now_axs = diff_indiv_axs[idx_row][idx_col]
        idx_data = 0
        for idx_data, each_shot_diff in enumerate(delay_diff_list):
            now_axs.plot(common_q, each_shot_diff)
            if (idx_data % num_plot_in_one_fig) == (num_plot_in_one_fig - 1):
                now_axs.grid(ls=":")
                now_axs.axhline(y=0, c="k")
                in_fig_idx = (in_fig_idx + 1) % sep_fig_num_subplot
                if in_fig_idx == 0:
                    diff_indiv_fig.set_tight_layout(True)
                    diff_indiv_fig.show()
                    diff_indiv_fig, diff_indiv_axs = plt.subplots(nrows=sep_fig_num_row, ncols=sep_fig_num_col,
                                                                  figsize=(sep_fig_num_col * subplot_witdh, sep_fig_num_row * subplot_heigth))
                    diff_indiv_fig.suptitle(common_suptitle)
                idx_row = in_fig_idx // sep_fig_num_col
                idx_col = in_fig_idx % sep_fig_num_col
                now_axs = diff_indiv_axs[idx_row][idx_col]
        if (idx_data % num_plot_in_one_fig) != (num_plot_in_one_fig - 1):
            now_axs.grid(ls=":")
            now_axs.axhline(y=0, c="k")
            diff_indiv_fig.set_tight_layout(True)
            diff_indiv_fig.show()
        elif in_fig_idx != 0:
            diff_indiv_fig.set_tight_layout(True)
            diff_indiv_fig.show()


each_delay_diff_avg = []
each_delay_stderr = []
delay_to_plot = []
for idx_delay, delay_dat_list in enumerate(diff_int_list):
    delay_to_plot.append(idx_delay)
    delay_dat_list = np.array(delay_dat_list)
    now_delay_avg_diff = np.average(delay_dat_list, axis=0)
    now_delay_stderr = np.std(delay_dat_list, axis=0) / np.sqrt(len(delay_dat_list))
    each_delay_diff_avg.append(now_delay_avg_diff)
    each_delay_stderr.append(now_delay_stderr)

neg_diff_int_list = np.array(neg_diff_int_list)
neg_diff_all_avg = np.average(neg_diff_int_list, axis=0)

waxs_plot_mask = (common_q >= waxs_plot_range[0]) & (common_q <= waxs_plot_range[1])

fig, axs = plt.subplots(figsize=(10,6))
axs.set_title(f"{save_name} each delay diff (on - neg) avg")
axs.plot(common_q[waxs_plot_mask], neg_diff_all_avg[waxs_plot_mask], label=f"neg delay", c="r")

colors = sns.color_palette("viridis", len(pos_delay_list))

for idx_avg_data, (each_avg, c) in enumerate(zip(each_delay_diff_avg, colors)):
    idx_delay = delay_to_plot[idx_avg_data]
    axs.plot(common_q[waxs_plot_mask], each_avg[waxs_plot_mask], label=f"{idx_delay}-th_{pos_delay_list[idx_delay]}ns", color=c)
    axs.axhline(y=0, c='k', alpha=0.3)
    # axs.set_ylim([-1e-5,1.5e-5])
    # axs.set_xlim(1,6)

# axs.legend()
axs.legend(loc="center left", bbox_to_anchor=(1, 0.5))
axs.grid(ls=":")
fig.set_tight_layout(True)
fig.show()

each_fig, each_axs = plt.subplots(nrows=delay_fig_num_row, ncols=delay_fig_num_col, figsize=(delay_fig_num_col * subplot_witdh, delay_fig_num_row * subplot_heigth))
each_fig.suptitle(f"{save_name} each delay diff (on - neg) avg")

neg_axs = each_axs[0][0]
neg_axs.plot(common_q[waxs_plot_mask], neg_diff_all_avg[waxs_plot_mask], label=f"neg_delay")
neg_axs.axhline(y=0, c='k', alpha=0.6)
neg_axs.legend()
neg_axs.grid(ls=":")

for idx_avg_data, each_avg in enumerate(each_delay_diff_avg):
    idx_data_add_neg = idx_avg_data + 1
    idx_row = idx_data_add_neg // delay_fig_num_col
    idx_col = idx_data_add_neg % delay_fig_num_col
    now_axs = each_axs[idx_row][idx_col]
    idx_delay = delay_to_plot[idx_avg_data]
    now_axs.plot(common_q[waxs_plot_mask], each_avg[waxs_plot_mask], label=f"{idx_delay}-th_{pos_delay_list[idx_avg_data]}ns")
    # now_axs.set_ylim([-1e-5, 1.5e-5])
    # now_axs.set_xlim(1,6)
    now_axs.axhline(y=0, c='k', alpha=0.6)
    now_axs.legend()
    now_axs.grid(ls=":")

each_fig.set_tight_layout(True)
each_fig.show()

save_data = np.transpose(np.array([common_q, neg_diff_all_avg] + each_delay_diff_avg))
save_header = f"q_A^-1\tneg_delay"
for delay_val in pos_delay_list:
    save_header += f"\t{delay_val:.2e}ns"
save_file_name = f"{multi_avg_save_dir}{save_name}_delay_avg.dat"
np.savetxt(save_file_name, save_data, header=save_header, fmt="%.8e")
print(save_file_name)

if save_stderr:
    for idx, delay_stderr in enumerate(each_delay_stderr):
        np.save(multi_avg_save_dir + run_series_name + "/" + f"{pos_delay_list[idx]}_stderr.npy", delay_stderr)

waxs_plot_range = (2.5, 8.5)
waxs_plot_mask = (common_q >= waxs_plot_range[0]) & (common_q <= waxs_plot_range[1])
