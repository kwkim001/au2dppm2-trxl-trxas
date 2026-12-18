"""Step 2: shot-by-shot difference curves for one run.

Each laser-on curve is paired with its negative-delay (reference) curve, normalized over norm_start_q-norm_end_q,
and screened for outliers using the integrated difference intensity and the integrated raw WAXS intensity.
Valid difference curves are saved per delay for merging in Step 3 (merge_runs.py).
Set the run-specific parameters in the block below before running.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
from trxl.svd import SVDCalc
from trxl.processing.plot_utils import plot_many_data, select_axs_with_idx

#########TODO: set this part#######################################
folder_name = "sample_name"


run_num = 1
neg_pos_interval = 3  # interval between first "m" delay and next
neg_start_pos = 0  # first negative exist delay idx
###################################################################
###################################################################
show_hist = True
show_hist_with_cut = True  # only work when show_hist is True
show_each_diff = False
show_svd_analysis = False
save_svd_result = True  # only work when show_svd_analysis is True
# shot numbers are 0-based

run_weird_shot_dict = {}  # {run_num: [shot indices to exclude]} identified by inspection
target_shot_num_list = None # automatic detect, and remove shots in dictionary
###################################################################

avg_common_y_scale = (-6e-6, 6e-6)

# Outlier rejection: integrated |difference| intensity window for each delay
# (set by inspecting the histograms shown with show_hist=True)
diff_intg_cut_range = (0.001, 0.002)
diff_intg_cut_range_list = [diff_intg_cut_range] * 18   # one (low, high) window per delay

norm_start_q = 2.5
norm_end_q = 6
# Outlier rejection: integrated raw WAXS intensity window (e.g., to remove shots with unstable jet or X-ray flux)
raw_waxs_intg_cut_range = (0, 2e7)

waxs_plot_range = (0, 9)
svd_q_range = (1, 9)
svd_select_data_num = 3

preprocess_file_dir = "path/to/shot_azi_intg/"   # output of integrate_run.py
rawdata_file_dir = "path/to/raw_images/"         # contains <folder_name>/run###/run###_delayinfo.log
now_run_name = f"run{run_num:03d}"
now_run_azi_int_dir = f"{preprocess_file_dir}{now_run_name}/"
avg_save_dir = "path/to/run_delay_avg/"
diff_save_dir = "path/to/each_delay_diff/"
svd_save_dir = "path/to/single_run_svd/"

if target_shot_num_list is None:
    int_file_name_list = os.listdir(now_run_azi_int_dir)
    on_file_name_list = []
    for each_file_name in int_file_name_list:
        if each_file_name.startswith(f"{now_run_name}") and each_file_name.endswith("on.dat"):
            on_file_name_list.append(each_file_name)
    on_file_name_list.sort()

    first_shot_num = int(on_file_name_list[0].split("_")[1][4:])
    last_shot_num = int(on_file_name_list[-1].split("_")[1][4:])

    if run_num in run_weird_shot_dict.keys():
        target_shot_num_list = []
        shots_to_remove = run_weird_shot_dict[run_num]
        for now_shot in list(range(first_shot_num, last_shot_num + 1)):
            if not now_shot in shots_to_remove:
                target_shot_num_list.append(now_shot)
    else:
        target_shot_num_list = list(range(first_shot_num, last_shot_num + 1))

    print("auto detect shot num range : ", target_shot_num_list)


print("plot range : run ", target_shot_num_list)

diff_save_sub_dir = f"{diff_save_dir}{now_run_name}/"
try:
    os.mkdir(diff_save_sub_dir)
except FileExistsError:
    print("dir already exist : ", diff_save_sub_dir)

delay_info_file = f"{rawdata_file_dir}{folder_name}/{now_run_name}/{now_run_name}_delayinfo.log"
delay_list = np.loadtxt(delay_info_file)
if delay_list.size == 1:
    delay_list = np.array([delay_list])
print(delay_info_file)
print("now run delay list : ", delay_list)
print(f"total (on) {len(target_shot_num_list)} shots : {(len(target_shot_num_list) / delay_list.size):.2f} shots per delay")

def calc_q_cut_idx(data, q_start, q_end):
    start_idx = int(np.where(data > q_start)[0][0])
    end_idx = int(np.where(data > q_end)[0][0])
    return start_idx, end_idx

def make_remainder_to_delay_idx_dict(delay_list):
    now_delay_len = delay_list.size
    divider = now_delay_len * 2
    convert_dict = {}
    for remainder_val in range(divider):
        delay_idx = remainder_val
        if remainder_val >=  now_delay_len:
            delay_idx = (divider - remainder_val) - 1
        convert_dict[remainder_val] = delay_idx
    print(convert_dict)
    return divider, convert_dict

divider_for_delay, remainder2idx = make_remainder_to_delay_idx_dict(delay_list)

neg_exist_delay_remainder = np.arange(start=neg_start_pos, stop=divider_for_delay, step=neg_pos_interval)
print("neg exist delay remainder : ", neg_exist_delay_remainder)


common_q = []
num_delay = delay_list.size
valid_diff_shot_idx_list = [[] for _ in range(num_delay)]
diff_int_list = [[] for _ in range(num_delay)]
norm_diff_int_list = [[] for _ in range(num_delay)]
each_delay_shot_idx_list = [[] for _ in range(num_delay)]
on_int_list = [[] for _ in range(num_delay)]
on_waxs_intg_list_before_cut = [[] for _ in range(num_delay)]
diff_waxs_intg_list_before_cut = [[] for _ in range(num_delay)]
on_waxs_intg_list = [[] for _ in range(num_delay)]
diff_waxs_intg_list = [[] for _ in range(num_delay)]
on_waxs_intg_cut_idx_list = [[] for _ in range(num_delay)]
diff_waxs_intg_cut_idx_list = [[] for _ in range(num_delay)]

intg_start_idx = None
intg_end_idx = None

subplot_witdh = 4
subplot_heigth = 4
delay_fig_num_col = 6 if num_delay > 6 else 3
delay_fig_num_row = 4 if num_delay > 6 else 2
delay_fig_num_subplot = delay_fig_num_col * delay_fig_num_row
num_plot_in_one_ax = 5

hist_row_num = 4 if num_delay > 6 else 2
hist_col_num = delay_fig_num_col

print_per_shot = 20

unique_neg_data = []
unique_neg_waxs_intg_list = []
unique_neg_shot_num_list = []

# make diff with pair neg data
for shot_num in target_shot_num_list:
    on_file_path = f"{now_run_azi_int_dir}{now_run_name}_shot{shot_num:03d}_on.dat"
    neg_file_path = f"{now_run_azi_int_dir}{now_run_name}_shot{shot_num:03d}_off.dat"
    try:
        on_rawdata = np.loadtxt(on_file_path)
        neg_raw_data = np.loadtxt(neg_file_path)
    except OSError as e:
        print(e)
        break
    if len(common_q) == 0:
        common_q = on_rawdata[:, 0]
        intg_start_idx, intg_end_idx = calc_q_cut_idx(common_q, norm_start_q, norm_end_q)

    now_on_int = on_rawdata[:, 1]
    on_range_sum = np.sum(now_on_int[intg_start_idx:intg_end_idx])

    now_remainder = shot_num % divider_for_delay
    now_time_delay_idx = remainder2idx[now_remainder]
    on_waxs_intg_list_before_cut[now_time_delay_idx].append(on_range_sum)

    if on_range_sum > raw_waxs_intg_cut_range[1] or on_range_sum < raw_waxs_intg_cut_range[0]:
        on_waxs_intg_cut_idx_list[now_time_delay_idx].append(shot_num)
    if shot_num not in on_waxs_intg_cut_idx_list[now_time_delay_idx]:
        on_waxs_intg_list[now_time_delay_idx].append(on_range_sum)

    now_off_int = neg_raw_data[:, 1]
    off_range_sum = np.sum(now_off_int[intg_start_idx:intg_end_idx])

    norm_on_int = now_on_int / on_range_sum
    norm_off_int = now_off_int / off_range_sum

    if now_remainder in neg_exist_delay_remainder:
        unique_neg_data.append(norm_off_int)
        unique_neg_waxs_intg_list.append(off_range_sum)
        unique_neg_shot_num_list.append(shot_num)

    now_norm_diff = norm_on_int - norm_off_int
    norm_diff_intg = np.sum(np.abs(now_norm_diff))
    diff_waxs_intg_list_before_cut[now_time_delay_idx].append(norm_diff_intg)

    if norm_diff_intg > diff_intg_cut_range_list[now_time_delay_idx][1] or norm_diff_intg < diff_intg_cut_range_list[now_time_delay_idx][0]:
        diff_waxs_intg_cut_idx_list[now_time_delay_idx].append(shot_num)
    if shot_num not in diff_waxs_intg_cut_idx_list[now_time_delay_idx]:
        diff_waxs_intg_list[now_time_delay_idx].append(norm_diff_intg)



    if (shot_num % print_per_shot) == (print_per_shot - 1):
        print(f"load dat done until shot{shot_num + 1}")

    if norm_diff_intg <= diff_intg_cut_range_list[now_time_delay_idx][1] and norm_diff_intg >= diff_intg_cut_range_list[now_time_delay_idx][0]:
        diff_waxs_intg_list[now_time_delay_idx].append(norm_diff_intg)
        norm_diff_int_list[now_time_delay_idx].append(now_norm_diff)
        valid_diff_shot_idx_list[now_time_delay_idx].append(shot_num)

# make negative diff
odd_neg_data = unique_neg_data[::2] # 0-th, 2-th, 4-th, ...
even_neg_data = unique_neg_data[1::2] # 1-th, 3-th, 5-th, ...
odd_shot_num_list = unique_neg_shot_num_list[::2]
even_shot_num_list = unique_neg_shot_num_list[1::2]
if len(odd_neg_data) > len(even_neg_data):
    odd_neg_data = odd_neg_data[:-1]

neg_diff_int_list = []
neg_diff_plot_label_list = []
for idx_pair, (now_odd, now_even) in enumerate(zip(odd_neg_data, even_neg_data)):
    now_diff = now_even - now_odd
    now_label = f"{even_shot_num_list[idx_pair]} - {odd_shot_num_list[idx_pair]}"

    neg_diff_int_list.append(now_diff)
    neg_diff_plot_label_list.append(now_label)


neg_diff_plot_nrows = 2
neg_diff_plot_ncols = 3
# negative diff plot
if show_each_diff:
    neg_plot_common_title = f"{now_run_name} neg(-3 ns) diff"
    plot_many_data(common_q, neg_diff_int_list, data_label_list=neg_diff_plot_label_list,
                   subplot_num_row=neg_diff_plot_nrows, subplot_num_col=neg_diff_plot_ncols,
                   subplot_width=subplot_witdh, subplot_height=subplot_heigth, suptitle_text=neg_plot_common_title,
                   common_xlabel=r"q ($\AA^{-1}$)", num_plot_in_one_ax=num_plot_in_one_ax, show_legend=True,
                   outside_legend=False, color_palette="gist_rainbow")

mean_neg_diff = np.average(neg_diff_int_list, axis=0)

if show_hist:
    num_bin = 50

    # static histogram
    on_hist_fig, on_axs = plt.subplots(nrows=hist_row_num, ncols=hist_col_num,
                                       figsize=(hist_col_num * subplot_witdh, hist_row_num * subplot_heigth))
    for idx_delay, delay_diff_list in enumerate(norm_diff_int_list):
        now_ax = select_axs_with_idx(on_axs, idx_axs=idx_delay, total_col=hist_col_num, total_row=hist_row_num)
        now_delay_text = f"[static - on] {idx_delay}-th delay ({delay_list[idx_delay]}ns)"
        now_ax.set_title(now_delay_text + "\nhist before cut")
        now_ax.hist(on_waxs_intg_list_before_cut[idx_delay], bins=num_bin)

    on_hist_fig.set_tight_layout(True)
    on_hist_fig.show()

    # diff histogram
    diff_hist_fig, diff_axs = plt.subplots(nrows=hist_row_num, ncols=hist_col_num,
                                           figsize=(hist_col_num * subplot_witdh, hist_row_num * subplot_heigth))
    for idx_delay, delay_diff_list in enumerate(norm_diff_int_list):
        now_ax = select_axs_with_idx(diff_axs, idx_axs=idx_delay, total_col=hist_col_num, total_row=hist_row_num)
        now_delay_text = f"[diff] {idx_delay}-th delay ({delay_list[idx_delay]}ns)"
        now_ax.set_title(now_delay_text + "\nhist before cut")
        now_ax.hist(diff_waxs_intg_list_before_cut[idx_delay], bins=num_bin)

    diff_hist_fig.set_tight_layout(True)
    diff_hist_fig.show()


    if show_hist_with_cut:
        # static histogram
        on_hist_fig, on_axs = plt.subplots(nrows=hist_row_num, ncols=hist_col_num,
                                           figsize=(hist_col_num * subplot_witdh, hist_row_num * subplot_heigth))
        for idx_delay, delay_diff_list in enumerate(norm_diff_int_list):
            now_start_row_idx = ((idx_delay // hist_col_num) % (hist_row_num // 2)) * 2
            now_col_idx = idx_delay % hist_col_num
            now_delay_text = f"[static - on] {idx_delay}-th delay ({delay_list[idx_delay]}ns)"

            on_axs[now_start_row_idx + 0][now_col_idx].set_title(now_delay_text + "\nhist before cut")
            on_axs[now_start_row_idx + 0][now_col_idx].hist(on_waxs_intg_list_before_cut[idx_delay], bins=num_bin)
            on_axs[now_start_row_idx + 0][now_col_idx].axvline(x=raw_waxs_intg_cut_range[0], c='r', ls='--')
            on_axs[now_start_row_idx + 0][now_col_idx].axvline(x=raw_waxs_intg_cut_range[1], c='r', ls='--')

            on_axs[now_start_row_idx + 1][now_col_idx].set_title(now_delay_text + "\nhist after cut")
            on_axs[now_start_row_idx + 1][now_col_idx].hist(on_waxs_intg_list[idx_delay], bins=num_bin)

            if (now_start_row_idx == hist_row_num - 2) and (now_col_idx == (hist_col_num - 1)):
                on_hist_fig.suptitle("on hist - cut below criteria")
                on_hist_fig.set_tight_layout(True)
                on_hist_fig.show()
                on_hist_fig, on_axs = plt.subplots(nrows=hist_row_num, ncols=hist_col_num, figsize=(
                hist_col_num * subplot_witdh, hist_row_num * subplot_heigth))
        if (now_start_row_idx < hist_row_num - 2) or now_col_idx != (hist_col_num - 1):
            on_hist_fig.suptitle("on hist - cut below criteria")
            on_hist_fig.set_tight_layout(True)
            on_hist_fig.show()

        # diff histogram
        diff_hist_fig, diff_axs = plt.subplots(nrows=hist_row_num, ncols=hist_col_num,
                                               figsize=(hist_col_num * subplot_witdh, hist_row_num * subplot_heigth))
        for idx_delay, delay_diff_list in enumerate(norm_diff_int_list):
            now_start_row_idx = ((idx_delay // hist_col_num) % (hist_row_num // 2)) * 2
            now_col_idx = idx_delay % hist_col_num
            now_delay_text = f"[diff] {idx_delay}-th delay ({delay_list[idx_delay]}ns)"

            diff_axs[now_start_row_idx + 0][now_col_idx].set_title(now_delay_text + "\nhist before cut")
            diff_axs[now_start_row_idx + 0][now_col_idx].hist(diff_waxs_intg_list_before_cut[idx_delay], bins=num_bin)
            diff_axs[now_start_row_idx + 0][now_col_idx].axvline(x=diff_intg_cut_range_list[idx_delay][0], c='r', ls='--')
            diff_axs[now_start_row_idx + 0][now_col_idx].axvline(x=diff_intg_cut_range_list[idx_delay][1], c='r', ls='--')


            diff_axs[now_start_row_idx + 1][now_col_idx].set_title(now_delay_text + "\nhist after cut")
            diff_axs[now_start_row_idx + 1][now_col_idx].hist(diff_waxs_intg_list[idx_delay], bins=num_bin)

            if (now_start_row_idx == hist_row_num - 2) and (now_col_idx == (hist_col_num - 1)):
                diff_hist_fig.suptitle("diff hist - cut above criteria")
                diff_hist_fig.set_tight_layout(True)
                diff_hist_fig.show()
                diff_hist_fig, diff_axs = plt.subplots(nrows=hist_row_num, ncols=hist_col_num,
                                                       figsize=(hist_col_num * subplot_witdh, hist_row_num * subplot_heigth))
        if (now_start_row_idx < hist_row_num - 2) or now_col_idx != (hist_col_num - 1):
            diff_hist_fig.suptitle("diff hist - cut above criteria")
            diff_hist_fig.set_tight_layout(True)
            diff_hist_fig.show()


if show_each_diff == True:
    # delay_diff_num_plot = num_plot_in_one_ax
    delay_diff_num_plot = 6

    for idx_delay, delay_diff_list in enumerate(norm_diff_int_list):

        now_delay_shot_idx_list = valid_diff_shot_idx_list[idx_delay]
        now_delay_data_label_list = [f"shot{shot_num}_norm_diff" for shot_num in now_delay_shot_idx_list]


        now_plot_common_title = f"[{now_run_name}] {idx_delay}-th delay : {delay_list[idx_delay]}ns"
        plot_many_data(common_q, delay_diff_list, data_label_list=now_delay_data_label_list,
                       subplot_num_row=neg_diff_plot_nrows, subplot_num_col=neg_diff_plot_ncols,
                       subplot_width=subplot_witdh, subplot_height=subplot_heigth, suptitle_text=now_plot_common_title,
                       common_xlabel=r"q ($\AA^{-1}$)", num_plot_in_one_ax=delay_diff_num_plot, show_legend=True,
                       outside_legend=False, color_palette="gist_rainbow", common_xrange=(0, 8), common_yrange=(-2e-5, 2e-5))



each_delay_diff = []
delay_to_plot = []
for idx_delay, delay_dat_list in enumerate(norm_diff_int_list):
    delay_to_plot.append(idx_delay)
    delay_dat_list = np.array(delay_dat_list)
    now_delay_avg_diff = np.average(delay_dat_list, axis=0)
    each_delay_diff.append(now_delay_avg_diff)

waxs_plot_mask = (common_q >= waxs_plot_range[0]) & (common_q <= waxs_plot_range[1])

fig, axs = plt.subplots(figsize=(13, 8))
axs.set_title(f"{now_run_name} each delay diff (on - neg) avg")
axs.set_xlabel("q_A^-1")
axs.set_ylabel("dI(q)")

axs.plot(common_q[waxs_plot_mask], mean_neg_diff[waxs_plot_mask], label="mean neg diff", color="r")

colors = sns.color_palette("gist_rainbow", num_delay)

for idx_avg_data, (each_avg, c) in enumerate(zip(each_delay_diff, colors)):
    idx_delay = delay_to_plot[idx_avg_data]
    axs.plot(common_q[waxs_plot_mask], each_avg[waxs_plot_mask], label=f"{idx_delay}-th_{delay_list[idx_delay]}ns", color=c)
    axs.axhline(y=0, c='k', alpha=0.3)
    # axs.set_ylim([-1e-5,1.5e-5])
    # axs.set_xlim(1,6)

axs.legend(loc="center left", bbox_to_anchor=(1, 0.5))
axs.grid(ls=":")
fig.set_tight_layout(True)
fig.show()

fig, axs = plt.subplots(figsize=(13, 8))
axs.set_title(f"{now_run_name} each delay diff (on - neg) avg")
axs.set_xlabel("q_A^-1")
axs.set_ylabel("qdI(q)")

axs.plot(common_q[waxs_plot_mask], common_q[waxs_plot_mask]*mean_neg_diff[waxs_plot_mask], label="mean neg diff", color="r")

colors = sns.color_palette("gist_rainbow", num_delay)

for idx_avg_data, (each_avg, c) in enumerate(zip(each_delay_diff, colors)):
    idx_delay = delay_to_plot[idx_avg_data]
    axs.plot(common_q[waxs_plot_mask], common_q[waxs_plot_mask]*each_avg[waxs_plot_mask], label=f"{idx_delay}-th_{delay_list[idx_delay]}ns", color=c)
    axs.axhline(y=0, c='k', alpha=0.3)
    # axs.set_ylim([-1e-5,1.5e-5])
    # axs.set_xlim(1,6)

axs.legend(loc="center left", bbox_to_anchor=(1, 0.5))
axs.grid(ls=":")
fig.set_tight_layout(True)
fig.show()
# delay_fig_num_col = 3
# delay_fig_num_row = 5
each_fig, each_axs = plt.subplots(nrows=delay_fig_num_row, ncols=delay_fig_num_col, figsize=(delay_fig_num_col * subplot_witdh, delay_fig_num_row * subplot_heigth))
# each_fig, each_axs = plt.subplots(nrows=6, ncols=2, figsize=(delay_fig_num_col * subplot_witdh, delay_fig_num_row * subplot_heigth))
each_fig.suptitle(f"{now_run_name} each delay diff (on - neg) avg")
for idx_avg_data, each_avg in enumerate(each_delay_diff):
    plot_pos = idx_avg_data + 1
    idx_delay = delay_to_plot[idx_avg_data]
    now_axs = select_axs_with_idx(each_axs, idx_axs=plot_pos, total_col=delay_fig_num_col, total_row=delay_fig_num_row)
    now_axs.plot(common_q[waxs_plot_mask], each_avg[waxs_plot_mask], label=f"{idx_delay}-th_{delay_list[idx_delay]}ns")
    # now_axs.set_ylim(avg_common_y_scale)
    # now_axs.set_xlim(1,6)
    now_axs.axhline(y=0, c='k', alpha=0.6)
    now_axs.legend()
    now_axs.grid(ls=":")

neg_avg_ax = each_axs[0][0]
neg_avg_ax.plot(common_q[waxs_plot_mask], mean_neg_diff[waxs_plot_mask], label="mean neg diff")
neg_avg_ax.axhline(y=0, c='k', alpha=0.6)
neg_avg_ax.legend()
neg_avg_ax.grid(ls=":")
# neg_avg_ax.set_ylim(avg_common_y_scale)

each_fig.set_tight_layout(True)
each_fig.show()

save_data = np.transpose(np.array([common_q, mean_neg_diff] + each_delay_diff))
save_header = "q_A^-1\tneg_diff_mean"
for delay_val in delay_list:
    save_header += f"\t{delay_val:.2e}ns"
save_file_name = f"{avg_save_dir}{now_run_name}_delay_avg.dat"
np.savetxt(save_file_name, save_data, header=save_header, fmt="%.8e")

# save_file_name_2 = f"{avg_save_dir}{now_run_name}_shot_num.txt"
# save_header_2 = [-3] + delay_list
# np.savetxt(save_file_name_2, )

if show_svd_analysis == True:

    all_data_list = [neg_diff_int_list]+norm_diff_int_list
    all_diff_data = np.concatenate(all_data_list)
    data_len_list = [len(each_data) for each_data in all_data_list]

    # all_diff_data = each_delay_diff
    # all_diff_data = np.array(all_diff_data)

    svd_q_mask = (common_q >= svd_q_range[0]) & (common_q <= svd_q_range[1])
    svd_target_data = all_diff_data[:, svd_q_mask]
    svd_q = common_q[svd_q_mask]

    now_svd = SVDCalc(np.transpose(svd_target_data))

    svd_fig, svd_axs = plt.subplots(ncols=2, nrows=2, figsize=(13, 8))
    sval_ax = svd_axs[0][0]
    int_ax = svd_axs[0][1]
    lsv_ax = svd_axs[1][0]
    rsv_ax = svd_axs[1][1]

    lsv_sep_fig, lsv_sep_axs = plt.subplots(ncols=1, nrows=svd_select_data_num, figsize=(8, 3 * svd_select_data_num))
    rsv_sep_fig, rsv_sep_axs = plt.subplots(ncols=1, nrows=svd_select_data_num, figsize=(8, 3 * svd_select_data_num))

    common_title = f"{folder_name} run{run_num}"
    common_title_full = f"{common_title} svd (q = {svd_q_range[0]} ~ {svd_q_range[1]})"
    now_svd.calc_svd()
    now_svd.plot_singular_val_given_axis(sval_ax)
    now_svd.pick_meaningful_data(svd_select_data_num)
    now_svd.plot_left_vec_given_axis(lsv_ax, plot_x_val=svd_q, title_data_name=common_title)

    prev_len = 0
    v_line_list = []
    for now_data_len in data_len_list:
        now_pos = prev_len + now_data_len
        rsv_ax.axvline(x=now_pos, ls='--', c='k')
        prev_len = now_pos
        v_line_list.append(now_pos)

    # now_svd.plot_right_vec(sep_graph=True, v_line_list=v_line_list)
    print(len(delay_list))

    now_svd.plot_right_vec_given_axis(rsv_ax, title_data_name=common_title,v_line_list=v_line_list)

    now_svd.plot_left_vec_given_axis(lsv_sep_axs, plot_x_val=svd_q, title_data_name=common_title, sep_graph=True)
    now_svd.plot_right_vec_given_axis(rsv_sep_axs, title_data_name=common_title, sep_graph=True, v_line_list=v_line_list)

    # now_svd.plot_right_vec_given_axis(rsv_ax, title_data_name=common_title, plot_x_val=[idx for idx in range(len(delay_list))],)
    # now_svd.plot_right_vec_given_axis(rsv_sep_axs, title_data_name=common_title, sep_graph=True,)

    target_data_len = len(svd_target_data)
    colors = sns.color_palette('viridis', target_data_len)
    for idx_data, each_data in enumerate(svd_target_data):
        now_color = colors[idx_data]
        int_ax.plot(svd_q, each_data, color=now_color)
    if target_data_len <= 5:
        int_ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    else:
        cmap = mpl.cm.viridis
        norm = mpl.colors.Normalize(vmin=0, vmax=target_data_len)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        divider = make_axes_locatable(int_ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        svd_fig.colorbar(sm, cax=cax, orientation='vertical')

    int_ax.set_title("I(q) used for svd")

    for each_ax in svd_axs.flatten():
        each_ax.grid(ls=':')

    svd_fig.suptitle(common_title_full)
    svd_fig.set_tight_layout(True)
    svd_fig.show()

    lsv_sep_fig.suptitle(common_title_full)
    lsv_sep_fig.set_tight_layout(True)
    lsv_sep_fig.show()

    rsv_sep_fig.suptitle(common_title_full)
    rsv_sep_fig.set_tight_layout(True)
    rsv_sep_fig.show()

    if save_svd_result == True:
        now_svd.file_output_svd_result(svd_save_dir, save_data_name=now_run_name, lsv_x_name="q_A^-1", lsv_x_val=svd_q,
                                       rsv_x_name="neg_after_on_shot_num")


diff_file_name = f"{diff_save_sub_dir}{now_run_name}_common_q.npy"
np.save(diff_file_name, np.array(common_q))
print("save common q :", diff_file_name)

diff_file_name = f"{diff_save_sub_dir}{now_run_name}_indiv_diff_neg.npy"
np.save(diff_file_name, np.array(neg_diff_int_list))
print("save indiv diff neg :", diff_file_name)

for idx_delay, delay_diff_list in enumerate(norm_diff_int_list):
    diff_file_name = f"{diff_save_sub_dir}{now_run_name}_indiv_diff_{idx_delay:02d}th_pos.npy"
    np.save(diff_file_name, np.array(delay_diff_list))
print("save each indiv diff pos :", diff_file_name)

save_file_name = f"{diff_save_sub_dir}{now_run_name}_pos_delay_list.dat"
np.savetxt(save_file_name, np.array(delay_list), header="delay_value(ns)", fmt="%.8e")