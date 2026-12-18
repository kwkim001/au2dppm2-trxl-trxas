"""Plotting helpers used by the data-processing scripts."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def select_axs_with_idx(whole_axs, idx_axs, total_col, total_row):
    now_row = idx_axs // total_col
    now_col = idx_axs % total_col
    if total_row == 1:
        if total_col == 1:
            now_axs = whole_axs
        else:
            now_axs = whole_axs[now_col]
    else:
        if total_col == 1:
            now_axs = whole_axs[now_row]
        else:
            now_axs = whole_axs[now_row][now_col]

    return now_axs

def split_given_size(data, size):
    return np.split(data, np.arange(size, len(data), size))

def plot_many_data(common_x, y_data_list, data_label_list=None, subplot_num_row=3, subplot_num_col=2, subplot_width=4, subplot_height=2,
                   suptitle_text=None, common_xlabel=None, common_ylabel=None, color_palette=None, num_plot_in_one_ax=5,
                   show_legend=False, outside_legend=False, common_xrange=None, common_yrange=None):
    if suptitle_text is None:
        suptitle_text = ""

    use_default_color = False
    if color_palette is None:
        use_default_color = True
        color_palette = 'viridis'

    if show_legend and (data_label_list is None):
        raise ValueError("data_label_list is not given but show_legend is True")

    plot_each_data_label = show_legend
    if data_label_list is None:
        data_label_list = [None] * len(y_data_list)
        plot_each_data_label = False

    num_subplot = subplot_num_row * subplot_num_col
    num_data_in_one_fig = num_subplot * num_plot_in_one_ax

    each_fig_data_list = split_given_size(y_data_list, num_data_in_one_fig)
    each_fig_label_list = split_given_size(data_label_list, num_data_in_one_fig)

    for idx_fig, now_fig_data in enumerate(each_fig_data_list):
        now_fig_label = each_fig_label_list[idx_fig]
        each_ax_data_list = split_given_size(now_fig_data, num_plot_in_one_ax)
        each_ax_label_list = split_given_size(now_fig_label, num_plot_in_one_ax)

        fig, axs = plt.subplots(subplot_num_row, subplot_num_col, figsize=(subplot_width * subplot_num_col, subplot_height * subplot_num_row))
        axs_list = axs.flatten()
        for idx_ax, now_ax_data in enumerate(each_ax_data_list):
            now_ax = axs_list[idx_ax]
            now_ax_label = each_ax_label_list[idx_ax]

            colors = sns.color_palette(color_palette, len(now_ax_data))  # default: viridis
            for idx_data, now_data in enumerate(now_ax_data):
                now_data_label = now_ax_label[idx_data]
                now_color = colors[idx_data]
                if use_default_color:
                    now_ax.plot(common_x, now_data, label=now_data_label)
                else:
                    now_ax.plot(common_x, now_data, label=now_data_label, color=now_color)

            if plot_each_data_label:
                if outside_legend:
                    now_ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
                else:
                    now_ax.legend()

            if common_xlabel is not None:
                now_ax.set_xlabel(common_xlabel)
            if common_ylabel is not None:
                now_ax.set_ylabel(common_ylabel)
            now_ax.grid(ls=':')

            if num_data_in_one_fig == 1:
                now_ax.set_title(each_ax_label_list[0])

            if common_xrange is not None:
                now_ax.set_xlim(common_xrange)
            if common_yrange is not None:
                now_ax.set_ylim(common_yrange)

        fig.set_tight_layout(True)
        fig.suptitle(suptitle_text)
        fig.show()

