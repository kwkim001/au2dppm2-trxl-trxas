"""Analysis of time-resolved X-ray absorption (TR-XAS) energy scans measured at beamline NW14A (KEK PF).

load_file() reads the raw scan files (*.dat) of one run together with the delays written in its log file (*.log),
XAS normalizes each scan (pre-edge average = 0, post-edge average = 1, using the first and last 10 points) and
forms the laser-on minus reference difference, and XasGroup averages the scans of several runs for each delay.
"""
import numpy as np
import matplotlib.pyplot as plt
import glob
import math

weird_point_dict = {  # run_num: [weird_point 0-base idx]
    "Au_002_003_0101_01001.dat": [0],
    "Au_009_004_0101_01001.dat": [0]
}

weird_file_keys = list(weird_point_dict.keys())


class XasGroup:
    def __init__(self, xas_list, family_name):

        self.xas_list = xas_list
        self.axis = xas_list[0].axis
        self.maximum_ax = self.axis[0]
        self.scan_type = xas_list[0].scan_type
        self.family_name = family_name
        self.delay_full_list = [int(x.delay) for x in self.xas_list]
        dl = list(set(self.delay_full_list))
        self.delay_list = np.array(dl)
        self.subgroup_for_delay = []
        self.timezero = 0

        self.run_list = []
        self.diff = []
        self.diff_avg = []
        self.diff_std = []
        self.pos = []
        self.pos_avg = []
        self.pos_std = []
        self.neg = []
        self.neg_avg = []
        self.neg_std = []

    def make_average(self):
        if self.scan_type == "Time_ps":
            self.axis_check()
            self.total_average()
        elif self.scan_type == "Energy_eV":
            for delay in self.delay_list:
                temp = [x for x in self.xas_list if int(x.delay) == delay]
                if len(temp) != 0:
                    self.subgroup_for_delay.append(XasGroup(temp, f"{self.family_name}_{delay}"))
                    self.subgroup_for_delay[-1].total_average()
                else:
                    print(f"Delay {delay} is empty.")
                    self.delay_list = np.delete(self.delay_list, np.where(self.delay_list == delay))
            self.run_list = np.array(self.subgroup_for_delay[0].run_list)
        self.delay_list = [int(x) for x in self.delay_list]

    def axis_check(self):
        axlen = [len(x.axis[0]) for x in self.xas_list]
        if np.max(axlen - np.roll(axlen, 1)) == 0:
            return

        for xas in self.xas_list:
            if xas.axis[0][-1] > 1000000:
                xas.I0_avg = xas.I0_avg[:-1]
                xas.normed_pos_avg = xas.normed_pos_avg[:-1]
                xas.normed_pos_std = xas.normed_pos_std[:-1]
                xas.normed_neg_avg = xas.normed_neg_avg[:-1]
                xas.normed_neg_std = xas.normed_neg_std[:-1]
                xas.diff_avg = xas.diff_avg[:-1]
                xas.diff_std = xas.diff_std[:-1]
                xas.axis = xas.axis[:, :-1]
                xas.diff = xas.diff[:, :-1]

        print("Axis length is different.")
        maximum_ax = np.array([])
        for xas in self.xas_list:
            maximum_ax = np.union1d(maximum_ax, xas.axis[0])
        self.maximum_ax = maximum_ax
        for xas in self.xas_list:
            if len(xas.axis[0]) < len(maximum_ax):
                empty = []
                for xidx, xval in enumerate(maximum_ax):
                    if xval not in xas.axis[0]:
                        empty.append(xidx)

                for xidx in empty:
                    xas.I0_avg = np.insert(xas.I0_avg, xidx, np.nan)
                    xas.normed_pos_avg = np.insert(xas.normed_pos_avg, xidx, np.nan)
                    xas.normed_pos_std = np.insert(xas.normed_pos_std, xidx, np.nan)
                    xas.normed_neg_avg = np.insert(xas.normed_neg_avg, xidx, np.nan)
                    xas.normed_neg_std = np.insert(xas.normed_neg_std, xidx, np.nan)
                    xas.diff = np.insert(xas.diff, xidx, np.nan, axis=1)
                    xas.diff_avg = np.insert(xas.diff_avg, xidx, np.nan)
                    xas.diff_std = np.insert(xas.diff_std, xidx, np.nan)

                    xas.axis = [maximum_ax]*len(xas.axis)

    def total_average(self):
        self.run_list = np.array([x.run_num for x in self.xas_list])

        self.diff = np.array([x.diff_avg for x in self.xas_list])
        self.diff_avg = np.nanmean(self.diff, axis=0)
        temp = np.array([x.diff_std for x in self.xas_list])
        if np.sum(np.square(temp)) == 0:
            self.diff_std = np.nanstd(self.diff, axis=0)
        else:
            self.diff_std = np.sqrt(np.sum(np.square(temp), axis=0)) / (len(self.xas_list))

        self.pos = np.array([x.normed_pos_avg for x in self.xas_list])
        self.pos_avg = np.nanmean(self.pos, axis=0)
        temp = np.array([x.normed_pos_std for x in self.xas_list])
        self.pos_std = np.sqrt(np.sum(np.square(temp), axis=0)) / (len(self.xas_list))

        self.neg = np.array([x.normed_neg_avg for x in self.xas_list])
        self.neg_avg = np.nanmean(self.neg, axis=0)
        temp = np.array([x.normed_neg_std for x in self.xas_list])
        self.neg_std = np.sqrt(np.sum(np.square(temp), axis=0)) / (len(self.xas_list))

        self.family_name = self.family_name

    def show_indiv_spectrum(self, xlim=None, ylim=None, xlog= False):

        if len(self.xas_list) > 9:
            fignum = math.ceil(len(self.xas_list)/9)
        else:
            fignum = 1
        xasnum = len(self.xas_list)

        for fn in range(fignum):

            if xasnum == 0:
                continue
            elif xasnum > 9:
                axnum = 9
            else:
                axnum = xasnum

            if axnum > 2:
                row = math.ceil(axnum / 3)
                col = 3
            else:
                row = 2
                col = axnum

            if row == 1:
                row = 2

            fig, ax = plt.subplots(row, col, figsize=(col*6, row*4))
            fig.suptitle(f"Individual spectrums")
            if self.scan_type == "Energy_eV":
                lbl = "delay"
            else:
                lbl = None

            if axnum > 1:
                for i in range(axnum):
                    x = self.xas_list[i + fn*9]
                    x.show_spectrum(ax[i//3][i%3], xlim, ylim, xlog, labelfmt=lbl)
            else:
                if self.scan_type == "Energy_eV":
                    self.xas_list[0 + fn*9].show_spectrum(ax[0], xlim, ylim, xlog, labelfmt=lbl)
                else:
                    self.xas_list[0 + fn*9].show_spectrum(ax[0], (-600, 1E3), ylim, False)
                    self.xas_list[0 + fn*9].show_spectrum(ax[-1], (100, 1E6), ylim, True)

            plt.tight_layout()
            fig.show()

            xasnum = xasnum - 9

    def show_linearity(self, canvas=None):
        if canvas is None:
            fig, canvas = plt.subplots(1, 1)
            plot = True
        else:
            plot = False

        if self.scan_type == "Energy_eV":
            for x in self.xas_list:
                canvas.scatter(x.I2, x.I4, label=f"{self.family_name}_{x.run_num:03d}.dat")
            canvas.set_xlabel("PLT1 OFF")
            canvas.set_ylabel("PLT2 OFF")
        elif self.scan_type == "Time_ps":
            plt1_corr = np.average(np.array([x.I2 for x in self.xas_list]))
            plt2_corr = np.average(np.array([x.I4 for x in self.xas_list]))

            for x in self.xas_list:
                canvas.scatter(x.I2 / plt1_corr, x.I1 / plt1_corr, c='r')
                canvas.scatter(x.I3 / plt2_corr, x.I4 / plt2_corr, c='b')
            canvas.set_xlabel("OFF/offavg")
            canvas.set_ylabel("ON/offavg")
            canvas.legend(title=f'      off avg\nplt1:{plt1_corr:.3e}\nplt2:{plt2_corr:.3e}')

        canvas.set_title("Linearity")
        if plot:
            fig.show()
        else:
            return canvas

    def save_indiv_file(self, path):
        for xas_idx, xas in enumerate(self.xas_list):
            save_path = f"{path}{xas.filename}_norm.dat"
            save_xas = self.xas_list[xas_idx]
            np.savetxt(save_path, np.transpose(np.array(
                [save_xas.axis[0], save_xas.normed_pos_avg, save_xas.normed_neg_avg, save_xas.diff_avg])),
                       fmt="%8e", delimiter='\t', header=f"{save_xas.scan_type}\tpos\tneg\tdiff")
            print(save_path)

    def make_static_file(self, filename, show=False):
        if self.scan_type == "Energy_eV":
            x = self.axis[0]
            neg = []
            for sub in self.subgroup_for_delay:
                neg.append(sub.neg_avg)
            y = np.average(neg, axis=0)
            if show:
                plt.plot(x, y)
                plt.show()
            np.savetxt(filename, np.transpose([x, y]), fmt="%8e", delimiter='\t', header="time\tneg")
            print(filename)
        else:
            print("This function is only for Energy scan.")

    def save_average_file(self, path, filename=""):
        print("\n###  Saving average file...  ###\n")

        def save(xas, filename):
            if filename == "":
                filename = f'{xas.family_name}_{xas.run_list[0]}_to_{xas.run_list[-1]}_avg.dat'

            savearr = [xas.maximum_ax, xas.pos_avg, xas.pos_std, xas.neg_avg, xas.neg_std, xas.diff_avg, xas.diff_std]
            savearr = np.transpose(np.array(savearr))
            header = f"{xas.xas_list[0].scan_type}\tPos_average\tPos_std\tNeg_average\tNeg_std\tDiff_average\tDiff_std"
            np.savetxt(f"{path}{filename}", savearr, header=header, fmt="%8e", delimiter='\t')
            print(f"{path}{filename}")

        if self.scan_type == "Time_ps":
            save(self, filename)

        elif self.scan_type == "Energy_eV":
            for xas in self.subgroup_for_delay:
                xas.family_name = xas.family_name+"ps"
                save(xas, filename)

    def show_average(self, canvas=None, fit=False):

        if self.scan_type == "Energy_eV":
            color = plt.cm.viridis(np.linspace(0, 1, len(self.delay_list)))
            totalfig, totalcanvas = plt.subplots(1, 1, figsize=(8, 4))
            self.subgroup_for_delay.sort(key=lambda x: int(x.delay_list[0]))
            for xas, c in zip(self.subgroup_for_delay, color):
                totalcanvas.plot(xas.axis[0], xas.diff_avg, label=f"{(int(xas.delay_list[0])-self.timezero):4.2e} ps", c=c)
            totalcanvas.set_xlabel(self.scan_type)
            totalcanvas.set_ylabel("difference")
            totalcanvas.legend(title="delay", bbox_to_anchor=(1, 0.5), loc='center left')
            totalcanvas.set_title("Energy Difference")
            totalcanvas.grid(True)
            plt.tight_layout()
            totalfig.show()

        elif self.scan_type == "Time_ps":
            if canvas is None:
                fig, canvas = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
                plot = True
            else:
                plot = False
            self.plot_average(canvas=canvas[0], xlog=False, xlim=(-500, 1000))
            self.plot_average(canvas=canvas[1], xlog=True, xlim=(1000, 2E6))

            plt.tight_layout()
            plt.subplots_adjust(wspace=0)
            fig.show()

            if fit:
                fit_time_range = [0, 1e7]

                time = self.axis[0]
                diff = self.diff_avg
                plt.plot(time, diff, label="data", color='k')

                def exp_fit(x, a, b, c):
                    return a * np.exp(-b * x) + c

                fit_time = time[(time > fit_time_range[0]) & (time < fit_time_range[1])]
                fit_diff = diff[(time > fit_time_range[0]) & (time < fit_time_range[1])]

                from scipy.optimize import curve_fit
                popt, pcov = curve_fit(exp_fit, fit_time, fit_diff, p0=[1, 1e-4, 0])
                plt.plot(fit_time, exp_fit(fit_time, *popt), label="fit", color='r')

                plt.legend(title=f"run_{self.run_list[0]} to {self.run_list[-1]}\ntau={1/popt[1]:.2e} ps")
                plt.title("Exponential Fit")
                plt.show()

    def plot_average(self, canvas=None, xlog=False, xlim=None, ylim=None):
        plot = False
        if canvas is None:
            fig, canvas = plt.subplots(1, 1)
            plot = True

        if xlim is not None:
            canvas.set_xlim(xlim)
        if ylim is not None:
            canvas.set_ylim(ylim)
        if xlog:
            canvas.set_xscale("log")

        if self.scan_type == "Time_ps":
            lbl = self.run_list
        elif self.scan_type == "Energy_eV":
            lbl = self.delay_full_list

        for idx, now_diff in enumerate(self.diff):
            canvas.scatter(self.maximum_ax, now_diff, label=lbl[idx], lw=2)

        if self.scan_type == "Time_ps":
            canvas.errorbar(self.maximum_ax, self.diff_avg, capsize=5, yerr=self.diff_std, c='k', label="avg")

        canvas.set_xlabel(self.xas_list[0].scan_type)
        canvas.set_ylabel("difference")
        canvas.legend(ncol=math.ceil((len(self.diff)+1)/4), fontsize=7)
        canvas.set_title("Average of All Runs")
        canvas.grid(True)
        # canvas.set_ylim(-0.001, 0.001)

        if plot:
            fig.show()

        return canvas

class XAS:
    def __init__(self, data, run_num, scan_type, filename=""):
        self.run_num = run_num
        self.delay = 0
        self.scan_type = scan_type
        self.filename = filename

        if scan_type == "Energy_eV":
            self.axis = data[:, :, 0]
        elif scan_type == "Time_ps":
            self.axis = data[:, :, 1]

        if self.axis[0, 1] - self.axis[0, 0] < 0:
            self.axis = np.flip(self.axis)
            data = np.flip(data, axis=1)

        self.I0 = data[:, :, 3]
        self.Ipos = data[:, :, 4]
        self.Ineg = data[:, :, 5]
        self.I1 = data[:, :, 6]
        self.I2 = data[:, :, 7]
        self.I3 = data[:, :, 8]
        self.I4 = data[:, :, 9]

        if scan_type == "Energy_eV":
            self.normed_pos, self.normed_neg, self.diff = escan_normalization(self.Ipos, self.Ineg, self.I0)
        else:
            self.normed_pos = np.divide(self.Ipos, self.I0)
            self.normed_neg = np.divide(self.Ineg, self.I0)
            self.diff = self.normed_pos - self.normed_neg
            self.diff = self.diff - np.average(self.diff[0], self.diff[1])

        self.I0_avg = np.nanmean(self.I0, axis=0)
        self.normed_pos_avg = np.nanmean(self.normed_pos, axis=0)
        self.normed_pos_std = np.nanstd(self.normed_pos, axis=0)
        self.normed_neg_avg = np.nanmean(self.normed_neg, axis=0)
        self.normed_neg_std = np.nanstd(self.normed_neg, axis=0)
        self.diff_avg = np.nanmean(self.diff, axis=0)
        self.diff_std = np.nanstd(self.diff, axis=0)

    def show_spectrum(self, ax=None, xlim=None, ylim=None, xlog=False, labelfmt=None):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(8, 8))
            plot = True
        else:
            plot = False

        for idx, diff in enumerate(self.diff):
            ax.plot(self.axis[idx], diff, "o") # , label=f"run_{self.run_num}")
        if xlim is not None:
            ax.set_xlim(xlim[0], xlim[1])
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])
        if xlog:
            ax.set_xscale("log", base=10)

        if labelfmt is None:
            lbl = f"run_{self.run_num}"
        elif labelfmt == "delay":
            lbl = f"{float(self.delay)/1000} ns run{self.run_num}"

        ax.plot(self.axis[0], self.diff_avg,  c='k', label=f'average', lw=2)
        ax.legend(title=lbl)
        ax.set_xlabel(self.scan_type)
        ax.grid(True)
        if plot:
            fig.show()
        else:
            return ax


def escan_normalization(Ipos, Ineg, I0):
    normed_pos = np.divide(Ipos, I0)
    normed_neg = np.divide(Ineg, I0)

    if len(normed_pos[0]) > 10:
        pos_base = np.average(normed_pos[:, :10], axis=1)
        pos_tail = np.average(normed_pos[:, -10:], axis=1)
    else:
        pos_base = normed_pos[:, 0]
        pos_tail = normed_pos[:, -1]

    new_pos = []
    for idx, now_pos in enumerate(normed_pos):
        new_pos.append(np.divide((now_pos - pos_base[idx]),(pos_tail[idx]-pos_base[idx])))
    normed_pos = np.array(new_pos)

    if len(normed_pos[0]) > 10:
        neg_base = np.average(normed_neg[:, :10], axis=1)
        neg_tail = np.average(normed_neg[:, -10:], axis=1)
    else:
        neg_base = normed_pos[:, 0]
        neg_tail = normed_pos[:, -1]

    new_neg = []
    for idx, now_neg in enumerate(normed_neg):
        new_neg.append((now_neg - neg_base[idx])/(neg_tail[idx]-neg_base[idx]))
    normed_neg = np.array(new_neg)

    diff = normed_pos - normed_neg

    return normed_pos, normed_neg, diff


def load_file(run_num, directory, family_name, t0):
# Read raw data files
# Read the list of bad files
    try:
        badf = open("bad_file.txt", "r")
        badfile = badf.read().splitlines(False)
        badf.close()
    except:
        badfile = []

# Common name of series of files for each run
    now_fname = f"{directory}{family_name}_{run_num:03d}"

# Load delays from the log file
    log_file = glob.glob(f"{now_fname}*.log")
    try:
        log = open(log_file[0], 'r')
        delayLine = False
        while True:
            line = log.readline()
            if delayLine:
                delay = [math.floor(float(d)) for d in line[:-1].split(",")]
                print(delay)
                break
            elif "-2000" in line:
                delayLine = True
    except:
        delay = [0]
        print("There is no log file...")

# Time-zero correction for early time delays
    temp = []
    for d in delay:
        if d < 1E4:
            temp.append(d-t0)
        else:
            temp.append(d)
    delay = temp
# Load files for each run
    file_list = glob.glob(f"{now_fname}*.dat")
    if len(file_list) == 0:
        print(f"No file found for run {now_fname}!")
        return []
    file_list.sort()

    dat = []

    f = open(file_list[0], 'r')
    header = f.readline().split()
    f.close()

    print(f"File:\t{file_list[0]} ~ {file_list[-1]}.")

    # For Time Scan
    if header[0] == "energy":
        pts = 0
        # Bad file filtration
        for file in file_list:
            now_dat = np.loadtxt(file, skiprows=1)
            print(file)
            if family_name+"_"+file[-11:-4] in badfile:
                print(f"File {file} is bad. SKIP")
                continue
            elif family_name+"_"+file[-22:-4] in badfile:
                print(f"File {file} is bad. SKIP")
                continue

            if len(now_dat.shape) == 1:
                print(f"File {file} has different number of points. SKIP")
                continue
            elif pts > len(now_dat[:, 0]):
                print(f"File {file} has different number of points. SKIP")
                continue
            pts = len(now_dat[:, 0])
            dat.append(now_dat)

        dat = np.array(dat)

        if np.sum(np.abs(dat[0, :, 2] - np.flip(dat[0, :, 2]))) > 1:
            print("Data is not symmetric. Reconstructing...")
            half_axis = sorted(list(set(dat[0, :, 2].tolist())))[:-1]
            other_half = sorted(half_axis, reverse=True)
            other_half[0] = other_half[0] + 0.1
            new_axis = half_axis + other_half

            halfarg = np.argmax(dat[0, :, 2])

            empty = []

            newdat = np.zeros((len(dat), len(new_axis), len(dat[0,0,:])))
            newdat = np.where(newdat == 0, np.nan, newdat)

            for idx, axis in enumerate(new_axis):
                if idx < len(new_axis)//2:
                    if axis in dat[0, :halfarg, 2]:
                        newdat[:, idx, :] = dat[:, np.where(dat[0, :halfarg, 2] == axis)[0][0], :]
                else:
                    if axis in dat[0, halfarg:, 2]:
                        newdat[:, idx, :] = dat[:, halfarg+np.where(dat[0, halfarg:, 2] == axis)[0][0], :]

            newdat[:,:,2] = new_axis

        refined_data = dat[:, :len(dat[0, :, 0]) // 2, :] + np.flip(dat[:, len(dat[0, :, 0]) // 2:, :], axis=1)
        refined_data[:, :, :3] = dat[:, :len(dat[0, :, 0]) // 2, :3]
        refined_data[:, :, 3] = refined_data[:, :, 3] - t0
        now_scan = [XAS(refined_data, run_num, "Time_ps", now_fname[len(directory):])]

    elif header[0] == 'SetEne':
        data_for_each_delay = [[] for _ in range(len(delay))]
        ptnum = 0
        for idx, file in enumerate(file_list):
            now_dat = np.loadtxt(file, skiprows=1)
            if idx == 0:
                ptnum = now_dat.shape[0]
            if len(now_dat.shape) == 1:
                print(f"File {file} has different number of points. SKIP")
                continue
            elif len(now_dat[:, 0]) != ptnum:
                print(f"File {file} has different number of points. SKIP")
                continue

            if family_name+"_"+file[-22:] in weird_file_keys:
                for pt in weird_point_dict[family_name+"_"+file[-22:]]:
                    now_dat[pt] = np.ones(np.shape(now_dat[pt])) * np.nan
            elif family_name+"_"+file[-11:] in weird_file_keys:
                for pt in weird_point_dict[family_name+"_"+file[-11:]]:
                    now_dat[pt] = np.ones(np.shape(now_dat[pt])) * np.nan

            data_for_each_delay[idx % len(delay)].append(now_dat)

        now_scan = []
        for i, d in enumerate(data_for_each_delay):
            d = np.array(d)
            if len(d) == 0:
                continue
            nXAS = XAS(d, run_num, "Energy_eV", filename=f"{now_fname[len(directory):]}_{delay[i]}ps")
            nXAS.delay = delay[i]
            now_scan.append(nXAS)

    else:
        raise NameError(f"Please check the file format: headers are {header}")

    return now_scan
