"""Azimuthal integration of the 2D MarCCD scattering images into 1D curves (pyFAI)."""
import pyFAI
import pyFAI.azimuthalIntegrator
import pyFAI.detectors
import numpy as np
import os
import matplotlib.pyplot as plt
from marccd import MarCCD

def load_n_azi_intg(file_common_path, common_save_path, folder_name, run_num, poni_file, mask_file_name,
                    dark_file_name=None, do_overwrite_file=False, do_intg_neg_data=False):
    """Azimuthally integrate the laser-on ("_on") and negative-delay ("_neg") MarCCD images of one run.

    file_common_path : directory containing <folder_name>/run###/ with the raw .mccd images and run###_delayinfo.log
    common_save_path : directory where the 1D curves (run###_shot###_on.dat / _off.dat) are written
    poni_file        : pyFAI geometry file obtained from the calibrant
    mask_file_name   : detector mask (.npy)
    dark_file_name   : optional dark image (.npy) subtracted before integration
    """
    num_data_in_plot = 15

    now_run_name = f"run{run_num:03d}"

    save_sub_folder = f"{common_save_path}{now_run_name}/"

    try:
        os.mkdir(save_sub_folder)
    except FileExistsError:
        print("dir already exist : ", save_sub_folder)

    now_run_dir = f"{file_common_path}{folder_name}/{now_run_name}/"
    dir_file_list = os.listdir(now_run_dir)
    delay_info_file = f"{now_run_dir}{now_run_name}_delayinfo.log"
    delay_list = np.loadtxt(delay_info_file)

    print("now run delay list : ", delay_list)
    on_file_name_list = []
    neg_file_name_list = []
    for each_file_name in dir_file_list:
        if each_file_name.startswith(f"{now_run_name}_on") and each_file_name.endswith(".mccd"):
            on_file_name_list.append(each_file_name)
        elif each_file_name.startswith(f"{now_run_name}_neg") and each_file_name.endswith(".mccd"):
            neg_file_name_list.append(each_file_name)
    on_file_name_list.sort()
    neg_file_name_list.sort()
    print(f"total (on) {len(on_file_name_list)} shots : {(len(on_file_name_list) / delay_list.size):.2f} shots per delay")
    ai = pyFAI.load(poni_file)
    mask = np.load(mask_file_name)

    if dark_file_name is not None:
        dark_img = np.load(dark_file_name)

        q_val, dark_int = ai.integrate1d(dark_img, npt=1024, mask=mask, unit="q_A^-1", polarization_factor=0.99)

    now_img_cnt = 0

    for shot_idx, now_file_name in enumerate(on_file_name_list):
        save_on_file = f"{save_sub_folder}{now_run_name}_shot{shot_idx:03d}_on.dat"

        # do overwirte True : do integrate1d
        # False : file exist -> skip
        # False : file not exist -> do
        # Thus : (do ovewrite) or (file not exist)

        if do_overwrite_file or (not os.path.isfile(save_on_file)):
            now_on_img_name = f"{now_run_dir}{now_file_name}"
            if dark_file_name is None:
                on_img = np.array(MarCCD(now_on_img_name).image)
            else:
                on_img = np.array(MarCCD(now_on_img_name).image) - dark_img

            now_q, now_on_int = ai.integrate1d(data=on_img, npt=1024, mask=mask, unit="q_A^-1",
                                               polarization_factor=0.99, filename=save_on_file)
            now_img_cnt += 1
        print_per_shot = 20
        if (shot_idx % print_per_shot) == (print_per_shot - 1):
            print(f"integrate done until shot{shot_idx + 1}")
    now_img_cnt = 0

    if do_intg_neg_data:
        for shot_idx, now_file_name in enumerate(neg_file_name_list):
            save_neg_file = f"{save_sub_folder}{now_run_name}_shot{shot_idx:03d}_off.dat"

            if do_overwrite_file or (not os.path.isfile(save_neg_file)):
                now_on_img_name = f"{now_run_dir}{now_file_name}"
                if dark_file_name is None:
                    on_img = np.array(MarCCD(now_on_img_name).image)
                else:
                    on_img = np.array(MarCCD(now_on_img_name).image) - dark_img

                now_q, now_on_int = ai.integrate1d(data=on_img, npt=1024, mask=mask, unit="q_A^-1",
                                                   polarization_factor=0.99, filename=save_neg_file)
                now_img_cnt += 1
            print_per_shot = 20
            if (shot_idx % print_per_shot) == (print_per_shot - 1):
                print(f"integrate done until shot{shot_idx + 1}")
