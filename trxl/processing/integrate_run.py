"""Step 1: integrate all images of the selected runs. Set the paths below before running."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from trxl.processing.integrate_images import load_n_azi_intg

########## set these for your data ##########
file_common_path = "path/to/raw_images/"        # contains <folder_name>/run###/
common_save_path = "path/to/shot_azi_intg/"     # output directory for 1D curves
poni_file = "path/to/calibration.poni"
mask_file_name = "path/to/mask.npy"
folder_name = "sample_name"
run_num_list = [1, 2, 3]
do_overwrite_file = True
do_intg_neg_data = True
#############################################

if do_overwrite_file:
    print("overwrite exist file")

for run_num in run_num_list:
    print(f"{run_num}th run is under processing")
    load_n_azi_intg(file_common_path, common_save_path, folder_name, run_num, poni_file, mask_file_name,
                    do_overwrite_file=do_overwrite_file, do_intg_neg_data=do_intg_neg_data)
