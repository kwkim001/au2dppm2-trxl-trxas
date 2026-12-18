"""Singular value decomposition of the TRXL data of the reaction mixture (Extended Data Fig. 3).

The data matrix has one column per time delay (100 ps - 1 us, 17 delays) and one row per q point.
Q_WEIGHTED = True decomposes qDeltaS(q, t); False decomposes DeltaS(q, t).
The first N_COMPONENTS left singular vectors (LSVs), right singular vectors (RSVs, scaled by the singular
values) and the singular values are plotted and saved as text files.
"""
import os
import sys
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
import numpy as np
from matplotlib import pyplot as plt
from trxl.svd import SVDCalc

Q_WEIGHTED = True
Q_RANGE = None          # e.g. (2, 8.5) to restrict the q range; None uses the full q range
N_COMPONENTS = 6

DATA = os.path.join(REPO, "data", "trxl")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

t_delay = [0.1, 0.178, 0.316, 0.562, 1.0, 1.78, 3.16, 5.62, 10.0, 17.8, 31.6, 56.2, 100.0, 178.0, 316.0, 562.0, 1000.0]

q = np.load(os.path.join(DATA, "q.npy"))
dS = np.transpose([np.load(os.path.join(DATA, "reaction_mixture", f"{t}_avg_diff.npy")) for t in t_delay])
if Q_RANGE is not None:
    q_mask = (q >= Q_RANGE[0]) & (q <= Q_RANGE[1])
    q, dS = q[q_mask], dS[q_mask]
data = q[:, np.newaxis] * dS if Q_WEIGHTED else dS

svd = SVDCalc(data)
svd.calc_svd()
svd.pick_meaningful_data(N_COMPONENTS)

fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for i in range(N_COMPONENTS):
    axs[0].plot(q, svd.meanLeftVec[:, i] - 0.15 * i, label=f"LSV {i + 1}")
    axs[1].plot(t_delay, svd.meanRightVec[:, i] * svd.meanSingValVec[i], marker="o", label=f"RSV {i + 1} x S{i + 1}")
axs[0].set_xlabel("q (1/Å)")
axs[0].set_title("left singular vectors (offset)")
axs[1].set_xscale("log")
axs[1].set_xlabel("time delay (ns)")
axs[1].set_title("right singular vectors x singular value")
axs[2].plot(np.arange(1, 11), svd.singValVec[:10], marker="o")
axs[2].set_xlabel("index")
axs[2].set_title("singular values")
for ax in axs[:2]:
    ax.legend(fontsize=7)
fig.tight_layout()
plt.show()

svd.file_output_svd_result(OUT + os.sep, save_data_name="edfig3_reaction_mixture",
                           lsv_x_name="q", lsv_x_val=q, rsv_x_name="time_delay_ns", rsv_x_val=np.array(t_delay))
