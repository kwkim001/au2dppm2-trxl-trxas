"""TR-XAS difference spectra at 100 ps near the Au L3 edge (Extended Data Fig. 5b).

Raw energy scans of the catalyst-only solution (file prefix "Au") and the reaction mixture (file prefix
"Au_subst_base") are normalized, averaged over scans and runs, and the 100 ps difference spectra are plotted
and saved as text files.

Time zero (T0, ps) was re-determined between runs, and the nominal delays were shifted accordingly so that the
real delays are the same (100 ps, 562 ps, 3.16 ns, ...). Delays below 10 ns are corrected as (nominal - T0).
"""
import os
import sys
import io
import contextlib
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
import numpy as np
from matplotlib import pyplot as plt
from trxas.xas_analyzer import load_file, XasGroup

DATA = os.path.join(REPO, "data", "trxas")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

DELAY_PS = 100
# sample: (data folder, file prefix, {run number: T0 in ps}, plot color)
SAMPLES = {
    "catalyst-only": ("catalyst_only", "Au", {1: -68, 2: -68, 9: -100}, "k"),
    "reaction mixture": ("reaction_mixture", "Au_subst_base", {1: -68, 5: -100}, "r"),
}

fig, ax = plt.subplots(figsize=(6, 4))
for label, (folder, prefix, runs, color) in SAMPLES.items():
    directory = os.path.join(DATA, folder) + os.sep
    scans = []
    with contextlib.redirect_stdout(io.StringIO()):   # load_file prints every file it reads
        for run_num, t0 in runs.items():
            scans += load_file(run_num, directory, prefix, t0)
    group = XasGroup(scans, prefix)
    group.make_average()

    sub = [g for g in group.subgroup_for_delay if g.delay_list[0] == DELAY_PS]
    assert len(sub) == 1, f"no {DELAY_PS} ps data for {label}"
    sub = sub[0]
    energy = sub.axis[0]
    print(f"{label}: {DELAY_PS} ps spectrum averaged over runs {list(sub.run_list)}")

    ax.plot(energy, sub.diff_avg, color=color, label=label)
    ax.fill_between(energy, sub.diff_avg - sub.diff_std, sub.diff_avg + sub.diff_std, color=color, alpha=0.2, lw=0)
    np.savetxt(os.path.join(OUT, f"edfig5b_{folder}_{DELAY_PS}ps.txt"),
               np.transpose([energy, sub.diff_avg, sub.diff_std]), fmt="%.8e", delimiter="\t",
               header="energy_eV\tdiff_avg\tdiff_std")

ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel("X-ray energy (eV)")
ax.set_ylabel("difference absorption (norm.)")
ax.set_title(f"TR-XAS, {DELAY_PS} ps")
ax.legend()
fig.tight_layout()
plt.show()
