"""Figures 1-3 for the R1 revision, drawn from the frozen results. Usage: make_figures.py OUTDIR [--png]"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np, pandas as pd

H = Path(__file__).parent; OUT = Path(sys.argv[1]); PNG = "--png" in sys.argv
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
LAB = {"D1_anhedonia": "Anhedonia", "D2_depressed_mood": "Depressed mood", "D3_fatigue": "Fatigue", "D4_appetite": "Appetite change",
       "D5_worthlessness": "Worthlessness", "D6_concentration": "Concentration", "D7_psychomotor": "Psychomotor change",
       "D8_death_self_harm": "Death/self-harm thoughts", "S1_sleep_disturbance": "Sleep disturbance", "S2_short_sleep": "Short sleep",
       "S3_frequent_snoring": "Frequent snoring", "S4_sdb_symptom": "SDB symptom", "S5_daytime_sleepiness": "Daytime sleepiness"}
N = list(LAB); BLUE, RED, GREY = "#2F5D8C", "#B5485D", "#6B7280"
XL = "Model-implied conditional contrast, $R_{\\mathrm{prop}}$"


def save(fig, name):
    if PNG: fig.savefig(OUT / f"{name}.png", dpi=150)
    else: fig.savefig(OUT / f"{name}.tif", dpi=1200, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


# Figure 1: circular layout keeps every label outside the edges
J = [np.load(H / f"input/J_{c}.npy") for c in ("derivation", "validation")]
fig, axes = plt.subplots(2, 1, figsize=(5.6, 9.4))
order = [2, 0, 1, 4, 7, 6, 5, 3, 9, 10, 11, 12, 8]
ang = {n: np.pi / 2 - 2 * np.pi * k / 13 for k, n in enumerate(order)}
for ax, M, other, let in zip(axes, J, J[::-1], "AB"):
    for i in range(13):
        for j in range(i + 1, 13):
            if M[i, j] != 0:
                only = other[i, j] == 0
                ax.plot(*zip(*[(np.cos(ang[k]), np.sin(ang[k])) for k in (i, j)]), lw=0.5 + 2.2 * abs(M[i, j]),
                        color="#D9822B" if only else GREY, ls=(0, (3, 1.5)) if only else "-", alpha=.85, zorder=1, solid_capstyle="round")
    for i, n in enumerate(N):
        x, y = np.cos(ang[i]), np.sin(ang[i]); dep = n[0] == "D"
        ax.scatter(x, y, s=130, marker="o" if dep else "D", color=BLUE if dep else RED, zorder=3, edgecolor="white")
        ax.text(1.11 * x, 1.11 * y, LAB[n].replace("Death/self-harm thoughts", "Death/self-harm\nthoughts"), fontsize=11,
                ha="center" if abs(x) < .2 else ("left" if x > 0 else "right"), va="bottom" if y > .9 else ("top" if y < -.9 else "center"))
    ax.set_xlim(-1.95, 1.95); ax.set_ylim(-1.2, 1.25); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-1.9, 1.15, let, fontsize=14, fontweight="bold")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="Depression node"), Line2D([], [], marker="D", ls="", color=RED, ms=8, label="Sleep node"),
                    Line2D([], [], color=GREY, lw=2, label="Edge in both cycles"), Line2D([], [], color="#D9822B", lw=2, ls=(0, (3, 1.5)), label="Edge in this cycle only")],
           loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.07, hspace=.02); save(fig, "06_Figure1")

T = pd.read_csv(H / "results/contrasts_all_variants.csv").query("quantity=='Rprop' and variant=='primary'").set_index("node")
# Figure 2
d = T.sort_values("derivation"); y = np.arange(13)
fig, ax = plt.subplots(figsize=(6.5, 5.6))
for c, off, m, col, lab in (("derivation", .16, "o", BLUE, "2015-2016 derivation"), ("replication", -.16, "D", RED, "2017-2018 replication")):
    ax.hlines(y + off, d[c + "_lo"], d[c + "_hi"], color=col, lw=1.6)
    ax.plot(d[c], y + off, m, color=col, mfc=col if m == "o" else "white", ms=6 if m == "o" else 5.5, mew=1.3, label=lab, ls="")
ax.axvline(0, color="#444", ls="--", lw=1); ax.set_yticks(y, [LAB[n] for n in d.index], fontsize=10); ax.set_xlabel(XL, fontsize=10.5)
ax.grid(axis="x", color="#E5E7EB", lw=.7); ax.set_axisbelow(True); ax.legend(frameon=False, loc="lower right", fontsize=10); fig.tight_layout(); save(fig, "07_Figure2")

# Figure 3
fig, ax = plt.subplots(figsize=(6.2, 5.9)); ax.plot([0, .95], [0, .95], ls="--", color=GREY, lw=1.1)
P = {"D3_fatigue": (0, -16, "center"), "D7_psychomotor": (8, -5, "left"), "D1_anhedonia": (-8, 6, "right"), "D2_depressed_mood": (4, -13, "center"), "S1_sleep_disturbance": (9, -3, "left"), "D6_concentration": (8, -4, "left"), "D5_worthlessness": (8, -9, "left"),
     "S5_daytime_sleepiness": (-8, 3, "right"), "S3_frequent_snoring": (-18, 8, "center"), "S4_sdb_symptom": (10, -5, "left"), "D8_death_self_harm": (8, -5, "left"), "S2_short_sleep": (9, -4, "left")}
for n, r in T.iterrows():
    dep = n[0] == "D"; ax.plot(r.derivation, r.replication, "o" if dep else "D", color=BLUE if dep else RED, ms=6.5 if dep else 6)
    x0, y0, ha = P.get(n, (-8, 4, "right")); ax.annotate(LAB[n], (r.derivation, r.replication), (x0, y0), textcoords="offset points", ha=ha, fontsize=9.5)
ax.set_xlabel("2015-2016 derivation $R_{\\mathrm{prop}}$", fontsize=10.5); ax.set_ylabel("2017-2018 replication $R_{\\mathrm{prop}}$", fontsize=10.5)
ax.set_xlim(-.09, .97); ax.set_ylim(-.04, .97); ax.set_aspect("equal"); ax.grid(color="#E5E7EB", lw=.7); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="Depression node"), Line2D([], [], marker="D", ls="", color=RED, label="Sleep node"), Line2D([], [], color=GREY, ls="--", label="Equal values in both cycles")], frameon=False, loc="upper left", fontsize=9.5)
fig.tight_layout(); save(fig, "08_Figure3")
