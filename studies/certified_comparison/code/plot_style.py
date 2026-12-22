"""Common matplotlib style for the figures of the studies (vector PDF output).

Colours: the first slots of a categorical palette checked for colour-vision
deficiency (adjacent pairs separated in OKLab under protan, deutan and
tritan simulation).  Three of the colours have less than 3:1 contrast
against white, so every series also carries a distinct marker or hatch and
a legend or direct label; colour never carries identity alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = ("#2a78d6", "#eb6834", "#1baf7a",
                                              "#eda100", "#e87ba4", "#008300")
GREY = "#8a8a85"
INK = "#2b2b29"
INK2 = "#5c5c57"

MARKERS = ["o", "s", "^", "D", "v", "P"]


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e4e0",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, path):
    import os
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    fig.savefig(path)
    exp = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"wrote {os.path.relpath(path, exp)}")
