import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import PALETTE, INK, INK_SOFT


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK_SOFT,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
    })


style()
