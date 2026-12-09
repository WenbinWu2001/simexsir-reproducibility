"""Plain common figure style; one PNG per manuscript sub-panel."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHOD_COLORS = {
    "naive": "#444444",
    "linear": "#E69F00",
    "quadratic": "#009E73",
    "cubic": "#CC3311",
    "plugin": "#0072B2",
    "regularized": "#56B4E9",
    "adjusted": "#CC79A7",
    "clean": "#000000",
    "reference": "#000000",
}

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def save_panel(fig, path):
    """Save a figure as PNG and close it."""
    fig.tight_layout()
    fig.savefig(path, format="png")
    plt.close(fig)
    print(f"wrote {path}")
