from typing import Tuple
# -*- coding: utf-8 -*-
"""
Publication-ready SHAP visualization for an XGBoost surrogate model.
Only two figures are generated:
1. Beeswarm plot
2. Polar/radial importance plot

Recommended environment:
    pip install pandas numpy matplotlib scikit-learn xgboost shap
"""

import os
import tempfile

LOCAL_TEMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(LOCAL_TEMP, exist_ok=True)
os.environ["TEMP"] = LOCAL_TEMP
os.environ["TMP"] = LOCAL_TEMP
tempfile.tempdir = LOCAL_TEMP
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import shap

from xgboost import XGBRegressor
from matplotlib.patches import Circle


# =========================
# 0. Publication-style Matplotlib setup
# =========================
GRID_COLOR = "#B5B5B5"
POLAR_BAR_COLOR = "#d8b8f0"
FONT_SIZE = 17
POLAR_NUMBER_SIZE = 17
CENTER_TEXT_SIZE = 18
RULER_TEXT_SIZE = 14


def set_publication_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "axes.linewidth": 1.15,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.25,
    })


def ensure_times_new_roman(fig: plt.Figure) -> None:
    for text in fig.findobj(match=mpl.text.Text):
        text.set_fontname("Times New Roman")
        text.set_fontsize(FONT_SIZE)



def beautify_figure(fig: plt.Figure, grid_axis: str = "x") -> None:
    for ax in fig.axes:
        ax.set_facecolor("white")
        if "polar" not in ax.name.lower() and "colorbar" not in repr(type(ax)).lower():
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(1.1)

        if grid_axis is not None and "polar" not in ax.name.lower():
            ax.grid(axis=grid_axis, linestyle="--", color=GRID_COLOR, alpha=0.30)

        ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE, width=1.0)

        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontname("Times New Roman")
            label.set_fontsize(FONT_SIZE)

        ax.xaxis.label.set_fontname("Times New Roman")
        ax.yaxis.label.set_fontname("Times New Roman")
        ax.xaxis.label.set_fontsize(FONT_SIZE)
        ax.yaxis.label.set_fontsize(FONT_SIZE)
        ax.title.set_fontname("Times New Roman")
        ax.title.set_fontsize(FONT_SIZE)

    ensure_times_new_roman(fig)


set_publication_style()


# =========================
# 1. Path settings
# =========================
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv")
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
EXTRA_SAVE_DIR = SAVE_DIR
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(EXTRA_SAVE_DIR, exist_ok=True)


# =========================
# 2. Variable configuration
# =========================
TARGET = "czzd_2"

FEATURE_NAME_MAP = {
    "jcsy_hyl": "Oxygen consumption",
    "jcsy_ph": "pH",
    "jcsy_ad": "Ammonia nitrogen",
    "jcsy_rjy": "Dissolved oxygen",
    "jcsy_sw": "Water temperature",
    "jcsy_ddl": "Electrical conductivity",
    "jcsy_zd": "Raw water turbidity",
    "jcsy_tp": "Total phosphorus",
    "cdcjsll_2_1": "Influent flow rate",
    "czzd_2": "Intermediate turbidity",
    "cdcjfl_2_1": "Coagulant dosage",
}


# =========================
# 3. Utility helpers
# =========================
def get_display_name(feature_key: str) -> str:
    return FEATURE_NAME_MAP.get(feature_key, feature_key)



def save_figure_png(fig: plt.Figure, filename: str, dpi: int = 600) -> None:
    path_main = os.path.join(SAVE_DIR, f"{filename}.png")
    path_extra = os.path.join(EXTRA_SAVE_DIR, f"{filename}.png")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        temp_path = tmp.name

    try:
        # Export normally at 600 dpi.
        fig.savefig(
            temp_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            transparent=False
        )

        # Convert to 8-bit PNG with 256 colors.
        img = Image.open(temp_path).convert("RGB")
        img_8bit = img.convert("P", palette=Image.ADAPTIVE, colors=256)

        img_8bit.save(path_main, format="PNG", optimize=True, compress_level=9)
        img_8bit.save(path_extra, format="PNG", optimize=True, compress_level=9)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)



def refine_beeswarm_figure(fig: plt.Figure) -> None:
    beautify_figure(fig, grid_axis="x")
    if len(fig.axes) >= 1:
        fig.axes[0].set_xlabel("SHAP value (impact on intermediate turbidity)")
    if len(fig.axes) >= 2:
        fig.axes[1].set_ylabel("Feature value")
    ensure_times_new_roman(fig)



def wrap_polar_label(label: str, width: int = 18) -> str:
    return str(label).replace("\n", " ").strip()



def radial_text_rotation(angle_rad: float) -> float:
    rotation = 90.0 - np.degrees(angle_rad)
    if rotation < -90:
        rotation += 180
    if rotation > 90:
        rotation -= 180
    return rotation



def tangential_text_rotation(angle_rad: float) -> float:
    rotation = -np.degrees(angle_rad)
    if rotation < -90:
        rotation += 180
    if rotation > 90:
        rotation -= 180
    return rotation


def get_outer_label_rotation(angle_rad: float, label: str) -> float:
    rotation = tangential_text_rotation(angle_rad)
    label_lower = str(label).strip().lower()
    if label_lower == "total phosphorus":
        rotation += 180
    if label_lower == "influent flow rate":
        rotation += 180
    return rotation



def outer_label_alignment(angle_deg: float) -> Tuple[str, str]:
    angle_deg = angle_deg % 360

    if angle_deg <= 12 or angle_deg >= 348:
        return "center", "bottom"
    if 168 <= angle_deg <= 192:
        return "center", "top"
    if 0 < angle_deg < 180:
        return "left", "center"
    return "right", "center"



def draw_external_scale_ruler(
    ax: plt.Axes,
    scale_max: float,
    major_tick_step: float = 0.1,
    minor_tick_step: float = 0.05,
) -> None:
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, scale_max)
    ax.axis("off")

    line_x = 0.18
    major_len = 0.15
    minor_len = 0.10
    label_x = 0.25

    ax.plot([line_x, line_x], [0, scale_max], color="#6F6F6F", lw=1.5)

    major_ticks = np.arange(0.0, scale_max + 1e-9, major_tick_step)
    minor_ticks = np.arange(0.0, scale_max + 1e-9, minor_tick_step)

    for tv in minor_ticks:
        if np.any(np.isclose(tv, major_ticks)):
            continue
        ax.plot([line_x - minor_len, line_x], [tv, tv], color="#6F6F6F", lw=1.5)

    for tv in major_ticks:
        ax.plot([line_x - major_len, line_x], [tv, tv], color="#6F6F6F", lw=1.5)
        ax.text(
            label_x,
            tv,
            f"{tv:.1f}",
            ha="left",
            va="center",
            fontname="Times New Roman",
            fontsize=RULER_TEXT_SIZE,
            color="black",
        )



def draw_polar_importance_plot(
    importance_df: pd.DataFrame,
    center_label: str = "Effluent\nTurbidity",
    color: str = POLAR_BAR_COLOR,
    max_display: int = None,
) -> plt.Figure:
    plot_df = importance_df.copy()
    if max_display is not None:
        plot_df = plot_df.head(max_display).copy()

    labels = [wrap_polar_label(x, width=50) for x in plot_df["feature_display"].tolist()]
    values = plot_df["mean_abs_shap"].to_numpy(dtype=float)

    values = values / values.sum()

    n = len(values)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    bar_width = 2 * np.pi / n * 0.82

    inner_radius = 0.16
    max_value = float(values.max())
    scale_max = max(0.1, float(np.ceil(max_value / 0.1) * 0.1))
    outer_margin = max(scale_max * 0.0001, 0.01)
    label_offset = max(scale_max * 0.0001, 0.01)
    label_radius = inner_radius + scale_max + outer_margin + label_offset
    fixed_value_radius = inner_radius + 0.08

    tick_vals = np.arange(0.0, scale_max + 1e-9, 0.1)

    fig = plt.figure(figsize=(7.5, 5.9), facecolor="white")
    ax = fig.add_axes([0.05, 0.06, 0.73, 0.88], projection="polar")
    scale_ax = fig.add_axes([0.80, 0.10, 0.10, 0.26])

    ax.set_facecolor("white")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_axisbelow(True)

    ax.bar(
        angles,
        values,
        width=bar_width,
        bottom=inner_radius,
        color=color,
        edgecolor="white",
        linewidth=1.2,
        alpha=0.92,
        zorder=3,
    )

    ax.set_ylim(0, inner_radius + scale_max)
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.set_yticks(inner_radius + tick_vals)
    ax.set_yticklabels([])
    ax.grid(color=GRID_COLOR, linestyle="-", alpha=0.55)
    ax.spines["polar"].set_linewidth(1.0)
    ax.spines["polar"].set_color("#7F7F7F")

    center_circle = Circle(
        (0.5, 0.5),
        0.118,
        transform=ax.transAxes,
        facecolor=color,
        edgecolor="#7F7F7F",
        linewidth=1.2,
        alpha=0.92,
        zorder=5,
    )
    ax.add_artist(center_circle)

    ax.text(
        0.5,
        0.5,
        center_label,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontname="Times New Roman",
        fontsize=CENTER_TEXT_SIZE,
        color="black",
        zorder=6,
    )

    for angle, v in zip(angles, values):
        rotation = radial_text_rotation(angle)
        ax.text(
            angle,
            fixed_value_radius,
            f"{v:.4f}",
            ha="center",
            va="center",
            rotation=rotation,
            rotation_mode="anchor",
            fontname="Times New Roman",
            fontsize=POLAR_NUMBER_SIZE,
            color="black",
            zorder=4,
        )

    for angle, label in zip(angles, labels):
        rotation = get_outer_label_rotation(angle, label)
        ax.text(
            angle,
            label_radius,
            label,
            ha="center",
            va="center",
            rotation=rotation,
            rotation_mode="anchor",
            fontname="Times New Roman",
            fontsize=FONT_SIZE,
            color="black",
            zorder=4,
            clip_on=False,
        )

    draw_external_scale_ruler(
        ax=scale_ax,
        scale_max=scale_max,
        major_tick_step=0.1,
        minor_tick_step=0.05,
    )

    ensure_times_new_roman(fig)
    return fig


# =========================
# 4. Read data and determine feature set
# =========================
df = pd.read_csv(DATA_PATH)

if TARGET not in df.columns:
    raise ValueError(f"The CSV file must contain target column '{TARGET}'.")

EXCLUDED_FEATURES = {"jcsy_ad", "jcsy_rjy"}
FEATURES = [c for c in df.columns if c != TARGET and c not in EXCLUDED_FEATURES]

df = df[FEATURES + [TARGET]].dropna().reset_index(drop=True)
X = df[FEATURES].copy()
y = df[TARGET].copy()

print("Data shape:", df.shape)
print("Input variables:", FEATURES)
print("Target variable:", TARGET)


# =========================
# 5. Time-order split: 70% train, 30% test
# =========================
train_size = int(len(df) * 0.7)
X_train = X.iloc[:train_size].copy()
X_test = X.iloc[train_size:].copy()
y_train = y.iloc[:train_size].copy()
y_test = y.iloc[train_size:].copy()

print(f"Training set size: {X_train.shape}, Test set size: {X_test.shape}")


# =========================
# 6. Train XGBoost surrogate model
# =========================
model = XGBRegressor(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=42,
)
model.fit(X_train, y_train)


# =========================
# 7. Prepare samples for SHAP
# =========================
MAX_SHAP_SAMPLES = 1000
if len(X_test) > MAX_SHAP_SAMPLES:
    X_shap = X_test.iloc[:MAX_SHAP_SAMPLES].copy()
else:
    X_shap = X_test.copy()

X_shap_display = X_shap.copy()
X_shap_display.columns = [get_display_name(c) for c in X_shap.columns]


# =========================
# 8. Compute SHAP values
# =========================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap)

importance_df = pd.DataFrame({
    "feature": X_shap.columns,
    "feature_display": X_shap_display.columns,
    "mean_abs_shap": np.abs(shap_values).mean(axis=0),
}).sort_values("mean_abs_shap", ascending=False)

print("\n=== Mean absolute SHAP importance ===")
print(importance_df)
# =========================
# Export data for plotting
# =========================
export_dir = os.path.join(SAVE_DIR, "data")
os.makedirs(export_dir, exist_ok=True)

# 1) Polar plot data
polar_df = importance_df.copy()
polar_df["ratio"] = polar_df["mean_abs_shap"] / polar_df["mean_abs_shap"].sum()
polar_df["order"] = range(1, len(polar_df) + 1)
polar_df.to_csv(
    os.path.join(export_dir, "polar.csv"),
    index=False,
    encoding="utf-8-sig"
)

# 2) Beeswarm long-format data
beeswarm_list = []
for i, feat in enumerate(X_shap_display.columns):
    tmp = pd.DataFrame({
        "feature": feat,
        "feature_value": X_shap_display.iloc[:, i].values,
        "shap_value": shap_values[:, i]
    })
    beeswarm_list.append(tmp)

beeswarm_df = pd.concat(beeswarm_list, ignore_index=True)
beeswarm_df.to_csv(
    os.path.join(export_dir, "beeswarm.csv"),
    index=False,
    encoding="utf-8-sig"
)

# 3) Optional wide-format data
shap_df = pd.DataFrame(
    shap_values,
    columns=[f"{c}_shap" for c in X_shap_display.columns]
)
feature_df = X_shap_display.reset_index(drop=True)
wide_df = pd.concat([feature_df, shap_df], axis=1)
wide_df.to_csv(
    os.path.join(export_dir, "wide.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("Plotting data were exported to:", export_dir)


# =========================
# 9. Global interpretation: beeswarm plot
# =========================
plt.figure(figsize=(11.5, 7.5))
shap.summary_plot(
    shap_values,
    X_shap_display,
    show=False,
    max_display=len(FEATURES),
    plot_size=(7.5, 4.9),
)
fig = plt.gcf()
refine_beeswarm_figure(fig)
save_figure_png(fig, "beeswarm")
plt.close(fig)


# =========================
# 10. Global interpretation: polar importance plot
# =========================
fig = draw_polar_importance_plot(
    importance_df=importance_df,
    center_label="Intermediate\nTurbidity",
    color=POLAR_BAR_COLOR,
    max_display=len(FEATURES),
)
save_figure_png(fig, "polar")
plt.close(fig)

print("\n=== Completed ===")
print(f"PNG figures were saved to:\n{SAVE_DIR}\nAnd also to:\n{EXTRA_SAVE_DIR}")
