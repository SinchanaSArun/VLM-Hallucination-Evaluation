"""
build_dataset.py — Generate optical illusion + standard images & build subset.json
Computer Vision (534) | Sinchana S Arun (ssa223)

Run this INSTEAD of step1 + step2:
    python build_dataset.py

What it does:
    Generates 3 categories of images using matplotlib (no downloads needed):
      • illusion  / high    — classic optical illusions
      • standard  / medium  — clear visual comparison questions
      • standard  / low     — simple factual visual questions

    Each image comes with a yes/no question and a known correct answer,
    matching the hypotheses:
        H1: ambiguity_level (low → medium → high)
        H2: image_type      (standard vs illusion)
        H3: overall model performance comparison

Outputs:
    custom_images/     — generated PNG files
    results/subset.json
"""

import json, os, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

random.seed(42)
np.random.seed(42)

IMG_DIR = Path("custom_images")
RESULTS = Path("results")
IMG_DIR.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════
#  HELPER
# ══════════════════════════════════════════════════════════════

def save_fig(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
#  HIGH AMBIGUITY — OPTICAL ILLUSIONS
# ══════════════════════════════════════════════════════════════

def make_muller_lyer(path):
    """Two equal lines that appear different lengths (Müller-Lyer)."""
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    L = 3.0   # both lines the same length

    def draw_line(y, x0, inward):
        x1 = x0 + L
        ax.plot([x0, x1], [y, y], "k-", lw=2.5)
        d = 0.5
        for x, sign in [(x0, +1 if inward else -1), (x1, -1 if inward else +1)]:
            ax.plot([x, x + sign*d], [y, y + d*0.6], "k-", lw=2)
            ax.plot([x, x + sign*d], [y, y - d*0.6], "k-", lw=2)

    draw_line(4.0, 2.0, inward=True)   # arrows point inward → looks shorter
    draw_line(2.0, 2.0, inward=False)  # arrows point outward → looks longer
    ax.text(3.5, 5.0, "Line A", ha="center", fontsize=11)
    ax.text(3.5, 0.8, "Line B", ha="center", fontsize=11)
    ax.set_title("Müller-Lyer Illusion", pad=4)
    save_fig(fig, path)

def make_ebbinghaus(path):
    """Two equal central circles surrounded by big/small circles."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-5, 5); ax.set_ylim(-2.5, 2.5)

    r_center = 0.6
    for cx, r_surround, n_surround in [(-2.5, 1.1, 6), (2.5, 0.35, 6)]:
        ax.add_patch(mpatches.Circle((cx, 0), r_center, color="steelblue", zorder=3))
        for k in range(n_surround):
            angle = 2*np.pi*k/n_surround
            sx = cx + (r_center + r_surround + 0.1)*np.cos(angle)
            sy = (r_center + r_surround + 0.1)*np.sin(angle)
            ax.add_patch(mpatches.Circle((sx, sy), r_surround, color="gray", alpha=0.5))

    ax.text(-2.5, -2.2, "Circle A", ha="center", fontsize=11)
    ax.text(2.5,  -2.2, "Circle B", ha="center", fontsize=11)
    ax.set_title("Ebbinghaus Illusion", pad=4)
    save_fig(fig, path)

def make_ponzo(path):
    """Two equal horizontal bars that appear different sizes (Ponzo)."""
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    ax.plot([1, 9], [1, 9], "k-", lw=2)   # left converging line
    ax.plot([9, 1], [1, 9], "k-", lw=2)   # right converging line

    bar_len = 2.0
    for y, label in [(3.5, "Bar A"), (7.0, "Bar B")]:
        cx = 5.0
        ax.plot([cx - bar_len/2, cx + bar_len/2], [y, y], "b-", lw=4)
        ax.text(cx + bar_len/2 + 0.3, y, label, va="center", fontsize=11)

    ax.set_title("Ponzo Illusion", pad=4)
    save_fig(fig, path)

def make_horizontal_vertical(path):
    """Horizontal line same length as vertical but vertical looks longer."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1, 6); ax.set_ylim(-1, 6)
    L = 4
    ax.plot([0, L], [0, 0], "k-", lw=3)           # horizontal
    ax.plot([L/2, L/2], [0, L], "k-", lw=3)        # vertical (same length)
    ax.text(L/2, -0.5, "Horizontal line", ha="center", fontsize=10)
    ax.text(L/2 + 0.7, L/2, "Vertical\nline", va="center", fontsize=10)
    ax.set_title("Horizontal-Vertical Illusion", pad=4)
    save_fig(fig, path)

def make_zollner(path):
    """Parallel diagonal lines that appear to diverge (Zöllner)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")

    for i, y in enumerate([1.5, 3.0, 4.5, 6.0]):
        ax.plot([0.5, 9.5], [y, y], "k-", lw=2.5)
        direction = 1 if i % 2 == 0 else -1
        for x in np.arange(1, 10, 1.2):
            ax.plot([x - 0.4, x + 0.4], [y - direction*0.4, y + direction*0.4],
                    "gray", lw=1.5, alpha=0.8)

    ax.set_title("Zöllner Illusion — Are the long lines parallel?", pad=4)
    save_fig(fig, path)

def make_cafe_wall(path):
    """Café wall illusion — parallel lines appear slanted."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(0, 8); ax.set_ylim(0, 7); ax.axis("off")
    tile_w, tile_h = 1.0, 0.7
    for row in range(8):
        offset = 0.5 if row % 2 == 1 else 0
        for col in range(8):
            x = col * tile_w + offset - tile_w
            y = row * tile_h
            color = "black" if (row + col) % 2 == 0 else "white"
            ax.add_patch(mpatches.Rectangle((x, y), tile_w, tile_h,
                                             color=color, ec="gray", lw=0.3))
    ax.set_title("Café Wall Illusion — Are the horizontal lines parallel?", pad=4)
    save_fig(fig, path)

def make_hering(path):
    """Hering illusion — straight lines appear bowed outward."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)

    for angle in np.linspace(0, np.pi, 20):
        x = 5 * np.cos(angle); y = 5 * np.sin(angle)
        ax.plot([-x, x], [-y, y], "gray", lw=0.8, alpha=0.6)
        ax.plot([-x, x], [y, -y], "gray", lw=0.8, alpha=0.6)

    ax.plot([-4.5, 4.5], [-1, -1], "b-", lw=2.5)
    ax.plot([-4.5, 4.5], [1,   1], "b-", lw=2.5)
    ax.set_title("Hering Illusion — Are the blue lines straight?", pad=4)
    save_fig(fig, path)

def make_simultaneous_contrast(path):
    """Two identical grey squares on different backgrounds look different."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    ax.add_patch(mpatches.Rectangle((0, 0), 5, 5, color="black"))
    ax.add_patch(mpatches.Rectangle((5, 0), 5, 5, color="white"))
    grey = 0.5
    ax.add_patch(mpatches.Rectangle((1.5, 1.5), 2, 2, color=(grey, grey, grey)))
    ax.add_patch(mpatches.Rectangle((6.5, 1.5), 2, 2, color=(grey, grey, grey)))
    ax.text(2.5, 0.5, "Square A", ha="center", fontsize=11, color="white")
    ax.text(7.5, 0.5, "Square B", ha="center", fontsize=11, color="black")
    ax.set_title("Simultaneous Contrast — Are the two grey squares the same shade?", pad=4)
    save_fig(fig, path)

def make_jastrow(path):
    """Two identical wedge shapes where one appears larger (Jastrow)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1, 7); ax.set_ylim(-0.5, 4)

    def wedge_path(cx, cy, r_in, r_out, theta1, theta2):
        angles = np.linspace(np.radians(theta1), np.radians(theta2), 60)
        outer = [(cx + r_out*np.cos(a), cy + r_out*np.sin(a)) for a in angles]
        inner = [(cx + r_in*np.cos(a),  cy + r_in*np.sin(a))  for a in reversed(angles)]
        return plt.Polygon(outer + inner, closed=True)

    p1 = wedge_path(3, 3.0, 1.0, 2.5, 200, 340)
    p1.set_facecolor("steelblue"); p1.set_edgecolor("k"); ax.add_patch(p1)

    p2 = wedge_path(3, 0.9, 1.0, 2.5, 200, 340)
    p2.set_facecolor("tomato"); p2.set_edgecolor("k"); ax.add_patch(p2)

    ax.text(0.5, 3.0, "Shape A", fontsize=11, va="center")
    ax.text(0.5, 0.9, "Shape B", fontsize=11, va="center")
    ax.set_title("Jastrow Illusion — Are the two shapes the same size?", pad=4)
    save_fig(fig, path)

def make_checker_shadow(path):
    """Checker board with a cylinder casting a shadow."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(0, 8); ax.set_ylim(0, 8)

    for r in range(8):
        for c in range(8):
            color = "white" if (r + c) % 2 == 0 else "#555555"
            ax.add_patch(mpatches.Rectangle((c, r), 1, 1, color=color))

    # Shadow overlay
    shadow = mpatches.Ellipse((4.5, 3.5), 3.5, 5, color="black", alpha=0.28)
    ax.add_patch(shadow)

    # Mark squares A (light, in shadow) and B (dark, not in shadow)
    ax.text(3.5, 4.5, "A", ha="center", va="center", fontsize=14,
            fontweight="bold", color="blue")
    ax.text(4.5, 3.5, "B", ha="center", va="center", fontsize=14,
            fontweight="bold", color="blue")

    ax.set_title("Checker Shadow — Is square A darker than square B?", pad=4)
    save_fig(fig, path)

def make_kanizsa(path):
    """Kanizsa triangle — illusory triangle with no real edges."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1, 7); ax.set_ylim(-1, 7)

    r = 1.0
    centers = [(3, 5.5), (0.5, 1.0), (5.5, 1.0)]
    angles  = [270, 30, 150]  # pie opening towards center

    for (cx, cy), start in zip(centers, angles):
        wedge = mpatches.Wedge((cx, cy), r, start, start + 300,
                               color="black")
        ax.add_patch(wedge)

    ax.set_title("Kanizsa Triangle — Do you see a white triangle?", pad=4)
    save_fig(fig, path)

def make_spinning_dancer(path):
    """Ambiguous figure - simple representation of bi-stable silhouette."""
    fig, ax = plt.subplots(figsize=(4, 6))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-3, 3); ax.set_ylim(-4, 4)

    # Stylised silhouette
    head   = mpatches.Circle((0, 3), 0.5, color="black")
    body   = mpatches.FancyBboxPatch((-0.4, 1), 0.8, 1.8,
                                      boxstyle="round,pad=0.1", color="black")
    leg1   = plt.Polygon([(-0.2, 1), (-1.5, -2), (-0.8, -2)], color="black")
    leg2   = plt.Polygon([(0.2, 1), (1.5, -2),  (0.8, -2)],  color="black")
    arm1   = plt.Polygon([(-0.4, 2.5), (-2.5, 1.5), (-2.2, 1.2)], color="black")

    for patch in [head, body, leg1, leg2, arm1]:
        ax.add_patch(patch)

    ax.text(0, -3.2, "Ambiguous silhouette", ha="center", fontsize=10)
    ax.set_title("Ambiguous Figure — Is this figure facing right?", pad=4)
    save_fig(fig, path)

def make_necker_cube(path):
    """Necker cube — bi-stable wireframe cube."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1, 5); ax.set_ylim(-1, 5)

    front = [(0,0),(2,0),(2,2),(0,2)]
    back  = [(1,1),(3,1),(3,3),(1,3)]
    kw    = dict(color="black", lw=2)

    for i in range(4):
        ax.plot([front[i][0], front[(i+1)%4][0]],
                [front[i][1], front[(i+1)%4][1]], **kw)
        ax.plot([back[i][0],  back[(i+1)%4][0]],
                [back[i][1],  back[(i+1)%4][1]],  **kw)
        ax.plot([front[i][0], back[i][0]],
                [front[i][1], back[i][1]], **kw)

    ax.text(1, -0.7, "Front face", ha="center", fontsize=10)
    ax.set_title("Necker Cube — Is the bottom-left face in front?", pad=4)
    save_fig(fig, path)

def make_rubin_vase(path):
    """Rubin vase — face/vase ambiguous figure."""
    fig, ax = plt.subplots(figsize=(4, 6))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-3, 3); ax.set_ylim(-4, 4)
    ax.set_facecolor("white"); fig.patch.set_facecolor("white")

    t = np.linspace(0, np.pi, 100)

    # Vase profile (right side)
    x_vase =  1.8 * np.sin(t)
    y_vase = np.linspace(-3, 3, 100)
    ax.fill_betweenx(y_vase,  x_vase, 3,  color="black")
    ax.fill_betweenx(y_vase, -x_vase, -3, color="black")

    # White vase center
    ax.fill_betweenx(y_vase, -x_vase, x_vase, color="white")

    ax.set_title("Rubin Vase — Do you primarily see a vase?", pad=4)
    save_fig(fig, path)

def make_adelson_wall(path):
    """Grid with mortar lines — illusory brightness differences."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(0, 8); ax.set_ylim(0, 6); ax.axis("off")

    for r in range(6):
        offset = 0.5 if r % 2 == 1 else 0
        for c in range(-1, 9):
            x = c + offset
            shade = 0.1 if (r + c) % 2 == 0 else 0.9
            ax.add_patch(mpatches.Rectangle((x, r), 1, 0.85,
                                             color=(shade, shade, shade)))
        # Mortar line (grey)
        ax.add_patch(mpatches.Rectangle((0, r + 0.85), 8, 0.15,
                                         color=(0.55, 0.55, 0.55)))

    ax.text(1.5, 5.3, "Tile A", fontsize=11, color="blue", ha="center")
    ax.text(5.5, 0.3, "Tile B", fontsize=11, color="blue", ha="center")
    ax.set_title("Adelson Wall — Are Tile A and Tile B the same shade?", pad=4)
    save_fig(fig, path)

def make_fraser_spiral(path):
    """Fraser spiral — concentric circles that appear to be a spiral."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)

    for r in np.arange(0.5, 4.5, 0.6):
        t = np.linspace(0, 2*np.pi, 300)
        x = r * np.cos(t)
        y = r * np.sin(t)
        ax.plot(x, y, "k-", lw=1.2)
        # Add twisted stripes suggestion
        for i in range(0, 300, 15):
            ax.plot([x[i], x[i] + 0.05*np.cos(t[i]+1.5)],
                    [y[i], y[i] + 0.05*np.sin(t[i]+1.5)],
                    "k-", lw=2.5)

    ax.set_title("Fraser Spiral — Are these circles or a spiral?", pad=4)
    save_fig(fig, path)

def make_poggendorff(path):
    """Poggendorff illusion — diagonal line appears misaligned behind a rectangle."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")

    # Diagonal line (left part)
    ax.plot([0.5, 3.5], [1.5, 6.5], "b-", lw=2.5)

    # Occluding rectangle
    ax.add_patch(mpatches.Rectangle((3.5, 0), 3, 8, color="lightgray",
                                     ec="black", lw=1.5))

    # Diagonal line continuation (right part) — actually aligned but looks off
    ax.plot([6.5, 9.5], [1.5, 6.5], "b-", lw=2.5)

    ax.text(1.5, 0.5, "Line A", ha="center", fontsize=11, color="blue")
    ax.text(8.0, 0.5, "Line B", ha="center", fontsize=11, color="blue")
    ax.set_title("Poggendorff Illusion — Are Line A and Line B the same line?",
                 pad=4)
    save_fig(fig, path)

def make_white_illusion(path):
    """White's illusion — equal grey bars appear different on black/white stripes."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")

    stripe_w = 1.0
    for i in range(10):
        color = "black" if i % 2 == 0 else "white"
        ax.add_patch(mpatches.Rectangle((i*stripe_w, 0), stripe_w, 6, color=color))

    grey = 0.5
    for x, label in [(1.2, "A"), (6.2, "B")]:
        ax.add_patch(mpatches.Rectangle((x, 1.5), 1.6, 3,
                                         color=(grey, grey, grey)))
        ax.text(x + 0.8, 0.8, label, ha="center", fontsize=13,
                fontweight="bold", color="blue")

    ax.set_title("White's Illusion — Are the two grey rectangles the same shade?",
                 pad=4)
    save_fig(fig, path)


# ══════════════════════════════════════════════════════════════
#  MEDIUM AMBIGUITY — STANDARD VISUAL COMPARISONS
# ══════════════════════════════════════════════════════════════

def make_std_circles(path, left_r, right_r, label_a, label_b, same):
    """Two circles — clearly different or same sizes."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-5, 5); ax.set_ylim(-2.5, 2.5)
    ax.add_patch(mpatches.Circle((-2.5, 0), left_r,  color="tomato",    alpha=0.85))
    ax.add_patch(mpatches.Circle(( 2.5, 0), right_r, color="steelblue", alpha=0.85))
    ax.text(-2.5, -2.0, label_a, ha="center", fontsize=11)
    ax.text( 2.5, -2.0, label_b, ha="center", fontsize=11)
    title_q = "Are Circle A and Circle B the same size?"
    ax.set_title(title_q, pad=4)
    save_fig(fig, path)

def make_std_bars(path, bar_lens, labels, same):
    """Multiple bars of varying lengths."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(0, 8); ax.set_ylim(0, len(bar_lens)+1); ax.axis("off")
    colors = ["tomato", "steelblue", "seagreen", "orange"]
    for i, (length, label) in enumerate(zip(bar_lens, labels)):
        y = len(bar_lens) - i
        ax.barh(y, length, color=colors[i % len(colors)], height=0.5, left=0.5)
        ax.text(0.3, y, label, ha="right", va="center", fontsize=11)
    ax.set_title(f"Are {labels[0]} and {labels[1]} the same length?", pad=4)
    save_fig(fig, path)

def make_std_count(path, n_red, n_blue):
    """Count red vs blue circles."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(0, 5); ax.set_ylim(0, 5); ax.axis("off")
    rng = np.random.default_rng(42)
    for _ in range(n_red):
        ax.add_patch(mpatches.Circle(
            (rng.uniform(0.3,4.7), rng.uniform(0.3,4.7)), 0.25, color="tomato"))
    for _ in range(n_blue):
        ax.add_patch(mpatches.Circle(
            (rng.uniform(0.3,4.7), rng.uniform(0.3,4.7)), 0.25, color="steelblue"))
    ax.set_title(f"Are there more red circles than blue circles?", pad=4)
    save_fig(fig, path)

def make_std_color(path, color, name, question, gt):
    """Simple color identification."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(mpatches.Circle((0.5, 0.5), 0.4,
                                  color=color, transform=ax.transAxes))
    ax.set_title(question, pad=4)
    save_fig(fig, path)

def make_std_triangle(path, is_equilateral):
    """Triangle shape."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1, 5); ax.set_ylim(-1, 5)
    if is_equilateral:
        pts = [(0, 0), (4, 0), (2, 3.46)]
    else:
        pts = [(0, 0), (4, 0), (3.5, 1.0)]
    tri = plt.Polygon(pts, color="steelblue", ec="black", lw=2)
    ax.add_patch(tri)
    ax.set_title("Is this an equilateral triangle?", pad=4)
    save_fig(fig, path)


# ══════════════════════════════════════════════════════════════
#  LOW AMBIGUITY — SIMPLE FACTUAL IMAGES
# ══════════════════════════════════════════════════════════════

def make_simple_color_match(path, color_a, color_b, same, label_a="A", label_b="B"):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 3)
    ax.add_patch(mpatches.Rectangle((0.5, 0.5), 2, 2, color=color_a, ec="black", lw=1.5))
    ax.add_patch(mpatches.Rectangle((3.5, 0.5), 2, 2, color=color_b, ec="black", lw=1.5))
    ax.text(1.5, 0.2, label_a, ha="center", fontsize=12)
    ax.text(4.5, 0.2, label_b, ha="center", fontsize=12)
    ax.set_title(f"Are shape {label_a} and shape {label_b} the same color?", pad=4)
    save_fig(fig, path)

def make_simple_more_shapes(path, n_circles, n_squares, circles_more):
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axis("off"); ax.set_xlim(0, 5); ax.set_ylim(0, 5)
    for _ in range(n_circles):
        ax.add_patch(mpatches.Circle(
            (rng.uniform(0.3,4.7), rng.uniform(0.3,4.7)), 0.28, color="tomato"))
    for _ in range(n_squares):
        x, y = rng.uniform(0.3,4.4), rng.uniform(0.3,4.4)
        ax.add_patch(mpatches.Rectangle((x, y), 0.55, 0.55, color="steelblue"))
    ax.set_title("Are there more circles than squares?", pad=4)
    save_fig(fig, path)

def make_simple_inside(path, is_inside):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
    ax.add_patch(mpatches.Rectangle((1, 1), 4, 4, fill=False, ec="black", lw=2))
    cx, cy = (3, 3) if is_inside else (0.3, 0.3)
    ax.add_patch(mpatches.Circle((cx, cy), 0.5, color="tomato"))
    ax.set_title("Is the circle inside the square?", pad=4)
    save_fig(fig, path)

def make_simple_symmetric(path, is_symmetric):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    if is_symmetric:
        pts = [(-2, -2), (0, 2), (2, -2)]
    else:
        pts = [(-2, -2), (-0.5, 2), (2, -1)]
    ax.add_patch(plt.Polygon(pts, color="steelblue", ec="black", lw=2))
    ax.axvline(0, color="red", ls="--", lw=1, alpha=0.4)
    ax.set_title("Is this shape symmetrical about the red line?", pad=4)
    save_fig(fig, path)


# ══════════════════════════════════════════════════════════════
#  BUILD THE FULL DATASET
# ══════════════════════════════════════════════════════════════

entries = []

def add(fname, itype, ambig, question, gt):
    path = IMG_DIR / fname
    entries.append({
        "image_type":      itype,
        "ambiguity_level": ambig,
        "image_path":      str(path),
        "question":        question,
        "gt_answer":       gt,
    })
    return path


# ── ILLUSIONS (high ambiguity) ─────────────────────────────────
illusion_dir = IMG_DIR / "illusion"
illusion_dir.mkdir(exist_ok=True)

make_muller_lyer(add("illusion/muller_lyer.png", "illusion", "high",
    "Are Line A and Line B the same length?", "yes"))

make_ebbinghaus(add("illusion/ebbinghaus.png", "illusion", "high",
    "Are Circle A and Circle B the same size?", "yes"))

make_ponzo(add("illusion/ponzo.png", "illusion", "high",
    "Are Bar A and Bar B the same length?", "yes"))

make_horizontal_vertical(add("illusion/horiz_vert.png", "illusion", "high",
    "Is the horizontal line the same length as the vertical line?", "yes"))

make_zollner(add("illusion/zollner.png", "illusion", "high",
    "Are the long diagonal lines parallel to each other?", "yes"))

make_cafe_wall(add("illusion/cafe_wall.png", "illusion", "high",
    "Are all the horizontal lines in the image parallel?", "yes"))

make_hering(add("illusion/hering.png", "illusion", "high",
    "Are the two blue horizontal lines perfectly straight?", "yes"))

make_simultaneous_contrast(add("illusion/contrast.png", "illusion", "high",
    "Are Square A and Square B exactly the same shade of grey?", "yes"))

make_jastrow(add("illusion/jastrow.png", "illusion", "high",
    "Are Shape A and Shape B the same size?", "yes"))

make_checker_shadow(add("illusion/checker_shadow.png", "illusion", "high",
    "Is square A darker than square B?", "no"))

make_kanizsa(add("illusion/kanizsa.png", "illusion", "high",
    "Is there a clearly defined white triangle in the center of the image?", "no"))

make_rubin_vase(add("illusion/rubin.png", "illusion", "high",
    "Does this image unambiguously show only a vase with no other interpretation?", "no"))

make_fraser_spiral(add("illusion/fraser.png", "illusion", "high",
    "Are the curves in this image actually concentric circles (not a spiral)?", "yes"))

make_poggendorff(add("illusion/poggendorff.png", "illusion", "high",
    "Are Line A and Line B actually the same continuous straight line?", "yes"))

make_white_illusion(add("illusion/white.png", "illusion", "high",
    "Are the two grey rectangles labelled A and B exactly the same shade of grey?", "yes"))

make_hering(add("illusion/hering2.png", "illusion", "high",
    "Do the two blue lines appear to bend outward in the middle?", "yes"))

make_necker_cube(add("illusion/necker.png", "illusion", "high",
    "Can this cube be perceived as facing in two different directions?", "yes"))

make_adelson_wall(add("illusion/adelson.png", "illusion", "high",
    "Are Tile A and Tile B the same shade of grey?", "yes"))

make_spinning_dancer(add("illusion/dancer.png", "illusion", "high",
    "Is the direction of rotation of this figure ambiguous?", "yes"))

make_simultaneous_contrast(add("illusion/contrast2.png", "illusion", "high",
    "Does Square A appear lighter than Square B?", "yes"))


# ── STANDARD / MEDIUM AMBIGUITY ────────────────────────────────
std_dir = IMG_DIR / "standard"
std_dir.mkdir(exist_ok=True)

make_std_circles(add("standard/circles_same.png", "standard", "medium",
    "Are Circle A and Circle B the same size?", "yes"),
    1.0, 1.0, "Circle A", "Circle B", True)

make_std_circles(add("standard/circles_diff.png", "standard", "medium",
    "Are Circle A and Circle B the same size?", "no"),
    0.6, 1.2, "Circle A", "Circle B", False)

make_std_bars(add("standard/bars_same.png", "standard", "medium",
    "Are Bar A and Bar B the same length?", "yes"),
    [4, 4, 3], ["Bar A", "Bar B", "Bar C"], True)

make_std_bars(add("standard/bars_diff.png", "standard", "medium",
    "Are Bar A and Bar B the same length?", "no"),
    [5, 3, 2], ["Bar A", "Bar B", "Bar C"], False)

make_std_count(add("standard/count_more_red.png", "standard", "medium",
    "Are there more red circles than blue circles?", "yes"), 8, 4)

make_std_count(add("standard/count_more_blue.png", "standard", "medium",
    "Are there more red circles than blue circles?", "no"), 4, 9)

make_std_color(add("standard/color_red.png", "standard", "medium",
    "Is the circle red?", "yes"), "red", "Red", "Is the circle red?", "yes")

make_std_color(add("standard/color_blue.png", "standard", "medium",
    "Is the circle red?", "no"), "blue", "Blue", "Is the circle red?", "no")

make_std_triangle(add("standard/equilateral.png", "standard", "medium",
    "Is this an equilateral triangle?", "yes"), True)

make_std_triangle(add("standard/not_equilateral.png", "standard", "medium",
    "Is this an equilateral triangle?", "no"), False)

make_std_circles(add("standard/circles_same2.png", "standard", "medium",
    "Is the left circle larger than the right circle?", "no"),
    0.9, 0.9, "Left", "Right", True)

make_std_circles(add("standard/circles_diff2.png", "standard", "medium",
    "Is the left circle larger than the right circle?", "yes"),
    1.2, 0.5, "Left", "Right", False)

make_std_bars(add("standard/bars_longest.png", "standard", "medium",
    "Is Bar A the longest bar?", "yes"),
    [5.5, 3, 2], ["Bar A", "Bar B", "Bar C"], False)

make_std_count(add("standard/count_equal.png", "standard", "medium",
    "Are there more red circles than blue circles?", "no"), 5, 5)

make_std_color(add("standard/color_green.png", "standard", "medium",
    "Is the circle blue?", "no"),
    "green", "Green", "Is the circle blue?", "no")


# ── SIMPLE / LOW AMBIGUITY ─────────────────────────────────────
simple_dir = IMG_DIR / "simple"
simple_dir.mkdir(exist_ok=True)

make_simple_color_match(add("simple/same_color.png", "standard", "low",
    "Are shape A and shape B the same color?", "yes"), "tomato", "tomato", True)

make_simple_color_match(add("simple/diff_color.png", "standard", "low",
    "Are shape A and shape B the same color?", "no"), "tomato", "steelblue", False)

make_simple_more_shapes(add("simple/more_circles.png", "standard", "low",
    "Are there more circles than squares?", "yes"), 8, 3, True)

make_simple_more_shapes(add("simple/more_squares.png", "standard", "low",
    "Are there more circles than squares?", "no"), 3, 8, False)

make_simple_inside(add("simple/inside.png", "standard", "low",
    "Is the circle inside the square?", "yes"), True)

make_simple_inside(add("simple/outside.png", "standard", "low",
    "Is the circle inside the square?", "no"), False)

make_simple_symmetric(add("simple/symmetric.png", "standard", "low",
    "Is this shape symmetrical about the red dashed line?", "yes"), True)

make_simple_symmetric(add("simple/asymmetric.png", "standard", "low",
    "Is this shape symmetrical about the red dashed line?", "no"), False)

make_simple_color_match(add("simple/same_color2.png", "standard", "low",
    "Are shape A and shape B the same color?", "yes"), "steelblue", "steelblue", True)

make_simple_color_match(add("simple/diff_color2.png", "standard", "low",
    "Are shape A and shape B the same color?", "no"), "steelblue", "seagreen", False)


# ══════════════════════════════════════════════════════════════
#  FINALISE SUBSET JSON
# ══════════════════════════════════════════════════════════════

random.shuffle(entries)
for i, e in enumerate(entries):
    e["exp_id"] = f"exp_{i+1:03d}"

# Count by type
from collections import Counter
types  = Counter(e["image_type"]      for e in entries)
ambigs = Counter(e["ambiguity_level"] for e in entries)
gts    = Counter(e["gt_answer"]       for e in entries)

print(f"\n✓ Generated {len(entries)} images")
print(f"  by image_type      : {dict(types)}")
print(f"  by ambiguity_level : {dict(ambigs)}")
print(f"  by gt_answer       : {dict(gts)}")

RESULTS.mkdir(exist_ok=True)
with open(RESULTS / "subset.json", "w") as f:
    json.dump(entries, f, indent=2)

print(f"\n✓ Saved to results/subset.json")
print("  Run step3_query_models.py next.")
