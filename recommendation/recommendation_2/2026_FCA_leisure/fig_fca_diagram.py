"""FCA 논문(ICML 2025) Figure 1을 한국어로 다시 그린 개념도. figures/fca_diagram.png 생성.
남녀 각 4명, 집단 2개. 괄호 안 값(비용, 균형도)은 논문에 보고된 값."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
NAVY, CORAL = "#1f2a8a", "#f4845f"
h = 2.67
x0 = {"a": (0, h), "b": (1, h), "c": (2, h), "d": (2, 0)}       # 성별 0 (흰 점)
x1 = {"p": (0, 1), "q": (1, 1), "r": (2, 1), "s": (3, h)}       # 성별 1 (회색 점)

def ell(ax, pts, color, pad=0.55):
    P = np.array(pts, float); c = P.mean(0)
    if len(P) > 2:
        v = np.linalg.svd(P - c)[2][0]; ang = np.degrees(np.arctan2(v[1], v[0]))
        R = np.array([[np.cos(np.radians(ang)), np.sin(np.radians(ang))], [-np.sin(np.radians(ang)), np.cos(np.radians(ang))]])
        Q = (P - c) @ R.T; w, hh = np.ptp(Q[:, 0]) + 2 * pad, np.ptp(Q[:, 1]) + 2 * pad
    else:
        d = P[1] - P[0]; ang = np.degrees(np.arctan2(d[1], d[0])); w, hh = np.linalg.norm(d) + 2 * pad, 2 * pad
    ax.add_patch(Ellipse(c, w, hh, angle=ang, fill=False, ec=color, lw=2))

panels = [
    ("기존 K-means\n(비용 8.50, 균형도 0.33)", [], [["a", "b", "c", "s"], ["p", "q", "r", "d"]], [(1.5, h), (1.25, 0.75)]),
    ("fairlet 기반 방법\n(비용 10.22, 균형도 1.0)", [("a", "p"), ("b", "q"), ("d", "r"), ("c", "s")],
     [["a", "b", "d", "p", "q", "r"], ["c", "s"]], [(1, 1.39), (2.5, h)]),
    ("FCA (제안 방법)\n(비용 9.82, 균형도 1.0)", [("a", "p"), ("b", "q"), ("c", "r"), ("d", "s")],
     [["a", "b", "p", "q"], ["c", "d", "r", "s"]], [(0.5, 1.83), (2.25, 1.59)]),
]
allp = {**x0, **x1}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
for ax, (title, pairs, clus, cents) in zip(axes, panels):
    for i, j in pairs:
        ax.plot(*zip(allp[i], allp[j]), ls="--", color="gray", lw=1.2, zorder=1)
    for cl, col in zip(clus, [NAVY, CORAL]):
        ell(ax, [allp[k] for k in cl], col)
    ax.scatter(*zip(*x0.values()), s=80, facecolor="white", edgecolor="black", zorder=3, label="성별 0")
    ax.scatter(*zip(*x1.values()), s=80, facecolor="gray", edgecolor="black", zorder=3, label="성별 1")
    for (cx, cy), col, nm in zip(cents, [NAVY, CORAL], ["집단 1 중심", "집단 2 중심"]):
        ax.scatter(cx, cy, marker="*", s=300, color=col, zorder=4, label=nm)
    ax.set_title(title, fontsize=13, fontweight="bold" if "FCA" in title else "normal")
    ax.set_xlim(-1, 4.2); ax.set_ylim(-1, 4.2); ax.set_aspect("equal")
h1, l1 = axes[2].get_legend_handles_labels()
h1.append(plt.Line2D([], [], ls="--", color="gray")); l1.append("짝지어진 남녀")
fig.legend(h1, l1, loc="center left", bbox_to_anchor=(0.99, 0.5), frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig("figures/fca_diagram.png", dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
