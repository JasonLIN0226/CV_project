"""Draw the first registered FetchPush calibration example from the two saved banks.

From the repo root on macOS:
    PYTHONPATH=src:. ~/miniconda3/bin/python -B scripts/aggregate_results/physical_fetchpush_figure.py

The plotting environment invokes the simulator interpreter for an offscreen render.
Set FETCH_SIM_PYTHON to select a different installation of the same simulator.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/physical_fetchpush_20261214"
WORK = ROOT/"build/fetchpush"
SIM = os.environ.get("FETCH_SIM_PYTHON", "/private/tmp/cvwm-fetch-env/bin/python")
COLORS = ("#285A96", "#04786C", "#B45120")
INK = "#132C41"
BODY = "#365066"
MUTED = "#536A7C"
RULE = "#D2DDE4"
CHECK = np.testing.assert_array_equal


def scene():
    """Draw only the resting setup. Hide simulator debug markers, including its native goal site."""
    from scripts.evaluate import physical_fetchpush_pose as P

    e, row = P.prepare(40600)
    m = P.L.mj
    with np.load(WORK/"dev.npz") as bank:
        for field in row:
            CHECK(row[field], bank[field][0])
    case = 3*np.argsort(row["mu"])[1]+np.argsort(row["mass"])[1]
    P.set_case(e, row, case)
    CHECK(e.model.geom("object0").size, [.025]*3)
    width, height = 944, 592
    e.model.vis.global_.offwidth = width
    e.model.vis.global_.offheight = height
    camera = m.MjvCamera()
    m.mjv_defaultCamera(camera)
    camera.lookat[:] = [1.077, .75, .608]
    camera.azimuth, camera.elevation, camera.distance = 124., -27., 1.36
    options = m.MjvOption()
    options.sitegroup[:] = 0
    with m.Renderer(e.model, height, width) as renderer:
        renderer.update_scene(e.data, camera=camera, scene_option=options)
        for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
            if geom.objtype == m.mjtObj.mjOBJ_GEOM and e.model.geom_bodyid[geom.objid] == e.model.body("robot0:mocap").id:
                geom.rgba[3] = 0.
        image = renderer.render()
        buf = BytesIO()
        np.save(buf, image, allow_pickle=False)
        sys.stdout.buffer.write(buf.getvalue())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def example():
    files = ("dev", "insert_dev")
    a, b = [json.loads((OUT/(s+".json")).read_text()) for s in files]
    CHECK(a["sha256"], b["anchor"])
    CHECK(a["source"], b["generator"])
    CHECK(a["source"], sha(ROOT/"scripts/evaluate/physical_fetchpush_pose.py"))
    CHECK(b["source"], sha(ROOT/"scripts/evaluate/physical_fetchpush_insert.py"))
    CHECK(a["protocol"], sha(OUT/"protocol.md"))
    CHECK(b["protocol"], sha(OUT/"insert.md"))
    fields = ("state", "history", "sequence", "seed", "mu", "mass")
    banks = []
    for name, receipt in zip(files, (a, b)):
        path = WORK/f"{name}.npz"
        CHECK(sha(path), receipt["sha256"])
        with np.load(path, allow_pickle=False) as z:
            banks.append({key: z[key][0] for key in (*fields, "action", "xyz", "axes", "yaw", "tilt",
                                                      "violation", "distance", "pose")})
    u, ins = banks
    for k in fields:
        CHECK(u[k], ins[k])
    CHECK(u["seed"], 40600)
    # Select by inputs alone. Use the central order statistic, not column 1.
    m, f = (np.argsort(u[k])[1] for k in ("mass", "mu"))
    case = int(3*f+m)
    j = int(u["sequence"][0])
    speed, lateral = a["menu"][j]
    initial = u["history"][-1, 3:6]
    labels = ("Uniform", "Left insert", "Right insert")
    rows = []
    for label, bank, sibling in zip(labels, (u, ins, ins), (case, case*2, case*2+1)):
        key = (sibling, j)
        CHECK(u["action"][case, j], bank["action"][key])
        xyz, R = bank["xyz"][key], bank["axes"][key][-1]
        error = np.linalg.norm(xyz[-1]-initial+[.1, 0., 0.])
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        passed = not bank["violation"][key] and bank["tilt"][key] <= 10 and abs(yaw) <= 10 and error < .05
        CHECK(passed, bank["pose"][key][2])
        np.testing.assert_allclose([error, yaw], [bank["distance"][key], bank["yaw"][key]], atol=1e-10)
        if bank["violation"][key]:
            raise ValueError("This example requires an exit marker")
        # Rotate into a top-down plot with +Y to the right and −X forward.
        transform = np.array([[0., 1., 0.], [-1., 0., 0.]])
        path = (np.vstack((initial, xyz))-initial) @ transform.T * 1000
        projected = np.array(list(product((-25., 25.), repeat=3))) @ R.T @ transform.T
        axis = transform @ -R[:, 0]
        rows.append(dict(label=label, path=path, corners=projected+path[-1], axis=axis,
                         error=error*1000, yaw=yaw, success=passed))
    CHECK([r["success"] for r in rows], [True, False, False])
    CHECK(np.array([r["error"] for r in rows]) < 50, [True]*3)
    return rows, dict(mass=u["mass"][m], mu=u["mu"][f], speed=speed, lateral=lateral,
                      case=case, command=j)


def plot(image, rows, data):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Polygon, Rectangle, FancyArrowPatch
    from scipy.spatial import ConvexHull

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.unicode_minus": True,
                         "text.color": INK, "axes.labelcolor": BODY, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(15, 8.8), dpi=160)

    def txt(x, y, label, size=11, color=INK, weight="normal", align="left", **kwargs):
        return fig.text(x, y, label, ha=align, va="center", fontsize=size,
                        fontweight=weight, color=color, **kwargs)

    def rule(x, y, x1, y1, color=RULE, width=.8, **kwargs):
        fig.add_artist(Line2D([x, x1], [y, y1], transform=fig.transFigure,
                              color=color, lw=width, **kwargs))

    txt(.038, .952, "FETCHPUSH-v4     /     MUJOCO", 10, COLORS[0], "bold")
    txt(.963, .952, "DEVELOPMENT EXAMPLE    ·    SEED 40600", 9.5, MUTED, "bold", "right")
    txt(.036, .888, "The same push turns the cube in different directions", 25.7, INK, "bold")
    txt(.038, .827, "All three centers finish within 50 mm of the target. Only the uniform cube meets the 0° ± 10° yaw goal.",
        13.5, BODY)
    rule(.038, .784, .963, .784)
    txt(.038, .737, "Shared starting pose", 14, INK, "bold")
    ax = fig.add_axes([.038, .389, .292, .313])
    ax.imshow(image, interpolation="none")
    ax.set_axis_off()
    txt(.038, .351, "The cube looks identical in all three trials.", 10.2, BODY)
    for k, (label, value) in enumerate([
        ("Cube side", "50 mm"),
        ("Total mass", f'{data["mass"]:.3f} kg'),
        ("Table friction", f'{data["mu"]:.3f}'),
        ("Command (x, y) × 4", f'({-data["speed"]:.2f}, {data["lateral"]:+.2f})'.replace("-", "−")),
    ]):
        y = .296-.042*k
        rule(.038, y+.020, .330, y+.020)
        txt(.038, y, label, 10.5, MUTED)
        txt(.330, y, value, 10.8, INK, "bold", "right")
    rule(.357, .737, .357, .147)
    for i, (r, color) in enumerate(zip(rows, COLORS)):
        cx = .487+.190*i
        txt(cx, .738, r["label"], 13.5, INK, "bold", "center")
        txt(cx, .682, f'{r["yaw"]:+.1f}°'.replace("-", "−"), 22, color, "bold", "center")
        ax = fig.add_axes([cx-.092, .216, .184, .416])
        ax.set(xlim=(-66, 66), ylim=(-32, 173), xticks=(-50, 0, 50), yticks=(0, 50, 100, 150))
        ax.set_aspect("equal")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=4, colors=MUTED, labelsize=9.8, labelleft=(i == 0))
        ax.grid(axis="y", color="#E2E9EE", lw=.85, zorder=0)
        ax.axvline(0, color="#CDD8DF", lw=.8, zorder=0)
        if i == 0:
            ax.set_ylabel("Forward (mm)", fontsize=10.5, labelpad=6)
        ax.add_patch(Circle((0, 100), 50, fc="#F1F5F8", ec="#94A9B7", lw=1.1,
                            linestyle=(0, (4, 3)), zorder=1))
        ax.add_patch(Rectangle((-25, -25), 50, 50, ec="#9AAEBB", fc="white", lw=1.15, zorder=2))
        path = r["path"]
        ax.plot(path[:, 0], path[:, 1], lw=2.3, color=color, zorder=3)
        ax.scatter(path[:, 0], path[:, 1], s=13, c=color, ec="white", lw=.55, zorder=3)
        start, end = path[0], path[-1]
        corners = r["corners"]
        ax.add_patch(Polygon(corners[ConvexHull(corners).vertices], closed=True,
                             facecolor=mpl.colors.to_rgba(color, .14), edgecolor=color, lw=2, zorder=4))
        ax.scatter([0], [100], s=112, marker="+", linewidths=3.6, color="white", zorder=5)
        ax.scatter([0], [100], s=94, marker="+", linewidths=1.7, color=INK, zorder=6)
        ax.add_patch(FancyArrowPatch(end, end+21*r["axis"], arrowstyle="-|>", mutation_scale=13,
                                     color=color, lw=2.5, shrinkA=0, shrinkB=0, zorder=7))
        ax.scatter(*end, s=25, color=color, edgecolors="white", lw=.8, zorder=8)
        ax.scatter(*start, s=21, color=color, zorder=8)
        txt(cx, .155, f'Center error   {r["error"]:.1f} mm', 10.5, BODY, "normal", "center")
    rule(.038, .123, .963, .123)
    txt(.038, .085, "Top view", 10, INK, "bold")
    txt(.125, .085, "Lateral distance (mm) · forward up", 10, BODY)
    txt(.371, .085, "+", 18, INK, "bold", "center")
    txt(.386, .085, "Target center", 10, BODY)
    rule(.504, .085, .528, .085, COLORS[0], 2, marker="o", markersize=3.5)
    txt(.539, .085, "Cube path", 10, BODY)
    fig.add_artist(FancyArrowPatch((.64, .085), (.672, .085), arrowstyle="-|>", mutation_scale=12,
                                   transform=fig.transFigure, color=COLORS[0], lw=2))
    txt(.68, .085, "Final body direction", 10, BODY)
    from matplotlib.patches import Ellipse
    fig.add_artist(Ellipse((.85, .085), .015, .015*15/8.8, transform=fig.transFigure, ec="#94A9B7",
                           fc="#F1F5F8", lw=1.1, linestyle=(0, (3, 2))))
    txt(.866, .085, "50 mm radius", 10, BODY)
    txt(.038, .040, "The selector never sees the insert labels or the ±14 mm shift in the center of mass.",
        9.8, MUTED)
    txt(.963, .040, "Median mass and friction · first calibration command", 9.4, MUTED, align="right")
    fig.savefig(OUT/"poses.png", dpi=160, metadata={"Title": "FetchPush matched pose responses",
                "Description": "Development seed 40600, first calibration command, matched median mass and friction."})
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["--scene"]:
        scene()
    else:
        rows, config = example()
        output = subprocess.run([SIM, "-B", str(Path(__file__).resolve()), "--scene"], cwd=ROOT,
                                stdout=subprocess.PIPE, check=True)
        image = np.load(BytesIO(output.stdout), allow_pickle=False)
        with tempfile.TemporaryDirectory() as cfg:
            os.environ.setdefault("MPLCONFIGDIR", cfg)
            plot(image, rows, config)
        print(config)
        for r in rows:
            print(r["label"], "yaw", r["yaw"], "center error mm", r["error"], "success", r["success"])
