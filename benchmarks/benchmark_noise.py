"""Measurement 3 of the report: noise against rays per pixel (Elisavet).

Renders cornell.json in distributed mode with N x N rays per pixel, with and without
jitter, and compares each image with reference/soft_reference.npy (1 024 rays per
pixel, linear values). The error is the RMSE over all pixels and channels.

Then it fits  error ~ rays^slope  (a straight line on a log-log plot) and reports how
many times more rays you need to halve the noise:  factor = 2 ** (-1 / slope).
Pure random noise falls as 1/sqrt(rays) (slope -0.5, factor 4).

Writes output/benchmark_noise.csv and output/benchmark_noise.png.

    py benchmarks/benchmark_noise.py
"""
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from renderer import raytracer as RT            # noqa: E402
from renderer.loadScene import loadScene        # noqa: E402

SPP = [1, 2, 3, 4, 6, 8]                        # N: N x N rays per pixel
SEED = 0


def main():
    scene = loadScene(os.path.join(ROOT, "project-files", "scenes", "cornell.json"))
    g = RT.prepare_scene(scene, "sah")
    ref = np.load(os.path.join(ROOT, "project-files", "reference", "soft_reference.npy"))
    RT.render(scene, g, mode="distributed", spp=1)          # compile once, not timed

    rows = []
    for jitter in (False, True):
        for n in SPP:
            t = time.perf_counter()
            img = RT.render(scene, g, mode="distributed", spp=n, jitter=jitter, seed=SEED)
            secs = time.perf_counter() - t
            rmse = float(np.sqrt(np.mean((img - ref) ** 2)))
            rows.append({"jitter": jitter, "spp": n, "rays_per_pixel": n * n,
                         "rmse": rmse, "seconds": secs})
            print(f"jitter={str(jitter):5}  {n * n:3d} rays/pixel  RMSE {rmse:.4f}  {secs:5.2f} s")

    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    with open(os.path.join(ROOT, "output", "benchmark_noise.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print()
    fits = {}
    for jitter in (False, True):
        r = [x for x in rows if x["jitter"] == jitter]
        x = np.log([v["rays_per_pixel"] for v in r])
        y = np.log([v["rmse"] for v in r])
        slope = np.polyfit(x, y, 1)[0]
        fits[jitter] = slope
        name = "with jitter   " if jitter else "without jitter"
        print(f"{name}: error ~ rays^{slope:.2f}  ->  {2 ** (-1 / slope):.1f}x more rays to halve the noise")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for jitter, style in ((False, "o-"), (True, "s-")):
            r = [x for x in rows if x["jitter"] == jitter]
            label = ("jitter" if jitter else "cell centres") + f" (slope {fits[jitter]:.2f})"
            ax.loglog([v["rays_per_pixel"] for v in r], [v["rmse"] for v in r], style, label=label)
        ax.set_xlabel("rays per pixel")
        ax.set_ylabel("RMSE against the 1 024-ray reference")
        ax.set_title("Noise of the distributed ray tracer (cornell.json)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "output", "benchmark_noise.png"), dpi=150)
        print("saved output/benchmark_noise.csv and output/benchmark_noise.png")
    except ImportError:
        print("saved output/benchmark_noise.csv (install matplotlib for the plot)")


if __name__ == "__main__":
    main()
