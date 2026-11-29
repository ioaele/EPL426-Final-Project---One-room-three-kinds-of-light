"""render.py: the command line of the renderer (handout Appendix A).

    python render.py SCENE.json --mode MODE -o OUT.png [options]

Modes implemented so far: whitted, distributed, final. The other modes (preview, radiosity)
are added by their owners in the MODES table at the bottom.
"""
import argparse
import os
import sys
import time

import numpy as np

from renderer import camera as C
from renderer.image import save_png
from renderer.loadScene import loadScene


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="EPL426 renderer")
    p.add_argument("scene")
    p.add_argument("--mode", required=True,
                   choices=["preview", "whitted", "distributed", "radiosity", "final"])
    p.add_argument("-o", "--output", required=True)
    # all modes
    p.add_argument("--size", nargs=2, type=int, metavar=("W", "H"))
    p.add_argument("--accel", choices=["brute", "median", "sah"], default="sah")
    p.add_argument("--max-depth", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats", action="store_true")
    # distributed / final
    p.add_argument("--spp", type=int, default=1)
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--light-samples", type=int, default=1)
    p.add_argument("--aperture", type=float)
    p.add_argument("--focus", type=float)
    p.add_argument("--shutter", nargs=2, type=float, metavar=("T0", "T1"))
    # preview
    p.add_argument("--shadows", choices=["none", "rays", "map", "planar"], default="map")
    p.add_argument("--map-size", type=int, default=1024)
    p.add_argument("--bias", type=float, default=0.02)
    p.add_argument("--pcf", type=int, choices=[1, 3, 5], default=1)
    p.add_argument("--transparency", default="bsp",
                   choices=["sorted", "bsp", "abuffer", "screen-door", "stochastic"])
    p.add_argument("--no-cull", action="store_true")
    # radiosity / final
    p.add_argument("--patch-size", type=float, default=0.6)
    p.add_argument("--form-factors", choices=["disc", "rays"], default="disc")
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--flat", action="store_true")
    return p.parse_args(argv)


def run_raytracer(args, scene, stats):
    from renderer.raytracer import prepare_scene, render

    t = time.perf_counter()
    g = prepare_scene(scene, args.accel)
    stats["build BVH"] = time.perf_counter() - t

    if args.mode == "distributed":
        scene["camera"] = C.apply_overrides(scene["camera"], args.aperture, args.focus,
                                            tuple(args.shutter) if args.shutter else None)

    t = time.perf_counter()
    img = render(scene, g, mode=args.mode, spp=args.spp,
                 jitter=args.jitter, light_samples=args.light_samples,
                 max_depth=args.max_depth, seed=args.seed)
    stats["trace rays"] = time.perf_counter() - t
    stats["triangles"] = scene["v0"].shape[0]
    return img


#(Eleni) the final frame (Chapter 5): radiosity for the bounced light + ray tracing for everything else
#it takes the options of distributed (--spp,--jitter,--light-samples,--aperture,--focus,--shutter)
#and of radiosity (--patch-size,--tolerance)
def run_final(args,scene,stats):
    from renderer.final import render_final

    #the lens and motion blur options, like in the distributed mode (if not given the scene's camera stays the same)
    if args.shutter:
        shutter=tuple(args.shutter)
    else:
        shutter=None
    scene["camera"]=C.apply_overrides(scene["camera"],args.aperture,args.focus,shutter)

    #make the final frame and time it (for --stats)
    start_time=time.perf_counter()
    image=render_final(scene,args.spp,args.jitter,args.light_samples,
                       args.patch_size,args.tolerance,args.seed,args.accel,args.max_depth)
    stats["final frame"]=time.perf_counter()-start_time
    stats["triangles"]=scene["v0"].shape[0] #the triangles of the room before the patches
    return image


MODES = {
    "whitted": run_raytracer,
    "distributed": run_raytracer,
    "final": run_final, #(Eleni)
}


def main(argv=None):
    args = parse_args(argv)
    if args.mode not in MODES:
        sys.exit(f"--mode {args.mode} is not implemented yet")
    stats = {}
    t = time.perf_counter()
    w, h = (args.size if args.size else (None, None))
    scene = loadScene(args.scene, w, h)
    stats["load scene"] = time.perf_counter() - t

    img = MODES[args.mode](args, scene, stats)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if args.output.endswith(".npy"):
        np.save(args.output, img)
    else:
        save_png(img, args.output)
    if args.stats:
        for k, v in stats.items():
            print(f"{k:>12}: {v:.3f} s" if isinstance(v, float) else f"{k:>12}: {v}")


if __name__ == "__main__":
    main()
