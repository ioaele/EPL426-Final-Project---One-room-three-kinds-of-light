import time
import argparse

import numpy as np

from numba import njit

from renderer import camera as Cam
from renderer import materials as Mat
from renderer.bvh_median import build_bvh_median
from renderer.bvh_sah import build_bvh_sah
from renderer.bvh_walk import bvh_any_hit, bvh_nearest_hit
from renderer.glass import clipNearTrig, edgeFun, eye2screen, world2eye
from renderer.image import save_png
from renderer.intersections import brute_force_any_hit, brute_force_nearest_hit
from renderer.loadScene import loadScene
from renderer.radiosity import compute_form_factor_disc, compute_form_factor_rays, compute_patch_properties, create_patches, render_radiosity, solve_radiosity_progressive
from renderer.raytracer import prepare_scene, render as render_raytracer
from renderer.reasteriser import rasterise



def buildBVH(v0, v1, v2, typeBVH):
    if(typeBVH=="brute" or v0.shape[0]==0):
        return None
    elif(typeBVH=="sah"):
        builder=build_bvh_sah 
    else:
        builder=build_bvh_median
    nmin, nmax, left, right, start, count, order=builder(v0, v1, v2)
    return (np.ascontiguousarray(nmin, np.float64), np.ascontiguousarray(nmax, np.float64), np.asarray(left, np.int64), np.asarray(right, np.int64), np.asarray(start, np.int64), np.asarray(count, np.int64), np.asarray(order, np.int64),)

@njit(cache=True)
def _rasterize_radiosity_kernel(patch_vertices, corner_colours, camera, width, height, background):
    img=np.empty((height, width, 3), dtype=np.float64)
    for i in range(height):
        for j in range(width):
            img[i, j, 0]=background[0]
            img[i, j, 1]=background[1]
            img[i, j, 2]=background[2]
    zbuf=np.full((height, width), np.inf, dtype=np.float64)
    cop=camera[Cam.COP : Cam.COP + 3]
    u=camera[Cam.U : Cam.U + 3]
    v=camera[Cam.V : Cam.V + 3]
    fwd=camera[Cam.FWD : Cam.FWD + 3]
    d=camera[Cam.D]
    umin, umax=camera[Cam.UMIN], camera[Cam.UMAX]
    vmin, vmax=camera[Cam.VMIN], camera[Cam.VMAX]
    near=camera[Cam.NEAR]
    e0=np.empty(3, dtype=np.float64)
    e1=np.empty(3, dtype=np.float64)
    e2=np.empty(3, dtype=np.float64)
    for i in range(patch_vertices.shape[0]):
        v0=patch_vertices[i, 0]
        v1=patch_vertices[i, 1]
        v2=patch_vertices[i, 2]
        
        fn0=(v1[1] - v0[1]) * (v2[2] - v0[2]) - (v1[2] - v0[2]) * (v2[1] - v0[1])
        fn1=(v1[2] - v0[2]) * (v2[0] - v0[0]) - (v1[0] - v0[0]) * (v2[2] - v0[2])
        fn2=(v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
        to_eye0=cop[0] - v0[0]
        to_eye1=cop[1] - v0[1]
        to_eye2=cop[2] - v0[2]
        if fn0 * to_eye0 + fn1 * to_eye1 + fn2 * to_eye2 <= 0.0:
            continue
        e0[0], e0[1], e0[2]=world2eye(v0, cop, u, v, fwd)
        e1[0], e1[1], e1[2]=world2eye(v1, cop, u, v, fwd)
        e2[0], e2[1], e2[2]=world2eye(v2, cop, u, v, fwd)
        if e0[2] < near and e1[2] < near and e2[2] < near:
            continue
        out, pOut, cOut=clipNearTrig(e0, e1, e2, corner_colours[i, 0], corner_colours[i, 1], corner_colours[i, 2], near,)
        if out < 3:
            continue
        for j in range(1, out - 1):
            c0, c1, c2=pOut[0], pOut[j], pOut[j + 1]
            col0, col1, col2=cOut[0], cOut[j], cOut[j + 1]

            sx0, sy0, iz0=eye2screen(c0[0], c0[1], c0[2], d, umin, umax, vmin, vmax, width, height)
            sx1, sy1, iz1=eye2screen(c1[0], c1[1], c1[2], d, umin, umax, vmin, vmax, width, height)
            sx2, sy2, iz2=eye2screen(c2[0], c2[1], c2[2], d, umin, umax, vmin, vmax, width, height)

            area=edgeFun(sx0, sy0, sx1, sy1, sx2, sy2)
            if abs(area) < 1e-12:
                continue
            diaArea=1.0 / area
            xmin=max(0, int(np.floor(min(sx0, min(sx1, sx2)))))
            xmax=min(width - 1, int(np.ceil(max(sx0, max(sx1, sx2)))))
            ymin=max(0, int(np.floor(min(sy0, min(sy1, sy2)))))
            ymax=min(height - 1, int(np.ceil(max(sy0, max(sy1, sy2)))))

            cw0=col0 * iz0
            cw1=col1 * iz1
            cw2=col2 * iz2
            for k in range(ymin, ymax + 1):
                py=k + 0.5
                for w in range(xmin, xmax + 1):
                    px=w + 0.5
                    w0=edgeFun(sx1, sy1, sx2, sy2, px, py) * diaArea
                    w1=edgeFun(sx2, sy2, sx0, sy0, px, py) * diaArea
                    w2=edgeFun(sx0, sy0, sx1, sy1, px, py) * diaArea
                    if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                        continue
                    iz=w0 * iz0 + w1 * iz1 + w2 * iz2
                    if iz <= 0.0:
                        continue
                    ze=1.0 / iz
                    if ze < zbuf[k, w]:
                        zbuf[k, w]=ze
                        img[k, w]=(w0 * cw0 + w1 * cw1 + w2 * cw2) * ze
    return img

def previewMode(args, scene, stats):
    t0=time.perf_counter()
    bvh=buildBVH(scene["v0"], scene["v1"], scene["v2"], args.accel)
    stats["bvh build"]=time.perf_counter() - t0
    t0=time.perf_counter()
    image, rStats=rasterise(
        scene["v0"],
        scene["v1"],
        scene["v2"],
        scene["n0"],
        scene["n1"],
        scene["n2"],
        scene["material_id"],
        scene["materials"],
        scene["lights"],
        scene["camera"],
        scene["width"],
        scene["height"],
        scene["background"],
        scene["ambient"],
        bvh=bvh,
        shadows=args.shadows,
        map_size=args.map_size,
        bias=args.bias,
        pcf=args.pcf,
        transparency=args.transparency,
        cull=not args.no_cull,
        seed=args.seed,)
    stats["preview render"]=time.perf_counter()-t0
    stats["triangles"]=rStats["total_tris"]
    stats["culled (frustum)"]=rStats["culled_frustum"]
    stats["culled (backface)"]=rStats["culled_backface"]
    return image

def run_raytrace(args, scene, stats):
    if args.shutter:
        shutter=tuple(args.shutter)
    else:
        shutter=None
    if args.mode=="distributed":
        scene["camera"]=Cam.apply_overrides(scene["camera"], args.aperture, args.focus, shutter)

    t0=time.perf_counter()
    g=prepare_scene(scene, accel=args.accel)
    stats["bvh build"]=time.perf_counter() - t0

    t0=time.perf_counter()
    image=render_raytracer(
        scene,
        g,
        mode=args.mode,
        spp=args.spp,
        jitter=args.jitter,
        light_samples=args.light_samples,
        max_depth=args.max_depth,
        seed=args.seed,
    )
    stats[f"{args.mode} render"]=time.perf_counter() - t0
    stats["triangles"]=scene["v0"].shape[0]
    return image

def radiosityMode(args, scene, stats):
    t0=time.perf_counter()
    v0, v1, v2=scene["v0"], scene["v1"], scene["v2"]
    triangles=np.stack((v0, v1, v2), axis=1)
    material_ids=scene["material_id"]
    materials=scene["materials"]

    is_patch=(materials[material_ids, Mat.KR]==0.0) & (materials[material_ids, Mat.KT]==0.0)
    patches, patch_material_ids, _=create_patches(
        triangles, material_ids, is_patch, patch_size=args.patch_size
    )
    centres, areas, normals=compute_patch_properties(patches)

    emissions=materials[patch_material_ids, Mat.EMISSION : Mat.EMISSION + 3].copy()
    reflectances=materials[patch_material_ids, Mat.KD : Mat.KD + 3].copy()

    non_patch_tris=triangles[~is_patch]
    visibility_triangles=np.concatenate((patches, non_patch_tris), axis=0)
    v0_vis=np.ascontiguousarray(visibility_triangles[:, 0], dtype=np.float64)
    v1_vis=np.ascontiguousarray(visibility_triangles[:, 1], dtype=np.float64)
    v2_vis=np.ascontiguousarray(visibility_triangles[:, 2], dtype=np.float64)

    tree=buildBVH(v0_vis, v1_vis, v2_vis, args.accel)
    stats["patch & bvh setup"]=time.perf_counter() - t0

    def any_hit(start, direction, tmax):
        if tree is None:
            return brute_force_any_hit(start, direction, v0_vis, v1_vis, v2_vis, 1e-4, tmax)
        return bvh_any_hit(start, direction, v0_vis, v1_vis, v2_vis, 1e-4, tmax, *tree)

    def nearest_hit(start, direction, tmin, tmax):
        if tree is None:
            t, tri, _, _=brute_force_nearest_hit(start, direction, v0_vis, v1_vis, v2_vis, tmin, tmax)
        else:
            t, tri, _, _=bvh_nearest_hit(start, direction, v0_vis, v1_vis, v2_vis, tmin, tmax, *tree)
        return (tri >= 0), t, tri

    num_patches=len(patches)
    triangle_to_patch=np.full(len(visibility_triangles), -1, dtype=np.int64)
    triangle_to_patch[:num_patches]=np.arange(num_patches, dtype=np.int64)

    if args.form_factors=="disc":
        def compute_form_factor_row(i):
            row=np.zeros(num_patches, dtype=np.float64)
            for j in range(num_patches):
                if j != i:
                    row[j]=compute_form_factor_disc(
                        centres[i], normals[i], areas[i],
                        centres[j], normals[j], areas[j],
                        any_hit,
                    )
            return row
    else:
        def compute_form_factor_row(i):
            return compute_form_factor_rays(
                i,
                patches,
                normals,
                ray_count=256,
                nearest_hit=nearest_hit,
                triangle_to_patch=triangle_to_patch,
                seed=args.seed + i,
            )

    t0=time.perf_counter()
    radiosity=solve_radiosity_progressive(
        emissions,
        reflectances,
        areas,
        compute_form_factor_row,
        tolerance=args.tolerance,
    )
    stats["radiosity solve"]=time.perf_counter() - t0

    black_cols=np.zeros((len(non_patch_tris), 3, 3), dtype=np.float64)
    def rasterize_colours(p_verts, corner_cols, cam):
        all_verts = np.concatenate((p_verts, non_patch_tris), axis=0) if len(non_patch_tris) > 0 else p_verts
        all_cols = np.concatenate((corner_cols, black_cols), axis=0) if len(non_patch_tris) > 0 else corner_cols
        return _rasterize_radiosity_kernel(
            all_verts,
            all_cols,
            cam,
            int(scene["width"]),
            int(scene["height"]),
            np.asarray(scene["background"], dtype=np.float64),
        )

    t0=time.perf_counter()
    image=render_radiosity(
        patches,
        radiosity,
        patch_material_ids,
        scene["camera"],
        rasterize_colours,
        flat=args.flat,
    )
    stats["radiosity rasterise"]=time.perf_counter() - t0
    stats["triangles"]=v0.shape[0]
    stats["patches"]=num_patches
    return image

# (Eleni) the final frame (Chapter 5): radiosity for the bounced light + ray tracing for everything else
# it takes the options of distributed (--spp,--jitter,--light-samples,--aperture,--focus,--shutter)
# and of radiosity (--patch-size,--tolerance)
def run_final(args, scene, stats):
    from renderer.final import render_final

    # the lens and motion blur options, like in the distributed mode (if not given the scene's camera stays the same)
    if args.shutter:
        shutter=tuple(args.shutter)
    else:
        shutter=None
    scene["camera"]=Cam.apply_overrides(scene["camera"], args.aperture, args.focus, shutter)

    # make the final frame and time it (for --stats)
    start_time=time.perf_counter()
    image=render_final(
        scene,
        args.spp,
        args.jitter,
        args.light_samples,
        args.patch_size,
        args.tolerance,
        args.seed,
        args.accel,
        args.max_depth,
    )
    stats["final frame"]=time.perf_counter() - start_time
    stats["triangles"]=scene["v0"].shape[0]  # the triangles of the room before the patches
    return image

def getArgs():
    parser=argparse.ArgumentParser(description="Render")
    parser.add_argument("scene", help="Path to SCENE.json")
    parser.add_argument("--mode", required=True, choices=["preview", "whitted", "distributed", "radiosity", "final"],)
    parser.add_argument("-o", required=True, help="Path to save the .png")
    #preview
    parser.add_argument("--shadows", choices=["none", "rays", "map", "planar"], default="map",)
    parser.add_argument("--map-size", type=int, default=1024,)
    parser.add_argument("--bias", type=float, default=0.02,)
    parser.add_argument("--pcf", type=int, choices=[1, 3, 5], default=1,)
    parser.add_argument("--transparency", choices=["sorted", "bsp", "abuffer", "screen-door", "stochastic"], default="bsp",)
    parser.add_argument("--no-cull", action="store_true",)
    #distributed AND final
    parser.add_argument("--spp", type=int, default=1,)
    parser.add_argument( "--jitter", action="store_true",)
    parser.add_argument("--light-samples", type=int, default=1,)
    parser.add_argument("--aperture", type=float, default=None,)
    parser.add_argument("--focus",type=float, default=None,)
    parser.add_argument("--shutter", type=float, nargs=2, metavar=("T0", "T1"), default=None,)
    #radiosity
    parser.add_argument("--patch-size", type=float, default=0.6,)
    parser.add_argument("--form-factors", choices=["disc", "rays"], default="disc",)
    parser.add_argument("--tolerance", type=float, default=0.01,)
    parser.add_argument("--flat", action="store_true",)
    #all modes
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"),default=None,)
    parser.add_argument("--accel", choices=["brute", "median", "sah"], default="sah",)
    parser.add_argument("--max-depth", type=int, default=None,)
    parser.add_argument("--seed", type=int, default=0,)
    parser.add_argument("--stats", action="store_true",)
    return parser.parse_args()

def main():
    args=getArgs()
    stats={}
    starting=time.perf_counter()
    if args.size:
        width, height=(args.size[0], args.size[1])
    else:
        width, height=(None, None)

    t0=time.perf_counter()
    scene=loadScene(args.scene, width=width, height=height)
    stats["scene load"]=time.perf_counter()-t0

    if(args.mode=="preview"):
        image=previewMode(args, scene, stats)
    elif args.mode in ("whitted", "distributed"):
        image=run_raytrace(args, scene, stats)
    elif(args.mode=="radiosity"):
        image=radiosityMode(args, scene, stats)
    elif(args.mode=="final"):
        image=run_final(args, scene, stats)
    else:
        raise ValueError(f"Wrong mode-> {args.mode}")

    t0=time.perf_counter()
    save_png(image, args.o)
    stats["save png"]=time.perf_counter()-t0
    stats["total time"]=time.perf_counter()-starting
    if args.stats:
        print(f"Statistics: ({args.mode} | {args.scene}) ===")
        for key, val in stats.items():
            if isinstance(val, float):
                print(f"  {key}: {val:.4f} secs")
            else:
                print(f"  {key}: {val}")

if __name__=="__main__":
    main()
