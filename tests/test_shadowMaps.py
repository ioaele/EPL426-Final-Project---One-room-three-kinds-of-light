import argparse
import os
import time
import numpy as np

from renderer.bvh_median import build_bvh_median
from renderer.bvh_sah import build_bvh_sah
from renderer.image import save_png
from renderer.loadScene import loadScene
from renderer.reasteriser import rasterise


def build_bvh(v0, v1, v2, accel):
    if accel == "brute" or v0.shape[0] == 0:
        return None
    builder=build_bvh_sah if accel == "sah" else build_bvh_median
    nmin, nmax, left, right, start, count, order=builder(v0, v1, v2)
    return (
        np.ascontiguousarray(nmin, np.float64),
        np.ascontiguousarray(nmax, np.float64),
        np.asarray(left, np.int64),
        np.asarray(right, np.int64),
        np.asarray(start, np.int64),
        np.asarray(count, np.int64),
        np.asarray(order, np.int64),
    )


def compute_metrics(ref_img, test_img, threshold=0.05):
    diff=np.abs(test_img - ref_img)
    sq_diff=(test_img - ref_img) ** 2

    mae=float(np.mean(diff))
    rmse=float(np.sqrt(np.mean(sq_diff)))
    max_err=float(np.max(diff))
    psnr=float("inf") if rmse == 0.0 else float(20.0 * np.log10(1.0 / rmse))

    pixel_err=np.max(diff, axis=2)
    mismatch_pct=float(np.mean(pixel_err > threshold) * 100.0)

    signed_diff=float(np.mean(test_img - ref_img))

    return {"mae": mae, "rmse": rmse, "psnr": psnr, "max_err": max_err, "mismatch_pct": mismatch_pct, "signed_diff": signed_diff,}


def make_diff_heatmap(ref_img, test_img, scale=5.0):
    err=np.mean(np.abs(test_img - ref_img), axis=2) * scale
    err=np.clip(err, 0.0, 1.0)
    r=np.clip(err * 3.0, 0.0, 1.0)
    g=np.clip(err * 3.0 - 1.0, 0.0, 1.0)
    b=np.clip(err * 3.0 - 2.0, 0.0, 1.0)
    return np.stack((r, g, b), axis=2)


def main():
    parser=argparse.ArgumentParser(description="shadow map test.")
    parser.add_argument("scene", nargs="?", default="scenes/spotlight.json",)
    parser.add_argument("--out-dir", default="shadow_benchmark",)
    parser.add_argument("--map-sizes", type=int, nargs="+", default=[256, 512, 1024, 2048],)
    parser.add_argument("--biases", type=float, nargs="+", default=[0.0, 0.002, 0.01, 0.02, 0.05],)
    parser.add_argument("--pcfs", type=int, nargs="+", choices=[1, 3, 5], default=[1, 3, 5],)
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), default=None,)
    parser.add_argument("--accel", choices=["brute", "median", "sah"], default="sah",)
    parser.add_argument("--transparency", choices=["sorted", "bsp", "abuffer", "screen-door", "stochastic"], default="bsp",)
    parser.add_argument("--no-cull", action="store_true",)
    parser.add_argument("--save-images", action="store_true",)
    args=parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    width, height=(args.size[0], args.size[1]) if args.size else (None, None)

    t0=time.perf_counter()
    scene=loadScene(args.scene, width=width, height=height)
    load_time=time.perf_counter() - t0

    t0=time.perf_counter()
    bvh=build_bvh(scene["v0"], scene["v1"], scene["v2"], args.accel)
    bvh_time=time.perf_counter() - t0

    _=rasterise(
        scene["v0"], scene["v1"], scene["v2"],
        scene["n0"], scene["n1"], scene["n2"],
        scene["material_id"], scene["materials"], scene["lights"],
        scene["camera"], scene["width"], scene["height"],
        scene["background"], scene["ambient"],
        bvh=bvh, shadows="rays", transparency=args.transparency, cull=not args.no_cull,)
    _=rasterise(
        scene["v0"], scene["v1"], scene["v2"],
        scene["n0"], scene["n1"], scene["n2"],
        scene["material_id"], scene["materials"], scene["lights"],
        scene["camera"], scene["width"], scene["height"],
        scene["background"], scene["ambient"],
        bvh=None, shadows="map", map_size=256, bias=0.02, pcf=1,
        transparency=args.transparency, cull=not args.no_cull,)

    print(f"Rendering with shadow rays ({args.scene})...")
    t0=time.perf_counter()
    ref_img, ref_stats=rasterise(
        scene["v0"], scene["v1"], scene["v2"],
        scene["n0"], scene["n1"], scene["n2"],
        scene["material_id"], scene["materials"], scene["lights"],
        scene["camera"], scene["width"], scene["height"],
        scene["background"], scene["ambient"],
        bvh=bvh,
        shadows="rays",
        transparency=args.transparency,
        cull=not args.no_cull,)
    ref_time=time.perf_counter() - t0
    ref_path=os.path.join(args.out_dir, "reference_shadow_rays.png")
    save_png(ref_img, ref_path)

    print(f"\nScene: {args.scene} ({scene['width']}x{scene['height']}, {ref_stats['total_tris']} tris)")
    print(f"Load time: {load_time:.4f}s | BVH ({args.accel}) build: {bvh_time:.4f}s")
    print(f"Reference (shadow rays) render time: {ref_time:.4f}s -> saved to {ref_path}\n")

    header=(
        f"{'MapSize':>7} | {'Bias':>7} | {'PCF':>3} | {'Time(s)':>8} | {'Speedup':>7} | "
        f"{'RMSE':>8} | {'MAE':>8} | {'PSNR(dB)':>8} | {'Mismatch%':>9} | {'SignedDiff':>10}")
    print(header)
    print("-" * len(header))

    results=[]
    for map_size in args.map_sizes:
        for bias in args.biases:
            for pcf in args.pcfs:
                t0=time.perf_counter()
                test_img, _=rasterise(
                    scene["v0"], scene["v1"], scene["v2"],
                    scene["n0"], scene["n1"], scene["n2"],
                    scene["material_id"], scene["materials"], scene["lights"],
                    scene["camera"], scene["width"], scene["height"],
                    scene["background"], scene["ambient"],
                    bvh=None,
                    shadows="map",
                    map_size=map_size,
                    bias=bias,
                    pcf=pcf,
                    transparency=args.transparency,
                    cull=not args.no_cull,
                )
                elapsed=time.perf_counter() - t0
                speedup=ref_time / elapsed if elapsed > 0 else float("inf")
                m=compute_metrics(ref_img, test_img)

                row={
                    "map_size": map_size,
                    "bias": bias,
                    "pcf": pcf,
                    "time_s": elapsed,
                    "speedup": speedup,
                    **m,
                }
                results.append(row)

                psnr_str=f"{m['psnr']:8.2f}" if np.isfinite(m["psnr"]) else "     inf"
                print(
                    f"{map_size:7d} | {bias:7.4f} | {pcf:3d} | {elapsed:8.4f} | {speedup:6.2f}x | "
                    f"{m['rmse']:8.5f} | {m['mae']:8.5f} | {psnr_str} | {m['mismatch_pct']:8.2f}% | {m['signed_diff']:+10.5f}"
                )

                if args.save_images:
                    tag=f"map{map_size}_bias{bias:.4f}_pcf{pcf}"
                    save_png(test_img, os.path.join(args.out_dir, f"{tag}.png"))
                    diff_img=make_diff_heatmap(ref_img, test_img)
                    save_png(diff_img, os.path.join(args.out_dir, f"{tag}_diff.png"))

    csv_path=os.path.join(args.out_dir, "shadow_map_stats.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("map_size,bias,pcf,time_s,speedup,rmse,mae,psnr_db,mismatch_pct,signed_diff\n")
        for r in results:
            f.write(
                f"{r['map_size']},{r['bias']},{r['pcf']},{r['time_s']:.6f},{r['speedup']:.4f},"
                f"{r['rmse']:.6f},{r['mae']:.6f},{r['psnr']:.4f},{r['mismatch_pct']:.4f},{r['signed_diff']:.6f}\n"
            )

    best_acc=min(results, key=lambda r: r["rmse"])
    fastest=min(results, key=lambda r: r["time_s"])
    worst_acne=min(results, key=lambda r: r["signed_diff"])
    worst_peter=max(results, key=lambda r: r["signed_diff"])

    print("\n=== Summary Statistics ===")
    print(
        f"Most Accurate (Lowest RMSE): map_size={best_acc['map_size']}, bias={best_acc['bias']}, "
        f"pcf={best_acc['pcf']} -> RMSE={best_acc['rmse']:.5f}, PSNR={best_acc['psnr']:.2f} dB, "
        f"Time={best_acc['time_s']:.4f}s ({best_acc['speedup']:.2f}x vs rays)"
    )
    print(
        f"Fastest Render:              map_size={fastest['map_size']}, bias={fastest['bias']}, "
        f"pcf={fastest['pcf']} -> Time={fastest['time_s']:.4f}s ({fastest['speedup']:.2f}x vs rays), "
        f"RMSE={fastest['rmse']:.5f}"
    )
    print(
        f"Strongest Shadow Acne:       map_size={worst_acne['map_size']}, bias={worst_acne['bias']}, "
        f"pcf={worst_acne['pcf']} -> SignedDiff={worst_acne['signed_diff']:+.5f} (too dark)"
    )
    print(
        f"Strongest Peter-Panning:     map_size={worst_peter['map_size']}, bias={worst_peter['bias']}, "
        f"pcf={worst_peter['pcf']} -> SignedDiff={worst_peter['signed_diff']:+.5f} (too bright)"
    )
    print(f"Full CSV stats written to: {csv_path}")


if __name__ == "__main__":
    main()
