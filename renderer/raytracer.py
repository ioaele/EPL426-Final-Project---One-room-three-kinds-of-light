"""The ray tracer of Chapter 3: Whitted mode and the distributed photograph.

One Numba kernel does both modes; flags switch the distributed effects on:

  whitted      : 1 ray per pixel centre, ambient on, area lights sampled once at their
                 centre, glossy surfaces drawn as perfect mirrors.
  distributed  : N x N rays per pixel (--spp, --jitter), no ambient, area lights sampled
                 at n x n points (--light-samples), glossy reflection, depth of field
                 (aperture/focus) and motion blur (shutter + node velocities).

Numba cannot recurse, so the ray tree is a loop over a small stack (an array) of rays,
each with origin, direction, weight and depth (handout Chapter 3).

Intersections use Eleni's functions (bvh_walk.py, intersections.py). Moving triangles
(nodes with a velocity) get their own BVH per velocity, built at t = 0; to test a ray
at time t against them we move the RAY by -velocity * t instead of moving the triangles.
"""
import numpy as np
from numba import njit, prange

from . import camera as C
from . import lights as L
from . import materials as Mt
from .bvh_median import build_bvh_median
from .bvh_sah import build_bvh_sah
from .bvh_walk import bvh_any_hit, bvh_nearest_hit
from .intersections import brute_force_any_hit, brute_force_nearest_hit
from .shading import (area_sample_contribution, area_sample_point, blinn_phong,
                      light_direction, material_kd)
from .vecmath import dot3

EPS = 1e-4          # offset of shadow and secondary rays (Appendix C)
STACK_SIZE = 64     # rays waiting in the ray tree of one pixel sample
ACCEL = {"brute": 0, "median": 1, "sah": 2}


# --------------------------------------------------------------------------------------
# Scene preparation (plain Python, runs once)
# --------------------------------------------------------------------------------------

def _empty_bvh():
    return (np.zeros((1, 3)), np.zeros((1, 3)), np.full(1, -1, np.int64),
            np.full(1, -1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64),
            np.zeros(0, np.int64))


def _build(v0, v1, v2, accel):
    if accel == "brute" or v0.shape[0] == 0:
        return _empty_bvh()
    builder = build_bvh_sah if accel == "sah" else build_bvh_median
    nmin, nmax, left, right, start, count, order = builder(v0, v1, v2)
    return (np.ascontiguousarray(nmin, np.float64), np.ascontiguousarray(nmax, np.float64),
            np.asarray(left, np.int64), np.asarray(right, np.int64),
            np.asarray(start, np.int64), np.asarray(count, np.int64),
            np.asarray(order, np.int64))


def prepare_scene(scene, accel="sah"):
    """Sort the triangles into static + moving groups and build their BVHs.

    `scene` is the dict returned by Charalambia's loadScene(). Returns a dict of
    arrays ready for the Numba kernel.
    """
    vel = scene["velocities"]
    moving = np.any(vel != 0.0, axis=1)
    static_idx = np.nonzero(~moving)[0]
    groups = []                                   # one group per distinct velocity
    if moving.any():
        uniq = np.unique(vel[moving], axis=0)
        for u in uniq:
            groups.append(np.nonzero(np.all(vel == u, axis=1) & moving)[0])
    order = np.concatenate([static_idx] + groups) if groups else static_idx

    g = {k: np.ascontiguousarray(scene[k][order]) for k in ("v0", "v1", "v2", "n0", "n1", "n2")}
    g["mat_id"] = np.ascontiguousarray(scene["material_id"][order]).astype(np.int64)
    
    #(Eleni)final frame: the patch number of every triangle in the same new order as the triangles
    if "patch_id" in scene:
        g["patch_id"]=scene["patch_id"][order]
        
    ns = static_idx.shape[0]

    # static BVH
    s = _build(g["v0"][:ns], g["v1"][:ns], g["v2"][:ns], accel)

    # moving BVHs, concatenated, with offsets (triangle and node rows are local per group)
    tri_off = [0]
    node_off = [0]
    order_off = [0]
    mvel = []
    parts = [[] for _ in range(7)]
    a = ns
    for grp in groups:
        b = a + grp.shape[0]
        bvh = _build(g["v0"][a:b], g["v1"][a:b], g["v2"][a:b], accel)
        for k in range(7):
            parts[k].append(bvh[k])
        tri_off.append(tri_off[-1] + grp.shape[0])
        node_off.append(node_off[-1] + bvh[0].shape[0])
        order_off.append(order_off[-1] + bvh[6].shape[0])
        mvel.append(vel[grp[0]])
        a = b
    if groups:
        m = tuple(np.concatenate(p) for p in parts)
    else:
        m = _empty_bvh()

    g.update(dict(
        ns=ns, accel=ACCEL[accel],
        s_nmin=s[0], s_nmax=s[1], s_left=s[2], s_right=s[3], s_start=s[4], s_count=s[5], s_order=s[6],
        m_nmin=m[0], m_nmax=m[1], m_left=m[2], m_right=m[3], m_start=m[4], m_count=m[5], m_order=m[6],
        m_vel=np.asarray(mvel, np.float64).reshape(-1, 3),
        tri_off=np.asarray(tri_off, np.int64), node_off=np.asarray(node_off, np.int64),
        order_off=np.asarray(order_off, np.int64),
    ))
    return g


# --------------------------------------------------------------------------------------
# Intersection with the whole scene (static + moving), at a given time
# --------------------------------------------------------------------------------------

@njit(cache=True)
def scene_nearest(o, d, tmax, time, V0, V1, V2, ns, accel,
                  s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                  m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                  m_vel, tri_off, node_off, order_off):
    """Nearest hit (t, triangle, u, v) over all triangles; triangle -1 = no hit."""
    best_t = tmax
    best_tri = -1
    bu = 0.0
    bv = 0.0
    if ns > 0:
        if accel == 0:
            t, tri, u, v = brute_force_nearest_hit(o, d, V0[:ns], V1[:ns], V2[:ns], 0.0, best_t)
        else:
            t, tri, u, v = bvh_nearest_hit(o, d, V0[:ns], V1[:ns], V2[:ns], 0.0, best_t,
                                           s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order)
        if tri >= 0:
            best_t, best_tri, bu, bv = t, tri, u, v
    for g in range(m_vel.shape[0]):
        a = ns + tri_off[g]
        b = ns + tri_off[g + 1]
        om = o - m_vel[g] * time                      # move the ray, not the triangles
        if accel == 0:
            t, tri, u, v = brute_force_nearest_hit(om, d, V0[a:b], V1[a:b], V2[a:b], 0.0, best_t)
        else:
            na, nb = node_off[g], node_off[g + 1]
            oa, ob = order_off[g], order_off[g + 1]
            t, tri, u, v = bvh_nearest_hit(om, d, V0[a:b], V1[a:b], V2[a:b], 0.0, best_t,
                                           m_nmin[na:nb], m_nmax[na:nb], m_left[na:nb], m_right[na:nb],
                                           m_start[na:nb], m_count[na:nb], m_order[oa:ob])
        if tri >= 0:
            best_t, best_tri, bu, bv = t, a + tri, u, v
    return best_t, best_tri, bu, bv


@njit(cache=True)
def scene_any(o, d, tmax, time, V0, V1, V2, ns, accel,
              s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
              m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
              m_vel, tri_off, node_off, order_off):
    """True if anything blocks the ray between 0 and tmax (shadow rays)."""
    if ns > 0:
        if accel == 0:
            if brute_force_any_hit(o, d, V0[:ns], V1[:ns], V2[:ns], 0.0, tmax):
                return True
        elif bvh_any_hit(o, d, V0[:ns], V1[:ns], V2[:ns], 0.0, tmax,
                         s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order):
            return True
    for g in range(m_vel.shape[0]):
        a = ns + tri_off[g]
        b = ns + tri_off[g + 1]
        om = o - m_vel[g] * time
        if accel == 0:
            if brute_force_any_hit(om, d, V0[a:b], V1[a:b], V2[a:b], 0.0, tmax):
                return True
        else:
            na, nb = node_off[g], node_off[g + 1]
            oa, ob = order_off[g], order_off[g + 1]
            if bvh_any_hit(om, d, V0[a:b], V1[a:b], V2[a:b], 0.0, tmax,
                           m_nmin[na:nb], m_nmax[na:nb], m_left[na:nb], m_right[na:nb],
                           m_start[na:nb], m_count[na:nb], m_order[oa:ob]):
                return True
    return False


# --------------------------------------------------------------------------------------
# Small vector helpers
# --------------------------------------------------------------------------------------

@njit(cache=True)
def _unit(v):
    return v / np.sqrt(dot3(v, v))


@njit(cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def _reflect(d, N):
    return d - 2.0 * dot3(d, N) * N


@njit(cache=True)
def glossy_direction(R, ng, gloss):
    """Random direction around the mirror direction R (Appendix C, glossy reflection).

    cos(alpha) = xi1^(1/(g+1)), turned by 2*pi*xi2 around R. If it points into the
    surface (behind ng), R is used instead.
    """
    cos_a = np.random.random() ** (1.0 / (gloss + 1.0))
    sin_a = np.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    phi = 2.0 * np.pi * np.random.random()
    if abs(R[0]) < 0.9:
        a = np.array([1.0, 0.0, 0.0])
    else:
        a = np.array([0.0, 1.0, 0.0])
    u = _unit(_cross(a, R))
    v = _cross(R, u)
    dirn = sin_a * np.cos(phi) * u + sin_a * np.sin(phi) * v + cos_a * R
    if dot3(dirn, ng) <= 0.0:
        return R
    return dirn


# --------------------------------------------------------------------------------------
# Direct light
# --------------------------------------------------------------------------------------

@njit(cache=True)
def direct_light_with_soft_shadows(P, N, E, kd, ks, m, lights, n_samples, jitter, time,
                                   V0, V1, V2, ns, accel,
                                   s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                                   m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                                   m_vel, tri_off, node_off, order_off):
    """Light reaching P directly from every light, with shadow rays.

    Point, directional and spot lights: one shadow ray each.
    Area lights: n_samples x n_samples points on the rectangle (cell centres, or random
    points in the cells with jitter), each tested with its own shadow ray; this gives
    soft shadows. With n_samples = 1 and no jitter it is Whitted's point light at the
    centre of the panel.
    """
    c = np.zeros(3)
    Ps = P + EPS * N                                  # shadow rays start at P + 1e-4 N
    for k in range(lights.shape[0]):
        I = lights[k, L.INTENSITY:L.INTENSITY + 3]
        if int(lights[k, L.TYPE]) == L.AREA:
            for a in range(n_samples):
                for b in range(n_samples):
                    y = area_sample_point(lights, k, a, b, n_samples, jitter)
                    contrib = area_sample_contribution(lights, k, P, N, E, kd, ks, m, y, n_samples)
                    if contrib[0] == 0.0 and contrib[1] == 0.0 and contrib[2] == 0.0:
                        continue                      # facing away: no shadow ray needed
                    dv = y - Ps
                    dist = np.sqrt(dot3(dv, dv))
                    w = dv / dist
                    # stop just short of the panel, so the panel's own quad does not block it
                    if not scene_any(Ps, w, dist - EPS, time, V0, V1, V2, ns, accel,
                                     s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                                     m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                                     m_vel, tri_off, node_off, order_off):
                        c += contrib
        else:
            l, r, f = light_direction(lights, k, P)
            if f <= 0.0 or dot3(N, l) <= 0.0:
                continue
            if not scene_any(Ps, l, r, time, V0, V1, V2, ns, accel,
                             s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                             m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                             m_vel, tri_off, node_off, order_off):
                c += f * I * blinn_phong(kd, ks, m, N, E, l, True)
    return c


# --------------------------------------------------------------------------------------
# The ray tree of one camera ray, as a loop over a stack
# --------------------------------------------------------------------------------------

@njit(cache=True)
def trace(o0, d0, time, max_depth, min_weight, background, Ia,
          use_ambient, glossy, light_n, light_jitter,
          mats, lights, N0, N1, N2, mat_id,
          V0, V1, V2, ns, accel,
          s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
          m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
          m_vel, tri_off, node_off, order_off):
    """Colour of one camera ray, following reflected and refracted rays."""
    st_o = np.empty((STACK_SIZE, 3))
    st_d = np.empty((STACK_SIZE, 3))
    st_w = np.empty(STACK_SIZE)
    st_depth = np.empty(STACK_SIZE, np.int64)
    st_o[0] = o0
    st_d[0] = d0
    st_w[0] = 1.0
    st_depth[0] = 0
    top = 1
    colour = np.zeros(3)

    while top > 0:
        top -= 1
        o = st_o[top].copy()
        d = st_d[top].copy()
        w = st_w[top]
        depth = st_depth[top]

        t, tri, u, v = scene_nearest(o, d, np.inf, time, V0, V1, V2, ns, accel,
                                     s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                                     m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                                     m_vel, tri_off, node_off, order_off)
        if tri < 0:
            colour += w * background
            continue

        P = o + t * d
        # face normal and interpolated normal; a moving triangle keeps its normals
        ng = _unit(_cross(V1[tri] - V0[tri], V2[tri] - V0[tri]))
        N = _unit((1.0 - u - v) * N0[tri] + u * N1[tri] + v * N2[tri])
        E = -d
        front = dot3(ng, E) > 0.0
        if not front:                    # flip both, tested with the face normal
            ng = -ng
            N = -N

        mi = mat_id[tri]
        kd = material_kd(mats, mi, P)
        ks = mats[mi, Mt.KS:Mt.KS + 3]
        m = mats[mi, Mt.M]

        local = np.zeros(3)
        if use_ambient:
            local += kd * Ia
        if front:
            local += mats[mi, Mt.EMISSION:Mt.EMISSION + 3]
        local += direct_light_with_soft_shadows(
            P, N, E, kd, ks, m, lights, light_n, light_jitter, time,
            V0, V1, V2, ns, accel,
            s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
            m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
            m_vel, tri_off, node_off, order_off)
        colour += w * local

        if depth >= max_depth:
            continue
        kr = mats[mi, Mt.KR]
        kt = mats[mi, Mt.KT]

        if kr > 0.0 and w * kr >= min_weight and top < STACK_SIZE:
            R = _reflect(d, N)
            gloss = mats[mi, Mt.GLOSS]
            if glossy and gloss > 0.0:
                R = glossy_direction(R, ng, gloss)
            st_o[top] = P + EPS * ng                    # outside
            st_d[top] = R
            st_w[top] = w * kr
            st_depth[top] = depth + 1
            top += 1

        if kt > 0.0 and w * kt >= min_weight and top < STACK_SIZE:
            ior = mats[mi, Mt.IOR]
            eta = 1.0 / ior if front else ior           # entering or leaving the glass
            cos_i = -dot3(d, N)
            k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
            if k < 0.0:                                 # total internal reflection
                st_o[top] = P + EPS * ng
                st_d[top] = _reflect(d, N)
            else:
                T = eta * d + (eta * cos_i - np.sqrt(k)) * N
                st_o[top] = P - EPS * ng                # inside
                st_d[top] = _unit(T)
            st_w[top] = w * kt
            st_depth[top] = depth + 1
            top += 1

    return colour


# --------------------------------------------------------------------------------------
# The whole image
# --------------------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def render_kernel(W, H, cam, spp, jitter, use_ambient, glossy, use_lens, use_motion,
                  light_n, light_jitter, seed, max_depth, min_weight, background, Ia,
                  mats, lights, N0, N1, N2, mat_id,
                  V0, V1, V2, ns, accel,
                  s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                  m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                  m_vel, tri_off, node_off, order_off):
    img = np.zeros((H, W, 3))
    inv = 1.0 / (spp * spp)
    for j in prange(H):
        np.random.seed(seed + j)                        # same image every run (Appendix E)
        for i in range(W):
            acc = np.zeros(3)
            for a in range(spp):
                for b in range(spp):
                    x, y = C.sample_position(i, j, a, b, spp, jitter)
                    o, d = C.generate_pixel_ray(cam, x, y, W, H)
                    if use_lens and cam[C.APERTURE] > 0.0:
                        o, d = C.depth_of_field_ray(cam, d, np.random.random(), np.random.random())
                    time = cam[C.T0]
                    if use_motion and cam[C.T1] > cam[C.T0]:
                        time = C.ray_time(cam, np.random.random())
                    acc += trace(o, d, time, max_depth, min_weight, background, Ia,
                                 use_ambient, glossy, light_n, light_jitter,
                                 mats, lights, N0, N1, N2, mat_id,
                                 V0, V1, V2, ns, accel,
                                 s_nmin, s_nmax, s_left, s_right, s_start, s_count, s_order,
                                 m_nmin, m_nmax, m_left, m_right, m_start, m_count, m_order,
                                 m_vel, tri_off, node_off, order_off)
            img[j, i] = acc * inv
    return img


def render(scene, g, mode="whitted", spp=1, jitter=False, light_samples=1,
           max_depth=None, seed=0):
    """Render a loaded scene. Returns a float image (H, W, 3) of linear colours.

    scene: dict from loadScene(); g: dict from prepare_scene().
    mode "whitted": ambient on, area lights sampled once at their centre, mirrors only,
    pinhole camera, no motion. mode "distributed": everything on.
    """
    distributed = mode == "distributed"
    if not distributed:
        light_samples, light_jitter = 1, False
    else:
        light_jitter = jitter
    md = scene["max_depth"] if max_depth is None else int(max_depth)
    return render_kernel(
        int(scene["width"]), int(scene["height"]), scene["camera"],
        int(spp), bool(jitter), not distributed, distributed, distributed, distributed,
        int(light_samples), bool(light_jitter), int(seed), md, float(scene["min_weight"]),
        np.asarray(scene["background"], np.float64), np.asarray(scene["ambient"], np.float64),
        scene["materials"], scene["lights"], g["n0"], g["n1"], g["n2"], g["mat_id"],
        g["v0"], g["v1"], g["v2"], g["ns"], g["accel"],
        g["s_nmin"], g["s_nmax"], g["s_left"], g["s_right"], g["s_start"], g["s_count"], g["s_order"],
        g["m_nmin"], g["m_nmax"], g["m_left"], g["m_right"], g["m_start"], g["m_count"], g["m_order"],
        g["m_vel"], g["tri_off"], g["node_off"], g["order_off"])
