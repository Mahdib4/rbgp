"""AustriaCircuit (Spielberg) trackside geometry:

  - Continuous Austria_Asphalt (ROAD_COLS=4) with positive banking in T1, T3, T4, T6, T7, T9, T10
  - 38 mm beveled Austrian Red-White-Red Austria_Kerb on all 10 corners with smooth end tapers
  - Signature Spielberg Yellow Anti-Cut Deterrent Sausage Kerbs (Austria_SausageKerb) behind key exits (T1, T6, T9, T10)
  - Flush dark tarmac Austria_RunOff + Austrian Red-White-Red Austria_RunOffStripe chevrons on corner runoffs,
    and vibrant Styrian Alpine Austria_Grass verges along straights & inside corners
  - Pale crushed Alpine limestone gravel beds (Austria_Gravel) outside T1, T3, T4, T6, T7, T9
  - Triple-beam silver Austria_Armco + concrete plinths, beveled Austria_ConcreteBarrier in pit/T1/T10,
    Tecpro/tyre walls, cranked catchfences, upright single-sided Austria_Banner + steel back
  - Start/Finish checkered strip, Finish Timing Line, 20 starting grid boxes, 3 DRS lines & braking skids
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import austria_pit as pit  # noqa: E402
from austria_track import FENCE_TOP, KERB_W, STEP, gauss_circ  # noqa: E402
from monaco_mesh_oct10 import box, grid_surface, ribbon  # noqa: E402

ROAD_COLS = 4
BANNER_ROWS = 8
BANNER_LEN = 6.0
WALL_H = 1.0
WALL_T = 0.52
BANNER_CLEAR = 9.0
POLE_BEHIND_LINE = 6.0
GRID_HALF = 2.3


def banner_mask(track):
    k = np.abs(gauss_circ(track.kappa, 3.0)) > 1.0 / 48.0
    near = gauss_circ(k.astype(float), BANNER_CLEAR / STEP) > 1e-3
    return ~near


def surface_normals(track, idx):
    g = (np.roll(track.y, -1) - np.roll(track.y, 1))[idx] / (2 * STEP)
    f = track.fwd[idx]
    l = track.left[idx]
    b = track.bank[idx]
    sb = np.sin(b)
    cb = np.cos(b)
    n = np.stack([
        -g * f[:, 0] + sb * l[:, 0],
        cb,
        -g * f[:, 1] + sb * l[:, 1],
    ], -1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def linear_runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def ribbon_vertical(bucket, material, base, height, normal, u, v_bottom, v_top):
    base = np.asarray(base, float)
    top = base + [0, height, 0]
    n = len(base)
    for a in range(0, n - 1, 120):
        b = min(n, a + 121)
        k = b - a
        pos = np.concatenate([base[a:b], top[a:b]])
        nrm = np.concatenate([np.broadcast_to(normal, base.shape)[a:b]] * 2)
        uv = np.concatenate([np.stack([u[a:b], np.full(k, v_bottom)], -1),
                             np.stack([u[a:b], np.full(k, v_top)], -1)])
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def ribbon_planar(bucket, material, A, B, N, tile, chunk=120):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    n = len(A)
    Nn = np.broadcast_to(np.asarray(N, float), A.shape) if np.asarray(N).shape[0] != n else np.asarray(N, float)
    for a in range(0, n - 1, chunk):
        b = min(n, a + chunk + 1)
        k = b - a
        pos = np.concatenate([A[a:b], B[a:b]])
        nrm = np.concatenate([Nn[a:b], Nn[a:b]])
        uv = np.stack([pos[:, 0] / tile, pos[:, 2] / tile], -1)
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def _add_grid_and_skids(track, bucket):
    """Paint 20 F1 Starting Grid slots, 3 official DRS activation lines, and braking rubber skids."""
    n = track.n
    start = (track.length2d - POLE_BEHIND_LINE) % track.length2d
    for slot in range(20):
        s_pos = (start - slot * 8.0) % track.length2d
        i = int(round(s_pos)) % n
        f = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        l = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        r = -l
        lat_side = -GRID_HALF if (slot % 2 == 0) else GRID_HALF
        c = np.array([track.xz[i, 0] + l[0] * lat_side, track.y[i] + 0.009, track.xz[i, 1] + l[2] * lat_side])
        p_rl = c - f * 2.1 - r * 1.15
        p_rr = c - f * 2.1 + r * 1.15
        p_fr = c + f * 2.1 + r * 1.15
        p_fl = c + f * 2.1 - r * 1.15
        u0, u1 = (0.5, 1.0) if slot == 0 else (0.0, 0.5)
        bucket.add('Austria_PropGridMarks', [p_rl, p_rr, p_fr, p_fl], [[0, 1, 0]] * 4,
                   [(u0, 0.5), (u0, 0.0), (u1, 0.0), (u1, 0.5)], [(0, 1, 2), (0, 2, 3)])

    # 3 Official Red Bull Ring DRS Activation Lines (Main Straight, T1->T3 Climb, T3->T4 Straight)
    for s_drs in (80, 680, 1520):
        i = s_drs % n
        f = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        l = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        hw = track.width[i] * 0.5 - 0.35
        c = np.array([track.xz[i, 0], track.y[i] + 0.008, track.xz[i, 1]])
        corners = [c - l * hw - f * 0.22, c + l * hw - f * 0.22, c + l * hw + f * 0.22, c - l * hw + f * 0.22]
        bucket.add('Austria_PropGridMarks', corners, [[0, 1, 0]] * 4,
                   [(0.5, 1.0), (1.0, 1.0), (1.0, 0.5), (0.5, 0.5)], [(0, 1, 2), (0, 2, 3)])

    # Braking rubber skids into T1, T3 Remus, T4 Schlossgold, T6 Rauch, T9 Rindt
    for s_apex, entry_side in [(345, +1.0), (1285, +1.0), (2105, +1.0), (2635, -1.0), (3680, +1.0)]:
        pts_a, pts_b = [], []
        for ds in range(-70, -10, 4):
            i = (s_apex + ds) % n
            lat_c = entry_side * (track.width[i] * 0.24)
            r = -track.left[i]
            y_s = track.y[i] - lat_c * math.sin(track.bank[i]) + 0.007
            cx, cz = track.xz[i, 0] + track.left[i, 0] * lat_c, track.xz[i, 1] + track.left[i, 1] * lat_c
            pts_a.append([cx - r[0] * 1.45, y_s, cz - r[1] * 1.45])
            pts_b.append([cx + r[0] * 1.45, y_s, cz + r[1] * 1.45])
        A = np.asarray(pts_a, float)
        B = np.asarray(pts_b, float)
        k = len(A)
        u_arr = np.linspace(0.0, 0.5, k)
        pos = np.concatenate([A, B])
        nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0]), pos.shape)
        uv = np.concatenate([np.stack([u_arr, np.full(k, 1.0)], -1), np.stack([u_arr, np.full(k, 0.5)], -1)])
        idx_s = np.arange(k - 1)
        idx = np.concatenate([np.stack([idx_s, idx_s + 1, k + idx_s], -1), np.stack([idx_s + 1, k + idx_s + 1, k + idx_s], -1)])
        bucket.add('Austria_PropGridMarks', pos, nrm, uv, idx)


def build(track, bucket, dem, city=None, boxes=None):
    stats = {}
    n = track.n
    kerb_flags = (track.kerb_left.astype(float), track.kerb_right.astype(float), track.bridge.astype(float))
    rows_k = track.adaptive(np.arange(n + 1), extra=kerb_flags)
    rows = rows_k % n
    v_road = rows_k * STEP / 8.0
    N = surface_normals(track, rows)

    # --- 1. Main Racing Asphalt ---
    lat_f = np.linspace(0.5, -0.5, ROAD_COLS)
    pts = np.zeros((len(rows), ROAD_COLS, 3))
    for j, f in enumerate(lat_f):
        L = track.width[rows] * f
        pts[:, j, 0] = track.xz[rows, 0] + track.left[rows, 0] * L
        pts[:, j, 2] = track.xz[rows, 1] + track.left[rows, 1] * L
        pts[:, j, 1] = track.y[rows] - L * np.sin(track.bank[rows])
    grid_surface(bucket, 'Austria_Asphalt', pts, np.repeat(N[:, None, :], ROAD_COLS, 1),
                 np.linspace(0, 1, ROAD_COLS), v_road, chunk=120)

    # --- 2. Austrian Red-White-Red Kerbs (38 mm beveled + smooth end tapers) ---
    _dl = np.roll(track.left, -1, 0) - np.roll(track.left, 1, 0)
    _k_mesh = -np.sum(_dl * track.fwd, axis=1) / (2.0 * STEP)
    _k_in = {s: maximum_filter1d(np.maximum(np.maximum(s * _k_mesh, s * track.kappa), 0.0), size=5, mode='wrap')
             for s in (+1, -1)}
    kw = {+1: KERB_W * np.clip(gauss_circ(track.kerb_left.astype(float), 1.2) * 1.6 - 0.3, 0, 1),
          -1: KERB_W * np.clip(gauss_circ(track.kerb_right.astype(float), 1.2) * 1.6 - 0.3, 0, 1)}
    k_inner, k_outer = {}, {}
    for side in (+1, -1):
        hw = track.width / 2.0
        safe_off = np.where(_k_in[side] > 1e-4, 0.72 / np.maximum(_k_in[side], 1e-4), 1e9)
        k_outer[side] = np.minimum(hw + kw[side], safe_off)
        k_w_eff = np.minimum(kw[side], np.maximum(0.45, k_outer[side] - np.maximum(3.6, hw - 0.85)))
        k_inner[side] = np.minimum(hw, k_outer[side] - k_w_eff)
        kw[side] = np.where(kw[side] > 0.01, k_outer[side] - k_inner[side], 0.0)
    track.kerb_width = kw
    for side in (+1, -1):
        for a, b in track.runs(kw[side] > 0.01):
            kk = track.adaptive(np.arange(a, b + 2), max_step=2.0, ang=2.0, extra=(kw[side],), dwidth=0.1)
            idx = kk % n
            prof = [(0.0, 0.0), (0.14, 0.036), (0.68, 0.038), (0.86, 0.018), (1.0, 0.0)]
            rws = np.zeros((len(idx), len(prof), 3))
            base_dy = np.where(k_inner[side][idx] < track.width[idx] / 2.0 - 0.01, 0.002, 0.0)
            k_pos = np.arange(len(idx), dtype=float)
            end_taper = np.minimum(1.0, np.minimum(k_pos + 0.5, (len(idx) - 0.5) - k_pos) / 6.0)
            height_scale = np.clip(kw[side][idx] / KERB_W, 0, 1) * end_taper
            for j, (fr, dy) in enumerate(prof):
                off = side * (k_inner[side][idx] + kw[side][idx] * fr)
                rws[:, j, 0] = track.xz[idx, 0] + track.left[idx, 0] * off
                rws[:, j, 2] = track.xz[idx, 1] + track.left[idx, 1] * off
                rws[:, j, 1] = track.y[idx] - off * np.sin(track.bank[idx]) + base_dy + dy * height_scale
            nn = surface_normals(track, idx)
            grid_surface(bucket, 'Austria_Kerb', rws, np.repeat(nn[:, None, :], len(prof), 1),
                         np.array([0.0, 0.16, 0.66, 0.86, 1.0]), kk * STEP / 2.0, chunk=80)
    stats['kerb_m'] = float((kw[1] > 0.01).sum() + (kw[-1] > 0.01).sum()) * STEP

    # --- 3. Partitioned Runoff Aprons (Austria_RunOff) vs Styrian Emerald Grass Verges (Austria_Grass) ---
    s_arr = track.s
    paved_both = (
        (s_arr <= 420.0) | (s_arr >= 3900.0) |           # Pit Straight, T1 Niki Lauda, T10 Final
        ((s_arr >= 1200.0) & (s_arr <= 1390.0)) |        # T3 Remus crest
        ((s_arr >= 2000.0) & (s_arr <= 2230.0)) |        # T4 Schlossgold
        ((s_arr >= 3570.0) & (s_arr <= 3790.0))          # T9 Rindt
    )
    paved_L = paved_both | (maximum_filter1d(track.gravel_left.astype(float), size=17, mode='wrap') > 0.5)
    paved_R = (
        paved_both
        | ((s_arr >= 2500.0) & (s_arr <= 2760.0))        # T5-T6 Rauch outside
        | ((s_arr >= 2820.0) & (s_arr <= 3020.0))        # T7-T8 Wurth outside
        | (maximum_filter1d(track.gravel_right.astype(float), size=17, mode='wrap') > 0.5)
    )
    paved_masks = {+1: paved_L, -1: paved_R}

    for side in (+1, -1):
        inner_off = side * (k_inner[side][rows] + kw[side][rows])
        bar_off = (track.barrier_left if side > 0 else track.barrier_right)[rows]
        outer_off = side * (bar_off + 0.85)
        tight = _k_in[side][rows] * (bar_off + 0.85) > 0.88
        outer_off = np.where(tight, side * (bar_off + 0.42), outer_off)
        if side == -1:
            pit_open = ((rows >= 222) & (rows <= 263)) | ((rows >= 360) & (rows <= 525)) | ((rows >= 3705) & (rows <= 3785))
            pit_div = (rows >= 264) & (rows <= 359)
            outer_off = np.where(pit_open, -(k_inner[side][rows] + kw[side][rows] + 0.45), outer_off)
            outer_off = np.where(pit_div, -np.minimum(bar_off + 0.10, k_inner[side][rows] + kw[side][rows] + 0.65), outer_off)
        A = np.stack([
            track.xz[rows, 0] + track.left[rows, 0] * inner_off,
            track.y[rows] - inner_off * np.sin(track.bank[rows]),
            track.xz[rows, 1] + track.left[rows, 1] * inner_off,
        ], -1)
        B = np.stack([
            track.xz[rows, 0] + track.left[rows, 0] * outer_off,
            track.y[rows] - outer_off * np.sin(track.bank[rows]) - 0.004,
            track.xz[rows, 1] + track.left[rows, 1] * outer_off,
        ], -1)
        pm = paved_masks[side][rows[:-1]]
        for is_paved, mat_v in ((True, 'Austria_RunOff'), (False, 'Austria_Grass')):
            mask_r = pm if is_paved else ~pm
            for ra, rb in linear_runs(mask_r):
                rb_end = min(len(rows), rb + 2)
                if rb_end - ra < 2:
                    continue
                ribbon_planar(bucket, mat_v, A[ra:rb_end], B[ra:rb_end], N[ra:rb_end], 8.0, chunk=120)

    # Signature Spielberg Red-White-Red Flag Striped Runoff Bands (T1, T3, T4, T9, T10)
    for s0, s1, side in [
        (305, 415, +1), (1230, 1365, +1), (2045, 2195, +1), (3605, 3770, +1), (3905, 4035, +1),
    ]:
        idx = track.adaptive(np.arange(s0, s1 + 1), max_step=3.0) % n
        bar_s = (track.barrier_left if side > 0 else track.barrier_right)[idx]
        hw_s = k_inner[side][idx] + kw[side][idx]
        ok = (bar_s - hw_s) >= 3.2
        for a, b in linear_runs(ok):
            if b - a < 2:
                continue
            ii = idx[a:b + 1]
            lat_in = side * np.maximum(hw_s[a:b + 1] + 0.9, bar_s[a:b + 1] - 4.6)
            lat_out = side * (bar_s[a:b + 1] - 0.85)
            A_s = np.stack([track.xz[ii, 0] + track.left[ii, 0] * lat_in,
                            track.y[ii] - lat_in * np.sin(track.bank[ii]) + 0.006,
                            track.xz[ii, 1] + track.left[ii, 1] * lat_in], -1)
            B_s = np.stack([track.xz[ii, 0] + track.left[ii, 0] * lat_out,
                            track.y[ii] - lat_out * np.sin(track.bank[ii]) + 0.005,
                            track.xz[ii, 1] + track.left[ii, 1] * lat_out], -1)
            ribbon_planar(bucket, 'Austria_RunOffStripe', A_s, B_s, surface_normals(track, ii), 4.0, chunk=80)

    # Signature Spielberg Yellow Anti-Cut Tabletop/Deterrent Kerbs (T1, T6, T9, T10 exits)
    for s0, s1, side in [
        (355, 422, +1), (2660, 2742, -1), (3705, 3788, +1), (3945, 4040, +1),
    ]:
        idx = track.adaptive(np.arange(s0, s1 + 1), max_step=2.5) % n
        hw_s = k_inner[side][idx] + kw[side][idx]
        bar_s = (track.barrier_left if side > 0 else track.barrier_right)[idx]
        if np.any((bar_s - hw_s) < 2.2):
            continue
        prof_s = [(0.0, 0.0), (0.28, 0.070), (0.72, 0.070), (1.0, 0.0)]
        rws_s = np.zeros((len(idx), len(prof_s), 3))
        taper_s = np.minimum(1.0, np.minimum(np.arange(len(idx)) + 0.5, len(idx) - 0.5 - np.arange(len(idx))) / 4.0)
        for j, (fr, dy) in enumerate(prof_s):
            off = side * (hw_s + 0.85 + 0.65 * fr)
            rws_s[:, j, 0] = track.xz[idx, 0] + track.left[idx, 0] * off
            rws_s[:, j, 2] = track.xz[idx, 1] + track.left[idx, 1] * off
            rws_s[:, j, 1] = track.y[idx] - off * np.sin(track.bank[idx]) + 0.005 + dy * taper_s
        nn_s = surface_normals(track, idx)
        grid_surface(bucket, 'Austria_SausageKerb', rws_s, np.repeat(nn_s[:, None, :], len(prof_s), 1),
                     np.array([0.0, 0.30, 0.70, 1.0]), idx * STEP / 1.8, chunk=60)

    # Crushed Alpine Limestone Gravel Traps
    for side, g_mask in ((+1, track.gravel_left), (-1, track.gravel_right)):
        for a, b in track.runs(g_mask):
            idx = track.adaptive(np.arange(a, b + 2), max_step=3.0) % n
            bar_s = (track.barrier_left if side > 0 else track.barrier_right)[idx]
            hw_s = k_inner[side][idx] + kw[side][idx]
            room = bar_s - hw_s
            ok = room >= 4.2
            for ra, rb in linear_runs(ok):
                if rb - ra < 2:
                    continue
                ii = idx[ra:rb + 1]
                lat_in = side * np.maximum(hw_s[ra:rb + 1] + 2.8, bar_s[ra:rb + 1] - room[ra:rb + 1] * 0.60)
                lat_out = side * (bar_s[ra:rb + 1] - 0.55)
                Ag = np.stack([track.xz[ii, 0] + track.left[ii, 0] * lat_in,
                               track.y[ii] - lat_in * np.sin(track.bank[ii]) + 0.012,
                               track.xz[ii, 1] + track.left[ii, 1] * lat_in], -1)
                Bg = np.stack([track.xz[ii, 0] + track.left[ii, 0] * lat_out,
                               track.y[ii] - lat_out * np.sin(track.bank[ii]) + 0.010,
                               track.xz[ii, 1] + track.left[ii, 1] * lat_out], -1)
                ribbon_planar(bucket, 'Austria_Gravel', Ag, Bg, surface_normals(track, ii), 6.0, chunk=80)

    # --- 4. Armco Guardrails + Concrete Barriers + Catchfences + Banners + Tyre Walls ---
    banner_mask_ = banner_mask(track)
    tyre_masks = {+1: track.tyre_left, -1: track.tyre_right}
    stats['tyre_walls'] = len(track.runs(track.tyre_left)) + len(track.runs(track.tyre_right))
    banner_count = 0

    ex_r, bar_r = pit.right_barrier_spec(track)
    ex_l, bar_l = pit.left_barrier_spec(track)
    pit_w_m = pit.pit_wall_mask(track)

    for side in (+1, -1):
        specs = [(ex_r, bar_r), (pit_w_m, track.barrier_right)] if side == -1 else [(ex_l, bar_l)]

        for run_mask, bar in specs:
            for a, b in track.runs(run_mask):
                kk = track.adaptive(np.arange(a, b + 2), extra=(banner_mask_.astype(float), tyre_masks[side].astype(float), bar))
                idx = kk % n
                lat = side * bar[idx]
                P = np.stack([track.xz[idx, 0] + track.left[idx, 0] * lat,
                              track.y[idx] - lat * np.sin(track.bank[idx]),
                              track.xz[idx, 1] + track.left[idx, 1] * lat], -1)
                toward = np.stack([-track.left[idx, 0] * side, np.zeros(len(idx)), -track.left[idx, 1] * side], -1)
                seglen = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1))])
                u = seglen / 4.0

                is_main_pitwall = (side == -1) & np.all(pit_w_m[idx])
                use_concrete = is_main_pitwall or (int(idx[0]) <= 360) or (int(idx[-1]) >= 3900)
                if use_concrete:
                    toe = P + toward * 0.11
                    toe_top = P + [0, 0.24, 0]
                    top_f = P + [0, WALL_H, 0]
                    back_bot = P - toward * WALL_T + [0, -1.2, 0]
                    back_top = P - toward * WALL_T + [0, WALL_H, 0]
                    ribbon(bucket, 'Austria_ConcreteBarrier', toe, toe_top, toward, toward, 0.0, 0.28, u)
                    ribbon(bucket, 'Austria_ConcreteBarrier', toe_top, top_f, toward, toward, 0.28, 1.0, u)
                    ribbon_vertical(bucket, 'Austria_ConcreteBarrier', back_bot, WALL_H + 1.2, -toward, u, 1, 0)
                    ribbon(bucket, 'Austria_Concrete', top_f, back_top, [0, 1, 0], [0, 1, 0], 0, 0.08, u)
                else:
                    plinth_bot = P - toward * 0.35 + [0, -1.2, 0]
                    plinth_top = P + [0, 0.15, 0]
                    ribbon(bucket, 'Austria_Concrete', plinth_bot, plinth_top, toward, toward, 0.0, 1.0, u)
                    rail_bot = P + [0, 0.12, 0]
                    rail_top = P + [0, 0.92, 0]
                    ribbon_vertical(bucket, 'Austria_Armco', rail_bot, 0.80, toward, seglen / 2.2, 1, 0)
                    ribbon_vertical(bucket, 'Austria_Armco', P - toward * 0.12 + [0, -0.35, 0], 1.27, -toward, seglen / 2.2, 1, 0)
                    ribbon(bucket, 'Austria_Armco', rail_top, P - toward * 0.12 + [0, 0.92, 0], [0, 1, 0], [0, 1, 0], 0, 0.1, u)
                    for k_p in np.arange(0, seglen[-1], 4.0):
                        p_k = np.array([np.interp(k_p, seglen, P[:, dim]) for dim in range(3)])
                        t_k = np.array([np.interp(k_p, seglen, toward[:, dim]) for dim in range(3)])
                        t_k /= max(float(np.linalg.norm(t_k)), 1e-9)
                        box(bucket, 'Austria_BarrierPost', p_k - t_k * 0.16 + [0, -0.2, 0], (0.12, 1.15, 0.12),
                            yaw=math.atan2(t_k[0], t_k[2]), faces='sides')

                if not is_main_pitwall:
                    fence_base = P - toward * 0.25 + [0, WALL_H, 0]
                    ribbon_vertical(bucket, 'Austria_Fence', fence_base, FENCE_TOP - WALL_H, toward, seglen / 2.5, 1, 0)
                    last_post_k = -1e9
                    for k in np.arange(0, seglen[-1], 6.0):
                        if k - last_post_k < 4.0:
                            continue
                        last_post_k = k
                        p_k = np.array([np.interp(k, seglen, P[:, dim]) for dim in range(3)])
                        t_k = np.array([np.interp(k, seglen, toward[:, dim]) for dim in range(3)])
                        t_k /= max(float(np.linalg.norm(t_k)), 1e-9)
                        yaw = math.atan2(t_k[0], t_k[2])
                        post_p = p_k - t_k * 0.28 + [0, WALL_H, 0]
                        box(bucket, 'Austria_FencePost', post_p, (0.09, FENCE_TOP - WALL_H, 0.09), yaw=yaw, faces='sides')
                        box(bucket, 'Austria_FencePost', post_p + t_k * 0.28 + [0, FENCE_TOP - WALL_H - 0.1, 0],
                            (0.08, 0.12, 0.62), yaw=yaw, faces='all')

                k = 0.0
                row = (0 if side > 0 else 4)
                while k + BANNER_LEN <= seglen[-1]:
                    ia = min(int(np.searchsorted(seglen, k)), len(idx) - 1)
                    ib = min(int(np.searchsorted(seglen, k + BANNER_LEN)), len(idx) - 1)
                    has_tyre = bool(tyre_masks[side][idx[ia]] or tyre_masks[side][idx[ib]])
                    if banner_mask_[idx[ia]] and banner_mask_[idx[ib]]:
                        d = np.concatenate([[k], seglen[(seglen > k) & (seglen < k + BANNER_LEN)], [k + BANNER_LEN]])
                        bp = np.stack([np.interp(d, seglen, P[:, c]) for c in range(3)], -1)
                        bt = np.stack([np.interp(d, seglen, toward[:, c]) for c in range(3)], -1)
                        bt /= np.maximum(np.linalg.norm(bt, axis=1, keepdims=True), 1e-9)
                        r = (row + banner_count) % BANNER_ROWS
                        uu = (d - k) / BANNER_LEN if side > 0 else 1.0 - (d - k) / BANNER_LEN
                        if has_tyre:
                            base_b = bp + bt * 0.02 + [0, 1.06, 0]
                            ribbon_vertical(bucket, 'Austria_Banner', base_b, 0.70, bt, uu,
                                            (r + 1) / BANNER_ROWS, r / BANNER_ROWS)
                            ribbon_vertical(bucket, 'Austria_BannerBack', base_b - bt * 0.03, 0.70, -bt, uu, 1, 0)
                        else:
                            base_b = bp + bt * 0.06 + [0, 0.22, 0]
                            ribbon_vertical(bucket, 'Austria_Banner', base_b, 0.72, bt, uu,
                                            (r + 1) / BANNER_ROWS, r / BANNER_ROWS)
                        banner_count += 1
                    k += BANNER_LEN + (0.0 if banner_count % 4 else 1.5)

                is_drs_zone = is_main_pitwall or (500 <= int(idx[0]) <= 1220) or (1380 <= int(idx[0]) <= 2000)
                if is_drs_zone:
                    k_u = 12.0
                    while k_u + BANNER_LEN <= seglen[-1] - 12.0:
                        d = np.concatenate([[k_u], seglen[(seglen > k_u) & (seglen < k_u + BANNER_LEN)], [k_u + BANNER_LEN]])
                        bp = np.stack([np.interp(d, seglen, P[:, c]) for c in range(3)], -1)
                        bt = np.stack([np.interp(d, seglen, toward[:, c]) for c in range(3)], -1)
                        bt /= np.maximum(np.linalg.norm(bt, axis=1, keepdims=True), 1e-9)
                        r = (2 + banner_count) % BANNER_ROWS
                        uu = (d - k_u) / BANNER_LEN if side > 0 else 1.0 - (d - k_u) / BANNER_LEN
                        y_up = 1.15 if is_main_pitwall else 2.15
                        base_up = bp - bt * 0.18 + [0, y_up, 0]
                        ribbon_vertical(bucket, 'Austria_Banner', base_up, 0.75, bt, uu,
                                        (r + 1) / BANNER_ROWS, r / BANNER_ROWS)
                        ribbon_vertical(bucket, 'Austria_BannerBack', base_up - bt * 0.03, 0.75, -bt, uu, 1, 0)
                        banner_count += 1
                        k_u += BANNER_LEN * 3.0

                tm = tyre_masks[side][idx]
                for ta, tb in linear_runs(tm):
                    ti = np.arange(ta, min(tb + 2, len(idx)))
                    if len(ti) < 3:
                        continue
                    F = P[ti] + toward[ti] * 0.75
                    tl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(F[:, [0, 2]], axis=0), axis=1))])
                    ribbon_vertical(bucket, 'Austria_Tyres', F, 1.0, toward[ti], tl / 2.4, 1, 0)
                    ribbon(bucket, 'Austria_Tyres', F + [0, 1.0, 0], P[ti] + [0, 1.0, 0],
                           [0, 1, 0], [0, 1, 0], 0, 0.1, tl / 2.4)

    stats['banners'] = banner_count

    # --- 5. Start/Finish Strip, 20 Grid Boxes, 3 DRS Lines & Braking Skids ---
    i0 = 0
    f = np.array([track.fwd[i0, 0], 0, track.fwd[i0, 1]])
    l = np.array([track.left[i0, 0], 0, track.left[i0, 1]])
    c = np.array([track.xz[i0, 0], track.y[i0] + 0.008, track.xz[i0, 1]])
    hw = track.width[i0] / 2.0 - 0.18
    corners = [c + l * hw - f * 0.5, c - l * hw - f * 0.5, c - l * hw + f * 0.5, c + l * hw + f * 0.5]
    bucket.add('Austria_StartLine', corners, [[0, 1, 0]] * 4, [(0, 1), (1, 1), (1, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)])
    _add_grid_and_skids(track, bucket)

    # --- 6. F1 Wing Pit Complex Roads, Portals & Strategy Stands ---
    stats['pit'] = pit.build_pit_geometry(track, bucket, city=city, boxes=boxes)
    return stats
