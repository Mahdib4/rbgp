"""AustriaCircuit (Spielberg) open-air F1 Pit Complex inside T10/Main/T1.

F1 Pit Lane runs along the NORTH/INSIDE (PIT_SIDE = -1) of the Start/Finish Straight:
  - Diverges cleanly right after T9 (ENTRY_START = 3716), sweeps inside T10 (lat ~ -33 m),
    joins straight main apron (PIT_FROM = 4035 -> PIT_TO = 225, 0.0% cross slope, 12 boxes @ 20 m pitch),
    then curves inside T1 Niki Lauda and merges uphill at s = 477 (MERGE_OPEN_A=415 .. MERGE_OPEN_B=490).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from austria_geo import BUILD  # noqa: E402
from monaco_mesh_oct10 import box, grid_surface, ribbon  # noqa: E402

DESIGN_JSON = BUILD / 'pit_design.json'

PIT_SIDE = -1
ENTRY_START = 3716
WALL_DEPART_A = 3710
WALL_DEPART_B = 3782
PIT_FROM = 4035
PIT_TO = 225
WALL_RETURN = 264
MERGE_OPEN_A = 360
MERGE_OPEN_B = 520

LI_OFFSET = 9.0
FAST_W = 3.5
LANE_W = 11.2
APRON_W = 13.6
GARAGE_D = 26.0
DEFAULT_PITCH = 20.0


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _polyline_resample(pts, step=1.0):
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-4])
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    n = max(2, int(round(L / step)) + 1)
    ss = np.linspace(0.0, L, n)
    out = np.stack([np.interp(ss, s, pts[:, j]) for j in range(pts.shape[1])], -1)
    return out, ss


def _catmull_rom(ctrl, samples_per_seg=18):
    P = np.asarray(ctrl, float)
    P_ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P_ext) - 2):
        p0, p1, p2, p3 = P_ext[i - 1], P_ext[i], P_ext[i + 1], P_ext[i + 2]
        for t in np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(P_ext) - 3)):
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t +
                       (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                       (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append(q)
    return np.array(out)


class PitLayout:
    pass


def build_layout(track):
    cached = getattr(track, '_austria_pit_layout', None)
    if cached is not None:
        return cached

    n = track.n
    fast_lat = -(LI_OFFSET + FAST_W * 0.5)  # -10.75 m

    # 1. Pit Entry sweeping smoothly inside T10 (matching OSM way 289111668)
    ent_ctrl = [
        track.xz[ENTRY_START % n] + track.left[ENTRY_START % n] * (-3.8),
        track.xz[3748 % n] + track.left[3748 % n] * (-9.5),
        track.xz[3785 % n] + track.left[3785 % n] * (-20.0),
        track.xz[3831 % n] + track.left[3831 % n] * (-34.0),
        track.xz[3911 % n] + track.left[3911 % n] * (-32.6),
        track.xz[3943 % n] + track.left[3943 % n] * (-23.5),
        track.xz[4009 % n] + track.left[4009 % n] * (-14.4),
        track.xz[PIT_FROM % n] + track.left[PIT_FROM % n] * fast_lat,
    ]
    ent_xz, s_ent = _polyline_resample(_catmull_rom(ent_ctrl, samples_per_seg=18), step=1.0)
    L_ent = float(s_ent[-1])
    pre_idx = np.arange(3705, 3810) % n
    _, pei = cKDTree(track.xz[pre_idx]).query(ent_xz)
    tpe = pre_idx[pei]
    dpe = ent_xz - track.xz[tpe]
    lat_e = dpe[:, 0] * track.left[tpe, 0] + dpe[:, 1] * track.left[tpe, 1]
    y_pre = track.y[tpe] - np.clip(lat_e, -8.5, 8.5) * np.sin(track.bank[tpe])
    k_dep = int(np.argmin(np.abs(s_ent - 45.0)))
    y_dep = float(y_pre[k_dep])
    y_en1 = float(track.y[PIT_FROM % n])
    u_rem = np.clip((s_ent - s_ent[k_dep]) / max(L_ent - s_ent[k_dep], 1e-6), 0.0, 1.0)
    y_ramp_e = y_dep + (y_en1 - y_dep) * (0.65 * u_rem + 0.35 * smoothstep(u_rem))
    w_e = smoothstep((s_ent - 28.0) / 30.0)
    ent_y = y_pre * (1.0 - w_e) + y_ramp_e * w_e
    ent_y = gaussian_filter1d(ent_y, sigma=4.0, mode='nearest')
    w_e0 = 1.0 - smoothstep((s_ent - 15.0) / 22.0)
    ent_y = ent_y * (1.0 - w_e0) + y_pre * w_e0
    ent_y += (y_en1 - ent_y[-1]) * smoothstep((s_ent / max(L_ent, 1e-6) - 0.85) / 0.15)
    ent_y[-1] = y_en1

    # 2. Main Straight Pit Lane (u = PIT_FROM..n+PIT_TO at 0.0% cross-slope matching track.y[i])
    u_main = np.arange(PIT_FROM - n, PIT_TO + 1)
    i_main = u_main % n
    main_xz = track.xz[i_main] + track.left[i_main] * fast_lat
    main_y = track.y[i_main].copy()

    # 3. Pit Exit curving inside T1 Niki Lauda and merging uphill at s=515
    ext_ctrl = [
        main_xz[-1],
        main_xz[-1] + track.fwd[PIT_TO] * 14.0,
        track.xz[262 % n] + track.left[262 % n] * (-15.2),
        track.xz[300 % n] + track.left[300 % n] * (-17.8),
        track.xz[342 % n] + track.left[342 % n] * (-17.2),
        track.xz[375 % n] + track.left[375 % n] * (-15.5),
        track.xz[415 % n] + track.left[415 % n] * (-12.5),
        track.xz[455 % n] + track.left[455 % n] * (-7.2),
        track.xz[495 % n] + track.left[495 % n] * (-4.2),
        track.xz[515 % n] + track.left[515 % n] * (-3.8),
    ]
    ext_xz, s_ext = _polyline_resample(_catmull_rom(ext_ctrl, samples_per_seg=18), step=1.0)
    L_ext = float(s_ext[-1])

    post_idx = np.arange(215, 535) % n
    _post_tree = cKDTree(track.xz[post_idx])
    _, _pi = _post_tree.query(ext_xz)
    _t_post = post_idx[_pi]
    _d_post = ext_xz - track.xz[_t_post]
    _lat_post = _d_post[:, 0] * track.left[_t_post, 0] + _d_post[:, 1] * track.left[_t_post, 1]
    y_post = track.y[_t_post] - np.clip(_lat_post, -8.5, 8.5) * np.sin(track.bank[_t_post])
    y_ex0 = float(main_y[-1])
    u_frac = np.clip(s_ext / max(L_ext, 1e-6), 0.0, 1.0)
    k_top = int(round(0.66 * (len(s_ext) - 1)))
    y_top = float(y_post[k_top])
    u_c = np.clip(u_frac / 0.66, 0.0, 1.0)
    y_ramp = y_ex0 + (y_top - y_ex0) * (0.72 * u_c + 0.28 * smoothstep(u_c))
    w_pin = smoothstep((u_frac - 0.56) / 0.14)
    ext_y = y_ramp * (1.0 - w_pin) + y_post * w_pin
    ext_y = gaussian_filter1d(ext_y, sigma=5.0, mode='nearest')
    ext_y += (y_ex0 - ext_y[0]) * (1.0 - smoothstep(u_frac / 0.08))
    w_end = smoothstep((u_frac - 0.68) / 0.10)
    ext_y = ext_y * (1.0 - w_end) + y_post * w_end
    ext_y[0] = y_ex0

    full_xyz = np.vstack([
        np.column_stack([ent_xz[:-1, 0], ent_y[:-1], ent_xz[:-1, 1]]),
        np.column_stack([main_xz[:-1, 0], main_y[:-1], main_xz[:-1, 1]]),
        np.column_stack([ext_xz[:, 0], ext_y, ext_xz[:, 1]]),
    ])
    full_xyz, s_full = _polyline_resample(full_xyz, step=1.0)

    p_ent_line = np.array([main_xz[0, 0], main_y[0], main_xz[0, 1]])
    p_ext_line = np.array([main_xz[-1, 0], main_y[-1], main_xz[-1, 1]])
    idx_ent_line = int(np.argmin(np.linalg.norm(full_xyz - p_ent_line, axis=1)))
    idx_ext_line = int(np.argmin(np.linalg.norm(full_xyz - p_ext_line, axis=1)))

    d_xz = np.gradient(full_xyz[:, [0, 2]], axis=0)
    fwd_xz = d_xz / np.maximum(np.linalg.norm(d_xz, axis=1, keepdims=True), 1e-9)
    left_xz = np.stack([-fwd_xz[:, 1], fwd_xz[:, 0]], -1)

    s_from_ext = s_full - s_full[idx_ext_line]
    in_ramp = (s_from_ext >= 2.0) & (s_from_ext <= L_ext - 12.0)

    lay = PitLayout()
    lay.xyz = full_xyz
    lay.s = s_full
    lay.fwd = fwd_xz
    lay.left = left_xz
    lay.idx_ent_line = idx_ent_line
    lay.idx_ext_line = idx_ext_line
    lay.u_main = u_main
    lay.i_main = i_main
    lay.s_from_ext = s_from_ext
    lay.L_ext = L_ext
    lay.L_ent = L_ent
    lay.in_ramp = in_ramp

    track._austria_pit_layout = lay
    return lay


def right_barrier_spec(track):
    n = track.n
    bar = track.barrier_right.copy()
    exists = np.ones(n, bool)
    for u in range(WALL_DEPART_A, WALL_DEPART_B + 1):
        exists[u % n] = False
    for u in range(PIT_FROM - n - 2, WALL_RETURN):
        exists[u % n] = False
    for u in range(MERGE_OPEN_A, MERGE_OPEN_B + 1):
        exists[u % n] = False
    return exists, bar


def left_barrier_spec(track):
    n = track.n
    return np.ones(n, bool), track.barrier_left.copy()


def pit_wall_mask(track):
    n = track.n
    m = np.zeros(n, bool)
    for u in range(PIT_FROM - n, PIT_TO + 1):
        m[u % n] = True
    return m


def write_design(track, path=DESIGN_JSON):
    lay = build_layout(track)
    out = dict(
        note='AustriaCircuit Spielberg F1 pit lane design line (fast-lane centre, inside T10 entry -> Wing apron -> T1 inner exit).',
        stations=dict(
            entryStart=ENTRY_START,
            pitFrom=PIT_FROM,
            pitTo=PIT_TO,
            entryLineIdx=lay.idx_ent_line,
            exitLineIdx=lay.idx_ext_line,
        ),
        pit_lane=[
            dict(x=round(float(q[0]), 3), y=round(float(q[1]), 3), z=round(float(q[2]), 3))
            for q in lay.xyz
        ],
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=1), encoding='ascii')
    tmp.replace(path)
    return out['stations']


def hole_polygon(track):
    lay = build_layout(track)
    n = track.n
    polys = []
    u_m = np.arange(PIT_FROM - n - 10, PIT_TO + 8)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-8.6)
    B = track.xz[i_m] + track.left[i_m] * (-22.8)
    for k in range(0, len(i_m) - 1, 2):
        k2 = min(k + 2, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)

    k_ent = np.arange(0, lay.idx_ent_line + 10)
    w_left_e_h = np.interp(lay.s[k_ent], [0.0, 35.0, max(36.0, lay.L_ent - 25.0), lay.L_ent], [2.8, 3.8, 3.8, 2.15])
    Ae = lay.xyz[k_ent][:, [0, 2]] + lay.left[k_ent] * w_left_e_h[:, None]
    Be = lay.xyz[k_ent][:, [0, 2]] - lay.left[k_ent] * 5.0
    for k in range(0, len(k_ent) - 1, 2):
        k2 = min(k + 2, len(k_ent) - 1)
        q = Polygon([Ae[k], Ae[k2], Be[k2], Be[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)

    ramp_open = (lay.s_from_ext >= 0.0) & (lay.s_from_ext <= lay.L_ext - 4.0)
    kr = np.nonzero(ramp_open)[0]
    if len(kr) >= 2:
        w_left_x_h = np.interp(lay.s_from_ext[kr], [0.0, 28.0, 175.0, lay.L_ext], [2.15, 3.8, 3.8, 2.8])
        Ar = lay.xyz[kr][:, [0, 2]] + lay.left[kr] * w_left_x_h[:, None]
        Br = lay.xyz[kr][:, [0, 2]] - lay.left[kr] * 5.0
        for k in range(0, len(kr) - 1, 2):
            k2 = min(k + 2, len(kr) - 1)
            q = Polygon([Ar[k], Ar[k2], Br[k2], Br[k]])
            if not q.is_valid:
                q = q.buffer(0)
            polys.append(q)

    return unary_union(polys).buffer(0)


def footprint_polygon(track, extra=1.0):
    n = track.n
    polys = [hole_polygon(track).buffer(extra)]
    u_m = np.arange(PIT_FROM - n, PIT_TO + 5)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-21.8)
    B = track.xz[i_m] + track.left[i_m] * (-(22.8 + GARAGE_D + extra))
    for k in range(0, len(i_m) - 1, 4):
        k2 = min(k + 4, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)
    return unary_union(polys).buffer(0)


def load_boxes(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return [dict(x=float(b['x']), y=float(b['y']), z=float(b['z']), yaw=float(b['yaw'])) for b in data.get('boxes', [])] or None


def _add_upright_sign(bucket, mat, center, w, h, nrm, u0=0.0, u1=1.0, v_bot=1.0, v_top=0.0):
    nrm = np.asarray(nrm, float)
    nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
    right = np.cross(nrm, np.array([0.0, 1.0, 0.0]))
    c = np.asarray(center, float)
    p0 = c - right * (w * 0.5)
    p1 = c + right * (w * 0.5)
    p2 = p1 + [0.0, h, 0.0]
    p3 = p0 + [0.0, h, 0.0]
    bucket.add(mat, [p0, p1, p2, p3], [nrm] * 4,
               [(u0, v_bot), (u1, v_bot), (u1, v_top), (u0, v_top)], [(0, 1, 2), (0, 2, 3)])


def _ribbon_vertical_vary(bucket, material, W_base, W_top, N_arr, u_arr, v_bot=1.0, v_top=0.0, chunk=100):
    n = len(W_base)
    for a in range(0, n - 1, chunk):
        b = min(n, a + chunk + 1)
        k = b - a
        pos = np.concatenate([W_base[a:b], W_top[a:b]])
        nrm = np.concatenate([N_arr[a:b], N_arr[a:b]])
        uv = np.concatenate([np.stack([u_arr[a:b], np.full(k, v_bot)], -1),
                             np.stack([u_arr[a:b], np.full(k, v_top)], -1)])
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def build_pit_geometry(track, bucket, city=None, boxes=None):
    lay = build_layout(track)
    n = track.n

    # 1. Main Pit Apron Ribbon (lat -8.6 to -22.9, flat laterally at track.y[i])
    u_m = np.arange(PIT_FROM - n - 10, PIT_TO + 1, 1)
    i_m = u_m % n
    A_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-8.6), track.y[i_m],
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-8.6)], -1)
    B_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-22.9), track.y[i_m],
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-22.9)], -1)
    nrm_up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), A_m.shape)
    grid_surface(bucket, 'Austria_PitLane', np.stack([A_m, B_m], 1),
                 np.stack([nrm_up, nrm_up], 1), np.array([0.0, 1.0]), np.arange(len(i_m)) * 0.175, chunk=120)

    # 2. Pit Entry Road Ribbon (1 m resolution inside T10)
    ke = np.arange(0, lay.idx_ent_line + 12, 1)
    w_left_e = np.interp(lay.s[ke], [0.0, 35.0, max(36.0, lay.L_ent - 25.0), lay.L_ent], [2.8, 3.8, 3.8, 2.15])
    Ae = np.stack([lay.xyz[ke, 0] + lay.left[ke, 0] * w_left_e, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] + lay.left[ke, 1] * w_left_e], -1)
    Be = np.stack([lay.xyz[ke, 0] - lay.left[ke, 0] * 5.0, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] - lay.left[ke, 1] * 5.0], -1)
    nrm_e = np.broadcast_to(np.array([0.0, 1.0, 0.0]), Ae.shape)
    grid_surface(bucket, 'Austria_PitLane', np.stack([Ae, Be], 1),
                 np.stack([nrm_e, nrm_e], 1), np.array([0.0, 1.0]), lay.s[ke] / 6.0, chunk=120)

    # 3. Pit Exit Road around inside of T1
    kx = np.arange(lay.idx_ext_line, len(lay.xyz), 1)
    w_right_x = 5.0
    w_left_x = np.interp(lay.s_from_ext[kx], [0.0, 28.0, 175.0, lay.L_ext], [2.15, 3.8, 3.8, 2.8])
    Ax = np.stack([lay.xyz[kx, 0] + lay.left[kx, 0] * w_left_x, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] + lay.left[kx, 1] * w_left_x], -1)
    Bx = np.stack([lay.xyz[kx, 0] - lay.left[kx, 0] * w_right_x, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] - lay.left[kx, 1] * w_right_x], -1)
    dy_ds = np.gradient(lay.xyz[kx, 1], lay.s[kx])
    nx_ = np.stack([-dy_ds * lay.fwd[kx, 0], np.ones_like(dy_ds), -dy_ds * lay.fwd[kx, 1]], -1)
    nx_ /= np.linalg.norm(nx_, axis=1, keepdims=True)
    grid_surface(bucket, 'Austria_PitLane', np.stack([Ax, Bx], 1),
                 np.stack([nx_, nx_], 1), np.array([0.0, 1.0]), lay.s[kx] / 6.0, chunk=120)

    # Outer safety wall along Pit Entry (s_idx 40..idx_ent_line-15) & Pit Exit (idx_ext_line+18..len-85)
    for k_a, k_b in ((40, max(45, lay.idx_ent_line - 15)), (lay.idx_ext_line + 18, len(lay.xyz) - 85)):
        if k_b - k_a < 6:
            continue
        kr_w = np.arange(k_a, k_b, 2)
        P_w, L_w, seg_w = lay.xyz[kr_w], lay.left[kr_w], lay.s[kr_w]
        W_b = np.stack([P_w[:, 0] - L_w[:, 0] * (w_right_x + 0.55), P_w[:, 1] - 0.5,
                        P_w[:, 2] - L_w[:, 1] * (w_right_x + 0.55)], -1)
        y_ter = city.terrain_height(W_b[:, 0], W_b[:, 2]) if city is not None else (P_w[:, 1] + 0.6)
        W_t = W_b.copy()
        W_t[:, 1] = np.maximum(P_w[:, 1] + 0.85, y_ter + 0.55)
        n_in = np.stack([L_w[:, 0], np.zeros(len(kr_w)), L_w[:, 1]], -1)
        _ribbon_vertical_vary(bucket, 'Austria_ConcreteBarrier', W_b, W_t, n_in, seg_w / 4.0, v_bot=1.0, v_top=0.0)
        W_out = W_t.copy()
        W_out[:, 0] -= L_w[:, 0] * 0.55
        W_out[:, 2] -= L_w[:, 1] * 0.55
        ribbon(bucket, 'Austria_Concrete', W_t, W_out, [0, 1, 0], [0, 1, 0], 0.0, 0.12, seg_w / 4.0)

    # 4. Pit Wall Nose Attenuators
    for s_nose, sgn in ((PIT_FROM, -1.0), (PIT_TO, +1.0)):
        i_n = s_nose % n
        lat_w = -(track.barrier_right[i_n] + 0.25)
        p_n = track.xz[i_n] + track.left[i_n] * lat_w
        yaw = math.atan2(track.fwd[i_n, 0] * sgn, track.fwd[i_n, 1] * sgn)
        box(bucket, 'Austria_PitAttenuator', (p_n[0], track.y[i_n], p_n[1]), (0.72, 0.95, 1.8), yaw=yaw, faces='no_bottom')

    # 5. Painted Pit Box Brackets (in Pass 2)
    if boxes:
        for b in boxes:
            yaw_r = math.radians(b['yaw'])
            f = np.array([math.sin(yaw_r), 0.0, math.cos(yaw_r)])
            r = np.array([f[2], 0.0, -f[0]])
            c = np.array([b['x'], b['y'] + 0.015, b['z']])
            q = [c - f * 2.2 - r * 1.15, c - f * 2.2 + r * 1.15,
                 c + f * 2.2 + r * 1.15, c + f * 2.2 - r * 1.15]
            bucket.add('Austria_PitDecals', q, [[0, 1, 0]] * 4,
                       [(0, 1), (0, 0), (1, 0), (1, 1)], [(0, 1, 2), (0, 2, 3)])

    # 6. Overhead Pit Entry & Exit Portal Gantries (readable 80 signs + Flag Panel)
    for idx_line, label in ((lay.idx_ent_line, 'entry'), (lay.idx_ext_line, 'exit')):
        p_s = lay.xyz[idx_line]
        l_s = np.array([lay.left[idx_line, 0], 0.0, lay.left[idx_line, 1]])
        f_s = np.array([lay.fwd[idx_line, 0], 0.0, lay.fwd[idx_line, 1]])
        yaw = math.atan2(f_s[0], f_s[2])
        for off in (-5.8, 2.15):
            pp = p_s + l_s * off
            box(bucket, 'Austria_LmWhiteSteel', (pp[0], p_s[1] - 0.8, pp[2]), (0.38, 6.4, 0.42), yaw=yaw, faces='all')
        beam_c = p_s + l_s * (-1.825) + [0.0, 4.9, 0.0]
        box(bucket, 'Austria_LmDarkSteel', beam_c, (8.4, 0.95, 0.50), yaw=yaw, faces='all')
        _add_upright_sign(bucket, 'Austria_PitSign80', beam_c - f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, -f_s, 0.0, 1.0, 1.0, 0.0)
        _add_upright_sign(bucket, 'Austria_PitSign80', beam_c + f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, f_s, 0.0, 1.0, 1.0, 0.0)
        if label == 'exit':
            _add_upright_sign(bucket, 'Austria_PropFlagPanel', beam_c - l_s * 1.8 - f_s * 0.27 + [0, 0.05, 0],
                              0.85, 0.85, -f_s, 0.0, 1.0, 1.0, 0.0)

    # 7. 12 Team Pit-Wall Strategy Command Stands along F1 pit wall (s = 4080..n+180)
    for k_st in range(12):
        s_st = (4080 + k_st * 34) % n
        lf_p = np.array([track.left[s_st, 0], 0.0, track.left[s_st, 1]])
        yaw_s = math.atan2(-lf_p[0], -lf_p[2])
        base_p = np.array([track.xz[s_st, 0] + lf_p[0] * (-8.58), float(track.y[s_st]) + 0.95,
                           track.xz[s_st, 1] + lf_p[2] * (-8.58)])
        box(bucket, 'Austria_PropPitStand', base_p, (5.2, 1.55, 0.62), yaw=yaw_s, faces='all')
        box(bucket, 'Austria_LmWhiteSteel', base_p + [0.0, 1.62, 0.0], (5.6, 0.14, 1.05), yaw=yaw_s, faces='all')

    return dict(
        pit_path_len=float(lay.s[-1]),
        boxes_painted=len(boxes) if boxes else 0,
    )
