"""Red Bull Ring / Austria Grand Prix Circuit (AustriaCircuit, Spielberg) 3D track profile, banking, kerbs, runoff, gravel & barriers.

Clockwise 4.31 km 10-turn Styrian Alps GP layout from OSM relation 5309181 (~65 m vertical relief:
steep +12% uphill climb T1->T3 Remus crest, fast -9.3% downhill sweepers through Schlossgold, Rauch, Wurth & Rindt),
Austrian Red-White-Red 38 mm beveled kerbs, crushed Alpine limestone gravel beds, and F1 Wing pit-wall corridor.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from austria_geo import BUILD  # noqa: E402
from track_profile_sanitize_nov26 import sanitize  # noqa: E402

STEP = 1.0
HEIGHT_SIGMA = 20.0
ENVELOPE_WINDOW = 85.0
MAX_GRADE = 0.145
KERB_W = 1.2
BARRIER_GAP = 0.8
ARMCO_H = 0.85
CONCRETE_H = 1.0
FENCE_TOP = 4.2
SIDEWALK = 0.8
TYRE_DEPTH = 0.75
TYRE_CLEAR = 0.50

# Exact 10 Red Bull Ring corners in clockwise race order (s=0 Start Line)
CORNER_HINT_S = [
    (348, -1, 'T01 Niki Lauda'),
    (755, +1, 'T02 Uphill Kink'),
    (1288, -1, 'T03 Remus'),
    (2110, -1, 'T04 Schlossgold'),
    (2520, +1, 'T05 Rauch 1'),
    (2645, +1, 'T06 Rauch 2'),
    (2870, +1, 'T07 Wurth 1'),
    (2975, +1, 'T08 Wurth 2'),
    (3682, -1, 'T09 Rindt'),
    (3930, -1, 'T10 Final'),
]


def gauss_circ(a, sigma):
    """Circular Gaussian smoothing along axis 0 (sigma in samples)."""
    if sigma <= 0:
        return a.copy()
    r = int(math.ceil(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    n = len(a)
    pad = np.concatenate([a[-r:], a, a[:r]], axis=0)
    if a.ndim == 1:
        return np.convolve(pad, k, mode='valid')
    return np.stack([np.convolve(pad[:, j], k, mode='valid') for j in range(a.shape[1])], -1)[:n]


class DEM:
    def __init__(self):
        g = np.load(BUILD / 'dem_local.npz')
        self.h = g['height'].astype(np.float64)
        self.x0, self.z0, self.st = float(g['x0']), float(g['z0']), float(g['step'])

    def sample(self, x, z):
        x = np.asarray(x, np.float64)
        z = np.asarray(z, np.float64)
        fx = np.clip((x - self.x0) / self.st, 0, self.h.shape[1] - 1.001)
        fz = np.clip((z - self.z0) / self.st, 0, self.h.shape[0] - 1.001)
        i, j = fx.astype(int), fz.astype(int)
        a, b = fx - i, fz - j
        H = self.h
        return (H[j, i] * (1 - a) * (1 - b) + H[j, i + 1] * a * (1 - b) +
                H[j + 1, i] * (1 - a) * b + H[j + 1, i + 1] * a * b)


class Track:
    def __init__(self, dem):
        cl = json.loads((BUILD / 'centreline_osm.json').read_text(encoding='utf-8'))
        corridor = json.loads((BUILD / 'corridor.json').read_text(encoding='utf-8'))
        pts = cl['points']
        P = np.array([[q['x'], q['z']] for q in pts])
        closed = np.vstack([P, P[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s_osm = np.concatenate([[0], np.cumsum(seg)])
        self.osm_length = float(s_osm[-1])
        n = int(round(self.osm_length / STEP))
        ss = np.linspace(0, self.osm_length, n, endpoint=False)
        xy = np.stack([np.interp(ss, s_osm, closed[:, 0]), np.interp(ss, s_osm, closed[:, 1])], -1)
        seg_idx = np.clip(np.searchsorted(s_osm, ss, side='right') - 1, 0, len(pts) - 1)

        # Gently smooth OSM polyline and ensure T3 Remus & T4/T10 hairpins stay >= ~14 m inner radius
        xy = gauss_circ(xy, 3.0 / STEP)
        for _ in range(28):
            d_xy = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
            f_xy = d_xy / np.maximum(np.linalg.norm(d_xy, axis=1, keepdims=True), 1e-9)
            k_xy = np.abs(f_xy[:, 0] * np.roll(f_xy, -1, 0)[:, 1] - f_xy[:, 1] * np.roll(f_xy, -1, 0)[:, 0]) / STEP
            if k_xy.max() <= 0.072:
                break
            w_tight = np.clip(gauss_circ((k_xy > 0.064).astype(float), 10.0 / STEP) * 2.5, 0.0, 1.0)[:, None]
            xy = xy * (1.0 - w_tight) + gauss_circ(xy, 8.5 / STEP) * w_tight

        i0 = int(np.argmin(np.linalg.norm(xy, axis=1)))
        xy = np.roll(xy, -i0, axis=0)
        seg_idx = np.roll(seg_idx, -i0)

        cl2 = np.vstack([xy, xy[:1]])
        s2 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cl2, axis=0), axis=1))])
        self.length2d = float(s2[-1])
        n = int(round(self.length2d / STEP))
        self.s = np.linspace(0, self.length2d, n, endpoint=False)
        self.xz = np.stack([np.interp(self.s, s2, cl2[:, 0]), np.interp(self.s, s2, cl2[:, 1])], -1)
        self.n = len(self.s)
        pick = np.clip(np.round(self.s / self.length2d * len(seg_idx)).astype(int), 0, len(seg_idx) - 1)
        self.bridge = np.array([bool(pts[seg_idx[k]].get('bridge', False)) for k in pick])
        self.covered = np.array([bool(pts[seg_idx[k]].get('covered', False)) for k in pick])
        self.shared_side = np.zeros(self.n, int)

        d = np.roll(self.xz, -1, 0) - np.roll(self.xz, 1, 0)
        self.fwd = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.left = np.stack([-self.fwd[:, 1], self.fwd[:, 0]], -1)
        fs = gauss_circ(self.fwd, 4.0 / STEP)
        fs /= np.linalg.norm(fs, axis=1, keepdims=True)
        fn = np.roll(fs, -1, 0)
        self.kappa = (fs[:, 0] * fn[:, 1] - fs[:, 1] * fn[:, 0]) / STEP

        # --- Authentic Styrian Spielberg 65 m elevation profile ---
        raw = dem.sample(self.xz[:, 0], self.xz[:, 1])
        raw = np.clip(np.where(np.isfinite(raw), raw, 35.0), 4.0, 200.0)
        win = int(ENVELOPE_WINDOW / STEP) | 1
        opened = ndimage.maximum_filter1d(ndimage.minimum_filter1d(raw, win, mode='wrap'), win, mode='wrap')
        fit = 0.55 * gauss_circ(raw, HEIGHT_SIGMA / STEP) + 0.45 * gauss_circ(opened, HEIGHT_SIGMA / STEP)

        # Keep Main F1 Pit Straight (s = 4020..n+235) on a clean smooth gentle climb <= 2.4%
        n_tr = len(fit)
        u_pit_a, u_pit_b = 4020, n_tr + 235
        y_pa = float(fit[u_pit_a % n_tr])
        y_pb = y_pa + float(np.clip(float(fit[u_pit_b % n_tr]) - y_pa,
                                    -(u_pit_b - u_pit_a) * 0.024,
                                    +(u_pit_b - u_pit_a) * 0.024))
        for u in range(u_pit_a, u_pit_b + 1):
            fit[u % n_tr] = y_pa + (y_pb - y_pa) * ((u - u_pit_a) / float(u_pit_b - u_pit_a))
        for k_t in range(1, 111):
            t_s = k_t / 110.0
            sm = t_s * t_s * (3.0 - 2.0 * t_s)
            i_b = (u_pit_a - k_t) % n_tr
            fit[i_b] = y_pa * (1.0 - sm) + float(fit[i_b]) * sm
            i_a = (u_pit_b + k_t) % n_tr
            fit[i_a] = y_pb * (1.0 - sm) + float(fit[i_a]) * sm

        fit = gauss_circ(fit, 12.0 / STEP)
        for u in range(u_pit_a + 15, u_pit_b - 15):
            fit[u % n_tr] = y_pa + (y_pb - y_pa) * ((u - u_pit_a) / float(u_pit_b - u_pit_a))
        pit_zone_mask = (self.s >= 3980.0) | (self.s <= 360.0)
        for _ in range(40):
            g = np.abs(np.roll(fit, -1) - np.roll(fit, 1)) / (2 * STEP)
            over = (g > MAX_GRADE) | (pit_zone_mask & (g > 0.09))
            if not over.any():
                break
            hot = gauss_circ(over.astype(float), 10.0) > 1e-3
            fit = np.where(hot, gauss_circ(fit, 5.0), fit)

        # --- Track widths ---
        w = np.full(self.n, 13.4, float)
        w = np.where((self.s <= 400.0) | (self.s >= 3980.0), 14.6, w)
        self.width = gauss_circ(w, 16.0 / STEP)

        self.y_unsanitized = fit.copy()
        self.y = sanitize(fit, STEP, self.kappa, self.width / 2.0 + 0.5 * KERB_W,
                          name='AustriaCircuit', xz=self.xz, left=self.left)

        # --- Authentic positive corner banking at T1, T3, T4, T6, T7, T9, T10 ---
        bank = np.zeros(self.n, float)
        for s0, s1, deg in [
            (295, 410, -2.5),     # T1 Niki Lauda right
            (1215, 1370, -3.2),   # T3 Remus right hairpin
            (2020, 2205, -3.0),   # T4 Schlossgold right
            (2500, 2730, +3.5),   # T5-T6 Rauch fast left sweepers
            (2820, 3020, +2.8),   # T7-T8 Wurth left
            (3595, 3765, -3.0),   # T9 Rindt fast right
            (3845, 4005, -2.6),   # T10 Final corner right
        ]:
            m = np.clip((self.s - s0) / 35.0, 0.0, 1.0) * np.clip((s1 - self.s) / 35.0, 0.0, 1.0)
            m = m * m * (3.0 - 2.0 * m)
            bank += np.radians(deg) * m
        pit_flat = (self.s >= 4020.0) | (self.s <= 250.0)
        bank = np.where(pit_flat, 0.0, bank)
        self.bank = gauss_circ(bank, 10.0 / STEP)

        # --- Corridor caps ---
        cs = corridor['samples']
        cs_s = np.array([q['s'] for q in cs]) / corridor['total'] * self.length2d
        cap_l = np.interp(self.s, cs_s, np.array([q['left'] for q in cs]), period=self.length2d)
        cap_r = np.interp(self.s, cs_s, np.array([q['right'] for q in cs]), period=self.length2d)
        self.cap_left, self.cap_right = cap_l, cap_r

        # --- Continuous Austrian Red-White-Red Kerbs across all 10 corners ---
        self.kerb_left = np.zeros(self.n, bool)
        self.kerb_right = np.zeros(self.n, bool)
        k = self.kappa
        for a, b in self.runs(np.abs(k) > 1.0 / 135.0):
            if b - a < 5:
                continue
            seg_k = k[np.arange(a, b + 1) % self.n]
            kmax = np.abs(seg_k).max()
            left_turn = seg_k.mean() > 0
            inner = self.kerb_left if left_turn else self.kerb_right
            outer = self.kerb_right if left_turn else self.kerb_left
            for i in range(a - 5, b + 6):
                inner[i % self.n] = True
            if kmax > 1.0 / 95.0:
                start = a + int((b - a) * 0.40)
                for i in range(start, b + 14):
                    outer[i % self.n] = True
        for s0, s1, side in [
            (295, 395, -1), (345, 425, +1),     # T1 Niki Lauda
            (725, 815, +1),                     # T2 uphill kink
            (1220, 1345, -1), (1285, 1375, +1), # T3 Remus hairpin
            (2030, 2170, -1), (2115, 2210, +1), # T4 Schlossgold
            (2485, 2735, +1), (2655, 2750, -1), # T5-T6 Rauch
            (2820, 3015, +1),                   # T7-T8 Wurth
            (3595, 3765, -1), (3685, 3795, +1), # T9 Rindt
            (3835, 3995, -1), (3935, 4045, +1), # T10 Final corner
        ]:
            arr = self.kerb_left if side > 0 else self.kerb_right
            arr[np.arange(s0, s1 + 1) % self.n] = True
        for arr, capside in ((self.kerb_left, cap_l), (self.kerb_right, cap_r)):
            arr &= (capside - SIDEWALK - 0.3 - self.width / 2.0) > KERB_W + 0.35

        def _clean_kerb_mask(arr, capside):
            n_m = len(arr)
            for a, b in self.runs(arr):
                if (b - a + 1) < 20:
                    arr[a:b + 1] = False
            runs = self.runs(arr)
            if len(runs) >= 2:
                for k_r in range(len(runs)):
                    _, b1 = runs[k_r]
                    a2, _ = runs[(k_r + 1) % len(runs)]
                    gap = (a2 - b1 - 1) if (k_r + 1 < len(runs)) else (n_m - b1 - 1 + a2)
                    if 0 < gap <= 35:
                        arr[np.arange(b1 + 1, b1 + 1 + gap) % n_m] = True
            arr &= (capside - SIDEWALK - 0.3 - self.width / 2.0) > KERB_W + 0.35
            for a, b in self.runs(arr):
                if (b - a + 1) < 20:
                    arr[a:b + 1] = False
            return arr

        self.kerb_left = _clean_kerb_mask(self.kerb_left, cap_l)
        self.kerb_right = _clean_kerb_mask(self.kerb_right, cap_r)

        # --- Runoff pockets & barrier offsets ---
        gap_l = np.full(self.n, 4.2, float)
        gap_r = np.full(self.n, 4.2, float)

        pit_wall_core = (self.s >= 4035.0) | (self.s <= 225.0)
        pit_wall_pad = (self.s >= 4015.0) | (self.s <= 245.0)
        gap_r = np.where(pit_wall_pad, 0.90, gap_r)

        # Keep inside of T10 (s=3780..4015) and inside of T1 (s=245..480) compact so pit entry/exit stay outside track inner wall
        t10_inner_guard = (self.s >= 3770.0) & (self.s <= 4015.0)
        pit_exit_side = (self.s >= 245.0) & (self.s <= 485.0)
        gap_r = np.where(t10_inner_guard | pit_exit_side, 2.2, gap_r)

        gap_l = gauss_circ(gap_l, 8.0)
        gap_r = gauss_circ(gap_r, 8.0)
        gap_r = np.where(pit_wall_core, np.minimum(gap_r, 0.90), gap_r)

        MAX_BARRIER_HALF = 26.0
        self.barrier_left = np.minimum(
            self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + gap_l,
            np.minimum(cap_l - SIDEWALK, MAX_BARRIER_HALF),
        )
        self.barrier_right = np.minimum(
            self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + gap_r,
            np.minimum(cap_r - SIDEWALK, MAX_BARRIER_HALF),
        )
        self.barrier_left = np.maximum(self.barrier_left, self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + 0.45)
        self.barrier_right = np.maximum(self.barrier_right, self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + 0.45)

        pocket_l = np.zeros(self.n)
        for s_c, extra_m, sig_m in (
            (345.0, 14.0, 26.0),   # T1 Niki Lauda wide tarmac + gravel
            (1285.0, 15.0, 32.0),  # T3 Remus uphill hairpin
            (2105.0, 15.0, 36.0),  # T4 Schlossgold heavy braking gravel bowl
            (3690.0, 13.0, 34.0),  # T9 Rindt outside tarmac + gravel
            (3940.0, 10.0, 26.0),  # T10 exit runoff
        ):
            ds = np.abs(self.s - s_c)
            ds = np.minimum(ds, self.length2d - ds)
            pocket_l = np.maximum(pocket_l, extra_m * np.exp(-0.5 * (ds / sig_m) ** 2))

        pocket_r = np.zeros(self.n)
        for s_c, extra_m, sig_m in (
            (2600.0, 13.0, 40.0),  # T5-T6 Rauch sweeping gravel
            (2915.0, 12.0, 34.0),  # T7-T8 Wurth outside
        ):
            ds = np.abs(self.s - s_c)
            ds = np.minimum(ds, self.length2d - ds)
            pocket_r = np.maximum(pocket_r, extra_m * np.exp(-0.5 * (ds / sig_m) ** 2))
        pocket_r = np.where(pit_wall_pad | pit_exit_side | t10_inner_guard, 0.0, pocket_r)

        cap_r_max = np.minimum(cap_r - SIDEWALK - 0.3, MAX_BARRIER_HALF)
        cap_l_max = np.minimum(cap_l - SIDEWALK - 0.3, MAX_BARRIER_HALF)
        self.barrier_right = np.minimum(self.barrier_right + pocket_r, np.maximum(self.barrier_right, cap_r_max))
        self.barrier_left = np.minimum(self.barrier_left + pocket_l, np.maximum(self.barrier_left, cap_l_max))
        self.barrier_right = np.where(pit_wall_core, np.minimum(self.barrier_right, self.width / 2.0 + 0.90), self.barrier_right)

        _tree = cKDTree(self.xz)
        sep_cap_l = np.full(self.n, MAX_BARRIER_HALF, float)
        sep_cap_r = np.full(self.n, MAX_BARRIER_HALF, float)
        for i_s, cand in enumerate(_tree.query_ball_point(self.xz, 52.0)):
            if not cand:
                continue
            j_arr = np.asarray(cand, int)
            along = np.abs(self.s[j_arr] - self.s[i_s])
            along = np.minimum(along, self.length2d - along)
            j_arr = j_arr[along > 65.0]
            if len(j_arr) == 0:
                continue
            vecs = self.xz[j_arr] - self.xz[i_s]
            dists = np.linalg.norm(vecs, axis=1)
            dots = np.sum((vecs / np.maximum(dists[:, None], 1e-6)) * self.left[i_s], axis=1)
            for _side, _cap_arr in ((+1.0, sep_cap_l), (-1.0, sep_cap_r)):
                m_side = _side * dots > 0.25
                if m_side.any():
                    lim_s = float(np.min(np.maximum(self.width[i_s] / 2.0 + 0.85, dists[m_side] * 0.5 - 1.5)))
                    if lim_s < _cap_arr[i_s]:
                        _cap_arr[i_s] = lim_s
        self.barrier_left = np.minimum(gauss_circ(self.barrier_left, 2.0), sep_cap_l)
        self.barrier_right = np.minimum(gauss_circ(self.barrier_right, 2.0), sep_cap_r)

        _dl = np.roll(self.left, -1, 0) - np.roll(self.left, 1, 0)
        _k_mesh = -np.sum(_dl * self.fwd, axis=1) / (2.0 * STEP)
        for _side, _attr, _sep in ((+1, 'barrier_left', sep_cap_l), (-1, 'barrier_right', sep_cap_r)):
            _kin = maximum_filter1d(np.maximum(np.maximum(_side * _k_mesh, _side * self.kappa), 0.0), size=5, mode='wrap')
            _bar = getattr(self, _attr)
            _lim = np.maximum(5.0, 0.84 / np.maximum(_kin, 1e-4))
            _bar = np.minimum(_bar, _lim)
            _bar = np.minimum(gauss_circ(_bar, 1.0), np.minimum(np.maximum(5.0, 0.86 / np.maximum(_kin, 1e-4)), _sep))
            setattr(self, _attr, np.minimum(_bar, MAX_BARRIER_HALF))

        self._tyre_and_gravel_walls()
        self.barrier_left = np.minimum(self.barrier_left, sep_cap_l)
        self.barrier_right = np.minimum(self.barrier_right, sep_cap_r)
        t1_pit_divider = (self.s >= 220.0) & (self.s <= 375.0)
        self.barrier_right = np.where(t1_pit_divider, np.minimum(self.barrier_right, 8.2), self.barrier_right)
        self.barrier_override = {}
        self.barrier_override_n = {}
        self.length3d = float(np.sum(np.sqrt(np.sum(np.diff(np.vstack([self.xz, self.xz[:1]]), axis=0) ** 2, 1) +
                                             np.diff(np.concatenate([self.y, self.y[:1]])) ** 2)))

    def _tyre_and_gravel_walls(self):
        self.tyre_left = np.zeros(self.n, bool)
        self.tyre_right = np.zeros(self.n, bool)
        self.gravel_left = np.zeros(self.n, bool)
        self.gravel_right = np.zeros(self.n, bool)

        for s0, s1 in [(295, 395), (1220, 1350), (2030, 2185), (3610, 3765)]:
            ok = (self.barrier_left - self.width / 2.0 - np.where(self.kerb_left, KERB_W, 0.0)) >= TYRE_DEPTH + 0.5
            m = (self.s >= s0) & (self.s <= s1) & ok
            self.tyre_left |= m
            self.gravel_left |= m

        for s0, s1 in [(2525, 2720), (2835, 2965)]:
            ok = (self.barrier_right - self.width / 2.0 - np.where(self.kerb_right, KERB_W, 0.0)) >= TYRE_DEPTH + 0.5
            m = (self.s >= s0) & (self.s <= s1) & ok
            self.tyre_right |= m
            self.gravel_right |= m

    def dy_bank(self, lat):
        return -lat * np.sin(self.bank)

    def height_at(self, i, lat):
        return self.y[i] + self.dy_bank(lat)

    def runs(self, mask):
        m = np.asarray(mask, bool)
        n = len(m)
        if m.all():
            return [(0, n - 1)]
        if not m.any():
            return []
        start = int(np.argmin(m))
        out, i = [], 0
        while i < n:
            if m[(start + i) % n]:
                a = start + i
                while i < n and m[(start + i) % n]:
                    i += 1
                b = start + i - 1
                out.append((a % n, a % n + (b - a)))
            else:
                i += 1
        return out

    def adaptive(self, idx, max_step=4.0, ang=1.5, dgrade=0.012, dwidth=0.06, extra=()):
        idx = [int(k) for k in idx]
        if len(idx) <= 2:
            return np.array(idx)
        g = (np.roll(self.y, -1) - np.roll(self.y, 1)) / (2 * STEP)
        arrays = [self.width, self.barrier_left, self.barrier_right, self.bank] + list(extra)
        keep = [idx[0]]
        last = idx[0]
        for k in idx[1:-1]:
            i, j = k % self.n, last % self.n
            if ((k - last) * STEP >= max_step or
                    math.degrees(math.acos(max(-1.0, min(1.0, float(self.fwd[i] @ self.fwd[j]))))) >= ang or
                    abs(g[i] - g[j]) >= dgrade or any(abs(float(a[i]) - float(a[j])) >= dwidth for a in arrays)):
                keep.append(k)
                last = k
        keep.append(idx[-1])
        return np.array(keep)

    def point(self, i, lateral, dy=0.0):
        i %= self.n
        p = self.xz[i] + self.left[i] * lateral
        return np.array([p[0], self.y[i] - float(lateral) * math.sin(float(self.bank[i])) + dy, p[1]])

    def edge(self, side, extra=0.0):
        return (self.width / 2.0 + extra)[:, None] * self.left * side + self.xz

    def barrier_xy(self, side, idx=None, extra=0.0):
        if idx is None:
            idx = np.arange(self.n)
        else:
            idx = np.asarray(idx, int) % self.n
        bar = self.barrier_left if side > 0 else self.barrier_right
        inward = -self.left[idx] * side
        xy = self.xz[idx] - inward * (bar[idx] + extra)[:, None]
        ov = self.barrier_override.get(side)
        ovn = self.barrier_override_n.get(side)
        if ov:
            for k, i in enumerate(idx):
                ii = int(i)
                if ii in ov:
                    n2 = ovn[ii]
                    inward[k] = n2
                    xy[k] = ov[ii] - n2 * extra
        return xy, inward

    def barrier_pts(self, side, idx, extra=0.0):
        idx = np.asarray(idx, int) % self.n
        xz, inward = self.barrier_xy(side, idx, extra)
        off = (self.barrier_left[idx] if side > 0 else self.barrier_right[idx]) + extra
        y = self.y[idx] + self.dy_bank(side * off)[idx]
        return np.stack([xz[:, 0], y, xz[:, 1]], -1), inward

    def footprint(self, upto='barrier', extra=0.0):
        import shapely
        if upto == 'road':
            lo = self.width / 2.0 + extra
            ro = self.width / 2.0 + extra
            L = self.xz + self.left * lo[:, None]
            R = self.xz - self.left * ro[:, None]
        elif upto in ('kerb', 'surface'):
            lo = self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + extra
            ro = self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + extra
            L = self.xz + self.left * lo[:, None]
            R = self.xz - self.left * ro[:, None]
        else:
            all_i = np.arange(self.n)
            L, _ = self.barrier_xy(+1, all_i, extra)
            R, _ = self.barrier_xy(-1, all_i, extra)
        L2, R2 = np.roll(L, -1, 0), np.roll(R, -1, 0)
        quads = shapely.polygons(np.stack([L, L2, R2, R, L], 1))
        quads = shapely.make_valid(quads)
        return shapely.union_all(quads).buffer(0)

    def route_points(self, spacing=8.0, start_s=0.0):
        m = int(round(self.length2d / spacing))
        ss = (start_s + np.linspace(0.0, self.length2d, m, endpoint=False)) % self.length2d
        x = np.interp(ss, self.s, self.xz[:, 0], period=self.length2d)
        y = np.interp(ss, self.s, self.y, period=self.length2d)
        z = np.interp(ss, self.s, self.xz[:, 1], period=self.length2d)
        return np.stack([x, y, z], -1)

    def turn_apexes(self):
        out = []
        for s_hint, sgn, label in CORNER_HINT_S:
            i = int(round(s_hint)) % self.n
            p = self.point(i, 0.0)
            out.append({'name': label, 's': float(s_hint), 'side': int(sgn),
                        'x': round(float(p[0]), 3), 'y': round(float(p[1]), 3), 'z': round(float(p[2]), 3)})
        return out
