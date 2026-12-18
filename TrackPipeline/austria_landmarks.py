"""AustriaCircuit (Spielberg) iconic landmarks:
  1. All 9+ Terraced Grandstands (Start/Ziel, Steiermark, Red Bull Main/North, T13, Nord, Mitte, Ost, T10 + dynamic)
     with outward winding, precast concrete podiums, solid vertical tier risers, parapets, handrails, 3D canopies & sightlines
  2. Futuristic 'Wing' 12-Module F1 Pit Complex & Paddock Club + Glazed Race Control Tower
  3. Giant Rearing Metallic Crimson Bull & Sweeping Aluminum Arch Sculpture at OSM node 5443064309 (-310.4, 359.7)
  4. Grounded F1 Paddock Team Transporters inside the concrete Paddock Plaza
"""
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import austria_pit as pit  # noqa: E402
from monaco_mesh_oct10 import box, polygon_flat  # noqa: E402

GRANDSTAND_WAYS = [
    (312030921, 'Start/Ziel Tribüne', 16.5),
    (312030917, 'Steiermark Tribüne', 17.5),
    (118364945, 'Red Bull Main', 15.5),
    (604402038, 'Red Bull North', 15.5),
    (1228485529, 'Tribüne 13', 14.5),
    (565072384, 'Tribüne Nord', 15.5),
    (1077517159, 'Tribüne Mitte', 14.5),
    (1077423719, 'Tribüne Ost', 15.0),
    (1077423720, 'Tribüne T10', 14.5),
]

BULL_POS_XZ = (-310.4, 359.7)

CROWD_V_BANDS = [
    (0.019, 0.103),
    (0.120, 0.204),
    (0.221, 0.306),
    (0.323, 0.407),
    (0.425, 0.509),
    (0.525, 0.610),
    (0.625, 0.712),
    (0.729, 0.814),
]


def _extrude_poly(bucket, mat_wall, mat_roof, poly, y_bot_fn, y_top_fn,
                  uv_tile_u=16.0, uv_tile_v=14.0, col_bot=None, col_top=None, roof_tile=12.0):
    if poly is None or poly.is_empty:
        return
    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    for g in geoms:
        if g.area < 4.0:
            continue
        g = orient(g.simplify(0.5, preserve_topology=True), sign=1.0)
        if g.is_empty or g.area < 4.0:
            continue
        coords = list(g.exterior.coords)[:-1]
        if len(coords) < 3:
            continue
        pts = np.array(coords)
        c = pts.mean(0)
        yb = y_bot_fn(pts[:, 0], pts[:, 1])
        yt = y_top_fn(pts[:, 0], pts[:, 1])
        u_acc = 0.0
        pos, nrm, uv, idx, cols = [], [], [], [], []
        cb = np.asarray(col_bot, float) if col_bot is not None else np.array([0.82, 0.82, 0.84, 1.0])
        ct = np.asarray(col_top, float) if col_top is not None else np.array([1.0, 1.0, 1.0, 1.0])
        for k in range(len(pts)):
            a, b = pts[k], pts[(k + 1) % len(pts)]
            dx, dz = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dz)
            if L < 0.2:
                continue
            n = np.array([dz / L, 0.0, -dx / L])
            base = len(pos)
            pos.extend([[a[0], yb[k], a[1]], [b[0], yb[(k + 1) % len(pts)], b[1]],
                        [b[0], yt[(k + 1) % len(pts)], b[1]], [a[0], yt[k], a[1]]])
            nrm.extend([n] * 4)
            cols.extend([cb, cb, ct, ct])
            u0, u1 = u_acc / uv_tile_u, (u_acc + L) / uv_tile_u
            h_avg = max(1.0, float(yt[k] - yb[k]))
            uv.extend([(u0, h_avg / uv_tile_v), (u1, h_avg / uv_tile_v), (u1, 0.0), (u0, 0.0)])
            idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
            u_acc += L
        if pos:
            bucket.add(mat_wall, pos, nrm, uv, idx, center=np.array([c[0], float(yt.mean()), c[1]]), col=np.array(cols))
        if mat_roof:
            polygon_flat(bucket, mat_roof, g, lambda x, z: y_top_fn(x, z), roof_tile)


def _add_upright_quad(bucket, mat, p_left, p_right, height, nrm, u0, u1, v_bot, v_top, col_bot=None, col_top=None):
    p_left = np.asarray(p_left, float)
    p_right = np.asarray(p_right, float)
    nrm = np.asarray(nrm, float)
    v_right = np.array([-nrm[2], 0.0, nrm[0]])
    if np.dot(p_right - p_left, v_right) < 0:
        p_left, p_right = p_right, p_left
    q = [p_left, p_right, p_right + [0.0, height, 0.0], p_left + [0.0, height, 0.0]]
    col = None
    if col_bot is not None or col_top is not None:
        cb = np.asarray(col_bot if col_bot is not None else [1, 1, 1, 1], float)
        ct = np.asarray(col_top if col_top is not None else [1, 1, 1, 1], float)
        col = np.array([cb, cb, ct, ct])
    bucket.add(mat, q, [nrm] * 4, [(u0, v_bot), (u1, v_bot), (u1, v_top), (u0, v_top)], [(0, 1, 2), (0, 2, 3)], col=col)


def _beam(bucket, mat, p0, p1, w, h, col=None):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 0.05:
        return
    u = v / L
    up = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    right = np.cross(up, u)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up2 = np.cross(u, right)
    hw, hh = w * 0.5, h * 0.5
    c0 = [p0 - right * hw - up2 * hh, p0 + right * hw - up2 * hh, p0 + right * hw + up2 * hh, p0 - right * hw + up2 * hh]
    c1 = [p1 - right * hw - up2 * hh, p1 + right * hw - up2 * hh, p1 + right * hw + up2 * hh, p1 - right * hw + up2 * hh]
    faces = [
        ([c0[0], c0[1], c1[1], c1[0]], -up2),
        ([c0[1], c0[2], c1[2], c1[1]], right),
        ([c0[2], c0[3], c1[3], c1[2]], up2),
        ([c0[3], c0[0], c1[0], c1[3]], -right),
        ([c0[3], c0[2], c0[1], c0[0]], -u),
        ([c1[0], c1[1], c1[2], c1[3]], u),
    ]
    pos, nrm, uv, idx = [], [], [], []
    for q, n in faces:
        b = len(pos)
        pos.extend(q)
        nrm.extend([n] * 4)
        uv.extend([(0, 1), (1, 1), (1, 0), (0, 0)])
        idx.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])
    bucket.add(mat, pos, nrm, uv, idx, center=(p0 + p1) * 0.5, col=col)


def _extract_intervals(geom):
    out = []
    if geom.is_empty:
        return out
    geoms = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    for gg in geoms:
        if gg.geom_type == 'LineString' and gg.length > 0.5:
            out.append(list(gg.coords))
    return out


def _build_grandstands(city, track, bucket):
    """Build all Spielberg terraced grandstands in precast concrete with risers, parapets, rails, 3D canopies & sightlines."""
    safe_cut = city.carve.buffer(2.6).union(pit.footprint_polygon(track, 1.5)).buffer(0)
    rng = np.random.default_rng(1969)
    built = 0
    banner_i = 0
    gs_polys = []
    sight_polys = []

    known_ids = {wid for wid, _, _ in GRANDSTAND_WAYS}
    gs_specs = list(GRANDSTAND_WAYS)
    from austria_city import SKIP_LANDMARK_WAYS
    for wid, w in city.ways.items():
        if wid in known_ids or wid in SKIP_LANDMARK_WAYS:
            continue
        t = w.get('tags', {})
        if t.get('building') == 'grandstand' or t.get('leisure') == 'bleachers' or t.get('grandstand') == 'yes':
            gs_specs.append((wid, t.get('name', f'Tribune_{wid}'), 14.5))

    for wid, label, max_h in gs_specs:
        w = city.ways.get(wid)
        if not w:
            continue
        p = city.way_polygon(w)
        if p is None:
            continue
        p = p.difference(safe_cut).buffer(0)
        if p.is_empty:
            continue
        geoms = list(p.geoms) if isinstance(p, MultiPolygon) else [p]
        for g in geoms:
            if g.area < 100.0:
                continue
            g = g.simplify(1.0, preserve_topology=True)
            if g.is_empty or g.area < 100.0:
                continue

            cen = g.centroid
            _, tidx = city.track_tree.query([cen.x, cen.y])
            to_tr = track.xz[tidx] - np.array([cen.x, cen.y])
            to_tr /= max(float(np.linalg.norm(to_tr)), 1e-9)
            back2 = -to_tr
            along2 = np.array([to_tr[1], -to_tr[0]])

            coords = np.array(list(g.exterior.coords)[:-1])
            u_vals = coords @ along2
            v_vals = coords @ back2
            u0, u1 = float(u_vals.min()), float(u_vals.max())
            v0, v1 = float(v_vals.min()), float(v_vals.max())
            if (v1 - v0) > 34.0:
                clip_strip = Polygon([
                    along2 * (u0 - 2.0) + back2 * (v0 - 1.0),
                    along2 * (u1 + 2.0) + back2 * (v0 - 1.0),
                    along2 * (u1 + 2.0) + back2 * (v0 + 32.0),
                    along2 * (u0 - 2.0) + back2 * (v0 + 32.0),
                ])
                g = g.intersection(clip_strip).buffer(0)
                if g.is_empty or g.area < 100.0:
                    continue
                if isinstance(g, MultiPolygon):
                    g = max(g.geoms, key=lambda s: s.area)
                coords = np.array(list(g.exterior.coords)[:-1])
                u_vals = coords @ along2
                v_vals = coords @ back2
                u0, u1 = float(u_vals.min()), float(u_vals.max())
                v0, v1 = float(v_vals.min()), float(v_vals.max())

            gs_polys.append(g)
            sight_polys.append(Polygon([
                along2 * (u0 - 3.0) + back2 * (v0 - 32.0),
                along2 * (u1 + 3.0) + back2 * (v0 - 32.0),
                along2 * (u1 + 3.0) + back2 * (v0 + 2.0),
                along2 * (u0 - 3.0) + back2 * (v0 + 2.0),
            ]))

            span_u = max(4.0, u1 - u0)
            span_v = max(6.0, v1 - v0)

            y_min, y_max = city.ground_at_polygon(g, step=12.0)
            y_base = 0.5 * (y_min + y_max)
            y_bot = y_min - 5.5
            y_front = max(y_base + 1.8, float(track.y[tidx]) + 2.2)
            bowl_h = max(6.5, max_h - 3.2)

            def top_bowl_y(x, z, dm=v0, ds=span_v, yf=y_front, bh=bowl_h):
                vv = np.asarray(x, float) * back2[0] + np.asarray(z, float) * back2[1]
                frac = np.clip((vv - dm) / ds, 0.0, 1.0)
                return yf + frac * bh

            _extrude_poly(
                bucket, 'Austria_Concrete', None, g,
                lambda x, z, yb=y_bot: np.full_like(np.asarray(x, float), yb),
                top_bowl_y, uv_tile_u=10.0, uv_tile_v=8.0,
                col_bot=[0.74, 0.74, 0.76, 1.0], col_top=[0.96, 0.96, 0.98, 1.0],
            )

            n_tiers = max(6, min(14, int(round(span_v / 1.65))))
            td = span_v / n_tiers
            trise = bowl_h / n_tiers
            nrm_crowd = np.array([to_tr[0], 0.18, to_tr[1]])
            nrm_crowd /= np.linalg.norm(nrm_crowd)
            nrm_front = np.array([to_tr[0], 0.0, to_tr[1]])

            for t in range(n_tiers):
                va = v0 + t * td
                vb = va + td
                y_tread = y_front + (t + 0.5) * trise

                strip_poly = Polygon([
                    along2 * (u0 - 2.0) + back2 * va,
                    along2 * (u1 + 2.0) + back2 * va,
                    along2 * (u1 + 2.0) + back2 * vb,
                    along2 * (u0 - 2.0) + back2 * vb,
                ])
                tier_g = g.intersection(strip_poly).buffer(0)
                if not tier_g.is_empty and tier_g.area >= 2.0:
                    polygon_flat(bucket, 'Austria_GrandstandSeats', tier_g,
                                 lambda x, z, yt=y_tread: np.full_like(np.asarray(x, float), yt), 4.5)

                scan_riser = LineString([along2 * (u0 - 1.5) + back2 * va, along2 * (u1 + 1.5) + back2 * va]).intersection(g)
                y_riser_bot = y_front - 0.15 if t == 0 else (y_front + (t - 0.5) * trise - 0.08)
                h_riser = max(0.35, y_tread - y_riser_bot + 0.04)
                for r_coords in _extract_intervals(scan_riser):
                    pa_r, pb_r = np.array(r_coords[0]), np.array(r_coords[-1])
                    L_r = float(np.linalg.norm(pb_r - pa_r))
                    if L_r < 0.8:
                        continue
                    _add_upright_quad(
                        bucket, 'Austria_Concrete',
                        [pa_r[0], y_riser_bot, pa_r[1]], [pb_r[0], y_riser_bot, pb_r[1]],
                        h_riser, nrm_front, 0.0, L_r / 8.0, 1.0, 0.0,
                        col_bot=[0.80, 0.80, 0.82, 1.0], col_top=[0.96, 0.96, 0.98, 1.0],
                    )

                sub_rows = ((va + 0.28 * td, -0.04, 0.0), (va + 0.56 * td, 0.18, 0.04), (va + 0.84 * td, 0.40, 0.07))
                for sub_v, sub_dy, sub_dark in sub_rows:
                    scan = LineString([along2 * (u0 - 1.0) + back2 * sub_v, along2 * (u1 + 1.0) + back2 * sub_v]).intersection(g)
                    for seg_coords in _extract_intervals(scan):
                        p_a = np.array(seg_coords[0])
                        p_b = np.array(seg_coords[-1])
                        d_vec = p_b - p_a
                        L_seg = float(np.linalg.norm(d_vec))
                        if L_seg < 1.4:
                            continue
                        dir_u = d_vec / L_seg
                        cur = 0.4
                        while cur + 1.1 <= L_seg - 0.4:
                            blk_len = min(float(rng.uniform(1.45, 2.05)), (L_seg - 0.4) - cur)
                            if blk_len < 1.1:
                                break
                            c_start = p_a + dir_u * cur
                            c_end = p_a + dir_u * (cur + blk_len)
                            pl = np.array([c_start[0], y_tread + sub_dy, c_start[1]])
                            pr = np.array([c_end[0], y_tread + sub_dy, c_end[1]])
                            row_idx = int(rng.integers(0, len(CROWD_V_BANDS)))
                            v_top, v_bot = CROWD_V_BANDS[row_idx]
                            u_off = float(rng.uniform(0.0, 0.5))
                            u_span = blk_len / 18.0
                            shade = max(0.45, 0.92 - 0.34 * (t / max(1, n_tiers - 1)) - sub_dark)
                            tint = float(rng.uniform(0.92, 1.04)) * shade
                            _add_upright_quad(
                                bucket, 'Austria_P2Crowd', pl, pr, 1.62, nrm_crowd,
                                u_off, u_off + u_span, v_bot, v_top,
                                col_bot=[tint * 0.82, tint * 0.82, tint * 0.84, 0.0],
                                col_top=[tint, tint, tint, 1.0],
                            )
                            cur += blk_len + (0.28 if rng.random() < 0.22 else 0.05)

            scan_f = LineString([along2 * (u0 - 1.0) + back2 * (v0 + 0.50), along2 * (u1 + 1.0) + back2 * (v0 + 0.50)]).intersection(g)
            for seg_coords in _extract_intervals(scan_f):
                p_a = np.array(seg_coords[0])
                p_b = np.array(seg_coords[-1])
                L_seg = float(np.linalg.norm(p_b - p_a))
                if L_seg < 3.0:
                    continue
                dir_u = (p_b - p_a) / L_seg
                _add_upright_quad(
                    bucket, 'Austria_Concrete',
                    [p_a[0] + to_tr[0] * 0.15, y_front - 0.10, p_a[1] + to_tr[1] * 0.15],
                    [p_b[0] + to_tr[0] * 0.15, y_front - 0.10, p_b[1] + to_tr[1] * 0.15],
                    1.05, nrm_front, 0.0, L_seg / 8.0, 1.0, 0.0,
                )
                _add_upright_quad(
                    bucket, 'Austria_LmRedAccent',
                    [p_a[0] + to_tr[0] * 0.18, y_front + 0.78, p_a[1] + to_tr[1] * 0.18],
                    [p_b[0] + to_tr[0] * 0.18, y_front + 0.78, p_b[1] + to_tr[1] * 0.18],
                    0.18, nrm_front, 0.0, 1.0, 1.0, 0.0,
                )
                _beam(bucket, 'Austria_LmDarkSteel',
                      [p_a[0] + to_tr[0] * 0.12, y_front + 1.12, p_a[1] + to_tr[1] * 0.12],
                      [p_b[0] + to_tr[0] * 0.12, y_front + 1.12, p_b[1] + to_tr[1] * 0.12],
                      0.10, 0.10)
                for p_s in np.arange(0.0, L_seg + 0.01, max(4.0, L_seg / max(2, int(round(L_seg / 6.0))))):
                    ps = p_a + dir_u * min(p_s, L_seg) + to_tr * 0.12
                    _beam(bucket, 'Austria_LmDarkSteel', [ps[0], y_front + 0.90, ps[1]], [ps[0], y_front + 1.16, ps[1]], 0.09, 0.09)

                cur = 0.5
                while cur + 5.5 <= L_seg:
                    w_b = min(6.0, L_seg - cur)
                    if w_b < 4.0:
                        break
                    pa = np.array([p_a[0] + dir_u[0] * cur + to_tr[0] * 0.22, y_front - 0.95,
                                   p_a[1] + dir_u[1] * cur + to_tr[1] * 0.22])
                    pb = np.array([p_a[0] + dir_u[0] * (cur + w_b) + to_tr[0] * 0.22, y_front - 0.95,
                                   p_a[1] + dir_u[1] * (cur + w_b) + to_tr[1] * 0.22])
                    r_ban = banner_i % 8
                    _add_upright_quad(bucket, 'Austria_Banner', pa, pb, 0.85, nrm_front,
                                      0.0, 1.0, (r_ban + 1) / 8.0, r_ban / 8.0)
                    banner_i += 1
                    cur += w_b + 0.3

            scan_b = LineString([along2 * (u0 - 1.0) + back2 * (v1 - 0.55), along2 * (u1 + 1.0) + back2 * (v1 - 0.55)]).intersection(g)
            nrm_back = np.array([back2[0], 0.0, back2[1]])
            for seg_coords in _extract_intervals(scan_b):
                p_a, p_b = np.array(seg_coords[0]), np.array(seg_coords[-1])
                L_b = float(np.linalg.norm(p_b - p_a))
                if L_b < 2.0:
                    continue
                yb_w = y_front + bowl_h - 0.35
                _add_upright_quad(bucket, 'Austria_Concrete', [p_a[0], yb_w, p_a[1]], [p_b[0], yb_w, p_b[1]],
                                  2.55, nrm_front, 0.0, L_b / 8.0, 1.0, 0.0)
                _add_upright_quad(bucket, 'Austria_Concrete',
                                  [p_a[0] + back2[0] * 0.22, yb_w, p_a[1] + back2[1] * 0.22],
                                  [p_b[0] + back2[0] * 0.22, yb_w, p_b[1] + back2[1] * 0.22],
                                  2.55, nrm_back, 0.0, L_b / 8.0, 1.0, 0.0)
                _beam(bucket, 'Austria_LmDarkSteel',
                      [p_a[0] + back2[0] * 0.11, yb_w + 2.55, p_a[1] + back2[1] * 0.11],
                      [p_b[0] + back2[0] * 0.11, yb_w + 2.55, p_b[1] + back2[1] * 0.11],
                      0.26, 0.16)

            def roof_y(x, z, dm=v0, ds=span_v, yf=y_front, bh=bowl_h):
                vv = np.asarray(x, float) * back2[0] + np.asarray(z, float) * back2[1]
                frac = np.clip((vv - dm) / ds, 0.0, 1.0)
                return yf + bh + 4.4 + 1.6 * np.sin(frac * math.pi)

            canopy_mat = 'Austria_WingSilver' if ('Start/Ziel' in label or 'Steiermark' in label) else 'Austria_CanopyDark'
            canopy_poly = g.buffer(2.2, join_style=2).difference(safe_cut).buffer(0)
            if not canopy_poly.is_empty:
                _extrude_poly(
                    bucket, canopy_mat, canopy_mat, canopy_poly,
                    lambda x, z, fn=roof_y: fn(x, z) - 0.48,
                    roof_y, uv_tile_u=14.0, uv_tile_v=8.0, roof_tile=12.0,
                )
                polygon_flat(bucket, canopy_mat, canopy_poly,
                             lambda x, z, fn=roof_y: fn(x, z) - 0.48, 12.0)

            n_ribs = max(3, int(round(span_u / 14.0)) + 1)
            for ir in range(n_ribs):
                uu = u0 + span_u * (ir + 0.5) / n_ribs
                rib_line = LineString([along2 * uu + back2 * (v0 - 3.0), along2 * uu + back2 * (v1 + 3.0)]).intersection(g)
                ivs = _extract_intervals(rib_line)
                if not ivs:
                    continue
                q_front, q_rear = np.array(ivs[0][0]), np.array(ivs[-1][-1])
                if np.dot(q_rear - q_front, back2) < 0:
                    q_front, q_rear = q_rear, q_front
                yb_r = float(city.terrain_height(np.array([q_rear[0]]), np.array([q_rear[1]]))[0]) - 3.5
                yt_r = float(roof_y(np.array([q_rear[0]]), np.array([q_rear[1]]))[0])
                yt_f = float(roof_y(np.array([q_front[0]]), np.array([q_front[1]]))[0])
                p_col_bot = np.array([q_rear[0], yb_r, q_rear[1]])
                p_col_top = np.array([q_rear[0], yt_r + 0.25, q_rear[1]])
                p_front_tip = np.array([q_front[0], yt_f - 0.15, q_front[1]])
                _beam(bucket, 'Austria_P2StandFrame', p_col_bot, p_col_top, 0.72, 0.72)
                p_brace_mid = 0.68 * p_col_bot + 0.32 * p_col_top + np.array([back2[0] * 1.2, 0.0, back2[1] * 1.2])
                _beam(bucket, 'Austria_LmDarkSteel', p_brace_mid, 0.55 * p_col_top + 0.45 * p_front_tip - [0, 0.35, 0], 0.42, 0.42)
                _beam(bucket, 'Austria_LmDarkSteel', p_col_top - [0, 0.2, 0], p_front_tip, 0.48, 0.75)

            built += 1

    city.grandstand_union = unary_union(gs_polys).buffer(0) if gs_polys else Polygon()
    city.sightline_union = unary_union(sight_polys).buffer(0) if sight_polys else Polygon()
    return built


def _build_wing_pit_complex_and_paddock(city, track, bucket, boxes=None):
    """Build 12-module Futuristic 'Wing' F1 Pit Complex, Race Control Bridge Tower & Paddock Team Transporters."""
    n = track.n
    lat_front = -22.8
    depth = pit.GARAGE_D
    h1, h2 = 5.0, 8.6

    n_mods = 12
    u_start = 4065
    u_end = n + 190
    u_edges = np.linspace(u_start, u_end, n_mods + 1)

    for m_k in range(n_mods):
        ua = int(round(u_edges[m_k]))
        ub = int(round(u_edges[m_k + 1]))
        uc = int(round(0.5 * (ua + ub)))
        ia, ib, ic = ua % n, ub % n, uc % n

        fa, la = track.fwd[ic], track.left[ic]
        inw = np.array([la[0], 0.0, la[1]])
        outw = -inw
        fwd3 = np.array([fa[0], 0.0, fa[1]])
        yaw = math.atan2(fa[0], fa[1])

        ya, yb, yc = float(track.y[ia]), float(track.y[ib]), float(track.y[ic])
        y_bot_min = min(ya, yb, yc) - 4.5

        A = np.array([track.xz[ia, 0] + la[0] * lat_front, ya, track.xz[ia, 1] + la[1] * lat_front])
        B = np.array([track.xz[ib, 0] + la[0] * lat_front, yb, track.xz[ib, 1] + la[1] * lat_front])
        C_back = B + outw * depth
        D_back = A + outw * depth

        _add_upright_quad(bucket, 'Austria_PitGarage', B - [0, 1.5, 0], A - [0, 1.5, 0], h1 + 1.5, inw, 0.0, 1.0, 1.0, 0.0)
        box(bucket, 'Austria_LmWhiteSteel', A - [0, 1.5, 0] + inw * 0.25, (0.55, h1 + 1.5, 0.55), yaw=yaw, faces='all')

        H_tot = h1 + h2
        _add_upright_quad(bucket, 'Austria_BldGlass', [C_back[0], y_bot_min, C_back[2]],
                          [D_back[0], y_bot_min, D_back[2]], (yc + H_tot) - y_bot_min, outw, 0.0, 2.0, 1.4, 0.0)
        for P1, P2, n_end in ((D_back, A, -fwd3), (B, C_back, fwd3)):
            _add_upright_quad(bucket, 'Austria_FacadeModern', [P1[0], y_bot_min, P1[2]],
                              [P2[0], y_bot_min, P2[2]], (yc + H_tot) - y_bot_min, n_end, 0.0, 2.0, 1.2, 0.0)

        cant = 2.8
        A2 = A + inw * cant + [0, h1, 0]
        B2 = B + inw * cant + [0, h1, 0]
        bucket.add('Austria_FacadeModern', [A + [0, h1, 0], B + [0, h1, 0], B2, A2],
                   [[0, -1, 0]] * 4, [(0, 0), (2, 0), (2, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)])
        _add_upright_quad(bucket, 'Austria_BldGlass', B2, A2, h2, inw, 0.0, 2.2, 1.0, 0.0)

        # Level 2-3 Paddock Club Balcony Handrails + Vertical Glazing Mullions + Pit-Lane Air-Hose Gantries
        for h_rail in (h1 + 1.05, h1 + 4.35):
            _beam(bucket, 'Austria_LmDarkSteel', A2 + inw * 0.14 + [0, h_rail - h1, 0],
                  B2 + inw * 0.14 + [0, h_rail - h1, 0], 0.08, 0.08)
        for fr_m in np.linspace(0.12, 0.88, 5):
            pm_f = A2 * (1.0 - fr_m) + B2 * fr_m + inw * 0.06
            _beam(bucket, 'Austria_LmWhiteSteel', pm_f, pm_f + [0, h2, 0], 0.14, 0.14)
        for fr_g in (0.25, 0.75):
            pg_a = A * (1.0 - fr_g) + B * fr_g + [0, h1 - 0.35, 0]
            _beam(bucket, 'Austria_LmDarkSteel', pg_a, pg_a + inw * 2.45, 0.10, 0.10)
            box(bucket, 'Austria_LmRedAccent', pg_a + inw * 2.45 - [0, 0.12, 0], (0.20, 0.24, 0.20), yaw=yaw, faces='all')

        # Signature Sweeping Aerodynamic F1 'Wing' Roof Canopy (brushed aluminum camber wing + angled V-struts + red endplates)
        R_f1 = A2 + inw * 5.2 + [0, h2 - 0.25, 0]
        R_f2 = B2 + inw * 5.2 + [0, h2 - 0.25, 0]
        R_c1 = 0.5 * (A2 + D_back) + [0, H_tot + 2.2, 0]
        R_c2 = 0.5 * (B2 + C_back) + [0, H_tot + 2.2, 0]
        R_b1 = D_back + outw * 5.5 + [0, H_tot + 0.8, 0]
        R_b2 = C_back + outw * 5.5 + [0, H_tot + 0.8, 0]
        for q_pts in ([R_f1, R_f2, R_c2, R_c1], [R_c1, R_c2, R_b2, R_b1]):
            n_w = np.cross(q_pts[1] - q_pts[0], q_pts[3] - q_pts[0])
            if n_w[1] < 0:
                n_w = -n_w
            n_w /= max(float(np.linalg.norm(n_w)), 1e-6)
            bucket.add('Austria_WingSilver', q_pts, [n_w] * 4,
                       [(0, 0), (2, 0), (2, 2), (0, 2)], [(0, 1, 2), (0, 2, 3)])
        # Crimson aerodynamic wing endplate strip along front & rear leading edges
        _beam(bucket, 'Austria_LmRedAccent', R_f1, R_f2, 0.35, 0.45)
        _beam(bucket, 'Austria_LmRedAccent', R_b1, R_b2, 0.35, 0.45)
        # Wing support V-struts down to upper glass parapet & paddock plaza columns
        _beam(bucket, 'Austria_WingSilver', A2 + [0, h2, 0], R_f1, 0.26, 0.26)
        _beam(bucket, 'Austria_WingSilver', D_back + [0, H_tot, 0], R_b1, 0.26, 0.26)
        rb = (m_k * 3) % 8
        _add_upright_quad(bucket, 'Austria_Banner', R_f2 + [0, 0.22, 0], R_f1 + [0, 0.22, 0], 1.05, inw,
                          0.0, 1.0, (rb + 1) / 8.0, rb / 8.0)

        if m_k == 7:
            c_rc = 0.5 * (A2 + B2) + outw * 8.0 + [0, h2 + 1.2, 0]
            box(bucket, 'Austria_FacadeModern', c_rc - [0, 0.5, 0], (16.0, 9.5, 14.0), yaw=yaw, faces='all')
            box(bucket, 'Austria_BldGlass', c_rc + [0, 4.0, 0], (15.2, 4.2, 13.4), yaw=yaw, faces='all')
            box(bucket, 'Austria_WingSilver', c_rc + [0, 3.6, 0], (16.8, 0.40, 14.8), yaw=yaw, faces='all')
            box(bucket, 'Austria_LmRedAccent', c_rc + [0, 8.2, 0], (16.4, 0.65, 14.4), yaw=yaw, faces='all')
            box(bucket, 'Austria_Concrete', c_rc + [0, 8.85, 0], (16.6, 0.55, 14.6), yaw=yaw, faces='all')
            for s_ant in (-4.8, 4.8):
                pa_m = c_rc + fwd3 * s_ant + [0, 9.4, 0]
                _beam(bucket, 'Austria_LmDarkSteel', pa_m, pa_m + [0, 5.4, 0], 0.14, 0.14)

    # F1 Paddock Team Transporters inside Paddock Plaza
    rng_t = np.random.default_rng(771)
    for row_lat in (-58.0, -74.0):
        for tk in range(8):
            s_tk = (4075 + tk * 34) % n
            f_t, l_t = track.fwd[s_tk], track.left[s_tk]
            px = float(track.xz[s_tk, 0] + l_t[0] * row_lat)
            pz = float(track.xz[s_tk, 1] + l_t[1] * row_lat)
            yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.15
            yaw_t = math.atan2(f_t[0], f_t[1]) + (0.0 if row_lat == -58.0 else math.pi)
            box(bucket, 'Austria_LmDarkSteel', (px, yg, pz), (2.5, 0.95, 13.8), yaw=yaw_t, faces='all')
            lv = int(rng_t.integers(0, 4))
            box(bucket, 'Austria_LmWhiteSteel', (px, yg + 0.90, pz), (2.55, 2.95, 13.8), yaw=yaw_t, faces='all')
            v_top, v_bot = lv / 4.0, (lv + 1) / 4.0
            for sgn_l in (+1.0, -1.0):
                nl = np.array([l_t[0] * sgn_l, 0.0, l_t[1] * sgn_l])
                ctr = np.array([px + nl[0] * 1.30, yg + 0.95, pz + nl[2] * 1.30])
                r_q = np.cross(nl, np.array([0.0, 1.0, 0.0]))
                _add_upright_quad(bucket, 'Austria_TruckLivery', ctr - r_q * 6.8, ctr + r_q * 6.8, 2.85,
                                  nl, 0.0, 1.0, v_bot, v_top)


def _build_bull_sculpture(city, bucket):
    """Build iconic Giant Rearing Metallic Crimson Bull & Sweeping Aluminum Arch Sculpture at (-310.4, 359.7)."""
    bx, bz = BULL_POS_XZ
    angles = np.linspace(0.0, 2.0 * math.pi, 13)[:-1]
    plaza_poly = Polygon([(bx + 12.5 * math.cos(a), bz + 12.5 * math.sin(a)) for a in angles])
    y_min, y_max = city.ground_at_polygon(plaza_poly, step=6.0)
    y_p = y_max + 0.45

    _extrude_poly(
        bucket, 'Austria_Concrete', 'Austria_Concrete', plaza_poly,
        lambda x, z, yb=y_min - 4.5: np.full_like(np.asarray(x, float), yb),
        lambda x, z, yt=y_p: np.full_like(np.asarray(x, float), yt),
        uv_tile_u=8.0, uv_tile_v=6.0, roof_tile=6.0,
    )
    city.landmark_union = Point(bx, bz).buffer(18.0)

    # Local basis facing SE toward Start/Finish & T1
    yaw = math.radians(135.0)
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    right = np.array([fwd[2], 0.0, -fwd[0]])
    up = np.array([0.0, 1.0, 0.0])

    def W(f_off, r_off, u_off):
        return np.array([bx, y_p, bz]) + fwd * f_off + right * r_off + up * u_off

    # 1. Sweeping Brushed-Aluminum Ring Arch (~22 m wide x 15 m tall)
    arch_pts = []
    for t in np.linspace(-1.0, 1.0, 21):
        ang = t * (math.pi * 0.48)
        r_a = 10.8 * math.sin(ang)
        u_a = 15.2 * math.cos(ang)
        f_a = 2.6 * math.cos(ang) - 1.5
        arch_pts.append(W(f_a, r_a, max(0.0, u_a)))
    for k in range(len(arch_pts) - 1):
        _beam(bucket, 'Austria_WingSilver', arch_pts[k], arch_pts[k + 1], 0.85, 1.15)
    for sgn_p in (-1.0, +1.0):
        box(bucket, 'Austria_Concrete', W(-1.5, sgn_p * 10.5, -0.2), (2.2, 1.4, 2.2), yaw=yaw, faces='all')

    # 2. Giant Rearing Metallic Crimson Bull with Aluminum Structural Ribs (~16 m long x 12 m high)
    # Planted Hindlegs & Rear Haunches
    for sgn_h in (-0.85, 0.85):
        _beam(bucket, 'Austria_BullCrimson', W(-5.2, sgn_h, 0.0), W(-4.3, sgn_h * 0.9, 2.4), 0.95, 1.05)
        _beam(bucket, 'Austria_BullCrimson', W(-4.3, sgn_h * 0.9, 2.4), W(-3.4, sgn_h * 0.65, 4.6), 1.25, 1.35)
    # Rising Muscular Spine & Barrel Chest (crimson armor + silver biomimetic skeletal ribs)
    spine = [W(-3.4, 0.0, 4.8), W(-1.4, 0.0, 6.4), W(1.0, 0.0, 8.2), W(3.4, 0.0, 9.6)]
    widths = [2.2, 2.7, 3.0, 2.5]
    heights = [2.1, 2.7, 3.0, 2.3]
    for k in range(len(spine) - 1):
        _beam(bucket, 'Austria_BullCrimson', spine[k], spine[k + 1], widths[k], heights[k])
        mid_s = 0.5 * (spine[k] + spine[k + 1])
        # Biomimetic aluminum skeletal rib hoops
        _beam(bucket, 'Austria_WingSilver', mid_s - right * (widths[k] * 0.54) - up * 0.3,
              mid_s + right * (widths[k] * 0.54) - up * 0.3, 0.34, heights[k] * 1.04)

    # Massive Neck, Lowered Charging Head & Snout
    _beam(bucket, 'Austria_BullCrimson', W(3.1, 0.0, 9.5), W(5.2, 0.0, 10.6), 2.1, 2.2)
    _beam(bucket, 'Austria_BullCrimson', W(5.0, 0.0, 10.6), W(6.8, 0.0, 9.5), 1.55, 1.55)
    _beam(bucket, 'Austria_BullCrimson', W(6.6, 0.0, 9.5), W(7.7, 0.0, 8.8), 1.05, 0.95)

    # Sweeping Iconic Horns (~5 m wingspan!)
    for sgn_hn in (-1.0, +1.0):
        _beam(bucket, 'Austria_WingSilver', W(5.6, sgn_hn * 0.55, 10.6), W(6.2, sgn_hn * 1.75, 11.4), 0.42, 0.42)
        _beam(bucket, 'Austria_BullCrimson', W(6.2, sgn_hn * 1.75, 11.4), W(7.2, sgn_hn * 2.55, 12.2), 0.30, 0.30)

    # Dynamic Kicking Forelegs & Arched Tail
    for sgn_f, ext in ((-1.05, 1.0), (1.05, 0.5)):
        _beam(bucket, 'Austria_BullCrimson', W(1.8, sgn_f, 7.6), W(3.8 + ext * 1.2, sgn_f * 1.1, 6.2 + ext * 0.6), 0.85, 0.90)
        _beam(bucket, 'Austria_BullCrimson', W(3.8 + ext * 1.2, sgn_f * 1.1, 6.2 + ext * 0.6), W(5.2 + ext * 1.4, sgn_f * 0.9, 5.2 + ext * 0.9), 0.58, 0.58)
    _beam(bucket, 'Austria_BullCrimson', W(-3.6, 0.0, 5.0), W(-5.6, 0.2, 6.6), 0.35, 0.35)
    _beam(bucket, 'Austria_BullCrimson', W(-5.6, 0.2, 6.6), W(-6.8, -0.1, 7.6), 0.24, 0.24)

    # Perimeter Ground Uplight Bollards
    for ang_u in np.linspace(0.0, 2.0 * math.pi, 9)[:-1]:
        px_u, pz_u = bx + 9.2 * math.cos(ang_u), bz + 9.2 * math.sin(ang_u)
        box(bucket, 'Austria_LmDarkSteel', (px_u, y_p, pz_u), (0.35, 0.75, 0.35), yaw=ang_u, faces='no_bottom')
        box(bucket, 'Austria_LampHead', (px_u, y_p + 0.75, pz_u), (0.30, 0.14, 0.30), yaw=ang_u, faces='all')


def build_landmarks(city, track, bucket, boxes=None):
    n_gs = _build_grandstands(city, track, bucket)
    _build_wing_pit_complex_and_paddock(city, track, bucket, boxes=boxes)
    _build_bull_sculpture(city, bucket)
    return dict(grandstands=n_gs, landmarks_tris=bucket.triangle_count())
