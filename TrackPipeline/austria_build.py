#!/usr/bin/env python3
"""AustriaCircuit (Spielberg) master builder & Unity asset installer.

Usage:
  python austria_build.py [--install] [--pit-boxes path/to/Pits/AustriaCircuit.json] [--out path/to/glb]
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from austria_geo import BUILD, UNITY_PROJECT, load_osm, projection_for, write_json  # noqa: E402
from austria_materials import MATERIALS  # noqa: E402
from austria_track import DEM, Track  # noqa: E402
import austria_trackgeo as trackgeo  # noqa: E402
import austria_pit as pit  # noqa: E402
from austria_city import City  # noqa: E402
import austria_landmarks as lm  # noqa: E402
import austria_props as sp  # noqa: E402
import austria_backdrop as bd  # noqa: E402
from monaco_gltf_oct10 import GLB  # noqa: E402
from monaco_mesh_oct10 import Bucket  # noqa: E402

ASSET_DIR = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'AustriaCircuit'
ROUTE_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes' / 'AustriaCircuit.json'
TEX_DIR = BUILD / 'textures'

POLE_BEHIND_LINE = 6.0
GRID_SPACING = 8.0
GRID_HALF = 2.3
GENERATOR = 'ApexFormula AustriaCircuit Spielberg builder (OSM ODbL / Mapzen Terrarium)'


class AustriaGLB(GLB):
    def __init__(self):
        super().__init__(generator=GENERATOR)
        self.gltf['nodes'][self.root]['name'] = 'AustriaCircuit'


def route_json(track, materials):
    start = (track.length2d - POLE_BEHIND_LINE) % track.length2d
    pts = track.route_points(GRID_SPACING, start)
    i = int(round(start)) % track.n
    fwd = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]], dtype=float)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    roles = {r: sorted(k for k, v in materials.items() if v.get('role') == r)
             for r in ('road', 'ground', 'barrier', 'ignore')}
    if 'Austria_StreetAsphalt' not in roles['ground']:
        roles['ground'].append('Austria_StreetAsphalt')
        roles['ground'].sort()
    apexes = [{'x': a['x'], 'y': a['y'], 'z': a['z']} for a in track.turn_apexes()]
    return {
        'sourceAsset': 'Assets/Models/Circuits/AustriaCircuit/austria_circuit.glb',
        'routePoints': [{'x': round(float(p[0]), 4), 'y': round(float(p[1]), 4), 'z': round(float(p[2]), 4)} for p in pts],
        'gridPosition': {'x': round(float(pts[0][0]), 4), 'y': round(float(pts[0][1]), 4), 'z': round(float(pts[0][2]), 4)},
        'gridForward': {'x': round(float(fwd[0]), 4), 'y': 0.0, 'z': round(float(fwd[2]), 4)},
        'gridSlotSpacing': GRID_SPACING,
        'gridHalfWidth': GRID_HALF,
        'roadNodes': [],
        'groundNodes': [],
        'barrierNodes': [],
        'ignoreNodes': [],
        'roadMaterials': roles['road'],
        'groundMaterials': roles['ground'],
        'barrierMaterials': roles['barrier'],
        'ignoreMaterials': roles['ignore'],
        'turnApexes': apexes,
    }


def atomic_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def add_bucket(glb, group_name, mesh_prefix, bucket):
    grp = glb.group(group_name)
    for tile, parts in bucket.parts():
        m = glb.mesh(f'{mesh_prefix}_{tile}', parts, MATERIALS)
        glb.add(f'{mesh_prefix}_{tile}', m, grp)


def install_files(glb_path, textures, route):
    tex_dst = ASSET_DIR / 'MobileTextures'
    for name in textures:
        atomic_copy(TEX_DIR / name, tex_dst / name)
    atomic_copy(glb_path, ASSET_DIR / 'austria_circuit.glb')
    write_json(ROUTE_PATH, route)
    print(f'installed {ASSET_DIR / "austria_circuit.glb"}, {len(textures)} textures, {ROUTE_PATH}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--install', action='store_true')
    ap.add_argument('--pit-boxes', type=str, default='')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    t0 = time.time()
    osm = load_osm('ways.json', 'multipolygons.json', 'tagged_nodes.json')
    proj = projection_for(osm[0])
    dem = DEM()
    track = Track(dem)
    city = City(osm, proj, dem, track)
    stats = {'pit_stations': pit.write_design(track)}

    boxes_path = args.pit_boxes or (str(BUILD / 'pit_boxes.json') if (BUILD / 'pit_boxes.json').exists() else '')
    boxes = pit.load_boxes(boxes_path) if boxes_path else None

    glb = AustriaGLB()

    # 1. Grounded Spielberg terrain, Schönbergbach alpine creek & ponds, Paddock plaza & access streets
    b_terrain = Bucket(tile=420.0)
    city.build_terrain_and_water(b_terrain)
    add_bucket(glb, 'Terrain', 'Terrain', b_terrain)

    # 2. Outward Styrian chalets & commercial motorsport buildings
    b_bld = Bucket(tile=350.0)
    city.build_buildings(b_bld)
    add_bucket(glb, 'Buildings', 'Building', b_bld)

    # 3. 9+ Terraced Grandstands, Wing 12-module Pit Complex, Giant Crimson Bull & Arch, Team Transporters
    b_lm = Bucket(tile=450.0)
    stats['landmarks'] = lm.build_landmarks(city, track, b_lm, boxes=boxes)
    add_bucket(glb, 'Landmarks', 'Landmark', b_lm)

    # 4. Track, 38 mm beveled kerbs, yellow deterrent kerbs, Austrian runoff stripes, DRS, Grid, Pit & Barriers
    b_track = Bucket(tile=350.0)
    stats['track'] = trackgeo.build(track, b_track, dem, city=city, boxes=boxes)
    add_bucket(glb, 'Track', 'Track', b_track)

    # 5. Start Gantry, 4 Sponsor Bridges, Leader Tower, Floodlights, Brake Boards & Trackside Micro-Props
    b_props = Bucket(tile=320.0)
    stats['bridges'] = sp.place_gantry_and_bridges(city, track, b_props)
    stats['floodlights'], stats['brake_boards'] = sp.place_floodlights_and_boards(city, track, b_props)
    stats['micro_props'] = sp.place_micro_props(city, track, b_props)
    add_bucket(glb, 'Props', 'Prop', b_props)

    # 6. Dense Grounded Styrian Spruce/Pine/Broadleaf Woodland & Undergrowth Shrubs
    stats['trees'] = sp.place_trees(city, track, glb, terrain_bucket=b_terrain)

    # 7. 13 km Seckau Alps 4-Zone Valley-and-Peak Backdrop
    b_back, stats['backdrop'] = bd.build_backdrop(city, proj)
    add_bucket(glb, 'Backdrop', 'Backdrop', b_back)

    tris = sum(glb.gltf['accessors'][p['indices']]['count'] // 3
               for m in glb.gltf['meshes'] for p in m['primitives'])
    stats['meshes'] = len(glb.gltf['meshes'])
    stats['materials'] = len(glb.gltf['materials'])
    stats['triangles'] = int(tris)

    BUILD.mkdir(parents=True, exist_ok=True)
    out_glb = Path(args.out) if args.out else (BUILD / 'austria_circuit.glb')
    stats['glb_bytes'] = glb.save(out_glb)
    route = route_json(track, MATERIALS)
    write_json(BUILD / 'AustriaCircuit.route.json', route)

    used = sorted({img['uri'].split('/')[-1] for img in glb.gltf.get('images', [])})
    missing = [u for u in used if not (TEX_DIR / u).exists()]
    stats['textures'] = len(used)
    stats['missing_textures'] = missing
    stats['seconds'] = round(time.time() - t0, 1)
    write_json(BUILD / 'report.json', stats)

    print(f'BUILD COMPLETE in {stats["seconds"]}s | {tris:,} tris | {stats["materials"]} mats | '
          f'{stats["glb_bytes"] / 1e6:.2f} MB | {len(used)} tex | missing={missing}', flush=True)
    if args.install:
        if missing:
            raise SystemExit(f'Missing textures: {missing}')
        install_files(out_glb, used, route)


if __name__ == '__main__':
    main()
