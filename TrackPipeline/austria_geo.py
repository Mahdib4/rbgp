"""Shared helpers for the Red Bull Ring / Austria Grand Prix Circuit (AustriaCircuit, Spielberg) build from public data.

Local east-north-up tangent plane on the WGS84 ellipsoid, origin at the F1 Start Line
on the main straight (node 13826152421 on way 822592410).
Unity world: x = east, y = up, z = north (metres).
Styrian valley elevations (~675..738 m ASL) are shifted by ELEV_OFFSET = 650.0 m so world Y sits cleanly around +25..+88 m.
"""
import json
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
RESOURCES_CORE = PIPELINE_DIR / 'Resources' / 'tools' / 'core'
if str(RESOURCES_CORE) not in sys.path:
    sys.path.insert(0, str(RESOURCES_CORE))

from monaco_geo_oct10 import Projection, write_json  # noqa: E402

UNITY_PROJECT = PIPELINE_DIR.parent
SOURCE = PIPELINE_DIR / 'SourceData' / 'AustriaCircuit'
OSM_DIR = SOURCE / 'osm'
DEM_NEAR = SOURCE / 'dem_terrarium'
DEM_FAR = SOURCE / 'dem_terrarium_far'
BUILD = SOURCE / 'build'

CIRCUIT_RELATION = 5309181
PIT_WAY = 289111668
PIT_WAYS = (PIT_WAY,)

# Exact F1 Start Line anchor on main straight (node 13826152421 on way 822592410)
ORIGIN_LAT = 47.2200148
ORIGIN_LON = 14.7651982
ELEV_OFFSET = 650.0  # Shift Spielberg ~675..738 m ASL down by 650 m so world Y sits around +25..+88 m


def load_osm(*names):
    """Merge OSM JSON files: returns (nodes {id: (lat, lon, tags)}, ways {id: way}, relations {id: rel})."""
    nodes, ways, rels = {}, {}, {}
    for name in names:
        p = OSM_DIR / name
        if not p.exists():
            continue
        for e in json.loads(p.read_text(encoding='utf-8'))['elements']:
            if e['type'] == 'node':
                old = nodes.get(e['id'])
                tags = e.get('tags') or (old[2] if old else {})
                nodes[e['id']] = (e['lat'], e['lon'], tags)
            elif e['type'] == 'way':
                ways[e['id']] = e
            elif e['type'] == 'relation':
                rels[e['id']] = e
    return nodes, ways, rels


def projection_for(nodes=None):
    return Projection(ORIGIN_LAT, ORIGIN_LON)
