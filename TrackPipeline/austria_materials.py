"""Red Bull Ring / Austria Grand Prix Circuit (AustriaCircuit, Spielberg) material contract.

Roles (F1ImportedCircuitDefinition):
  road    = drivable track surface & Austrian red-white-red kerbs (Road collider + track limits)
  ground  = runoff, Austrian red-white stripes, yellow deterrent kerbs, Alpine gravel traps, pit lane, meadow grass, spruce forest floor, concrete
  barrier = armco guardrails, concrete barriers, tyre/Tecpro walls (Barrier collider)
  ignore  = visual-only Wing building, Bull sculpture, grandstands, canopies, fences, banners, trees, stream water, trucks, backdrop

Strict substring hygiene:
  - Never put 'road' inside kerb or barrier material names
  - Never put 'stone' inside foliage/bark material names
  - Explicitly list Austria_StreetAsphalt in groundMaterials
  - Never put 'fia' or third-party trademarks inside any material name
  - Every texture > 1024 px includes '_2k' (max 2048 px)
"""

MATERIALS = {
    # Track & ground
    'Austria_Asphalt': dict(base='srgb_austria_track_asphalt.png', normal='linear_austria_asphalt_n.png', roughness=0.84, role='road'),
    'Austria_Kerb': dict(base='srgb_austria_kerb.png', normal=None, roughness=0.58, role='road'),
    'Austria_SausageKerb': dict(base='srgb_austria_sausage_kerb.png', roughness=0.52, role='ground'),
    'Austria_PitLane': dict(base='srgb_austria_pit_asphalt.png', normal='linear_austria_asphalt_n.png', roughness=0.84, role='ground', tile=6.0),
    'Austria_PitDecals': dict(base='srgb_austria_pitdecals.png', alpha='BLEND', roughness=0.72, role='ignore'),
    'Austria_RunOff': dict(base='srgb_austria_runoff_dark.png', normal='linear_austria_asphalt_n.png', roughness=0.82, role='ground', tile=8.0),
    'Austria_RunOffStripe': dict(base='srgb_austria_runoff_stripe.png', normal='linear_austria_asphalt_n.png', roughness=0.80, role='ground', tile=4.0),
    'Austria_Gravel': dict(base='srgb_austria_gravel.png', normal='linear_austria_gravel_n.png', roughness=0.95, role='ground', tile=6.0),
    'Austria_StreetAsphalt': dict(base='srgb_austria_street_asphalt.png', normal='linear_austria_asphalt_n.png', roughness=0.86, role='ground', tile=6.0),
    'Austria_Concrete': dict(base='srgb_austria_concrete.png', normal='linear_austria_pavement_n.png', roughness=0.88, role='ground', tile=6.0),
    'Austria_Pavement': dict(base='srgb_austria_pavement.png', normal='linear_austria_pavement_n.png', roughness=0.82, role='ground', tile=4.0),
    'Austria_Grass': dict(base='srgb_austria_grass.png', normal='linear_austria_grass_n.png', roughness=0.92, role='ground', tile=8.0),
    'Austria_ForestFloor': dict(base='srgb_austria_forest_floor.png', normal='linear_austria_forest_floor_n.png', roughness=0.94, role='ground', tile=12.0),
    'Austria_StartLine': dict(base='srgb_austria_startline.png', roughness=0.68, role='ignore'),
    'Austria_PropGridMarks': dict(base='srgb_austria_grid_marks.png', alpha='BLEND', roughness=0.72, role='ignore'),

    # Schönbergbach alpine creek & ponds
    'Austria_Water': dict(base='srgb_austria_water.png', normal='linear_austria_water_n.png', color=(1, 1, 1, 1), metallic=0.0, roughness=0.08, role='ignore', tile=18.0),

    # Barriers & catch fences
    'Austria_ConcreteBarrier': dict(base='srgb_austria_barrier_concrete.png', roughness=0.85, role='barrier'),
    'Austria_Armco': dict(base='srgb_austria_armco.png', metallic=0.72, roughness=0.38, role='barrier'),
    'Austria_Tyres': dict(base='srgb_austria_block_barrier.png', roughness=0.84, role='barrier'),
    'Austria_BarrierPost': dict(base=None, color=(0.56, 0.58, 0.61, 1.0), metallic=0.74, roughness=0.44, role='ignore'),
    'Austria_FencePost': dict(base=None, color=(0.16, 0.17, 0.19, 1.0), metallic=0.40, roughness=0.56, role='ignore'),
    'Austria_Fence': dict(base='srgb_austria_fence.png', metallic=0.58, roughness=0.48, alpha='MASK', cutoff=0.5, double=True, role='ignore'),
    'Austria_Banner': dict(base='srgb_austria_banners.png', roughness=0.60, double=False, role='ignore'),
    'Austria_BannerBack': dict(base=None, color=(0.13, 0.14, 0.16, 1.0), metallic=0.35, roughness=0.55, role='ignore'),
    'Austria_BridgeBanner': dict(base='srgb_austria_bridge_banners.png', roughness=0.58, role='ignore'),

    # Pit complex & trackside micro-props
    'Austria_PitGarage': dict(base='srgb_austria_pit_garage_2k.png', normal='linear_austria_pit_garage_n_2k.png', roughness=0.64, role='ignore'),
    'Austria_PitAttenuator': dict(base='srgb_austria_pit_attenuator.png', roughness=0.65, role='ignore'),
    'Austria_PitSign80': dict(base='srgb_austria_pit_sign_80.png', roughness=0.55, role='ignore'),
    'Austria_TrackKit': dict(base='srgb_austria_trackkit.png', roughness=0.62, role='ignore'),
    'Austria_BrakeBoard': dict(base='srgb_austria_brake_boards.png', roughness=0.60, role='ignore'),
    'Austria_PropVideoScreen': dict(base='srgb_austria_video_screen.png', emissive=(0.85, 0.90, 1.0), roughness=0.25, role='ignore'),
    'Austria_PropFlagPanel': dict(base='srgb_austria_flag_panel.png', emissive=(0.35, 1.0, 0.45), roughness=0.25, role='ignore'),
    'Austria_PropPitStand': dict(base='srgb_austria_pit_stand.png', roughness=0.45, role='ignore'),
    'Austria_LeaderTower': dict(base='srgb_austria_leader_tower.png', emissive=(0.88, 0.92, 1.0), roughness=0.24, role='ignore'),

    # Buildings, Styrian Alpine Chalets, Wing Canopy, Bull Sculpture, Crowds & Grandstands
    'Austria_FacadeTrim': dict(base='srgb_austria_facade_trim_2k.png', normal='linear_austria_facade_trim_n_2k.png', roughness=0.72, role='ignore'),
    'Austria_FacadeModern': dict(base='srgb_austria_facade_modern_2k.png', normal='linear_austria_facade_modern_n_2k.png', roughness=0.66, role='ignore'),
    'Austria_ChaletWall': dict(base='srgb_austria_chalet_2k.png', normal='linear_austria_chalet_n_2k.png', roughness=0.78, role='ignore'),
    'Austria_TileRoof': dict(base='srgb_austria_tile_roof.png', normal='linear_austria_tile_roof_n.png', roughness=0.74, role='ignore'),
    'Austria_SlateRoof': dict(base='srgb_austria_slate_roof.png', normal='linear_austria_slate_roof_n.png', roughness=0.76, role='ignore'),
    'Austria_RoofMembrane': dict(base='srgb_austria_roof_membrane.png', normal='linear_austria_roof_membrane_n.png', roughness=0.84, role='ignore'),
    'Austria_WingSilver': dict(base=None, color=(0.82, 0.85, 0.89, 1.0), metallic=0.78, roughness=0.26, double=True, role='ignore'),
    'Austria_BullCrimson': dict(base=None, color=(0.76, 0.08, 0.12, 1.0), metallic=0.68, roughness=0.28, role='ignore'),
    'Austria_BldGlass': dict(base='srgb_austria_tower_glass.png', normal='linear_austria_tower_glass_n.png', metallic=0.48, roughness=0.16, role='ignore'),
    'Austria_GrandstandSeats': dict(base='srgb_austria_grandstand_seats.png', roughness=0.78, role='ignore'),
    'Austria_P2Crowd': dict(base='srgb_austria_crowd_2k.png', alpha='MASK', cutoff=0.48, double=True, roughness=0.88, role='ignore'),
    'Austria_P2StandFrame': dict(base=None, color=(0.78, 0.80, 0.84, 1.0), metallic=0.45, roughness=0.42, role='ignore'),
    'Austria_CanopyDark': dict(base='srgb_austria_roof_membrane.png', normal='linear_austria_roof_membrane_n.png', color=(0.24, 0.26, 0.30, 1.0), metallic=0.18, roughness=0.48, double=True, role='ignore'),

    # Landmarks & Paddock Team Transporters
    'Austria_LmWhiteSteel': dict(base=None, color=(0.88, 0.89, 0.91, 1.0), metallic=0.35, roughness=0.38, role='ignore'),
    'Austria_LmDarkSteel': dict(base=None, color=(0.14, 0.16, 0.19, 1.0), metallic=0.55, roughness=0.42, role='ignore'),
    'Austria_LmRedAccent': dict(base=None, color=(0.78, 0.11, 0.14, 1.0), metallic=0.30, roughness=0.34, role='ignore'),
    'Austria_LampHead': dict(base=None, color=(1.0, 0.97, 0.88, 1.0), emissive=(1.0, 0.94, 0.80), roughness=0.25, role='ignore'),
    'Austria_StartLight': dict(base=None, color=(0.95, 0.14, 0.14, 1.0), emissive=(0.95, 0.14, 0.14), roughness=0.25, role='ignore'),
    'Austria_TruckLivery': dict(base='srgb_austria_truck_livery.png', roughness=0.38, metallic=0.15, role='ignore'),

    # Styrian Alpine spruce/broadleaf trees & mountain horizon backdrop
    'Austria_VegFoliage': dict(base='srgb_austria_veg_foliage_2k.png', alpha='MASK', cutoff=0.42, double=True, roughness=0.88, role='ignore'),
    'Austria_VegBark': dict(base='srgb_austria_veg_bark_2k.png', normal='linear_austria_veg_bark_n_2k.png', roughness=0.92, role='ignore'),
    'Austria_BackdropTerrain': dict(base='srgb_austria_backdrop_woods.png', roughness=0.95, role='ignore'),
}
