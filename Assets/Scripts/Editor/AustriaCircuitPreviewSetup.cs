using System;
using System.Collections.Generic;
using System.IO;
using ApexFormula.Circuits;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

namespace ApexFormula.Editor
{
    /// <summary>
    /// Builds and opens the standalone AustriaCircuit (Spielberg GP) preview scene in Assets/Scenes/AustriaCircuit.unity.
    /// Upgrades imported glTFast materials to production ApexFormula URP shaders backed by real .mat assets,
    /// binds Styrian summer Alpine lighting & globals, assigns MeshColliders, and configures 8 camera views.
    /// </summary>
    [InitializeOnLoad]
    public static class AustriaCircuitPreviewSetup
    {
        private const string SceneVersion = "austria-v1.1";
        private const string VersionFile = "Library/AustriaCircuitSceneVersion.txt";

        private const string GlbPath = "Assets/Models/Circuits/AustriaCircuit/austria_circuit.glb";
        private const string ScenePath = "Assets/Scenes/AustriaCircuit.unity";
        private const string SkyboxAssetPath = "Assets/Materials/AustriaAlpineSkybox.mat";
        private const string ProfileAssetPath = "Assets/Settings/AustriaAlpineProfile.asset";
        private const string MatFolderPath = "Assets/Materials/AustriaCircuit";
        private const string RouteJsonPath = "Assets/Resources/ApexFormula/Circuits/Routes/AustriaCircuit.json";
        private const string PitJsonPath = "Assets/Resources/ApexFormula/Circuits/Pits/AustriaCircuit.json";
        private const string MobileTexRoot = "Assets/Models/Circuits/AustriaCircuit/MobileTextures/";
        private const string RoadLayersRoot = "Assets/Resources/ApexFormula/Graphics/RoadLayers/";

        private const float LapLengthMeters = 4297.9f;

        static AustriaCircuitPreviewSetup()
        {
            EditorApplication.delayCall += EnsureInitialPreviewSceneBuilt;
        }

        private static void EnsureInitialPreviewSceneBuilt()
        {
            if (Application.isBatchMode) return;
            if (!File.Exists(GlbPath)) return;

            string current = File.Exists(VersionFile) ? File.ReadAllText(VersionFile).Trim() : "";
            if (current == SceneVersion && File.Exists(ScenePath)) return;

            File.WriteAllText(VersionFile, SceneVersion);
            BuildAndOpenPreviewScene();
        }

        [Serializable]
        private sealed class Vec3Dto
        {
            public float x;
            public float y;
            public float z;
            public Vector3 ToVector3() => new Vector3(x, y, z);
        }

        [Serializable]
        private sealed class RouteRoleData
        {
            public string[] roadMaterials;
            public string[] groundMaterials;
            public string[] barrierMaterials;
            public Vec3Dto[] routePoints;
            public Vec3Dto gridPosition;
            public Vec3Dto gridForward;
            public float gridHalfWidth = 2.3f;
            public float gridSlotSpacing = 8.0f;
        }

        [Serializable]
        private sealed class PitPathData
        {
            public Vec3Dto[] path;
        }

        [MenuItem("ApexFormula/Austria Circuit/Build & Open Preview Scene")]
        public static void BuildAndOpenPreviewScene()
        {
            if (!File.Exists(GlbPath))
            {
                Debug.LogError($"[AustriaCircuit] Missing circuit GLB at '{GlbPath}'. Run austria_build.py --install first.");
                return;
            }

            ConfigureModelImporter(GlbPath);
            ConfigureTextureImporters();
            AssetDatabase.Refresh();

            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(GlbPath);
            if (prefab == null)
            {
                Debug.LogError($"[AustriaCircuit] Could not load GLB prefab at '{GlbPath}'.");
                return;
            }

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var roles = LoadRouteRoles();

            var instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
            instance.name = "AustriaCircuit";

            UpgradeMaterialsAndAttachColliders(instance, roles);

            var globals = instance.AddComponent<AustriaCircuitShaderGlobals>();
            globals.lapLengthMeters = LapLengthMeters;
            globals.dustColor = new Color(0.235f, 0.220f, 0.195f, 1.0f);
            globals.roadLapMap = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "AustriaCircuit_lap.png");
            globals.roadMicro = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "RoadMicro_a.png");
            globals.roadMicroN = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "RoadMicro_normal.png");
            globals.roadMid = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "RoadMid.png");
            globals.grimeMap = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "Grime.png");
            globals.grassMacro = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "GrassMacro.png");
            globals.backdropDetail = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "AustriaCircuit_backdrop_detail.png");
            globals.ApplyGlobals();

            AttachRouteGizmo(instance, roles);
            SetupStyrianAlpineAtmosphere();
            CreateInspectionCameras(roles);

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath) ?? "Assets/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            AssetDatabase.SaveAssets();

            RunSafetyAudit();
            Debug.Log($"[AustriaCircuit] Built and saved preview scene '{ScenePath}'. Press Play for camera tour (1-8 / L / P / F / H).");
        }

        private static void ConfigureModelImporter(string assetPath)
        {
            var importer = AssetImporter.GetAtPath(assetPath);
            if (importer == null) return;

            bool dirty = false;
            var mi = importer as ModelImporter;
            if (mi != null)
            {
                if (!mi.isReadable) { mi.isReadable = true; dirty = true; }
                if (mi.importBlendShapes) { mi.importBlendShapes = false; dirty = true; }
            }
            else
            {
                var so = new SerializedObject(importer);
                var prop = so.FindProperty("isReadable") ?? so.FindProperty("m_IsReadable");
                if (prop != null && !prop.boolValue)
                {
                    prop.boolValue = true;
                    so.ApplyModifiedPropertiesWithoutUndo();
                    dirty = true;
                }
            }

            if (dirty) importer.SaveAndReimport();
        }

        private static void ConfigureTextureImporters()
        {
            if (Directory.Exists(MobileTexRoot))
            {
                foreach (string file in Directory.GetFiles(MobileTexRoot, "*.png"))
                {
                    string ap = file.Replace('\\', '/');
                    var ti = AssetImporter.GetAtPath(ap) as TextureImporter;
                    if (ti == null) continue;

                    bool isNormal = Path.GetFileName(ap).StartsWith("linear_", StringComparison.OrdinalIgnoreCase);
                    bool is2k = Path.GetFileName(ap).Contains("_2k", StringComparison.OrdinalIgnoreCase);
                    bool isCutout = Path.GetFileName(ap).Contains("crowd", StringComparison.OrdinalIgnoreCase)
                                 || Path.GetFileName(ap).Contains("foliage", StringComparison.OrdinalIgnoreCase)
                                 || Path.GetFileName(ap).Contains("fence", StringComparison.OrdinalIgnoreCase);

                    bool dirty = false;
                    if (isNormal && ti.textureType != TextureImporterType.NormalMap)
                    {
                        ti.textureType = TextureImporterType.NormalMap;
                        ti.sRGBTexture = false;
                        dirty = true;
                    }
                    else if (!isNormal && ti.textureType != TextureImporterType.Default)
                    {
                        ti.textureType = TextureImporterType.Default;
                        ti.sRGBTexture = true;
                        dirty = true;
                    }

                    int maxSize = is2k ? 2048 : 1024;
                    if (ti.maxTextureSize != maxSize) { ti.maxTextureSize = maxSize; dirty = true; }
                    if (isCutout && !ti.mipMapsPreserveCoverage) { ti.mipMapsPreserveCoverage = true; ti.alphaTestReferenceValue = 0.45f; dirty = true; }

                    if (dirty) ti.SaveAndReimport();
                }
            }

            if (Directory.Exists(RoadLayersRoot))
            {
                foreach (string file in Directory.GetFiles(RoadLayersRoot, "*.png"))
                {
                    string ap = file.Replace('\\', '/');
                    var ti = AssetImporter.GetAtPath(ap) as TextureImporter;
                    if (ti == null) continue;
                    string fn = Path.GetFileName(ap);
                    bool dirty = false;
                    if (fn.Contains("_lap", StringComparison.OrdinalIgnoreCase))
                    {
                        if (ti.sRGBTexture) { ti.sRGBTexture = false; dirty = true; }
                        if (ti.maxTextureSize != 8192) { ti.maxTextureSize = 8192; dirty = true; }
                        if (ti.textureCompression != TextureImporterCompression.Uncompressed)
                        {
                            ti.textureCompression = TextureImporterCompression.Uncompressed;
                            dirty = true;
                        }
                    }
                    else if (fn.Contains("_normal", StringComparison.OrdinalIgnoreCase) && ti.textureType != TextureImporterType.NormalMap)
                    {
                        ti.textureType = TextureImporterType.NormalMap;
                        ti.sRGBTexture = false;
                        dirty = true;
                    }
                    if (dirty) ti.SaveAndReimport();
                }
            }
        }

        private static RouteRoleData LoadRouteRoles()
        {
            if (!File.Exists(RouteJsonPath)) return null;
            return JsonUtility.FromJson<RouteRoleData>(File.ReadAllText(RouteJsonPath));
        }

        private static void AttachRouteGizmo(GameObject root, RouteRoleData roles)
        {
            var gizmo = root.AddComponent<AustriaCircuitRouteGizmo>();
            if (roles?.routePoints != null)
            {
                gizmo.routePoints = new Vector3[roles.routePoints.Length];
                for (int i = 0; i < roles.routePoints.Length; i++)
                    gizmo.routePoints[i] = roles.routePoints[i].ToVector3();
            }
            if (File.Exists(PitJsonPath))
            {
                var pit = JsonUtility.FromJson<PitPathData>(File.ReadAllText(PitJsonPath));
                if (pit?.path != null)
                {
                    gizmo.pitPoints = new Vector3[pit.path.Length];
                    for (int i = 0; i < pit.path.Length; i++)
                        gizmo.pitPoints[i] = pit.path[i].ToVector3();
                }
            }
        }

        private static Material CreateOrLoadMatAsset(string matName, Shader shader)
        {
            Directory.CreateDirectory(MatFolderPath);
            string assetPath = $"{MatFolderPath}/{matName}.mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(assetPath);
            if (mat == null)
            {
                mat = new Material(shader) { name = matName };
                AssetDatabase.CreateAsset(mat, assetPath);
            }
            else if (mat.shader != shader)
            {
                mat.shader = shader;
            }
            return mat;
        }

        private static void UpgradeMaterialsAndAttachColliders(GameObject root, RouteRoleData roles)
        {
            var roadSet = new HashSet<string>(roles?.roadMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);
            var groundSet = new HashSet<string>(roles?.groundMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);
            var barrierSet = new HashSet<string>(roles?.barrierMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);

            Shader shRoad = Shader.Find("ApexFormula/RoadSurface");
            Shader shTrack = Shader.Find("ApexFormula/TrackSurface");
            Shader shBld = Shader.Find("ApexFormula/ApexBuilding");
            Shader shCrowd = Shader.Find("ApexFormula/MobileCrowd");
            Shader shFoliage = Shader.Find("ApexFormula/MobileFoliage");
            Shader shBark = Shader.Find("ApexFormula/MobileBark");
            Shader shGrass = Shader.Find("ApexFormula/MobileGrass");
            Shader shWater = Shader.Find("ApexFormula/MobileWater");
            Shader shBackdrop = Shader.Find("ApexFormula/BackdropTerrain");
            Shader shUrpLit = Shader.Find("Universal Render Pipeline/Lit");

            Texture2D LayerTex(string name) => AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + name);
            Texture2D MobTex(string name) => AssetDatabase.LoadAssetAtPath<Texture2D>(MobileTexRoot + name);

            Texture2D roadLap = LayerTex("AustriaCircuit_lap.png");
            Texture2D roadMicro = LayerTex("RoadMicro_a.png");
            Texture2D roadMicroN = LayerTex("RoadMicro_normal.png");
            Texture2D roadMid = LayerTex("RoadMid.png");
            Texture2D grimeMap = LayerTex("Grime.png");
            Texture2D grassMacro = LayerTex("GrassMacro.png");
            Texture2D backdropDetail = LayerTex("AustriaCircuit_backdrop_detail.png");
            Vector4 dustColor = new Vector4(0.235f, 0.220f, 0.195f, 1.0f);

            var upgradedMats = new Dictionary<string, Material>(StringComparer.OrdinalIgnoreCase);

            Material UpgradeMaterial(Material src)
            {
                if (src == null) return null;
                string mn = src.name;
                if (upgradedMats.TryGetValue(mn, out Material cached)) return cached;

                Texture baseTex = src.HasProperty("baseColorTexture") ? src.GetTexture("baseColorTexture")
                                : (src.HasProperty("_BaseMap") ? src.GetTexture("_BaseMap") : null);
                Texture bumpTex = src.HasProperty("normalTexture") ? src.GetTexture("normalTexture")
                                : (src.HasProperty("_BumpMap") ? src.GetTexture("_BumpMap") : null);
                Color baseCol = src.HasProperty("baseColorFactor") ? src.GetColor("baseColorFactor")
                              : (src.HasProperty("_BaseColor") ? src.GetColor("_BaseColor") : Color.white);

                Material mat = src;

                // 1. Road, Runoff, Austrian Stripes, Pit & Local Roads -> ApexFormula/RoadSurface
                if ((mn == "Austria_Asphalt" || mn == "Austria_PitLane" || mn == "Austria_RunOff" || mn == "Austria_RunOffStripe" || mn == "Austria_StreetAsphalt") && shRoad != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shRoad);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetTexture("_RoadMicro", roadMicro);
                    mat.SetTexture("_RoadMicroN", roadMicroN);
                    mat.SetTexture("_RoadMid", roadMid);
                    mat.SetTexture("_RoadLap", roadLap);
                    mat.SetFloat("_LapV", 8.0f / LapLengthMeters);
                    mat.SetFloat("_MicroTile", 2.0f);
                    mat.SetFloat("_MicroTile2", 7.34f);
                    mat.SetFloat("_MidTile", 6.0f);
                    mat.SetFloat("_Smoothness", mn == "Austria_Asphalt" ? 0.22f : 0.18f);
                    mat.SetFloat("_DetailNormalMapScale", 0.90f);
                    mat.SetFloat("_RoadGain", 0.98f);
                    mat.SetVector("_DustColor", dustColor);
                    mat.EnableKeyword("_APEX_HQ");
                    if (mn == "Austria_Asphalt") mat.EnableKeyword("_APEX_LAP");
                    else mat.DisableKeyword("_APEX_LAP");
                }
                // 2. Red-White Kerbs, Yellow Deterrent Kerbs, Concrete Barriers, Tyre Walls & Armco -> ApexFormula/TrackSurface
                else if ((mn == "Austria_Kerb" || mn == "Austria_SausageKerb" || mn == "Austria_ConcreteBarrier" || mn == "Austria_Tyres" || mn == "Austria_Armco") && shTrack != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shTrack);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    string prefix = (mn == "Austria_Kerb" || mn == "Austria_SausageKerb") ? "kerb"
                                  : (mn == "Austria_ConcreteBarrier" ? "wall"
                                  : (mn == "Austria_Tyres" ? "foam" : "armco"));
                    mat.SetTexture("_BumpMap", LayerTex($"AustriaCircuit_{prefix}_normal.png") ?? bumpTex);
                    mat.SetTexture("_MaskMap", LayerTex($"AustriaCircuit_{prefix}_mask.png"));
                    mat.SetTexture("_GrimeMap", grimeMap);
                    mat.SetTexture("_RoadLap", roadLap);
                    mat.SetFloat("_BaseTileV", 1.0f);
                    mat.SetFloat("_LapV", 2.0f / LapLengthMeters);
                    mat.SetFloat("_GrimeTile", 3.7f);
                    mat.SetFloat("_GrimeAmount", 0.28f);
                    mat.SetFloat("_KerbRubber", (mn == "Austria_Kerb" || mn == "Austria_SausageKerb") ? 0.55f : 0.0f);
                    mat.SetFloat("_Smoothness", (mn == "Austria_Kerb" || mn == "Austria_SausageKerb") ? 0.42f : 0.26f);
                    if (mn == "Austria_Kerb" || mn == "Austria_SausageKerb") mat.EnableKeyword("_APEX_KERB");
                    else mat.DisableKeyword("_APEX_KERB");
                }
                // 3. Wing Complex, Bull Sculpture, Styrian Chalets, Roofs, Glass, Steel, Gravel, Trucks -> ApexFormula/ApexBuilding
                else if ((mn.Contains("Facade") || mn.Contains("Bld") || mn.Contains("Roof") || mn.Contains("Chalet") ||
                          mn.Contains("Tile") || mn.Contains("Slate") || mn.Contains("PitGarage") || mn.Contains("Canopy") ||
                          mn.Contains("WingSilver") || mn.Contains("BullCrimson") || mn.Contains("LmWhiteSteel") ||
                          mn.Contains("LmDarkSteel") || mn.Contains("LmRedAccent") || mn.Contains("GrandstandSeats") ||
                          mn.Contains("P2StandFrame") || mn == "Austria_Concrete" || mn == "Austria_Pavement" ||
                          mn == "Austria_Gravel" || mn == "Austria_BannerBack" || mn == "Austria_TruckLivery") && shBld != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBld);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", baseCol);
                    Texture2D resolvedBump = bumpTex as Texture2D;
                    if (mn == "Austria_Gravel") resolvedBump = MobTex("linear_austria_gravel_n.png") ?? resolvedBump;
                    if (resolvedBump != null)
                    {
                        mat.SetTexture("_BumpMap", resolvedBump);
                        mat.SetFloat("_BumpScale", 1.15f);
                        mat.EnableKeyword("_NORMALMAP");
                    }
                    else
                    {
                        mat.DisableKeyword("_NORMALMAP");
                    }

                    bool isMetalHero = mn.Contains("WingSilver") || mn.Contains("BullCrimson") || mn.Contains("Steel") ||
                                       mn.Contains("RedAccent") || mn.Contains("BannerBack") || mn.Contains("TruckLivery") ||
                                       mn.Contains("FacadeTrim") || mn.Contains("P2StandFrame");
                    int mode = mn.Contains("Glass") ? 1
                             : (isMetalHero ? 3
                             : ((mn.Contains("Roof") || mn.Contains("Tile") || mn.Contains("Slate") || mn.Contains("Concrete") || mn.Contains("Gravel") || mn.Contains("Seats")) ? 2 : 0));
                    mat.SetFloat("_SurfaceMode", mode);

                    float metallic = mn.Contains("WingSilver") ? 0.78f : (mn.Contains("BullCrimson") ? 0.68f : (mode == 3 ? 0.42f : 0.0f));
                    float smoothness = mn.Contains("WingSilver") ? 0.74f : (mn.Contains("BullCrimson") ? 0.72f : (mode == 3 ? 0.54f : 0.22f));
                    mat.SetFloat("_Metallic", metallic);
                    mat.SetFloat("_Smoothness", smoothness);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_GlassSmoothness", 0.90f);
                    mat.SetFloat("_GlassMetallic", 0.35f);
                    mat.SetFloat("_InteriorDepth", 0.70f);
                    mat.SetFloat("_DetailStrength", 0.55f);
                    mat.SetFloat("_Weathering", 0.34f);
                    mat.SetFloat("_MacroVar", 0.45f);
                    mat.SetFloat("_Cull", (mn.Contains("Canopy") || mn.Contains("GrandstandSeats") || mn.Contains("WingSilver")) ? 0f : 2f);
                }
                // 4. Grandstand Crowd -> ApexFormula/MobileCrowd
                else if (mn == "Austria_P2Crowd" && shCrowd != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shCrowd);
                    mat.SetTexture("_BaseMap", MobTex("srgb_austria_crowd_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetFloat("_Cutoff", 0.48f);
                    mat.SetFloat("_UpBlend", 0.38f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_BackFaceNormalFlip", 0.0f);
                    mat.SetFloat("_MotionScale", 0.85f);
                    mat.SetFloat("_AlphaToMask", 1.0f);
                    mat.SetFloat("_Cull", 0.0f);
                }
                // 5. Styrian Alpine Spruce/Broadleaf Foliage -> ApexFormula/MobileFoliage
                else if (mn == "Austria_VegFoliage" && shFoliage != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shFoliage);
                    mat.SetTexture("_BaseMap", MobTex("srgb_austria_veg_foliage_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", new Color(1.02f, 1.05f, 0.97f, 1.0f));
                    mat.SetFloat("_Cutoff", 0.42f);
                    mat.SetFloat("_UpBlend", 0.40f);
                    mat.SetFloat("_Translucency", 0.52f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_BackFaceNormalFlip", 0.0f);
                    mat.SetFloat("_CanopyFill", 0.92f);
                    mat.SetFloat("_AlphaToMask", 1.0f);
                    mat.SetFloat("_Cull", 0.0f);
                }
                // 6. Styrian Woodland Bark -> ApexFormula/MobileBark
                else if (mn == "Austria_VegBark" && shBark != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBark);
                    mat.SetTexture("_BaseMap", MobTex("srgb_austria_veg_bark_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    Texture2D barkN = MobTex("linear_austria_veg_bark_n_2k.png");
                    if (barkN != null)
                    {
                        mat.SetTexture("_BumpMap", barkN);
                        mat.SetFloat("_BumpScale", 1.6f);
                        mat.EnableKeyword("_NORMALMAP");
                    }
                    mat.SetFloat("_BarkLift", 1.32f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetColor("_MossTint", new Color(0.18f, 0.28f, 0.14f, 1.0f));
                }
                // 7. Styrian Emerald Alpine Meadow Grass & Spruce Floor -> ApexFormula/MobileGrass
                else if ((mn == "Austria_Grass" || mn == "Austria_ForestFloor") && shGrass != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shGrass);
                    string baseName = mn == "Austria_ForestFloor" ? "srgb_austria_forest_floor.png" : "srgb_austria_grass.png";
                    mat.SetTexture("_BaseMap", MobTex(baseName) ?? baseTex);
                    mat.SetTexture("_BumpMap", MobTex("linear_austria_grass_n.png"));
                    mat.SetTexture("_MacroMap", grassMacro);
                    mat.SetColor("_BaseColor", mn == "Austria_ForestFloor" ? new Color(0.90f, 1.06f, 0.84f, 1.0f) : new Color(1.12f, 1.20f, 1.02f, 1.0f));
                    mat.SetFloat("_BumpScale", 1.25f);
                    mat.SetFloat("_StripeStrength", mn == "Austria_Grass" ? 0.06f : 0.0f);
                    mat.SetFloat("_DryStrength", mn == "Austria_Grass" ? 0.12f : 0.10f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                }
                // 8. Schoenbergbach Alpine Creek & Ponds -> ApexFormula/MobileWater
                else if (mn == "Austria_Water" && shWater != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shWater);
                    mat.SetTexture("_WaveMap", MobTex("linear_austria_water_n.png"));
                    mat.SetVector("_WaveTiling", new Vector4(18f, 42f, 0f, 0f));
                    mat.SetColor("_DeepColor", new Color(0.05f, 0.16f, 0.22f, 1.0f));
                    mat.SetColor("_ShallowColor", new Color(0.11f, 0.28f, 0.34f, 1.0f));
                    mat.SetFloat("_ReflectionStrength", 0.72f);
                    mat.SetFloat("_SunGlint", 12.0f);
                    mat.SetFloat("_SunSharpness", 550.0f);
                }
                // 9. 13 km Seckau Alps Backdrop -> ApexFormula/BackdropTerrain
                else if (mn == "Austria_BackdropTerrain" && shBackdrop != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBackdrop);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetTexture("_DetailMap", backdropDetail);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetVector("_DetailSize", new Vector4(24f, 150f, 800f, 0f));
                    mat.SetFloat("_DetailStrength", 0.65f);
                    mat.SetColor("_RockColor", new Color(0.36f, 0.36f, 0.35f, 1.0f));
                    mat.SetFloat("_RockAmount", 0.56f);
                    mat.SetColor("_ScrubColor", new Color(0.12f, 0.24f, 0.11f, 1.0f));
                    mat.SetFloat("_ScrubAmount", 0.68f);
                    mat.SetFloat("_VertexTint", 0.90f);
                }
                // 10. Leader Tower LEDs, Signage, Jumbotrons, Start Lights, Brake Boards & Pit Displays -> URP Lit + Emission
                else if (mn == "Austria_LeaderTower" || mn == "Austria_LampHead" || mn == "Austria_StartLight" ||
                         mn == "Austria_PropVideoScreen" || mn == "Austria_PropFlagPanel" || mn == "Austria_Banner" ||
                         mn == "Austria_BridgeBanner" || mn == "Austria_BrakeBoard" || mn == "Austria_PitSign80" ||
                         mn == "Austria_PitAttenuator" || mn == "Austria_PropPitStand")
                {
                    if (shUrpLit != null)
                    {
                        mat = CreateOrLoadMatAsset(mn, shUrpLit);
                        mat.SetTexture("_BaseMap", baseTex);
                        mat.SetColor("_BaseColor", baseCol);
                        if (bumpTex != null) { mat.SetTexture("_BumpMap", bumpTex); mat.EnableKeyword("_NORMALMAP"); }
                        mat.SetFloat("_Smoothness", (mn == "Austria_LeaderTower" || mn == "Austria_PropVideoScreen" || mn == "Austria_PropFlagPanel") ? 0.72f : 0.30f);
                    }
                    mat.EnableKeyword("_EMISSION");
                    if (baseTex != null && mat.HasProperty("_EmissionMap")) mat.SetTexture("_EmissionMap", baseTex);

                    if (mn == "Austria_LeaderTower") mat.SetColor("_EmissionColor", Color.white * 1.35f);
                    else if (mn == "Austria_LampHead") mat.SetColor("_EmissionColor", new Color(1.0f, 0.94f, 0.80f) * 2.2f);
                    else if (mn == "Austria_StartLight") mat.SetColor("_EmissionColor", new Color(1.0f, 0.12f, 0.12f) * 2.4f);
                    else if (mn == "Austria_PropVideoScreen" || mn == "Austria_PropFlagPanel") mat.SetColor("_EmissionColor", Color.white * 1.30f);
                    else mat.SetColor("_EmissionColor", Color.white * 0.22f);
                }

                EditorUtility.SetDirty(mat);
                upgradedMats[mn] = mat;
                return mat;
            }

            int collidersAdded = 0;
            foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            {
                var mr = mf.GetComponent<MeshRenderer>();
                if (mr == null || mf.sharedMesh == null) continue;

                var mats = mr.sharedMaterials;
                bool needsCollider = false;
                bool castShadows = false;
                for (int i = 0; i < mats.Length; i++)
                {
                    var m = mats[i];
                    if (m == null) continue;
                    string mn = m.name;
                    if (roadSet.Contains(mn) || groundSet.Contains(mn) || barrierSet.Contains(mn))
                        needsCollider = true;
                    if (barrierSet.Contains(mn) || mn.Contains("Facade") || mn.Contains("Bld") || mn.Contains("Chalet") ||
                        mn.Contains("Canopy") || mn.Contains("Steel") || mn.Contains("WingSilver") || mn.Contains("BullCrimson") ||
                        mn.Contains("PitGarage") || mn.Contains("VegBark") || mn.Contains("Bridge") || mn.Contains("Truck") ||
                        mn == "Austria_Concrete" || mn == "Austria_GrandstandSeats" || mn == "Austria_LeaderTower")
                        castShadows = true;

                    mats[i] = UpgradeMaterial(m);
                }
                mr.sharedMaterials = mats;
                mr.shadowCastingMode = castShadows ? ShadowCastingMode.On : ShadowCastingMode.Off;

                if (needsCollider && mf.GetComponent<MeshCollider>() == null)
                {
                    var mc = mf.gameObject.AddComponent<MeshCollider>();
                    mc.sharedMesh = mf.sharedMesh;
                    collidersAdded++;
                }
            }

            AssetDatabase.SaveAssets();
            Debug.Log($"[AustriaCircuit] Upgraded {upgradedMats.Count} production shaders/materials & assigned {collidersAdded} MeshColliders.");
        }

        private static void SetupStyrianAlpineAtmosphere()
        {
            var sunGo = new GameObject("Styria_Sun_DirectionalLight");
            var light = sunGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = new Color(1.0f, 0.96f, 0.89f);
            light.intensity = 2.85f;
            light.shadows = LightShadows.Soft;
            sunGo.transform.rotation = Quaternion.Euler(44f, 162f, 0f);

            Directory.CreateDirectory(Path.GetDirectoryName(SkyboxAssetPath) ?? "Assets/Materials");
            var skyMat = AssetDatabase.LoadAssetAtPath<Material>(SkyboxAssetPath);
            Shader shSky = Shader.Find("Skybox/Procedural");
            if (skyMat == null && shSky != null)
            {
                skyMat = new Material(shSky);
                AssetDatabase.CreateAsset(skyMat, SkyboxAssetPath);
            }
            if (skyMat != null)
            {
                skyMat.SetFloat("_SunSize", 0.036f);
                skyMat.SetFloat("_SunSizeConvergence", 5.8f);
                skyMat.SetFloat("_AtmosphereThickness", 0.86f);
                skyMat.SetColor("_SkyTint", new Color(0.38f, 0.56f, 0.84f, 1.0f));
                skyMat.SetColor("_GroundColor", new Color(0.22f, 0.27f, 0.20f, 1.0f));
                skyMat.SetFloat("_Exposure", 1.15f);
                EditorUtility.SetDirty(skyMat);
                RenderSettings.skybox = skyMat;
            }

            RenderSettings.sun = light;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.42f, 0.55f, 0.72f);
            RenderSettings.ambientEquatorColor = new Color(0.48f, 0.53f, 0.46f);
            RenderSettings.ambientGroundColor = new Color(0.20f, 0.25f, 0.18f);
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = new Color(0.56f, 0.64f, 0.72f);
            RenderSettings.fogDensity = 0.000095f;
            DynamicGI.UpdateEnvironment();

            var probeGo = new GameObject("Austria_Styria_ReflectionProbe");
            probeGo.transform.position = new Vector3(-250f, 90f, 200f);
            var probe = probeGo.AddComponent<ReflectionProbe>();
            probe.mode = ReflectionProbeMode.Realtime;
            probe.refreshMode = ReflectionProbeRefreshMode.OnAwake;
            probe.timeSlicingMode = ReflectionProbeTimeSlicingMode.NoTimeSlicing;
            probe.resolution = 256;
            probe.size = new Vector3(4000f, 700f, 4000f);

            Directory.CreateDirectory(Path.GetDirectoryName(ProfileAssetPath) ?? "Assets/Settings");
            var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(ProfileAssetPath);
            if (profile == null)
            {
                profile = ScriptableObject.CreateInstance<VolumeProfile>();
                AssetDatabase.CreateAsset(profile, ProfileAssetPath);
            }
            if (!profile.TryGet(out Bloom bloom)) bloom = profile.Add<Bloom>(true);
            bloom.threshold.Override(0.95f);
            bloom.intensity.Override(0.32f);
            if (!profile.TryGet(out Tonemapping tm)) tm = profile.Add<Tonemapping>(true);
            tm.mode.Override(TonemappingMode.ACES);
            EditorUtility.SetDirty(profile);
            AssetDatabase.SaveAssets();

            var volGo = new GameObject("Austria_PostProcess_Volume");
            var vol = volGo.AddComponent<Volume>();
            vol.isGlobal = true;
            vol.sharedProfile = profile;
        }

        private static (Vector3 pos, Vector3 fwd, Vector3 right) SampleRouteAtS(Vector3[] pts, float[] cum, float total, float s)
        {
            if (pts == null || pts.Length < 2) return (Vector3.zero, Vector3.forward, Vector3.right);
            float d = Mathf.Repeat(s, total);
            int lo = 0, hi = cum.Length - 2;
            while (lo < hi)
            {
                int mid = (lo + hi) >> 1;
                if (cum[mid + 1] < d) lo = mid + 1;
                else hi = mid;
            }
            float t = cum[lo + 1] > cum[lo] ? (d - cum[lo]) / (cum[lo + 1] - cum[lo]) : 0f;
            Vector3 pA = pts[lo];
            Vector3 pB = pts[(lo + 1) % pts.Length];
            Vector3 pos = Vector3.Lerp(pA, pB, t);
            Vector3 dir = new Vector3(pB.x - pA.x, 0f, pB.z - pA.z);
            dir = dir.sqrMagnitude > 1e-6f ? dir.normalized : Vector3.forward;
            Vector3 right = new Vector3(dir.z, 0f, -dir.x);
            return (pos, dir, right);
        }

        private static void CreateInspectionCameras(RouteRoleData roles)
        {
            var camRoot = new GameObject("InspectionCameras");
            var views = new List<(string name, Vector3 pos, Vector3 look)>();

            if (roles?.routePoints != null && roles.routePoints.Length >= 4)
            {
                int nPts = roles.routePoints.Length;
                var pts = new Vector3[nPts];
                var cum = new float[nPts + 1];
                Vector3 centroid = Vector3.zero;
                for (int i = 0; i < nPts; i++)
                {
                    pts[i] = roles.routePoints[i].ToVector3();
                    centroid += pts[i];
                }
                centroid /= nPts;
                for (int i = 1; i <= nPts; i++)
                    cum[i] = cum[i - 1] + Vector3.Distance(pts[i - 1], pts[i % nPts]);
                float total = cum[nPts];

                var (pSf, fSf, rSf) = SampleRouteAtS(pts, cum, total, total - 55f);
                var (pSfLook, _, _) = SampleRouteAtS(pts, cum, total, 75f);
                views.Add(("1. Start/Finish & Wing Complex", pSf - rSf * 14f + Vector3.up * 16f, pSfLook + Vector3.up * 4f));

                var (pT1, fT1, rT1) = SampleRouteAtS(pts, cum, total, 260f);
                var (pT1Look, _, _) = SampleRouteAtS(pts, cum, total, 360f);
                views.Add(("2. T1 Niki Lauda Corner", pT1 + rT1 * 28f + Vector3.up * 16f, pT1Look + Vector3.up * 2f));

                var (pT3, _, rT3) = SampleRouteAtS(pts, cum, total, 1210f);
                var (pT3Look, _, _) = SampleRouteAtS(pts, cum, total, 1310f);
                views.Add(("3. T3 Remus & Seckau Alps", pT3 - rT3 * 2f + Vector3.up * 12f, pT3Look + Vector3.up * 2.5f));

                float bullY = pT1Look.y + 8f;
                Physics.SyncTransforms();
                if (Physics.Raycast(new Vector3(-310.4f, 180f, 359.7f), Vector3.down, out RaycastHit bHit, 250f))
                    bullY = bHit.point.y;
                Vector3 bullPos = new Vector3(-310.4f, bullY, 359.7f);
                views.Add(("4. Giant Metallic Bull & Arch", bullPos + new Vector3(44f, 20f, -38f), bullPos + Vector3.up * 7.0f));

                var (pT4, _, rT4) = SampleRouteAtS(pts, cum, total, 2030f);
                var (pT4Look, _, _) = SampleRouteAtS(pts, cum, total, 2130f);
                views.Add(("5. T4 Schlossgold & Spruce Forest", pT4 - rT4 * 4f + Vector3.up * 13f, pT4Look + Vector3.up * 2.5f));

                var (pT6, _, rT6) = SampleRouteAtS(pts, cum, total, 2560f);
                var (pT6Look, _, _) = SampleRouteAtS(pts, cum, total, 2720f);
                views.Add(("6. T6-T7 Rauch & Wuerth Sweeps", pT6 - rT6 * 28f + Vector3.up * 18f, pT6Look + Vector3.up * 3f));

                var (pT9, _, rT9) = SampleRouteAtS(pts, cum, total, 3640f);
                var (pT9Look, _, _) = SampleRouteAtS(pts, cum, total, 3820f);
                views.Add(("7. T9-T10 Rindt & Pit Entry", pT9 + rT9 * 4f + Vector3.up * 14f, pT9Look + Vector3.up * 1.5f));

                views.Add(("8. Spielberg Bowl Aerial Overview", centroid + new Vector3(-180f, 880f, -640f), centroid));
            }
            else
            {
                views.Add(("1. Start/Finish & Wing Complex", new Vector3(48f, 44f, 18f), new Vector3(-60f, 32f, -15f)));
            }

            var markers = new Transform[views.Count];
            var names = new string[views.Count];
            for (int i = 0; i < views.Count; i++)
            {
                var markerGo = new GameObject($"View_{i + 1}_{views[i].name}");
                markerGo.transform.SetParent(camRoot.transform);
                markerGo.transform.position = views[i].pos;
                markerGo.transform.LookAt(views[i].look);
                markers[i] = markerGo.transform;
                names[i] = views[i].name;
            }

            var mainCamGo = new GameObject("MainCamera");
            mainCamGo.tag = "MainCamera";
            mainCamGo.transform.SetPositionAndRotation(markers[0].position, markers[0].rotation);

            var cam = mainCamGo.AddComponent<Camera>();
            cam.farClipPlane = 18000f;

            var uac = cam.GetUniversalAdditionalCameraData();
            if (uac != null)
            {
                uac.renderPostProcessing = true;
                uac.antialiasing = AntialiasingMode.FastApproximateAntialiasing;
            }

            var tour = mainCamGo.AddComponent<AustriaCircuitCameraTour>();
            tour.viewpoints = markers;
            tour.viewpointNames = names;
        }

        [MenuItem("ApexFormula/Austria Circuit/Run Safety & Mobile Budget Audit")]
        public static void RunSafetyAudit()
        {
            var root = GameObject.Find("AustriaCircuit");
            if (root == null)
            {
                Debug.LogError("[AustriaCircuit] Open AustriaCircuit.unity first (ApexFormula/Austria Circuit/Build & Open Preview Scene).");
                return;
            }
            var roles = LoadRouteRoles();
            var roadSet = new HashSet<string>(roles?.roadMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);

            int totalTris = 0;
            int nonReadable = 0;
            var matNames = new HashSet<string>();
            foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            {
                var m = mf.sharedMesh;
                if (m == null) continue;
                if (!m.isReadable) nonReadable++;
                totalTris += m.triangles.Length / 3;
                var mr = mf.GetComponent<MeshRenderer>();
                if (mr != null)
                    foreach (var mat in mr.sharedMaterials)
                        if (mat != null) matNames.Add(mat.name);
            }

            int gridHits = 0;
            if (roles != null && roles.gridPosition != null && roles.gridForward != null)
            {
                Physics.SyncTransforms();
                Vector3 p0 = roles.gridPosition.ToVector3();
                Vector3 fwd = roles.gridForward.ToVector3().normalized;
                Vector3 right = new Vector3(fwd.z, 0f, -fwd.x);
                for (int slot = 0; slot < 20; slot++)
                {
                    float side = (slot % 2 == 0) ? -roles.gridHalfWidth : roles.gridHalfWidth;
                    Vector3 c = p0 - fwd * (slot * roles.gridSlotSpacing) + right * side;
                    foreach (float df in new[] { -1.8f, 1.8f })
                    foreach (float dr in new[] { -0.95f, 0.95f })
                    {
                        Vector3 q = c + fwd * df + right * dr + Vector3.up * 15.0f;
                        if (Physics.Raycast(q, Vector3.down, out RaycastHit hit, 30.0f))
                        {
                            var mr = hit.collider.GetComponent<MeshRenderer>();
                            if (mr != null && mr.sharedMaterials.Length > 0)
                            {
                                Material hitMat = mr.sharedMaterials[0];
                                var mfHit = hit.collider.GetComponent<MeshFilter>();
                                if (mfHit != null && mfHit.sharedMesh != null && hit.triangleIndex >= 0)
                                {
                                    int triCursor = 0;
                                    for (int sm = 0; sm < mfHit.sharedMesh.subMeshCount; sm++)
                                    {
                                        int smTris = (int)(mfHit.sharedMesh.GetIndexCount(sm) / 3);
                                        if (hit.triangleIndex < triCursor + smTris && sm < mr.sharedMaterials.Length && mr.sharedMaterials[sm] != null)
                                        {
                                            hitMat = mr.sharedMaterials[sm];
                                            break;
                                        }
                                        triCursor += smTris;
                                    }
                                }
                                if (hitMat != null && roadSet.Contains(hitMat.name.Replace(" (Instance)", "")))
                                    gridHits++;
                            }
                        }
                    }
                }
            }

            Debug.Log($"[AustriaCircuit Audit] Tris={totalTris:N0} (limit 1,050,000) | Mats={matNames.Count} (limit 70) | NonReadable={nonReadable} | GridTyresOnRoad={gridHits}/80");
        }
    }
}
