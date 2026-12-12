using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace BMB.Editor
{
    /// <summary>
    /// docs/unity_handoff.md §14.5: the RGB visible-ice datasets (format: models/rgb_ice/data.py). An ordinary saved scene
    /// (<see cref="ScenePath"/>) holds a sun; the job builds a 60 x 60 m level of IsaacTiles with ice patches and a random
    /// appearance, then captures (a) posed frames (camera-only rig, no physics) and (b) walking episodes of v1 / v2.
    /// Runs as a cancellable background job (progress bar); entering Play or recompiling stops it.
    /// </summary>
    public static class RgbDataGenerator
    {
        public const string ScenePath = "Assets/Scenes/RgbData.unity";
        const int TilesPerSide = 7;
        const float Border = 2f;
        const float EpisodeSeconds = 15f;
        const float IceMuValue = 0.1f;
        const float PFree = 0.2f, MeanPatches = 6f, SideMin = 0.4f, SideMax = 2.5f, SpawnClear = 1.2f, MeanDistractors = 1.5f;
        const int FramesPerLevel = 400;
        const int WalkersPerBatch = 16;

        public sealed class Options
        {
            public string Split = "check";
            public int Seed = 1;
            public int Posed = 60;
            public int Episodes = 4;
            public float EpisodeSeconds = RgbDataGenerator.EpisodeSeconds;
            public float HiddenFraction = 0.5f;
            public bool HeldOutAppearance;

            // Round 2 (docs/unity_handoff.md §14.8)
            public bool Round2;
            public AppearanceRandomizer.LightMode Light2 = AppearanceRandomizer.LightMode.Round2;
            public string[] Families2 = AppearanceRandomizer.TrainFamilies;
            public int EpisodesPerFamily;
        }

        static Options R2(string split, int seed, int posed, int perFamily, float hidden, string[] families = null,
                          AppearanceRandomizer.LightMode light = AppearanceRandomizer.LightMode.Round2)
        {
            families ??= AppearanceRandomizer.TrainFamilies;
            return new Options
            {
                Split = "r2_" + split, Seed = seed, Posed = posed, EpisodesPerFamily = perFamily, Episodes = perFamily * families.Length,
                HiddenFraction = hidden, Round2 = true, Families2 = families, Light2 = light,
            };
        }

        static Options R2Train => R2("train", 21, 20000, 50, 0f);
        static Options R2Val => R2("val", 22, 2000, 10, 0f);
        static Options R2TestDim => R2("test_dim", 23, 0, 15, 0.5f, light: AppearanceRandomizer.LightMode.Round2Dim);
        static Options R2TestAppearance2 => R2("test_appearance2", 24, 1000, 60, 0.5f, AppearanceRandomizer.Round2HeldOutFamilies);
        static Options R2Check => R2("check", 25, 60, 1, 0.5f);

        static readonly Options Train = new Options { Split = "train", Seed = 11, Posed = 20000, Episodes = 40, HiddenFraction = 0f };
        static readonly Options Val = new Options { Split = "val", Seed = 12, Posed = 2000, Episodes = 30, HiddenFraction = 0f };
        static readonly Options Test = new Options { Split = "test", Seed = 13, Posed = 1000, Episodes = 120, HiddenFraction = 0.5f };
        static readonly Options TestAppearance = new Options { Split = "test_appearance", Seed = 14, Posed = 1000, Episodes = 120, HiddenFraction = 0.5f, HeldOutAppearance = true };

        // --- menus ---------------------------------------------------------------------------------------------------

        [MenuItem("BMB/Build RGB data scene")]
        public static void BuildScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var sun = new GameObject("Sun", typeof(Light));
            var light = sun.GetComponent<Light>();
            light.type = LightType.Directional;
            light.shadows = LightShadows.Soft;
            sun.transform.rotation = Quaternion.Euler(50f, 30f, 0f);
            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
            EditorSceneManager.SaveScene(scene, ScenePath);
            UnityEngine.Debug.Log($"[BMB] RGB data scene saved: {ScenePath}");
        }

        [MenuItem("BMB/RGB/Generate check set (~100 frames)")]
        public static void GenerateCheck() => Start(new[] { new Options { Split = "check", Seed = 5, Posed = 60, Episodes = 4, EpisodeSeconds = 5f } });

        [MenuItem("BMB/RGB/Generate dataset")]
        public static void GenerateAll() => Start(new[] { Train, Val, Test, TestAppearance });

        [MenuItem("BMB/RGB/Round 2/Generate check set (60 frames + 4 episodes)")]
        public static void GenerateCheck2() => Start(new[] { R2Check });

        [MenuItem("BMB/RGB/Round 2/Generate dataset (val, train, test_dim, test_appearance2)")]
        public static void GenerateAll2() => Start(new[] { R2Val, R2Train, R2TestDim, R2TestAppearance2 });

        // --- job driver ----------------------------------------------------------------------------------------------

        static IEnumerator<float> job;
        static int progressId;
        static bool cancel;
        static readonly Stopwatch budget = new Stopwatch();

        static void Start(Options[] splits)
        {
            if (job != null)
            {
                UnityEngine.Debug.LogWarning("[BMB] RGB generator already running");
                return;
            }
            if (EditorApplication.isPlaying || EditorSceneManager.GetActiveScene().path != ScenePath)
            {
                if (EditorApplication.isPlaying)
                {
                    UnityEngine.Debug.LogError("[BMB] RGB generator: leave Play mode first");
                    return;
                }
                if (!File.Exists(ScenePath))
                    BuildScene();
                else
                    EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
            }
            cancel = false;
            progressId = Progress.Start("RGB dataset", "starting", Progress.Options.Managed);
            Progress.RegisterCancelCallback(progressId, () => { cancel = true; return true; });
            job = Run(splits);
            EditorApplication.update += Tick;
            AssemblyReloadEvents.beforeAssemblyReload += Abort;
            EditorApplication.playModeStateChanged += OnPlayMode;
        }

        static void OnPlayMode(PlayModeStateChange c) { if (c == PlayModeStateChange.ExitingEditMode) Abort(); }

        static void Abort()
        {
            if (job == null)
                return;
            cancel = true;
            try { while (job.MoveNext()) { } } catch (Exception) { }
            Finish("aborted");
        }

        static void Finish(string why)
        {
            EditorApplication.update -= Tick;
            AssemblyReloadEvents.beforeAssemblyReload -= Abort;
            EditorApplication.playModeStateChanged -= OnPlayMode;
            job = null;
            Progress.Remove(progressId);
            UnityEngine.Debug.Log($"[BMB] RGB generator finished ({why})");
        }

        static void Tick()
        {
            if (job == null)
                return;
            budget.Restart();
            try
            {
                var more = true;
                while (more && budget.ElapsedMilliseconds < 300)
                {
                    more = job.MoveNext();
                    if (more)
                        Progress.Report(progressId, job.Current, status);
                }
                if (!more)
                    Finish(cancel ? "cancelled" : "done");
            }
            catch (Exception e)
            {
                UnityEngine.Debug.LogException(e);
                Finish("error");
            }
        }

        static string status = "";

        // --- the job -------------------------------------------------------------------------------------------------

        static IEnumerator<float> Run(Options[] splits)
        {
            var itf = RobotInterface.Load();
            var spec = itf.RgbIce;
            var prevMode = Physics.simulationMode;
            Physics.simulationMode = SimulationMode.Script;
            var policies = new Dictionary<string, PolicyRunner>();
            Rig rig = null;
            var sun = UnityEngine.Object.FindFirstObjectByType<Light>();
            try
            {
                foreach (var v in new[] { "v1", "v2" })
                    policies[v] = PolicyRunner.Load(v == "v1" ? "rough" : "v2", itf);
                rig = new Rig(itf);
                for (var s = 0; s < splits.Length && !cancel; s++)
                {
                    var o = splits[s];
                    var gen = new SplitGenerator(o, itf, spec, policies, rig, sun, s, splits.Length);
                    var it = gen.Run();
                    while (!cancel && it.MoveNext())
                    {
                        status = gen.Status;
                        yield return it.Current;
                    }
                    gen.Close(cancel);
                }
            }
            finally
            {
                rig?.Dispose();
                foreach (var p in policies.Values)
                    p.Dispose();
                Physics.simulationMode = prevMode;
            }
        }

        /// <summary>Camera-only rig for posed frames: a root with the front_camera link at the robot's mount pose.</summary>
        sealed class Rig : IDisposable
        {
            public readonly GameObject Root;
            public readonly RgbCamera Camera;

            public Rig(RobotInterface itf)
            {
                // the mount relative to the base, measured on a robot at its spawn pose
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(Go2Setup.PrefabPath);
                var probe = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
                probe.transform.SetPositionAndRotation(new Vector3(0f, 1f, 0f), Quaternion.identity);
                var root = BaseTransform(probe);
                var link = RgbCamera.FindDeep(probe.transform, RgbCamera.MountName);
                var relPos = root.InverseTransformPoint(link.position);
                var relRot = Quaternion.Inverse(root.rotation) * link.rotation;
                UnityEngine.Object.DestroyImmediate(probe);

                Root = new GameObject("PosedRig") { hideFlags = HideFlags.DontSave };
                var mount = new GameObject(RgbCamera.MountName).transform;
                mount.SetParent(Root.transform, false);
                mount.localPosition = relPos;
                mount.localRotation = relRot;
                Camera = RgbCamera.Attach(Root.transform, itf);
            }

            public void Dispose()
            {
                if (Root != null)
                    UnityEngine.Object.DestroyImmediate(Root);
            }
        }

        static Transform BaseTransform(GameObject robot)
        {
            foreach (var ab in robot.GetComponentsInChildren<ArticulationBody>())
                if (ab.isRoot)
                    return ab.transform;
            throw new InvalidOperationException("robot has no root ArticulationBody");
        }

        /// <summary>
        /// Contrast of the visible ice in a frame (§14.8 item 3): the mean over the three channels of |mean ice colour − mean
        /// ground colour|, 0-255, where the ground pixels are those labelled ground within 3 px of an ice pixel. -1 if the
        /// frame has no ice pixel or no such ground pixel. <paramref name="rgb"/> is w x h x 3 and <paramref name="label"/>
        /// w x h (0 ground, 1 visible ice, 2 other), both rows top first.
        /// </summary>
        public static float IceContrast(byte[] rgb, byte[] label, int w, int h)
        {
            const int Reach = 3;
            var near = new bool[w * h];
            double ir = 0, ig = 0, ib = 0;
            var iceCount = 0;
            for (var y = 0; y < h; y++)
                for (var x = 0; x < w; x++)
                {
                    var i = y * w + x;
                    if (label[i] != 1)
                        continue;
                    iceCount++;
                    ir += rgb[i * 3];
                    ig += rgb[i * 3 + 1];
                    ib += rgb[i * 3 + 2];
                    for (var dy = Math.Max(0, y - Reach); dy <= Math.Min(h - 1, y + Reach); dy++)
                        for (var dx = Math.Max(0, x - Reach); dx <= Math.Min(w - 1, x + Reach); dx++)
                            near[dy * w + dx] = true;
                }
            if (iceCount == 0)
                return -1f;
            double gr = 0, gg = 0, gb = 0;
            var groundCount = 0;
            for (var i = 0; i < w * h; i++)
                if (near[i] && label[i] == 0)
                {
                    groundCount++;
                    gr += rgb[i * 3];
                    gg += rgb[i * 3 + 1];
                    gb += rgb[i * 3 + 2];
                }
            if (groundCount == 0)
                return -1f;
            return (float)((Math.Abs(ir / iceCount - gr / groundCount) + Math.Abs(ig / iceCount - gg / groundCount) + Math.Abs(ib / iceCount - gb / groundCount)) / 3.0);
        }

        // --- one split -----------------------------------------------------------------------------------------------

        sealed class SplitGenerator
        {
            readonly Options o;
            readonly RobotInterface itf;
            readonly RgbIceSpec spec;
            readonly Dictionary<string, PolicyRunner> policies;
            readonly Rig rig;
            readonly Light sun;
            readonly int index, count;
            readonly string dir;
            readonly StreamWriter frames;
            readonly HashSet<string> families = new HashSet<string>();
            readonly CultureInfo inv = CultureInfo.InvariantCulture;
            readonly Texture2D rgbTex, labelTex;
            int frameCount;
            int levelCounter;
            public string Status = "";

            GameObject levelGo;
            LevelGround level;
            FrictionZones zones;
            AppearanceRandomizer randomizer;
            List<GroundFeature> tiles;
            Material groundMaterial;
            string appearance = "";
            float size;

            public SplitGenerator(Options o, RobotInterface itf, RgbIceSpec spec, Dictionary<string, PolicyRunner> policies, Rig rig, Light sun, int index, int count)
            {
                this.o = o;
                this.itf = itf;
                this.spec = spec;
                this.policies = policies;
                this.rig = rig;
                this.sun = sun;
                this.index = index;
                this.count = count;
                dir = Path.Combine(RepoPaths.RepoRoot, "logs", "rgb_data", o.Split);
                if (Directory.Exists(dir))
                    Directory.Delete(dir, true);
                Directory.CreateDirectory(Path.Combine(dir, "rgb"));
                Directory.CreateDirectory(Path.Combine(dir, "label"));
                frames = new StreamWriter(Path.Combine(dir, "frames.jsonl"), false, new UTF8Encoding(false));
                var w = spec.Camera.Width;
                var h = spec.Camera.Height;
                rgbTex = new Texture2D(w, h, TextureFormat.RGB24, false, false) { hideFlags = HideFlags.DontSave };
                labelTex = new Texture2D(w, h, TextureFormat.RGB24, false, false) { hideFlags = HideFlags.DontSave };
                size = TilesPerSide * IsaacTiles.Size + 2f * Border;
            }

            int Seed(int a, int b) => unchecked(o.Seed * 1000003 + a * 7919 + b * 104729 + 17);

            public void Close(bool cancelled)
            {
                DestroyLevel();
                frames.Dispose();
                UnityEngine.Object.DestroyImmediate(rgbTex);
                UnityEngine.Object.DestroyImmediate(labelTex);
                if (cancelled)
                    return;
                var yaml = File.ReadAllBytes(RepoPaths.InterfaceYaml);
                var sha = string.Concat(SHA256.Create().ComputeHash(yaml).Select(b => b.ToString("x2")));
                var manifest = "{\"format\":\"bmb_rgb_ice/1\",\"split\":\"" + o.Split + "\",\"seed\":" + o.Seed +
                               ",\"git\":\"" + GitHash() + "\",\"robot_interface_sha256\":\"" + sha + "\",\"width\":" + spec.Camera.Width +
                               ",\"height\":" + spec.Camera.Height + ",\"frames\":" + frameCount + ",\"hidden_fraction\":" + F(o.HiddenFraction) +
                               ",\"held_out_appearance\":" + (o.HeldOutAppearance ? "true" : "false") + ",\"episode_s\":" + F(o.EpisodeSeconds) +
                               ",\"rate_hz\":" + F(spec.RateHz) + ",\"families\":[" + string.Join(",", families.OrderBy(x => x).Select(x => "\"" + x + "\"")) + "]" +
                               (o.Round2
                                   ? ",\"round\":2,\"light_mode\":\"" + o.Light2 + "\",\"episodes_per_family\":" + o.EpisodesPerFamily +
                                     ",\"episodes_by_family\":{" + string.Join(",", (episodesByFamily ?? new Dictionary<string, int>()).OrderBy(kv => kv.Key).Select(kv => "\"" + kv.Key + "\":" + kv.Value)) + "}" +
                                     ",\"walks_started\":" + walksStarted + ",\"walks_ended_early\":" + walksEnded
                                   : "") + "}";
                File.WriteAllText(Path.Combine(dir, "manifest.json"), manifest);
            }

            static string GitHash()
            {
                try
                {
                    var p = Process.Start(new ProcessStartInfo("git", "rev-parse HEAD") { WorkingDirectory = RepoPaths.RepoRoot, RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true });
                    var s = p.StandardOutput.ReadToEnd().Trim();
                    p.WaitForExit();
                    return s;
                }
                catch (Exception) { return "unknown"; }
            }

            string F(float v) => v.ToString("0.#####", inv);

            // -- level -------------------------------------------------------------------------------------------------

            void DestroyLevel()
            {
                randomizer?.Dispose();
                randomizer = null;
                if (levelGo != null)
                    UnityEngine.Object.DestroyImmediate(levelGo);
                if (groundMaterial != null)
                    UnityEngine.Object.DestroyImmediate(groundMaterial);
                levelGo = null;
                level = null;
                zones = null;
            }

            AppearanceRandomizer.LightDraw light;

            void NewLevel(int seed, int appearanceSeed, string family = null)
            {
                DestroyLevel();
                groundMaterial = new Material(W3Scenes.LevelMaterial()) { hideFlags = HideFlags.DontSave };
                levelGo = new GameObject("RgbLevel") { hideFlags = HideFlags.DontSave };
                levelGo.SetActive(false);
                levelGo.layer = LayerMask.NameToLayer(SimSettings.TerrainLayer);
                level = levelGo.AddComponent<LevelGround>();
                level.Configure(new Vector2(size, size), groundMaterial, W3Scenes.GroundFriction(itf));
                zones = levelGo.AddComponent<FrictionZones>();
                zones.Configure(new Vector2(size, size));
                levelGo.SetActive(true);
                tiles = UnityEval.TileLayout(TilesPerSide, seed, IsaacTiles.V2Mix, new Vector2(0f, 1f));
                foreach (var f in tiles)
                    level.Add(f, refresh: false);
                level.Refresh();

                var rng = new System.Random(seed ^ 0x5bd1e995);
                var areas = new List<Rect>();
                foreach (var f in tiles)
                {
                    var rect = new Rect(f.centre.x - IsaacTiles.Size / 2f, f.centre.y - IsaacTiles.Size / 2f, IsaacTiles.Size, IsaacTiles.Size);
                    areas.Add(rect);
                    if (rng.NextDouble() < PFree)
                        continue;
                    var n = Poisson(rng, MeanPatches);
                    var centre = new Vector3(f.centre.x, 0f, f.centre.y);
                    for (var k = 0; k < n; k++)
                    {
                        var c = new Vector3(rect.xMin + (float)rng.NextDouble() * rect.width, 0f, rect.yMin + (float)rng.NextDouble() * rect.height);
                        var sides = new Vector2(Lerp(rng, SideMin, SideMax), Lerp(rng, SideMin, SideMax));
                        var yaw = (float)rng.NextDouble() * Mathf.PI;
                        var hidden = rng.NextDouble() < o.HiddenFraction;
                        zones.PaintRect(c, sides, yaw, IceMuValue, hidden, rect, centre, SpawnClear);
                    }
                }
                Physics.SyncTransforms();
                randomizer = new AppearanceRandomizer(sun, groundMaterial, zones, rig.Camera.Cam);
                if (o.Round2)
                {
                    var ap = randomizer.Apply2(appearanceSeed, family ?? o.Families2[0], o.Light2, areas);
                    appearance = ap.Family;
                    light = ap.Light;
                }
                else
                    appearance = randomizer.Apply(appearanceSeed, o.HeldOutAppearance, areas);
                families.Add(appearance);
                zones.RebuildOverlay();
                Physics.SyncTransforms();
                // warm-up renders (shader compilation: the first renders can come back empty)
                for (var i = 0; i < 2; i++)
                    rig.Camera.Capture();
            }

            static float Lerp(System.Random r, float a, float b) => a + (float)r.NextDouble() * (b - a);

            static int Poisson(System.Random rng, float mean)
            {
                var l = Math.Exp(-mean);
                var k = 0;
                var p = 1.0;
                do { k++; p *= rng.NextDouble(); } while (p > l);
                return k - 1;
            }

            // -- run ---------------------------------------------------------------------------------------------------

            public IEnumerator<float> Run()
            {
                var total = o.Posed + o.Episodes * Mathf.RoundToInt(o.EpisodeSeconds * spec.RateHz);
                var done = 0;
                foreach (var step in Posed())
                {
                    done++;
                    Status = $"{o.Split}: posed {done}/{o.Posed}";
                    yield return (index + done / (float)Math.Max(1, total)) / count;
                }
                var it = Walking().GetEnumerator();
                while (it.MoveNext())
                {
                    Status = $"{o.Split}: walking, {frameCount} frames";
                    yield return (index + Mathf.Min(0.999f, frameCount / (float)Math.Max(1, total))) / count;
                }
            }

            IEnumerable<int> Posed()
            {
                var rng = new System.Random(Seed(1, 0));
                var q = spec.PosedFrames;
                for (var i = 0; i < o.Posed; i++)
                {
                    if (i % FramesPerLevel == 0)
                    {
                        var lc = levelCounter++;
                        NewLevel(Seed(2, lc), Seed(3, lc), o.Round2 ? o.Families2[lc % o.Families2.Length] : null);
                    }
                    var policy = i % 2 == 0 ? "v1" : "v2";
                    var pq = policy == "v1" ? q.V1 : q.V2;
                    var half = size / 2f - 1.5f;
                    var x = Lerp(rng, -half, half);
                    var z = Lerp(rng, -half, half);
                    var ray = new Ray(new Vector3(x, 50f, z), Vector3.down);
                    if (!Physics.Raycast(ray, out var hit, 100f, LayerMask.GetMask(SimSettings.TerrainLayer)))
                    {
                        i--;
                        continue;
                    }
                    var height = Quantile(q.Quantiles, pq.BaseHeightM, rng);
                    var roll = Quantile(q.Quantiles, pq.RollDeg, rng);
                    var pitch = Quantile(q.Quantiles, pq.PitchDeg, rng);
                    var yaw = Lerp(rng, -180f, 180f);
                    // Isaac Z-Y-X Euler (yaw, pitch, roll) in Isaac axes, then to Unity
                    var qi = Quaternion.AngleAxis(yaw, Vector3.forward) * Quaternion.AngleAxis(pitch, Vector3.up) * Quaternion.AngleAxis(roll, Vector3.right);
                    var rot = IsaacFrame.QuatFromIsaac(qi.w, qi.x, qi.y, qi.z);
                    rig.Root.transform.SetPositionAndRotation(new Vector3(x, hit.point.y + height, z), rot);
                    Physics.SyncTransforms();
                    WriteFrame(rig.Camera, "posed", null);
                    yield return i;
                }
            }

            static float Quantile(float[] qs, float[] vals, System.Random rng)
            {
                var u = (float)rng.NextDouble();
                if (u <= qs[0]) return vals[0];
                for (var k = 1; k < qs.Length; k++)
                    if (u <= qs[k])
                        return Mathf.Lerp(vals[k - 1], vals[k], Mathf.InverseLerp(qs[k - 1], qs[k], u));
                return vals[vals.Length - 1];
            }

            sealed class Walker
            {
                public Go2Controller Controller;
                public Transform Base;
                public RgbCamera Camera;
                public string Policy;
                public int Episode;
                public Vector3 Cmd;
                public bool Active = true;
                public bool Fell;
                public int Frames;
                public GameObject Robot, ControllerGo;
            }

            IEnumerable<int> Walking() => o.Round2 ? WalkingRound2() : WalkingBatched();

            IEnumerable<int> WalkingBatched()
            {
                var perFrame = Mathf.RoundToInt(1f / itf.Timing.PolicyDt / spec.RateHz);
                var frameCountPerEpisode = Mathf.RoundToInt(o.EpisodeSeconds * spec.RateHz);
                var decim = itf.Timing.Decimation;
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(Go2Setup.PrefabPath);
                var episode = 0;
                var batch = 0;
                while (episode < o.Episodes)
                {
                    var n = Math.Min(WalkersPerBatch, o.Episodes - episode);
                    NewLevel(Seed(4, batch), Seed(5, batch));
                    var rng = new System.Random(Seed(6, batch));
                    var order = Enumerable.Range(0, tiles.Count).OrderBy(_ => rng.Next()).ToList();
                    var walkers = new List<Walker>();
                    for (var k = 0; k < n; k++)
                    {
                        var w = new Walker { Policy = (episode + k) % 2 == 0 ? "v1" : "v2", Episode = episode + k };
                        var tile = tiles[order[k % order.Count]];
                        w.Cmd = new Vector3(Lerp(rng, 0.3f, 1.0f), Lerp(rng, -0.2f, 0.2f), Lerp(rng, -0.5f, 0.5f));
                        var pos = new Vector3(tile.centre.x, 0f, tile.centre.y);
                        Spawn(prefab, w, pos, Lerp(rng, -180f, 180f));
                        walkers.Add(w);
                    }
                    foreach (var f in RunWalkers(walkers, frameCountPerEpisode, perFrame, decim))
                        yield return f;
                    DestroyWalkers(walkers);
                    episode += n;
                    batch++;
                }
            }

            /// <summary>Round 2 (§14.8 item 4): every episode has its own new level and appearance, one walker, one family; the
            /// policy alternates v1 / v2 within a family. Only full-length episodes (no fall, still in the arena) count towards a
            /// family's quota; the others stay in the data but are redone, until every family has its count.</summary>
            IEnumerable<int> WalkingRound2()
            {
                var perFrame = Mathf.RoundToInt(1f / itf.Timing.PolicyDt / spec.RateHz);
                var frameCountPerEpisode = Mathf.RoundToInt(o.EpisodeSeconds * spec.RateHz);
                var decim = itf.Timing.Decimation;
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(Go2Setup.PrefabPath);
                var fams = o.Families2;
                var done = new int[fams.Length];
                var started = 0;
                while (done.Any(d => d < o.EpisodesPerFamily) && started < 8 * fams.Length * o.EpisodesPerFamily)
                {
                    var fi = Array.IndexOf(done, done.Where(d => d < o.EpisodesPerFamily).Min());
                    NewLevel(Seed(4, started), Seed(5, started), fams[fi]);
                    var rng = new System.Random(Seed(6, started));
                    var tile = tiles[rng.Next(tiles.Count)];
                    var w = new Walker { Policy = done[fi] % 2 == 0 ? "v1" : "v2", Episode = started };
                    w.Cmd = new Vector3(Lerp(rng, 0.3f, 1.0f), Lerp(rng, -0.2f, 0.2f), Lerp(rng, -0.5f, 0.5f));
                    Spawn(prefab, w, new Vector3(tile.centre.x, 0f, tile.centre.y), Lerp(rng, -180f, 180f));
                    var walkers = new List<Walker> { w };
                    foreach (var f in RunWalkers(walkers, frameCountPerEpisode, perFrame, decim))
                        yield return f;
                    if (w.Active && w.Frames == frameCountPerEpisode)
                        done[fi]++;
                    else
                        walksEnded++;
                    DestroyWalkers(walkers);
                    started++;
                    episodesByFamily = fams.Zip(done, (f, d) => (f, d)).ToDictionary(x => x.f, x => x.d);
                }
                walksStarted = started;
                if (done.Any(d => d < o.EpisodesPerFamily))
                    UnityEngine.Debug.LogWarning($"[BMB] {o.Split}: stopped after {started} episodes, quotas not reached: {string.Join(", ", fams.Zip(done, (f, d) => f + "=" + d))}");
            }

            int walksStarted, walksEnded;
            Dictionary<string, int> episodesByFamily;

            void Spawn(GameObject prefab, Walker w, Vector3 pos, float yawDeg)
            {
                w.Robot = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
                w.Robot.name = $"Go2_{w.Episode}";
                w.Robot.transform.SetPositionAndRotation(new Vector3(pos.x, itf.InitBaseHeight + 0.1f, pos.z), Quaternion.Euler(0f, yawDeg, 0f));
                var body = w.Robot.GetComponent<Go2Body>();
                body.ApplyRuntimeSettings();
                w.ControllerGo = new GameObject($"Go2Controller_{w.Episode}") { hideFlags = HideFlags.DontSave };
                w.Controller = w.ControllerGo.AddComponent<Go2Controller>();
                w.Controller.Configure(body, w.Policy == "v1" ? "rough" : "v2", resetAfterFall: false, footFrictionMu: 0f, sharedPolicy: policies[w.Policy]);
                w.Controller.ExternallyStepped = true;
                w.Controller.CommandOverride = w.Cmd;
                w.Controller.Zones = zones;
                Physics.SyncTransforms();
                w.Controller.Initialize();
                var captured = w;
                w.Controller.Fell += (c, reason) => captured.Fell = true;
                w.Base = BaseTransform(w.Robot);
                w.Camera = RgbCamera.Attach(w.Robot.transform, itf);
                w.Camera.Cam.backgroundColor = rig.Camera.Cam.backgroundColor;
            }

            IEnumerable<int> RunWalkers(List<Walker> walkers, int frameCountPerEpisode, int perFrame, int decim)
            {
                Physics.SyncTransforms();
                var half = size / 2f - 1f;
                for (var f = 1; f <= frameCountPerEpisode && walkers.Any(w => w.Active); f++)
                {
                    for (var s = 0; s < perFrame * decim; s++)
                    {
                        foreach (var w in walkers)
                            if (w.Active)
                                w.Controller.ControlStep();
                        Physics.defaultPhysicsScene.Simulate(itf.Timing.PhysicsDt);
                    }
                    foreach (var w in walkers)
                    {
                        if (!w.Active)
                            continue;
                        var p = w.Base.position;
                        if (w.Fell || Mathf.Abs(p.x) > half || Mathf.Abs(p.z) > half)
                        {
                            w.Active = false;
                            w.Robot.SetActive(false);
                            continue;
                        }
                        w.Frames++;
                        WriteFrame(w.Camera, "walk", w, f / spec.RateHz);
                    }
                    yield return f;
                }
            }

            static void DestroyWalkers(List<Walker> walkers)
            {
                foreach (var w in walkers)
                {
                    w.Controller.Shutdown();
                    UnityEngine.Object.DestroyImmediate(w.ControllerGo);
                    UnityEngine.Object.DestroyImmediate(w.Robot);
                }
            }

            void WriteFrame(RgbCamera cam, string kind, Walker w, float t = 0f)
            {
                var i = frameCount++;
                var name = i.ToString("D6");
                var rgbBytes = cam.Capture();
                var labelBytes = cam.Labels(zones);
                WritePng(Path.Combine(dir, "rgb", name + ".png"), rgbBytes, rgbTex, false);
                WritePng(Path.Combine(dir, "label", name + ".png"), labelBytes, labelTex, true);
                cam.Pose(out var pos, out var quat);
                var sb = new StringBuilder(kind == "walk" ? 600 + 3 * 37 * 47 * 8 : 300);
                sb.Append("{\"i\":").Append(i).Append(",\"kind\":\"").Append(kind).Append("\",\"rgb\":\"rgb/").Append(name).Append(".png\",\"label\":\"label/")
                  .Append(name).Append(".png\",\"camera\":").Append(Pose(pos, quat)).Append(",\"appearance\":\"").Append(appearance).Append('"');
                if (o.Round2)
                    sb.Append(",\"light\":{\"elevation_deg\":").Append(F(light.ElevationDeg)).Append(",\"azimuth_deg\":").Append(F(light.AzimuthDeg))
                      .Append(",\"intensity\":").Append(F(light.Intensity)).Append(",\"kelvin\":").Append(F(light.Kelvin))
                      .Append(",\"ambient\":").Append(F(light.Ambient)).Append("},\"ice_contrast\":")
                      .Append(F(IceContrast(rgbBytes, labelBytes, spec.Camera.Width, spec.Camera.Height)));
                if (w != null)
                {
                    var bp = IsaacFrame.PolarToIsaac(w.Base.position);
                    var bq = IsaacFrame.QuatToIsaac(w.Base.rotation);
                    sb.Append(",\"episode\":").Append(w.Episode).Append(",\"t_s\":").Append(F(t)).Append(",\"policy\":\"").Append(w.Policy)
                      .Append("\",\"cmd\":[").Append(F(w.Cmd.x)).Append(',').Append(F(w.Cmd.y)).Append(',').Append(F(w.Cmd.z)).Append("],\"base\":").Append(Pose(bp, bq));
                    var win = w.Camera.Window(w.Base, zones);
                    sb.Append(",\"window\":{\"height\":");
                    Grid(sb, win.Height, win.Nx, win.Ny, true);
                    sb.Append(",\"ice\":");
                    Grid(sb, win.Ice, win.Nx, win.Ny);
                    sb.Append(",\"occluded\":");
                    Grid(sb, win.Occluded, win.Nx, win.Ny);
                    sb.Append('}');
                }
                sb.Append('}');
                frames.WriteLine(sb.ToString());
            }

            string Pose(Vector3 p, Vector4 q) =>
                "{\"pos\":[" + F6(p.x) + "," + F6(p.y) + "," + F6(p.z) + "],\"quat_wxyz\":[" + F6(q.x) + "," + F6(q.y) + "," + F6(q.z) + "," + F6(q.w) + "]}";

            string F6(float v) => v.ToString("0.######", inv);

            void Grid(StringBuilder sb, float[] a, int nx, int ny, bool _)
            {
                sb.Append('[');
                for (var j = 0; j < ny; j++)
                {
                    sb.Append(j > 0 ? ",[" : "[");
                    for (var i = 0; i < nx; i++)
                        sb.Append(i > 0 ? "," : "").Append(a[j * nx + i].ToString("0.####", inv));
                    sb.Append(']');
                }
                sb.Append(']');
            }

            void Grid(StringBuilder sb, byte[] a, int nx, int ny)
            {
                sb.Append('[');
                for (var j = 0; j < ny; j++)
                {
                    sb.Append(j > 0 ? ",[" : "[");
                    for (var i = 0; i < nx; i++)
                        sb.Append(i > 0 ? "," : "").Append(a[j * nx + i]);
                    sb.Append(']');
                }
                sb.Append(']');
            }

            /// <summary>Rows top first in, PNG out (Texture2D raw data is bottom row first).</summary>
            void WritePng(string path, byte[] data, Texture2D tex, bool label)
            {
                int w = tex.width, h = tex.height;
                var raw = new byte[w * h * 3];
                for (var r = 0; r < h; r++)
                {
                    var dst = (h - 1 - r) * w * 3;
                    for (var c = 0; c < w; c++)
                    {
                        if (label)
                        {
                            var v = data[r * w + c];
                            raw[dst + c * 3] = raw[dst + c * 3 + 1] = raw[dst + c * 3 + 2] = v;
                        }
                        else
                            Buffer.BlockCopy(data, (r * w + c) * 3, raw, dst + c * 3, 3);
                    }
                }
                tex.LoadRawTextureData(raw);
                tex.Apply(false);
                File.WriteAllBytes(path, tex.EncodeToPNG());
            }
        }
    }
}
