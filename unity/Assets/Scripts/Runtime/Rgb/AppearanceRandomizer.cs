using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using Random = System.Random;

namespace BMB
{
    /// <summary>
    /// Appearance randomization for the RGB data generator (docs/unity_handoff.md §14.2): everything procedural, no
    /// external assets, every draw from the given seed. It changes the ground texture and tint, the visible-ice
    /// material, the sun and ambient light, the sky colour, and adds distractors that are not ice (blue or white painted
    /// ground, glossy dry patches). Splits other than <c>test_appearance</c> use only the training families and light
    /// ranges; <c>test_appearance</c> uses families and ranges that no other split draws.
    /// </summary>
    public sealed class AppearanceRandomizer
    {
        public static readonly string[] TrainFamilies = { "checker", "noise", "tiles", "speckle" };
        public static readonly string[] HeldOutFamilies = { "stripes", "cells" };

        /// <summary>The sun and ambient ranges (elevation °, intensity, kelvin, ambient). Held-out draws the outer bands.</summary>
        public static readonly Vector2 TrainElevation = new Vector2(20f, 80f), TrainIntensity = new Vector2(0.6f, 1.5f),
                                       TrainKelvin = new Vector2(4000f, 7500f), TrainAmbient = new Vector2(0.2f, 0.6f);

        readonly Light sun;
        readonly Material ground;
        readonly FrictionZones zones;
        readonly Camera camera;
        readonly Material ice;
        readonly Material paint, glossy;
        readonly List<GameObject> distractors = new List<GameObject>();
        readonly List<UnityEngine.Object> owned = new List<UnityEngine.Object>();

        /// <param name="ground">The level's render material (modified in place; use a private runtime copy).</param>
        public AppearanceRandomizer(Light sun, Material ground, FrictionZones zones, Camera camera)
        {
            this.sun = sun;
            this.ground = ground;
            this.zones = zones;
            this.camera = camera;
            ice = MakeTransparentLit("VisibleIce");
            paint = MakeOpaqueLit("PaintedGround");
            glossy = MakeOpaqueLit("DryGloss");
            foreach (var m in new[] { ice, paint, glossy })
                owned.Add(m);
            zones.IceMaterial = ice;
        }

        /// <summary>Draws one appearance and applies it. Returns the family id written to the frame record.</summary>
        public string Apply(int seed, bool heldOut, IReadOnlyList<Rect> patchAreas = null)
        {
            var rng = new Random(seed);
            var family = heldOut ? HeldOutFamilies[rng.Next(HeldOutFamilies.Length)] : TrainFamilies[rng.Next(TrainFamilies.Length)];
            ApplyGround(rng, family);
            ApplyIce(rng);
            ApplyLight(rng, heldOut);
            if (camera != null)
                camera.backgroundColor = Color.HSVToRGB(Range(rng, 0.52f, 0.62f), Range(rng, 0.1f, 0.5f), Range(rng, 0.6f, 1f));
            if (patchAreas != null)
                ApplyDistractors(rng, patchAreas);
            return $"{family}{(heldOut ? "+light" : "")}";
        }

        // --- ground ------------------------------------------------------------------------------------------

        void ApplyGround(Random rng, string family)
        {
            var a = Color.HSVToRGB(Range(rng, 0f, 1f), Range(rng, 0f, 0.5f), Range(rng, 0.25f, 0.95f));
            var b = Color.HSVToRGB(Range(rng, 0f, 1f), Range(rng, 0f, 0.5f), Range(rng, 0.25f, 0.95f));
            var tex = GroundTexture(rng, family, a, b);
            Replace(ground, "_BaseMap", tex);
            var tint = Color.HSVToRGB(Range(rng, 0f, 1f), Range(rng, 0f, 0.25f), Range(rng, 0.8f, 1.1f));
            ground.SetColor("_BaseColor", tint);
            ground.SetFloat("_Smoothness", Range(rng, 0f, 0.4f));
        }

        static Texture2D GroundTexture(Random rng, string family, Color a, Color b)
        {
            const int n = 256;
            var px = new Color32[n * n];
            switch (family)
            {
                case "checker":
                {
                    var cell = rng.Next(4, 33);
                    for (var y = 0; y < n; y++)
                        for (var x = 0; x < n; x++)
                            px[y * n + x] = ((x / cell + y / cell) & 1) == 0 ? a : b;
                    break;
                }
                case "noise":
                {
                    var noise = ValueNoise(rng, n, rng.Next(3, 7), 3);
                    for (var i = 0; i < px.Length; i++)
                        px[i] = Color.Lerp(a, b, noise[i]);
                    break;
                }
                case "tiles":
                {
                    var cell = rng.Next(24, 65);
                    var grout = rng.Next(1, 4);
                    var jitter = new float[(n / cell + 2) * (n / cell + 2)];
                    for (var i = 0; i < jitter.Length; i++)
                        jitter[i] = (float)rng.NextDouble();
                    var stride = n / cell + 2;
                    for (var y = 0; y < n; y++)
                        for (var x = 0; x < n; x++)
                        {
                            var edge = x % cell < grout || y % cell < grout;
                            px[y * n + x] = edge ? (Color32)(b * 0.6f) : (Color32)Color.Lerp(a, b, 0.3f * jitter[(y / cell) * stride + x / cell]);
                        }
                    break;
                }
                case "speckle":
                {
                    for (var i = 0; i < px.Length; i++)
                        px[i] = Color.Lerp(a, b, 0.35f * (float)rng.NextDouble());
                    var specks = rng.Next(800, 3000);
                    for (var s = 0; s < specks; s++)
                    {
                        var x = rng.Next(n);
                        var y = rng.Next(n);
                        var c = Color.Lerp(a, b, (float)rng.NextDouble());
                        px[y * n + x] = c;
                        px[y * n + (x + 1) % n] = c;
                    }
                    break;
                }
                case "stripes":  // held out
                {
                    var period = rng.Next(8, 41);
                    var slope = (float)(rng.NextDouble() * 2 - 1);
                    for (var y = 0; y < n; y++)
                        for (var x = 0; x < n; x++)
                            px[y * n + x] = Mathf.Repeat(x + slope * y, period) < period * 0.5f ? a : b;
                    break;
                }
                default:  // "cells" (held out): nearest of random seed points, each with its own colour
                {
                    var k = rng.Next(12, 40);
                    var sx = new int[k];
                    var sy = new int[k];
                    var sc = new Color32[k];
                    for (var i = 0; i < k; i++)
                    {
                        sx[i] = rng.Next(n);
                        sy[i] = rng.Next(n);
                        sc[i] = Color.Lerp(a, b, (float)rng.NextDouble());
                    }
                    for (var y = 0; y < n; y++)
                        for (var x = 0; x < n; x++)
                        {
                            var best = 0;
                            var bd = int.MaxValue;
                            for (var i = 0; i < k; i++)
                            {
                                int dx = Mathf.Min(Mathf.Abs(x - sx[i]), n - Mathf.Abs(x - sx[i]));
                                int dy = Mathf.Min(Mathf.Abs(y - sy[i]), n - Mathf.Abs(y - sy[i]));
                                var d = dx * dx + dy * dy;
                                if (d < bd) { bd = d; best = i; }
                            }
                            px[y * n + x] = sc[best];
                        }
                    break;
                }
            }
            return Make(px, n);
        }

        // --- ice ---------------------------------------------------------------------------------------------

        void ApplyIce(Random rng)
        {
            // light blue .. white .. grey; the world-anchored texture coordinates make each patch sample a different
            // part of the (blotchy, frosted) base texture, so patches differ from one another
            var tone = (float)rng.NextDouble();
            var blue = new Color(0.62f, 0.8f, 1f);
            var white = new Color(0.95f, 0.97f, 1f);
            var grey = new Color(0.62f, 0.65f, 0.7f);
            var colour = tone < 0.5f ? Color.Lerp(blue, white, tone * 2f) : Color.Lerp(white, grey, (tone - 0.5f) * 2f);
            const int n = 256;
            var noise = ValueNoise(rng, n, 3, 3);
            var frost = rng.NextDouble() < 0.5;
            var px = new Color32[n * n];
            for (var i = 0; i < px.Length; i++)
            {
                var v = 0.85f + 0.3f * noise[i];
                var c = new Color(colour.r * v, colour.g * v, colour.b * v, 1f);
                if (frost && rng.NextDouble() < 0.02)
                    c = Color.white;
                px[i] = c;
            }
            Replace(ice, "_BaseMap", Make(px, n));
            ice.SetColor("_BaseColor", new Color(1f, 1f, 1f, Range(rng, 0.4f, 0.9f)));
            ice.SetFloat("_Smoothness", Range(rng, 0.7f, 0.98f));
            // normal map from a height noise, strength 0..1.5
            var strength = Range(rng, 0f, 1.5f);
            var height = ValueNoise(rng, n, 8, 2);
            var nm = new Color32[n * n];
            for (var y = 0; y < n; y++)
                for (var x = 0; x < n; x++)
                {
                    var dx = (height[y * n + (x + 1) % n] - height[y * n + (x + n - 1) % n]) * strength * 4f;
                    var dy = (height[((y + 1) % n) * n + x] - height[((y + n - 1) % n) * n + x]) * strength * 4f;
                    var nrm = new Vector3(-dx, -dy, 1f).normalized;
                    nm[y * n + x] = new Color32((byte)(nrm.x * 127.5f + 127.5f), (byte)(nrm.y * 127.5f + 127.5f), (byte)(nrm.z * 127.5f + 127.5f), 255);
                }
            Replace(ice, "_BumpMap", Make(nm, n));
            ice.EnableKeyword("_NORMALMAP");
            ice.SetFloat("_BumpScale", 1f);
        }

        // --- light -------------------------------------------------------------------------------------------

        void ApplyLight(Random rng, bool heldOut)
        {
            float elev, intensity, kelvin, ambient;
            if (!heldOut)
            {
                elev = Range(rng, TrainElevation.x, TrainElevation.y);
                intensity = Range(rng, TrainIntensity.x, TrainIntensity.y);
                kelvin = Range(rng, TrainKelvin.x, TrainKelvin.y);
                ambient = Range(rng, TrainAmbient.x, TrainAmbient.y);
            }
            else  // the bands outside the training ranges
            {
                elev = rng.Next(2) == 0 ? Range(rng, 6f, 20f) : Range(rng, 80f, 88f);
                intensity = rng.Next(2) == 0 ? Range(rng, 0.3f, 0.6f) : Range(rng, 1.5f, 2.0f);
                kelvin = rng.Next(2) == 0 ? Range(rng, 2500f, 4000f) : Range(rng, 7500f, 10000f);
                ambient = rng.Next(2) == 0 ? Range(rng, 0.08f, 0.2f) : Range(rng, 0.6f, 0.8f);
            }
            if (sun != null)
            {
                sun.transform.rotation = Quaternion.Euler(elev, Range(rng, 0f, 360f), 0f);
                sun.intensity = intensity;
                sun.color = Mathf.CorrelatedColorTemperatureToRGB(kelvin);
                sun.shadows = LightShadows.Soft;
            }
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(ambient, ambient, ambient);
        }

        // --- distractors -------------------------------------------------------------------------------------

        /// <summary>Poisson(1.5) per area (a tile): blue / white painted patches and glossy dry patches, labelled ground.</summary>
        void ApplyDistractors(Random rng, IReadOnlyList<Rect> areas)
        {
            foreach (var d in distractors)
                UnityEngine.Object.DestroyImmediate(d);
            distractors.Clear();
            var paintMesh = new PatchMesh();
            var glossMesh = new PatchMesh();
            foreach (var area in areas)
            {
                var count = Poisson(rng, 1.5);
                for (var i = 0; i < count; i++)
                {
                    var centre = new Vector3(Range(rng, area.xMin, area.xMax), 0f, Range(rng, area.yMin, area.yMax));
                    var sides = new Vector2(Range(rng, 0.4f, 2.5f), Range(rng, 0.4f, 2.5f));
                    var yaw = Range(rng, 0f, Mathf.PI);
                    (rng.Next(2) == 0 ? paintMesh : glossMesh).AddRect(centre, sides, yaw, 0.003f);
                }
            }
            var pc = rng.Next(3) == 0 ? new Color(0.92f, 0.94f, 0.96f) : Color.HSVToRGB(Range(rng, 0.55f, 0.62f), Range(rng, 0.4f, 0.85f), Range(rng, 0.6f, 0.95f));
            paint.SetColor("_BaseColor", pc);
            paint.SetFloat("_Smoothness", Range(rng, 0f, 0.3f));
            glossy.SetColor("_BaseColor", ground.GetColor("_BaseColor"));
            glossy.SetFloat("_Smoothness", Range(rng, 0.8f, 0.98f));
            foreach (var (mesh, mat) in new[] { (paintMesh, paint), (glossMesh, glossy) })
                if (mesh.VertexCount > 0)
                    distractors.Add(mesh.ToGameObject("Distractor", mat, gameObjectLayer: 0));
        }

        // --- helpers -----------------------------------------------------------------------------------------

        void Replace(Material m, string property, Texture2D tex)
        {
            var old = m.GetTexture(property);
            if (old != null && owned.Contains(old))
            {
                owned.Remove(old);
                UnityEngine.Object.DestroyImmediate(old);
            }
            m.SetTexture(property, tex);
            owned.Add(tex);
        }

        static Texture2D Make(Color32[] px, int n)
        {
            var t = new Texture2D(n, n, TextureFormat.RGBA32, true, false) { wrapMode = TextureWrapMode.Repeat, filterMode = FilterMode.Bilinear, hideFlags = HideFlags.DontSave };
            t.SetPixels32(px);
            t.Apply(true);
            return t;
        }

        /// <summary>Value noise in [0, 1], <paramref name="octaves"/> octaves from a coarse grid of <paramref name="cells"/> cells.</summary>
        static float[] ValueNoise(Random rng, int n, int cells, int octaves)
        {
            var result = new float[n * n];
            float amp = 1f, total = 0f;
            for (var o = 0; o < octaves; o++)
            {
                var g = cells << o;
                var lattice = new float[g * g];
                for (var i = 0; i < lattice.Length; i++)
                    lattice[i] = (float)rng.NextDouble();
                for (var y = 0; y < n; y++)
                    for (var x = 0; x < n; x++)
                    {
                        float fx = (float)x / n * g, fy = (float)y / n * g;
                        int x0 = (int)fx, y0 = (int)fy;
                        float tx = Smooth(fx - x0), ty = Smooth(fy - y0);
                        int x1 = (x0 + 1) % g, y1 = (y0 + 1) % g;
                        var v = Mathf.Lerp(Mathf.Lerp(lattice[y0 * g + x0], lattice[y0 * g + x1], tx), Mathf.Lerp(lattice[y1 * g + x0], lattice[y1 * g + x1], tx), ty);
                        result[y * n + x] += amp * v;
                    }
                total += amp;
                amp *= 0.5f;
            }
            for (var i = 0; i < result.Length; i++)
                result[i] /= total;
            return result;
        }

        static float Smooth(float t) => t * t * (3f - 2f * t);

        static float Range(Random rng, float lo, float hi) => lo + (float)rng.NextDouble() * (hi - lo);

        static int Poisson(Random rng, double mean)
        {
            var l = Math.Exp(-mean);
            var k = 0;
            var p = 1.0;
            do { k++; p *= rng.NextDouble(); } while (p > l);
            return k - 1;
        }

        static Material MakeOpaqueLit(string name)
        {
            var m = new Material(Shader.Find("Universal Render Pipeline/Lit")) { name = name, hideFlags = HideFlags.DontSave };
            return m;
        }

        static Material MakeTransparentLit(string name)
        {
            var m = MakeOpaqueLit(name);
            m.SetFloat("_Surface", 1f);   // transparent
            m.SetFloat("_Blend", 0f);     // alpha
            m.SetOverrideTag("RenderType", "Transparent");
            m.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
            m.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
            m.SetInt("_ZWrite", 0);
            m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
            m.renderQueue = (int)RenderQueue.Transparent;
            return m;
        }

        public void Dispose()
        {
            foreach (var d in distractors)
                UnityEngine.Object.DestroyImmediate(d);
            distractors.Clear();
            foreach (var o in owned)
                if (o != null)
                    UnityEngine.Object.DestroyImmediate(o);
            owned.Clear();
        }
    }

    /// <summary>
    /// Flat quads following the terrain (one per 0.1 m cell inside rotated rectangles), a few mm above it: the shape of
    /// the distractor patches. No collider, so a label ray goes through to the ground below: they are labelled ground.
    /// </summary>
    public sealed class PatchMesh
    {
        readonly List<Vector3> vertices = new List<Vector3>();
        readonly List<Vector2> uvs = new List<Vector2>();
        readonly List<int> triangles = new List<int>();
        public int VertexCount => vertices.Count;

        public void AddRect(Vector3 centre, Vector2 sides, float yawRad, float lift, float cell = 0.1f)
        {
            var physics = Physics.defaultPhysicsScene;
            var terrain = LayerMask.GetMask(SimSettings.TerrainLayer);
            float c = Mathf.Cos(yawRad), s = Mathf.Sin(yawRad), h = cell / 2f;
            var ext = 0.5f * Mathf.Sqrt(sides.x * sides.x + sides.y * sides.y);
            for (var gz = -ext; gz <= ext; gz += cell)
                for (var gx = -ext; gx <= ext; gx += cell)
                {
                    var p = new Vector3(centre.x + Mathf.Round(gx / cell) * cell, 0f, centre.z + Mathf.Round(gz / cell) * cell);
                    float dx = p.x - centre.x, dz = p.z - centre.z;
                    if (Mathf.Abs(dx * c + dz * s) > sides.x * 0.5f || Mathf.Abs(-dx * s + dz * c) > sides.y * 0.5f)
                        continue;
                    if (!physics.Raycast(new Vector3(p.x, 50f, p.z), Vector3.down, out var hit, 100f, terrain, QueryTriggerInteraction.Ignore))
                        continue;
                    var b = vertices.Count;
                    foreach (var (ox, oz) in new[] { (-h, -h), (-h, h), (h, h), (h, -h) })
                    {
                        vertices.Add(new Vector3(p.x + ox, hit.point.y + lift, p.z + oz));
                        uvs.Add(new Vector2(p.x + ox, p.z + oz) * 0.5f);
                    }
                    triangles.AddRange(new[] { b, b + 1, b + 2, b, b + 2, b + 3 });
                }
        }

        public GameObject ToGameObject(string name, Material material, int gameObjectLayer)
        {
            var mesh = new Mesh { name = name, hideFlags = HideFlags.DontSave, indexFormat = IndexFormat.UInt32 };
            mesh.SetVertices(vertices);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            var go = new GameObject(name, typeof(MeshFilter), typeof(MeshRenderer)) { hideFlags = HideFlags.DontSave, layer = gameObjectLayer };
            go.GetComponent<MeshFilter>().sharedMesh = mesh;
            var mr = go.GetComponent<MeshRenderer>();
            mr.sharedMaterial = material;
            mr.shadowCastingMode = ShadowCastingMode.Off;
            return go;
        }
    }
}
