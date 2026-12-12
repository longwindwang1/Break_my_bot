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
        /// <summary>Round 2 (docs/unity_handoff.md §14.8): two new held-out families, used only by r2_test_appearance2.</summary>
        public static readonly string[] Round2HeldOutFamilies = { "hex", "planks" };

        /// <summary>Light of a round-2 level: <see cref="Round2"/> the full wider range, <see cref="Round2Dim"/> only its dim tail.</summary>
        public enum LightMode { Round2, Round2Dim }

        public struct LightDraw
        {
            public float ElevationDeg, AzimuthDeg, Intensity, Kelvin, Ambient;
        }

        /// <summary>The result of <see cref="Apply2"/>: the family id and the light that goes into frames.jsonl.</summary>
        public struct Appearance
        {
            public string Family;
            public LightDraw Light;
        }

        /// <summary>CIELAB ΔE the visible ice must have against the ground under it (§14.8 item 3).</summary>
        public const float MinIceDeltaE = 12f;

        /// <summary>The sun and ambient ranges (elevation °, intensity, kelvin, ambient). Held-out draws the outer bands.</summary>
        public static readonly Vector2 TrainElevation = new Vector2(20f, 80f), TrainIntensity = new Vector2(0.6f, 1.5f),
                                       TrainKelvin = new Vector2(4000f, 7500f), TrainAmbient = new Vector2(0.2f, 0.6f);

        readonly Light sun;
        readonly Material ground;
        readonly FrictionZones zones;
        readonly Camera camera;
        readonly Material ice;
        readonly Material paint, glossy, paleMatte, darkGloss, tint;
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
            paleMatte = MakeOpaqueLit("PaleMatte");
            darkGloss = MakeOpaqueLit("DarkGloss");
            tint = MakeOpaqueLit("TintedGround");
            foreach (var m in new[] { ice, paint, glossy, paleMatte, darkGloss, tint })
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

        /// <summary>
        /// Round 2 (§14.8): the same machinery with a wider light range, hard negatives, ice-tinted ground tiles and ice
        /// that differs from the ground by CIELAB ΔE >= <see cref="MinIceDeltaE"/>. The caller draws <paramref name="family"/>
        /// (so each family gets its quota); round 2 never uses round 1's held-out families. Round 1's <see cref="Apply"/>
        /// is unchanged.
        /// </summary>
        public Appearance Apply2(int seed, string family, LightMode lightMode, IReadOnlyList<Rect> patchAreas)
        {
            var rng = new Random(seed);
            var ap = new Appearance { Family = family };
            ApplyGround(rng, family);
            var tintColour = IceColour((float)rng.NextDouble());
            ApplyIceContrasted(rng, tintColour);
            ap.Light = ApplyLight2(rng, lightMode);
            if (camera != null)
                camera.backgroundColor = Color.HSVToRGB(Range(rng, 0.52f, 0.62f), Range(rng, 0.1f, 0.5f), Range(rng, 0.6f, 1f));
            if (patchAreas != null)
                ApplyHardNegatives(rng, patchAreas, tintColour);
            return ap;
        }

        // --- ground ------------------------------------------------------------------------------------------

        Color groundTexMean = Color.gray, groundMean = Color.gray;

        static Color MeanColour(Texture2D tex)
        {
            double r = 0, g = 0, b = 0;
            var px = tex.GetPixels32();
            foreach (var c in px)
            {
                r += c.r;
                g += c.g;
                b += c.b;
            }
            var n = Math.Max(1, px.Length) * 255.0;
            return new Color((float)(r / n), (float)(g / n), (float)(b / n), 1f);
        }

        void ApplyGround(Random rng, string family)
        {
            var a = Color.HSVToRGB(Range(rng, 0f, 1f), Range(rng, 0f, 0.5f), Range(rng, 0.25f, 0.95f));
            var b = Color.HSVToRGB(Range(rng, 0f, 1f), Range(rng, 0f, 0.5f), Range(rng, 0.25f, 0.95f));
            var tex = GroundTexture(rng, family, a, b);
            Replace(ground, "_BaseMap", tex);
            var tint = Color.HSVToRGB(Range(rng, 0f, 1f), Range(rng, 0f, 0.25f), Range(rng, 0.8f, 1.1f));
            ground.SetColor("_BaseColor", tint);
            ground.SetFloat("_Smoothness", Range(rng, 0f, 0.4f));
            groundTexMean = MeanColour(tex);
            groundMean = groundTexMean * tint;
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
                case "hex":  // round 2 held out: hexagonal pavers with grout lines
                {
                    var nx = rng.Next(4, 9);
                    var ny = Mathf.Max(2, 2 * Mathf.RoundToInt(nx * 1.1547f / 2f));
                    var k = nx * ny;
                    var sx = new float[k];
                    var sy = new float[k];
                    var sc = new Color32[k];
                    float dx0 = (float)n / nx, dy0 = (float)n / ny;
                    for (var j = 0; j < ny; j++)
                        for (var i = 0; i < nx; i++)
                        {
                            var q = j * nx + i;
                            sx[q] = (i + 0.5f * (j & 1)) * dx0 + Range(rng, -0.08f, 0.08f) * dx0;
                            sy[q] = (j + 0.5f) * dy0 + Range(rng, -0.08f, 0.08f) * dy0;
                            sc[q] = Color.Lerp(a, b, 0.4f * (float)rng.NextDouble());
                        }
                    var groutWidth = Range(rng, 1.5f, 4f);
                    var groutColour = (Color32)(b * 0.6f);
                    for (var y = 0; y < n; y++)
                        for (var x = 0; x < n; x++)
                        {
                            float d1 = float.MaxValue, d2 = float.MaxValue;
                            var best = 0;
                            for (var q = 0; q < k; q++)
                            {
                                var ddx = Mathf.Abs(x - sx[q]);
                                var ddy = Mathf.Abs(y - sy[q]);
                                ddx = Mathf.Min(ddx, n - ddx);
                                ddy = Mathf.Min(ddy, n - ddy);
                                var d = Mathf.Sqrt(ddx * ddx + ddy * ddy);
                                if (d < d1) { d2 = d1; d1 = d; best = q; }
                                else if (d < d2) d2 = d;
                            }
                            px[y * n + x] = d2 - d1 < groutWidth ? groutColour : sc[best];
                        }
                    break;
                }
                case "planks":  // round 2 held out: boards with their own tone, end joints and grain noise
                {
                    var theta = (float)(rng.NextDouble() * Math.PI);
                    float c = Mathf.Cos(theta), sn = Mathf.Sin(theta);
                    var width = rng.Next(12, 41);
                    var length = rng.Next(60, 161);
                    var grain = ValueNoise(rng, n, 24, 2);
                    var seed = rng.Next();
                    for (var y = 0; y < n; y++)
                        for (var x = 0; x < n; x++)
                        {
                            float u = x * c + y * sn, v = -x * sn + y * c;
                            var board = Mathf.FloorToInt(v / width);
                            var offset = Hash(seed, board, 0) % length;
                            var seg = Mathf.FloorToInt((u + offset) / length);
                            var tone = (Hash(seed, board, seg + 7) & 1023) / 1023f;
                            var col = Color.Lerp(a, b, 0.15f + 0.7f * tone);
                            col = Color.Lerp(col, col * 0.75f, 0.5f * grain[y * n + x]);
                            var gap = Mathf.Repeat(v, width) < 1.5f || Mathf.Repeat(u + offset, length) < 1.5f;
                            px[y * n + x] = gap ? (Color32)(b * 0.5f) : (Color32)col;
                        }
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

        static int Hash(int seed, int a, int b)
        {
            unchecked
            {
                var h = seed * 73856093 ^ a * 19349663 ^ b * 83492791;
                h ^= h >> 13;
                h *= 1274126177;
                return h & 0x7fffffff;
            }
        }

        /// <summary>The ice colour range: light blue .. white .. grey, tone 0..1.</summary>
        public static Color IceColour(float tone)
        {
            var blue = new Color(0.62f, 0.8f, 1f);
            var white = new Color(0.95f, 0.97f, 1f);
            var grey = new Color(0.62f, 0.65f, 0.7f);
            return tone < 0.5f ? Color.Lerp(blue, white, tone * 2f) : Color.Lerp(white, grey, (tone - 0.5f) * 2f);
        }

        /// <summary>CIE76 ΔE between two sRGB colours (D65).</summary>
        public static float DeltaE(Color a, Color b) => (ToLab(a) - ToLab(b)).magnitude;

        static Vector3 ToLab(Color c)
        {
            static float Lin(float v) => v <= 0.04045f ? v / 12.92f : Mathf.Pow((v + 0.055f) / 1.055f, 2.4f);
            static float F(float t) => t > 0.008856f ? Mathf.Pow(t, 1f / 3f) : 7.787f * t + 16f / 116f;
            float r = Lin(Mathf.Clamp01(c.r)), g = Lin(Mathf.Clamp01(c.g)), bl = Lin(Mathf.Clamp01(c.b));
            var x = (0.4124564f * r + 0.3575761f * g + 0.1804375f * bl) / 0.95047f;
            var y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * bl;
            var z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * bl) / 1.08883f;
            float fx = F(x), fy = F(y), fz = F(z);
            return new Vector3(116f * fy - 16f, 500f * (fx - fy), 200f * (fy - fz));
        }

        /// <summary>
        /// The ice of a round-2 level: tone and opacity are redrawn (up to 50 times) until the blended ice differs from the
        /// plain ground and from the ice-tinted ground by <see cref="MinIceDeltaE"/>; if no draw gets there, the best one
        /// is pushed lighter or darker, whichever gives more contrast.
        /// </summary>
        void ApplyIceContrasted(Random rng, Color tintedGroundTone)
        {
            var tintedMean = groundTexMean * tintedGroundTone;
            var bestColour = Color.white;
            var bestAlpha = 0.6f;
            var best = -1f;
            for (var t = 0; t < 50; t++)
            {
                var colour = IceColour((float)rng.NextDouble());
                var alpha = Range(rng, 0.4f, 0.9f);
                var m = MinContrast(colour, alpha, tintedMean);
                if (m > best)
                {
                    best = m;
                    bestColour = colour;
                    bestAlpha = alpha;
                }
                if (m >= MinIceDeltaE)
                    break;
            }
            if (best < MinIceDeltaE)
            {
                var lighter = Color.Lerp(bestColour, Color.white, 0.6f);
                var darker = bestColour * 0.55f;
                bestColour = MinContrast(lighter, bestAlpha, tintedMean) >= MinContrast(darker, bestAlpha, tintedMean) ? lighter : darker;
            }
            LastIceDeltaE = MinContrast(bestColour, bestAlpha, tintedMean);
            ApplyIce(rng, bestColour, bestAlpha);
        }

        /// <summary>Smallest ΔE of the last round-2 ice against the plain and the tinted ground (for the checks).</summary>
        public float LastIceDeltaE { get; private set; }

        /// <summary>The ice texture's mean brightness is 1 (0.85 + 0.3 x noise mean 0.5), so the colour blends as it is.</summary>
        float MinContrast(Color iceColour, float alpha, Color tintedMean)
        {
            Color Blend(Color under) => alpha * iceColour + (1f - alpha) * under;
            return Mathf.Min(DeltaE(Blend(groundMean), groundMean), DeltaE(Blend(tintedMean), tintedMean));
        }

        void ApplyIce(Random rng, Color? colourOverride = null, float? alphaOverride = null)
        {
            // light blue .. white .. grey; the world-anchored texture coordinates make each patch sample a different
            // part of the (blotchy, frosted) base texture, so patches differ from one another
            var tone = (float)rng.NextDouble();
            var colour = colourOverride ?? IceColour(tone);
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
            ice.SetColor("_BaseColor", new Color(1f, 1f, 1f, alphaOverride ?? Range(rng, 0.4f, 0.9f)));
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

        /// <summary>
        /// Round 2 light (§14.8): elevation 5-80° (30 % of levels at 5-20°), intensity 0.25-1.5 (30 % at most 0.5), 2700-9000 K,
        /// ambient 0.05-0.6. <see cref="LightMode.Round2Dim"/> makes the level dim: elevation 5-20° or intensity at most 0.5
        /// (one of the two at random), the other drawn as usual.
        /// </summary>
        public static LightDraw DrawLight2(Random rng, LightMode mode)
        {
            var low = mode == LightMode.Round2Dim && rng.Next(2) == 0;   // dim by the sun's height, else by intensity
            var forceDimIntensity = mode == LightMode.Round2Dim && !low;
            var elev = low || rng.NextDouble() < 0.3 ? Range(rng, 5f, 20f) : Range(rng, 20f, 80f);
            var intensity = forceDimIntensity || rng.NextDouble() < 0.3 ? Range(rng, 0.25f, 0.5f) : Range(rng, 0.5f, 1.5f);
            return new LightDraw
            {
                ElevationDeg = elev,
                Intensity = intensity,
                Kelvin = Range(rng, 2700f, 9000f),
                Ambient = Range(rng, 0.05f, 0.6f),
                AzimuthDeg = Range(rng, 0f, 360f),
            };
        }

        LightDraw ApplyLight2(Random rng, LightMode mode)
        {
            var d = DrawLight2(rng, mode);
            if (sun != null)
            {
                sun.transform.rotation = Quaternion.Euler(d.ElevationDeg, d.AzimuthDeg, 0f);
                sun.intensity = d.Intensity;
                sun.color = Mathf.CorrelatedColorTemperatureToRGB(d.Kelvin);
                sun.shadows = LightShadows.Soft;
            }
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(d.Ambient, d.Ambient, d.Ambient);
            return d;
        }

        // --- hard negatives (round 2) ------------------------------------------------------------------------

        static float Luminance(Color c) => 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;

        /// <summary>
        /// Round 2 (§14.8 item 2), all labelled ground: Poisson(3) patches per tile of four kinds (pale matte in the colours
        /// of ice, dark glossy like wet ground, round 1's blue / white paint and glossy dry ground), and in 20 % of tiles a
        /// tile-sized patch that tints the ground with a colour from the ice range (keeping the ground's own texture).
        /// </summary>
        void ApplyHardNegatives(Random rng, IReadOnlyList<Rect> areas, Color tintTone)
        {
            foreach (var d in distractors)
                UnityEngine.Object.DestroyImmediate(d);
            distractors.Clear();
            var meshes = new[] { new PatchMesh(), new PatchMesh(), new PatchMesh(), new PatchMesh() };   // pale, dark, paint, glossy
            var tintMesh = new PatchMesh();
            foreach (var area in areas)
            {
                if (rng.NextDouble() < 0.2)
                    tintMesh.AddRect(new Vector3(area.center.x, 0f, area.center.y), new Vector2(area.width, area.height), 0f, 0.002f);
                var count = Poisson(rng, 3.0);
                for (var i = 0; i < count; i++)
                {
                    var centre = new Vector3(Range(rng, area.xMin, area.xMax), 0f, Range(rng, area.yMin, area.yMax));
                    var sides = new Vector2(Range(rng, 0.4f, 2.5f), Range(rng, 0.4f, 2.5f));
                    var yaw = Range(rng, 0f, Mathf.PI);
                    meshes[rng.Next(4)].AddRect(centre, sides, yaw, 0.003f);
                }
            }
            // pale matte: sand, white, light grey or pale blue, luminance 0.6-0.95, smoothness up to 0.3
            Color pale;
            var hue = new[] { 0.11f, 0f, 0f, 0.58f }[rng.Next(4)];
            var sat = hue == 0f ? Range(rng, 0f, 0.05f) : Range(rng, 0.1f, 0.35f);
            var tries = 0;
            do { pale = Color.HSVToRGB(hue, sat, Range(rng, 0.6f, 1f)); } while ((Luminance(pale) < 0.6f || Luminance(pale) > 0.95f) && ++tries < 50);
            paleMatte.SetColor("_BaseColor", pale);
            paleMatte.SetFloat("_Smoothness", Range(rng, 0f, 0.3f));
            // dark glossy: luminance 0.05-0.3, smoothness 0.8 and up
            Color dark;
            var dhue = Range(rng, 0f, 1f);
            tries = 0;
            do { dark = Color.HSVToRGB(dhue, Range(rng, 0f, 0.4f), Range(rng, 0.1f, 0.5f)); } while ((Luminance(dark) < 0.05f || Luminance(dark) > 0.3f) && ++tries < 50);
            darkGloss.SetColor("_BaseColor", dark);
            darkGloss.SetFloat("_Smoothness", Range(rng, 0.8f, 0.98f));
            // round 1's distractors
            var pc = rng.Next(3) == 0 ? new Color(0.92f, 0.94f, 0.96f) : Color.HSVToRGB(Range(rng, 0.55f, 0.62f), Range(rng, 0.4f, 0.85f), Range(rng, 0.6f, 0.95f));
            paint.SetColor("_BaseColor", pc);
            paint.SetFloat("_Smoothness", Range(rng, 0f, 0.3f));
            glossy.SetColor("_BaseColor", ground.GetColor("_BaseColor"));
            glossy.SetFloat("_Smoothness", Range(rng, 0.8f, 0.98f));
            // ice-tinted ground tiles: the ground texture with a tint from the ice range
            tint.SetTexture("_BaseMap", ground.GetTexture("_BaseMap"));
            tint.SetColor("_BaseColor", tintTone);
            tint.SetFloat("_Smoothness", ground.GetFloat("_Smoothness"));
            var mats = new[] { paleMatte, darkGloss, paint, glossy };
            for (var k = 0; k < meshes.Length; k++)
                if (meshes[k].VertexCount > 0)
                    distractors.Add(meshes[k].ToGameObject("HardNegative", mats[k], gameObjectLayer: 0));
            if (tintMesh.VertexCount > 0)
                distractors.Add(tintMesh.ToGameObject("TintedGround", tint, gameObjectLayer: 0));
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
