using System;
using NUnit.Framework;
using UnityEngine;
using BMB.Editor;
using Random = System.Random;

namespace BMB.Tests
{
    /// <summary>docs/unity_handoff.md §14.8: the round-2 light ranges, the new families, the ice contrast and the ice_contrast field.</summary>
    public class RgbDataTests
    {
        [Test]
        public void Round2_light_is_inside_the_spec_ranges_with_30_percent_dim_tails()
        {
            var rng = new Random(1);
            const int n = 4000;
            int lowSun = 0, lowIntensity = 0;
            for (var i = 0; i < n; i++)
            {
                var d = AppearanceRandomizer.DrawLight2(rng, AppearanceRandomizer.LightMode.Round2);
                Assert.That(d.ElevationDeg, Is.InRange(5f, 80f));
                Assert.That(d.Intensity, Is.InRange(0.25f, 1.5f));
                Assert.That(d.Kelvin, Is.InRange(2700f, 9000f));
                Assert.That(d.Ambient, Is.InRange(0.05f, 0.6f));
                Assert.That(d.AzimuthDeg, Is.InRange(0f, 360f));
                if (d.ElevationDeg <= 20f) lowSun++;
                if (d.Intensity <= 0.5f) lowIntensity++;
            }
            Assert.AreEqual(0.3f, lowSun / (float)n, 0.03f, "elevation 5-20 deg for 30 % of levels");
            Assert.AreEqual(0.3f, lowIntensity / (float)n, 0.03f, "intensity <= 0.5 for 30 % of levels");
        }

        [Test]
        public void Round2_dim_light_is_always_low_sun_or_low_intensity()
        {
            var rng = new Random(2);
            int sun = 0, intensity = 0;
            for (var i = 0; i < 2000; i++)
            {
                var d = AppearanceRandomizer.DrawLight2(rng, AppearanceRandomizer.LightMode.Round2Dim);
                var lowSun = d.ElevationDeg <= 20f;
                var dimLight = d.Intensity <= 0.5f;
                Assert.IsTrue(lowSun || dimLight, $"draw {i}: elevation {d.ElevationDeg}, intensity {d.Intensity}");
                if (lowSun) sun++;
                if (dimLight) intensity++;
            }
            Assert.Greater(sun, 800, "both ways of being dim occur");
            Assert.Greater(intensity, 800);
        }

        [Test]
        public void Round2_held_out_families_are_new_ones()
        {
            CollectionAssert.AreEquivalent(new[] { "hex", "planks" }, AppearanceRandomizer.Round2HeldOutFamilies);
            foreach (var f in AppearanceRandomizer.Round2HeldOutFamilies)
            {
                CollectionAssert.DoesNotContain(AppearanceRandomizer.TrainFamilies, f);
                CollectionAssert.DoesNotContain(AppearanceRandomizer.HeldOutFamilies, f, "round 1's families stay out of round 2's set");
            }
        }

        [Test]
        public void DeltaE_matches_known_cielab_values()
        {
            Assert.AreEqual(0f, AppearanceRandomizer.DeltaE(Color.gray, Color.gray), 1e-4f);
            Assert.AreEqual(100f, AppearanceRandomizer.DeltaE(Color.black, Color.white), 0.1f);
            // sRGB red (255,0,0) is about L 53.2, a 80.1, b 67.2; green about L 87.7, a -86.2, b 83.2: ΔE76 about 170
            Assert.AreEqual(170f, AppearanceRandomizer.DeltaE(Color.red, Color.green), 2f);
        }

        static AppearanceRandomizer Make(out Material ground, out GameObject go)
        {
            ground = new Material(Shader.Find("Universal Render Pipeline/Lit")) { hideFlags = HideFlags.DontSave };
            go = new GameObject("RgbDataTest") { hideFlags = HideFlags.HideAndDontSave };
            var zones = go.AddComponent<FrictionZones>();
            return new AppearanceRandomizer(null, ground, zones, null);
        }

        static byte[] GroundBytes(Material m) => ((Texture2D)m.GetTexture("_BaseMap")).GetRawTextureData();

        [Test]
        public void New_families_are_deterministic_per_seed_and_differ_from_each_other()
        {
            var r = Make(out var ground, out var go);
            try
            {
                var a = new byte[2][];
                var i = 0;
                foreach (var family in AppearanceRandomizer.Round2HeldOutFamilies)
                {
                    r.Apply2(7, family, AppearanceRandomizer.LightMode.Round2, null);
                    var first = GroundBytes(ground);
                    r.Apply2(7, family, AppearanceRandomizer.LightMode.Round2, null);
                    CollectionAssert.AreEqual(first, GroundBytes(ground), family + " is deterministic");
                    r.Apply2(8, family, AppearanceRandomizer.LightMode.Round2, null);
                    CollectionAssert.AreNotEqual(first, GroundBytes(ground), family + " changes with the seed");
                    a[i++] = first;
                }
                CollectionAssert.AreNotEqual(a[0], a[1]);
            }
            finally
            {
                r.Dispose();
                UnityEngine.Object.DestroyImmediate(go);
                UnityEngine.Object.DestroyImmediate(ground);
            }
        }

        [Test]
        public void Round2_visible_ice_always_differs_from_the_ground_by_delta_e_12()
        {
            var r = Make(out var ground, out var go);
            try
            {
                var families = new[] { "checker", "noise", "tiles", "speckle", "hex", "planks" };
                for (var seed = 0; seed < 120; seed++)
                {
                    r.Apply2(seed, families[seed % families.Length], AppearanceRandomizer.LightMode.Round2, null);
                    Assert.GreaterOrEqual(r.LastIceDeltaE, AppearanceRandomizer.MinIceDeltaE, $"seed {seed} {families[seed % families.Length]}");
                }
            }
            finally
            {
                r.Dispose();
                UnityEngine.Object.DestroyImmediate(go);
                UnityEngine.Object.DestroyImmediate(ground);
            }
        }

        static void Fill(byte[] rgb, byte[] label, int w, int x0, int x1, byte value, byte kind)
        {
            for (var y = 0; y < 10; y++)
                for (var x = x0; x < x1; x++)
                {
                    var i = y * w + x;
                    rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = value;
                    label[i] = kind;
                }
        }

        [Test]
        public void Ice_contrast_compares_ice_with_the_ground_next_to_it_only()
        {
            const int w = 20, h = 10;
            var rgb = new byte[w * h * 3];
            var label = new byte[w * h];
            Fill(rgb, label, w, 0, 5, 200, 1);     // ice
            Fill(rgb, label, w, 5, 8, 100, 0);     // ground within 3 px of the ice
            Fill(rgb, label, w, 8, 20, 0, 0);      // ground further away: not counted
            Assert.AreEqual(100f, RgbDataGenerator.IceContrast(rgb, label, w, h), 1e-3f);
            Fill(rgb, label, w, 0, 5, 100, 0);     // no ice in the frame
            Assert.AreEqual(-1f, RgbDataGenerator.IceContrast(rgb, label, w, h));
            Fill(rgb, label, w, 0, 20, 50, 1);     // ice everywhere, no ground to compare with
            Assert.AreEqual(-1f, RgbDataGenerator.IceContrast(rgb, label, w, h));
        }
    }
}
