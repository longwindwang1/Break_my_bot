using NUnit.Framework;
using UnityEngine;

namespace BMB.Tests
{
    /// <summary>docs/unity_handoff.md §14.1: ice is visible or hidden, the physics is the same, only visible ice is drawn.</summary>
    public class IceKindTests
    {
        static FrictionZones Make()
        {
            var zones = new GameObject("zones").AddComponent<FrictionZones>();
            zones.Configure(new Vector2(20f, 20f));
            return zones;
        }

        [Test]
        public void Kind_follows_mu_and_the_hidden_flag()
        {
            var zones = Make();
            try
            {
                zones.Paint(new Vector3(1f, 0f, 1f), 0.5f, 0.1f);                // visible ice
                zones.Paint(new Vector3(-3f, 0f, 1f), 0.5f, 0.1f, hidden: true);  // hidden ice
                zones.Paint(new Vector3(1f, 0f, -3f), 0.5f, 0.7f, hidden: true);  // not ice: the flag does nothing
                Assert.AreEqual(FrictionZones.KindVisibleIce, zones.KindAt(new Vector3(1f, 0f, 1f)));
                Assert.AreEqual(FrictionZones.KindHiddenIce, zones.KindAt(new Vector3(-3f, 0f, 1f)));
                Assert.AreEqual(FrictionZones.KindNone, zones.KindAt(new Vector3(1f, 0f, -3f)));
                Assert.AreEqual(FrictionZones.KindNone, zones.KindAt(new Vector3(5f, 0f, 5f)), "unpainted");
                Assert.AreEqual(FrictionZones.KindNone, zones.KindAt(new Vector3(500f, 0f, 5f)), "outside the grid");
                Assert.AreEqual(zones.MuAt(new Vector3(1f, 0f, 1f)), zones.MuAt(new Vector3(-3f, 0f, 1f)), 0f, "same physics for both kinds");
            }
            finally
            {
                Object.DestroyImmediate(zones.gameObject);
            }
        }

        [Test]
        public void Visible_wins_where_painted_over_and_erase_clears_the_kind()
        {
            var zones = Make();
            try
            {
                var p = new Vector3(0f, 0f, 0f);
                zones.Paint(p, 0.5f, 0.1f, hidden: true);
                Assert.AreEqual(FrictionZones.KindHiddenIce, zones.KindAt(p));
                zones.Paint(p, 0.5f, 0.1f);  // painting visible ice over it
                Assert.AreEqual(FrictionZones.KindVisibleIce, zones.KindAt(p));
                zones.Erase(p, 0.6f);
                Assert.AreEqual(FrictionZones.KindNone, zones.KindAt(p));
                zones.Paint(p, 0.5f, 0.1f);
                zones.ClearAll();
                Assert.AreEqual(FrictionZones.KindNone, zones.KindAt(p));
            }
            finally
            {
                Object.DestroyImmediate(zones.gameObject);
            }
        }

        [Test]
        public void Only_visible_ice_is_drawn_and_on_its_own_layer()
        {
            var zones = Make();
            try
            {
                zones.Paint(new Vector3(2f, 0f, 2f), 0.5f, 0.1f);
                var visibleCells = zones.PaintedCells;
                zones.Paint(new Vector3(-2f, 0f, 2f), 0.5f, 0.1f, hidden: true);
                zones.RebuildOverlay();
                var drawn = zones.transform.Find("VisibleIce");
                Assert.IsNotNull(drawn);
                Assert.AreEqual(LayerMask.NameToLayer(FrictionZones.IceVisualLayer), drawn.gameObject.layer);
                var mesh = drawn.GetComponent<MeshFilter>().sharedMesh;
                Assert.AreEqual(visibleCells * 4, mesh.vertexCount, "four vertices per visible cell, none for hidden ice");
                Assert.Greater(visibleCells, 0);
            }
            finally
            {
                Object.DestroyImmediate(zones.gameObject);
            }
        }

        [Test]
        public void The_two_layers_exist_and_differ()
        {
            var ice = LayerMask.NameToLayer(FrictionZones.IceVisualLayer);
            var overlay = LayerMask.NameToLayer(FrictionZones.DebugOverlayLayer);
            Assert.GreaterOrEqual(ice, 0);
            Assert.GreaterOrEqual(overlay, 0);
            Assert.AreNotEqual(ice, overlay);
        }
    }
}
