using NUnit.Framework;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace BMB.Tests
{
    /// <summary>
    /// docs/unity_handoff.md §14.7 camera convention: a small red quad at a known point must appear at the pixel the yaml's
    /// pinhole formula predicts (±1 px), upright, and the label ray of that pixel must hit it.
    /// </summary>
    public class RgbCameraTests
    {
        static GameObject Robot() =>
            (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(Editor.Go2Setup.PrefabPath));

        [Test]
        public void Camera_is_at_the_urdf_mount_and_looks_along_the_base_forward_axis()
        {
            var itf = RobotInterface.Load();
            var robot = Robot();
            try
            {
                robot.transform.SetPositionAndRotation(new Vector3(1f, 0.5f, -2f), Quaternion.Euler(0f, 37f, 0f));
                var rgb = RgbCamera.Attach(robot.transform, itf);
                var body = robot.GetComponent<Go2Body>();
                var inBase = IsaacFrame.PolarInBase(body.BaseRotation, rgb.Cam.transform.position - body.BasePosition);
                var m = itf.RgbIce.Camera.MountXyz;
                Assert.AreEqual(m[0], inBase.x, 1e-3f);
                Assert.AreEqual(m[1], inBase.y, 1e-3f);
                Assert.AreEqual(m[2], inBase.z, 1e-3f);
                Assert.Less(Vector3.Angle(rgb.Cam.transform.forward, body.BaseRotation * Vector3.forward), 0.01f, "optical axis = base +x");
                Assert.Less(Vector3.Angle(rgb.Cam.transform.up, body.BaseRotation * Vector3.up), 0.01f);
                Assert.AreEqual(88.51f, itf.RgbIce.Camera.VerticalFovDeg, 0.01f);
            }
            finally
            {
                Object.DestroyImmediate(robot);
            }
        }

        [Test]
        public void A_red_quad_lands_on_the_pixel_the_pinhole_formula_predicts()
        {
            var itf = RobotInterface.Load();
            var robot = Robot();
            GameObject quad = null;
            RgbCamera rgb = null;
            try
            {
                robot.transform.SetPositionAndRotation(new Vector3(0f, 0.5f, 0f), Quaternion.Euler(0f, 30f, 0f));
                rgb = RgbCamera.Attach(robot.transform, itf);
                var cam = rgb.Cam.transform;
                var spec = itf.RgbIce.Camera;
                // a point in the camera frame (X forward, Y left, Z up), Isaac axes
                var (X, Y, Z) = (3f, 0.6f, -0.15f);
                var world = cam.position + cam.forward * X - cam.right * Y + cam.up * Z;
                quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
                quad.transform.position = world;
                quad.transform.rotation = Quaternion.LookRotation(world - cam.position);  // faces the camera
                quad.transform.localScale = Vector3.one * 0.3f;
                var mat = new Material(Shader.Find("Universal Render Pipeline/Unlit")) { hideFlags = HideFlags.DontSave };
                mat.SetColor("_BaseColor", Color.red);
                quad.GetComponent<MeshRenderer>().sharedMaterial = mat;

                var image = rgb.Capture();
                double su = 0, sv = 0;
                var n = 0;
                for (var r = 0; r < spec.Height; r++)
                    for (var c = 0; c < spec.Width; c++)
                    {
                        var i = (r * spec.Width + c) * 3;
                        if (image[i] > 200 && image[i + 1] < 60 && image[i + 2] < 60)
                        {
                            su += c + 0.5;
                            sv += r + 0.5;
                            n++;
                        }
                    }
                Assert.Greater(n, 10, "the quad is visible");
                var f = spec.Width / 2f / Mathf.Tan(spec.HfovDeg / 2f * Mathf.Deg2Rad);
                var u = spec.Width / 2f - f * Y / X;   // yaml rgb_ice.camera
                var v = spec.Height / 2f - f * Z / X;
                Assert.AreEqual(u, su / n, 1.0, "column");
                Assert.AreEqual(v, sv / n, 1.0, "row: Z below the axis is lower in the image, row 0 is the top");

                Physics.SyncTransforms();
                var labels = rgb.Labels(null);
                var pixel = (int)(sv / n) * spec.Width + (int)(su / n);
                Assert.AreEqual(2, labels[pixel], "the label ray of that pixel hits the quad (an 'other' collider)");
            }
            finally
            {
                if (quad != null)
                    Object.DestroyImmediate(quad);
                Object.DestroyImmediate(robot);
            }
        }
    }
}
