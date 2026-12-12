using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;

namespace BMB
{
    /// <summary>One frame's terrain-risk window at the base pose: heights, ice kind, occlusion (docs/unity_handoff.md §14.4).</summary>
    public sealed class RgbWindow
    {
        /// <summary>Row-major [ny, nx] like the yaml (height[j][i], x fastest): world z (Isaac frame) of the vertical terrain rays.</summary>
        public float[] Height;
        /// <summary>FrictionZones.KindAt at each ray hit: 0 none, 1 visible, 2 hidden.</summary>
        public byte[] Ice;
        /// <summary>1 where a ray from the camera to the point hits terrain closer than range − (tol0 + tol1 · range).</summary>
        public byte[] Occluded;
        public int Nx, Ny;
    }

    /// <summary>
    /// The Go2's front RGB camera (docs/unity_handoff.md §14.3) and the ground-truth labels for it (§14.4). The camera is
    /// a child of the URDF's <c>front_camera</c> link with an identity local rotation, so it looks along the base forward
    /// axis. Rendering is manual (<c>camera.enabled = false</c>, <see cref="Capture"/> renders on demand). Image rows
    /// are written top row first, as the yaml says; Unity's textures start at the bottom, so every readout flips.
    /// </summary>
    public sealed class RgbCamera : MonoBehaviour
    {
        public const string MountName = "front_camera";

        public Camera Cam { get; private set; }
        public RgbIceSpec Spec { get; private set; }
        public int Width => Spec.Camera.Width;
        public int Height => Spec.Camera.Height;

        RenderTexture target;
        Texture2D readback;
        TerrainRiskWindow window;
        float resolution;

        /// <summary>Adds the camera under the robot's <c>front_camera</c> link (no extra offset: the link is the mount).</summary>
        public static RgbCamera Attach(Transform robot, RobotInterface itf)
        {
            var mount = FindDeep(robot, MountName) ?? throw new System.InvalidOperationException($"{robot.name} has no {MountName} link");
            var go = new GameObject("RgbCamera") { hideFlags = HideFlags.DontSave };
            go.transform.SetParent(mount, false);
            go.transform.localPosition = Vector3.zero;
            go.transform.localRotation = Quaternion.identity;
            var rgb = go.AddComponent<RgbCamera>();
            rgb.Init(itf);
            return rgb;
        }

        public static Transform FindDeep(Transform root, string name)
        {
            if (root.name == name)
                return root;
            for (var i = 0; i < root.childCount; i++)
            {
                var found = FindDeep(root.GetChild(i), name);
                if (found != null)
                    return found;
            }
            return null;
        }

        void Init(RobotInterface itf)
        {
            Spec = itf.RgbIce ?? throw new System.InvalidOperationException("robot_interface.yaml has no rgb_ice section");
            window = itf.TerrainRisk.Window;
            resolution = itf.TerrainRisk.Resolution;
            var c = Spec.Camera;
            Cam = gameObject.AddComponent<Camera>();
            Cam.enabled = false;
            Cam.fieldOfView = c.VerticalFovDeg;
            Cam.nearClipPlane = c.NearM;
            Cam.farClipPlane = 50f;
            Cam.cullingMask = ~(LayerBit(FrictionZones.DebugOverlayLayer) | LayerBit("UI"));
            Cam.clearFlags = CameraClearFlags.SolidColor;
            Cam.backgroundColor = new Color(0.6f, 0.75f, 0.95f);
            target = new RenderTexture(c.Width, c.Height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { name = "RgbCamera", hideFlags = HideFlags.DontSave };
            target.Create();
            Cam.targetTexture = target;
            readback = new Texture2D(c.Width, c.Height, TextureFormat.RGB24, false, false) { hideFlags = HideFlags.DontSave };
        }

        static int LayerBit(string layer)
        {
            var l = LayerMask.NameToLayer(layer);
            return l < 0 ? 0 : 1 << l;
        }

        /// <summary>Renders and returns the image: rows top first, RGB, 8 bit (W · H · 3 bytes).</summary>
        public byte[] Capture()
        {
            Cam.Render();
            var previous = RenderTexture.active;
            RenderTexture.active = target;
            readback.ReadPixels(new Rect(0, 0, Width, Height), 0, 0, false);
            RenderTexture.active = previous;
            var raw = readback.GetRawTextureData<byte>();
            var rowBytes = Width * 3;
            var image = new byte[rowBytes * Height];
            for (var r = 0; r < Height; r++)
                NativeArray<byte>.Copy(raw, (Height - 1 - r) * rowBytes, image, r * rowBytes, rowBytes);  // flip: texture row 0 is the bottom
            return image;
        }

        /// <summary>The camera frame in the Isaac world frame: position and (w, x, y, z).</summary>
        public void Pose(out Vector3 position, out Vector4 quatWxyz)
        {
            position = IsaacFrame.PolarToIsaac(Cam.transform.position);
            quatWxyz = IsaacFrame.QuatToIsaac(Cam.transform.rotation);
        }

        /// <summary>
        /// Label of every pixel, rows top first: 0 ground, 1 visible ice, 2 other (any other collider, or nothing
        /// within 50 m). Hidden ice is 0. The ray of pixel (c, r) starts at the camera and goes through its centre.
        /// </summary>
        public byte[] Labels(FrictionZones zones)
        {
            var n = Width * Height;
            var mask = ~(LayerBit(SimSettings.RobotLayer) | LayerBit(SimSettings.ScanOnlyLayer) | LayerBit(FrictionZones.IceVisualLayer) |
                         LayerBit(FrictionZones.DebugOverlayLayer) | LayerBit("Ignore Raycast"));
            var terrainLayer = LayerMask.NameToLayer(SimSettings.TerrainLayer);
            var commands = new NativeArray<RaycastCommand>(n, Allocator.TempJob);
            var results = new NativeArray<RaycastHit>(n, Allocator.TempJob);
            var q = new QueryParameters(mask, false, QueryTriggerInteraction.Ignore, false);
            for (var r = 0; r < Height; r++)
                for (var c = 0; c < Width; c++)
                {
                    var ray = Cam.ViewportPointToRay(new Vector3((c + 0.5f) / Width, 1f - (r + 0.5f) / Height, 0f));
                    commands[r * Width + c] = new RaycastCommand(ray.origin, ray.direction, q, 50f);
                }
            RaycastCommand.ScheduleBatch(commands, results, 128, 1, default).Complete();
            var labels = new byte[n];
            for (var i = 0; i < n; i++)
            {
                var hit = results[i];
                if (hit.colliderInstanceID == 0)
                    labels[i] = 2;
                else if (hit.collider.gameObject.layer == terrainLayer)
                    labels[i] = (byte)(zones != null && zones.KindAt(hit.point) == FrictionZones.KindVisibleIce ? 1 : 0);
                else
                    labels[i] = 2;
            }
            commands.Dispose();
            results.Dispose();
            return labels;
        }

        /// <summary>
        /// The terrain-risk window at a base pose (x forward, y left in the base yaw frame): vertical ray heights, the
        /// ice kind at each hit, and whether the camera sees the point (the yaml's occlusion test). Heights are world z
        /// in the Isaac frame (= Unity y).
        /// </summary>
        public RgbWindow Window(Transform robotBase, FrictionZones zones)
        {
            int nx = window.Nx, ny = window.Ny, n = nx * ny;
            var terrainMask = LayerBit(SimSettings.TerrainLayer);
            var fwd = Vector3.ProjectOnPlane(robotBase.forward, Vector3.up).normalized;
            var left = -Vector3.Cross(Vector3.up, fwd);
            var origin = robotBase.position;
            var tol = Spec.Projection.OcclusionTolM;
            var camPos = Cam.transform.position;
            var down = new NativeArray<RaycastCommand>(n, Allocator.TempJob);
            var downHits = new NativeArray<RaycastHit>(n, Allocator.TempJob);
            var q = new QueryParameters(terrainMask, false, QueryTriggerInteraction.Ignore, false);
            for (var j = 0; j < ny; j++)
                for (var i = 0; i < nx; i++)
                {
                    var p = origin + fwd * (window.X0 + resolution * i) + left * (window.Y0 + resolution * j);
                    down[j * nx + i] = new RaycastCommand(new Vector3(p.x, origin.y + 50f, p.z), Vector3.down, q, 100f);
                }
            RaycastCommand.ScheduleBatch(down, downHits, 128, 1, default).Complete();

            var w = new RgbWindow { Nx = nx, Ny = ny, Height = new float[n], Ice = new byte[n], Occluded = new byte[n] };
            var fallback = 0f;
            for (var k = 0; k < n && fallback == 0f; k++)
                if (downHits[k].colliderInstanceID != 0)
                    fallback = downHits[k].point.y;
            var toPoint = new NativeArray<RaycastCommand>(n, Allocator.TempJob);
            var toPointHits = new NativeArray<RaycastHit>(n, Allocator.TempJob);
            var range = new float[n];
            for (var k = 0; k < n; k++)
            {
                var hit = downHits[k];
                var has = hit.colliderInstanceID != 0;
                var point = has ? hit.point : new Vector3(origin.x, fallback, origin.z);
                if (!has)  // outside the level: the base's ground height, so the point stays finite; never observed as ice
                {
                    var i = k % nx;
                    var j = k / nx;
                    var pp = origin + fwd * (window.X0 + resolution * i) + left * (window.Y0 + resolution * j);
                    point = new Vector3(pp.x, fallback, pp.z);
                }
                w.Height[k] = point.y;
                w.Ice[k] = has && zones != null ? zones.KindAt(point) : (byte)0;
                var d = point - camPos;
                range[k] = d.magnitude;
                toPoint[k] = new RaycastCommand(camPos, d / Mathf.Max(range[k], 1e-6f), q, range[k]);
            }
            RaycastCommand.ScheduleBatch(toPoint, toPointHits, 128, 1, default).Complete();
            for (var k = 0; k < n; k++)
            {
                var h = toPointHits[k];
                w.Occluded[k] = (byte)(h.colliderInstanceID != 0 && h.distance < range[k] - (tol[0] + tol[1] * range[k]) ? 1 : 0);
            }
            down.Dispose();
            downHits.Dispose();
            toPoint.Dispose();
            toPointHits.Dispose();
            return w;
        }

        void OnDestroy()
        {
            if (target != null)
                target.Release();
            if (target != null)
                DestroyImmediate(target);
            if (readback != null)
                DestroyImmediate(readback);
        }
    }
}
