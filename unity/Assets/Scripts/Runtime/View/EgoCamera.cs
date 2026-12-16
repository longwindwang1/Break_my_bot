using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

namespace BMB
{
    /// <summary>
    /// The Go2's own view: an RGB camera at the URDF's <c>front_camera</c> link (base frame, Isaac axes:
    /// x 0.32715, y −0.00003, z 0.04297, no rotation), rendered on demand into a small texture.
    /// - The camera is body-fixed: it pitches and rolls with the base. <see cref="pitchDownDeg"/> tilts it further.
    /// - It is not parented to the articulation; its pose is set from <see cref="Go2Body"/> at each capture.
    /// - It sees what the game shows (obstacles, painted ice, deceptive covers that look like ground), not the
    ///   overlays: the ghost robot and every <see cref="LineRenderer"/> (goal ring, paths, brush cursor) are hidden
    ///   while it renders.
    /// - Capture is synchronous (GPU readback stalls a frame); fine for on-demand looks, not for a 50 Hz stream.
    /// </summary>
    public sealed class EgoCamera : MonoBehaviour
    {
        /// <summary>front_camera_joint origin in the base frame (Isaac axes), from go2_description.urdf.</summary>
        public static readonly Vector3 MountIsaac = new Vector3(0.32715f, -0.00003f, 0.04297f);

        [SerializeField] Go2Body body;
        [SerializeField, Min(16)] int width = 320;
        [SerializeField, Min(16)] int height = 240;
        [Tooltip("Vertical field of view (deg)")]
        [SerializeField, Range(10f, 150f)] float verticalFov = 70f;
        [Tooltip("Extra downward tilt on top of the URDF mount (deg)")]
        [SerializeField, Range(-30f, 60f)] float pitchDownDeg = 0f;
        [SerializeField] float nearClip = 0.05f;
        [SerializeField] float farClip = 30f;

        Camera cam;
        RenderTexture target;
        Texture2D readback;
        readonly List<Renderer> hidden = new List<Renderer>();

        public Go2Body Body => body;
        public int Width => width;
        public int Height => height;
        public float VerticalFov => verticalFov;
        public float PitchDownDeg => pitchDownDeg;
        public Camera Camera => cam;

        /// <summary>The robot's EgoCamera, added to its GameObject on first use.</summary>
        public static EgoCamera Ensure(Go2Body robot)
        {
            var ego = robot.GetComponent<EgoCamera>();
            if (ego == null)
            {
                ego = robot.gameObject.AddComponent<EgoCamera>();
                ego.body = robot;
            }
            return ego;
        }

        /// <summary>Changes resolution / optics; null keeps the current value.</summary>
        public void Configure(int? w = null, int? h = null, float? vfov = null, float? pitchDown = null)
        {
            width = Mathf.Clamp(w ?? width, 16, 2048);
            height = Mathf.Clamp(h ?? height, 16, 2048);
            verticalFov = Mathf.Clamp(vfov ?? verticalFov, 10f, 150f);
            pitchDownDeg = Mathf.Clamp(pitchDown ?? pitchDownDeg, -30f, 60f);
        }

        /// <summary>World pose of the camera (Unity frame; looks along +z of the returned rotation).</summary>
        public void Pose(out Vector3 position, out Quaternion rotation)
        {
            var baseRot = body.BaseRotation;
            position = body.BasePosition + baseRot * IsaacFrame.PolarFromIsaac(MountIsaac);
            rotation = baseRot * Quaternion.Euler(pitchDownDeg, 0f, 0f);
        }

        /// <summary>
        /// Renders the current view and returns it as an RGB24 texture (row 0 = bottom, Unity convention). The texture is
        /// owned and reused by this component: copy it if you keep it past the next capture.
        /// </summary>
        public Texture2D Capture()
        {
            if (body == null)
                body = GetComponent<Go2Body>();
            if (body == null)
                throw new System.InvalidOperationException("EgoCamera needs a Go2Body");
            EnsureResources();

            Pose(out var pos, out var rot);
            cam.transform.SetPositionAndRotation(pos, rot);
            cam.fieldOfView = verticalFov;
            cam.nearClipPlane = nearClip;
            cam.farClipPlane = farClip;
            cam.aspect = (float)width / height;

            HideOverlays();
            try
            {
                Render();
            }
            finally
            {
                RestoreOverlays();
            }

            var previous = RenderTexture.active;
            RenderTexture.active = target;
            readback.ReadPixels(new Rect(0, 0, width, height), 0, 0, false);
            readback.Apply(false);
            RenderTexture.active = previous;
            return readback;
        }

        public byte[] CapturePng() => Capture().EncodeToPNG();

        public byte[] CaptureJpg(int quality = 85) => Capture().EncodeToJPG(Mathf.Clamp(quality, 1, 100));

        /// <summary>Captures and writes a PNG (or JPG if the path ends in .jpg/.jpeg); returns the full path.</summary>
        public string CaptureToFile(string path, int jpgQuality = 85)
        {
            var ext = Path.GetExtension(path).ToLowerInvariant();
            var bytes = ext is ".jpg" or ".jpeg" ? CaptureJpg(jpgQuality) : CapturePng();
            var full = Path.GetFullPath(path);
            Directory.CreateDirectory(Path.GetDirectoryName(full));
            File.WriteAllBytes(full, bytes);
            return full;
        }

        void Render()
        {
            var request = new RenderPipeline.StandardRequest { destination = target };
            if (RenderPipeline.SupportsRenderRequest(cam, request))
                RenderPipeline.SubmitRenderRequest(cam, request);
            else
                cam.Render();  // built-in pipeline
        }

        void EnsureResources()
        {
            if (cam == null)
            {
                var go = new GameObject("EgoCamera") { hideFlags = HideFlags.DontSave };
                // Same scene as the robot, so a headless preview-scene robot is seen in its own scene.
                if (go.scene != gameObject.scene && gameObject.scene.IsValid())
                    UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(go, gameObject.scene);
                cam = go.AddComponent<Camera>();
                cam.enabled = false;  // renders only when asked
                cam.clearFlags = CameraClearFlags.Skybox;
                cam.cullingMask = ~0;
                if (gameObject.scene.IsValid() && gameObject.scene != UnityEngine.SceneManagement.SceneManager.GetActiveScene())
                    cam.scene = gameObject.scene;  // preview scene (HeadlessWorld)
            }
            if (target == null || target.width != width || target.height != height)
            {
                if (target != null)
                {
                    target.Release();
                    Destroy(target);
                }
                target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32) { name = "EgoCameraRT", antiAliasing = 1 };
                target.Create();
                cam.targetTexture = target;
            }
            if (readback == null || readback.width != width || readback.height != height)
            {
                if (readback != null)
                    Destroy(readback);
                readback = new Texture2D(width, height, TextureFormat.RGB24, false) { name = "EgoCameraImage" };
            }
        }

        void HideOverlays()
        {
            hidden.Clear();
            foreach (var g in FindObjectsByType<GhostRobot>(FindObjectsSortMode.None))
                foreach (var r in g.Renderers)
                    Hide(r);
            foreach (var l in FindObjectsByType<LineRenderer>(FindObjectsSortMode.None))
                Hide(l);
        }

        void Hide(Renderer r)
        {
            if (r != null && r.enabled)
            {
                r.enabled = false;
                hidden.Add(r);
            }
        }

        void RestoreOverlays()
        {
            foreach (var r in hidden)
                if (r != null)
                    r.enabled = true;
            hidden.Clear();
        }

        void OnDestroy()
        {
            if (target != null)
            {
                target.Release();
                Destroy(target);
            }
            if (readback != null)
                Destroy(readback);
            if (cam != null)
                Destroy(cam.gameObject);
        }
    }
}
