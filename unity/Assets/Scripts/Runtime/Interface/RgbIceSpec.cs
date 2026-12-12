using System.Collections.Generic;

namespace BMB
{
    /// <summary>
    /// robot_interface.yaml → rgb_ice: the front-camera visible-ice segmentation model (W9). Python reader:
    /// models/rgb_ice/; Unity-side description: docs/unity_handoff.md §14.
    /// </summary>
    public sealed class RgbIceSpec
    {
        public RgbCameraSpec Camera { get; set; }
        public float RateHz { get; set; }
        public List<string> Classes { get; set; }
        public RgbProjectionSpec Projection { get; set; }
        public PosedFramesSpec PosedFrames { get; set; }
    }

    public sealed class RgbCameraSpec
    {
        public string MountLink { get; set; }
        public float[] MountXyz { get; set; }
        public float[] MountRpy { get; set; }
        public int Width { get; set; }
        public int Height { get; set; }
        public float HfovDeg { get; set; }
        public float NearM { get; set; }

        /// <summary>Unity's Camera.fieldOfView is vertical: 2 atan(tan(hfov/2) · H / W) (88.51° for 120°, 320 × 180).</summary>
        public float VerticalFovDeg =>
            2f * UnityEngine.Mathf.Atan(UnityEngine.Mathf.Tan(HfovDeg * 0.5f * UnityEngine.Mathf.Deg2Rad) * Height / Width) * UnityEngine.Mathf.Rad2Deg;
    }

    public sealed class RgbProjectionSpec
    {
        /// <summary>A window point is occluded if a ray from the camera hits closer than range − (tol[0] + tol[1] · range).</summary>
        public float[] OcclusionTolM { get; set; }
    }

    public sealed class PosedFramesSpec
    {
        public float[] Quantiles { get; set; }
        public PoseQuantiles V1 { get; set; }
        public PoseQuantiles V2 { get; set; }
    }

    public sealed class PoseQuantiles
    {
        public float[] BaseHeightM { get; set; }
        public float[] RollDeg { get; set; }
        public float[] PitchDeg { get; set; }
    }

    /// <summary>terrain_risk.window: nx × ny points of resolution m, yaw-aligned, centred on the base (x forward, y left).</summary>
    public sealed class TerrainRiskSpec
    {
        public float Resolution { get; set; }
        public TerrainRiskWindow Window { get; set; }
    }

    public sealed class TerrainRiskWindow
    {
        public int Nx { get; set; }
        public int Ny { get; set; }
        public float X0 { get; set; }
        public float Y0 { get; set; }
    }
}
