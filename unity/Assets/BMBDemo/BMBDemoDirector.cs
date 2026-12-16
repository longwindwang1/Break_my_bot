using BMB;
using UnityEngine;

/// <summary>
/// Scripted Playground demo for the portfolio video. Added at runtime by "BMB Demo/Record Playground".
/// Uses only the public game API (DisturbanceManager, Go2Controller, ClaudePilot), so it does exactly what a
/// player could do with the tools. Everything happens in Play mode; the scene asset is not modified.
/// Timeline: walk a circle -> ice -> pushes -> thrown balls -> pilot order toward a 40 cm pit with the
/// safety layer on (lookahead halt) -> the same order with it off (falls in).
/// </summary>
public class BMBDemoDirector : MonoBehaviour
{
    public bool showCaptions = true;
    public bool ReadyToRecord { get; private set; }
    public bool Finished { get; private set; }

    Go2Controller robot;
    DisturbanceManager manager;
    ClaudePilot pilot;

    float t0 = -1f;
    string caption = "";
    string sub = "";

    const float End = 40f;

    const string Version = "v5 (pit 3 m, extra lookahead tick while recording)";

    void Start()
    {
        Debug.Log($"BMBDemoDirector {Version}");
        robot = FindAnyObjectByType<Go2Controller>();
        manager = FindAnyObjectByType<DisturbanceManager>();
        pilot = FindAnyObjectByType<ClaudePilot>();
        if (robot == null || manager == null)
        {
            Debug.LogError("BMBDemoDirector: open the Playground scene (needs Go2Controller and DisturbanceManager).");
            Finished = true;
            return;
        }
        StartCoroutine(Run());
    }

    Vector3 Pos => robot.Body.BasePosition;

    Vector3 FlatVelocityDir()
    {
        var v = robot.Body.BaseComLinearVelocity; v.y = 0f;
        return v.sqrMagnitude > 1e-4f ? v.normalized : Vector3.forward;
    }

    static Vector2 ToIsaacXY(Vector3 unity)
    {
        var i = IsaacFrame.PolarToIsaac(unity);
        return new Vector2(i.x, i.y);
    }

    void Drive(Vector3 cmd) => robot.CommandOverride = cmd;   // (vx, vy, wz) base frame, like the player's stick

    // The pilot's lookahead dreams a fixed real-time budget per rendered frame. The Recorder runs at a
    // constant 30 fps of game time, so each simulated second gets fewer dream steps than in normal
    // real-time play. During the pilot segment we add one more tick per frame to restore that budget.
    bool extraLookahead;

    void Update()
    {
        if (extraLookahead && pilot != null) pilot.TickLookahead(6);
    }

    System.Collections.IEnumerator Wait(float seconds)
    {
        float until = Time.time + seconds;
        while (Time.time < until) yield return null;
    }

    System.Collections.IEnumerator Run()
    {
        while (!robot.Initialized) yield return null;
        yield return null;
        var ui = FindAnyObjectByType<GameUI>();
        if (ui != null) ui.ShowHelp(false);   // the CONTROLS panel opens on start and covers the robot
        if (pilot != null && pilot.Engaged) pilot.Release();
        manager.HardMode = true;          // 40 cm pit, as in the pilot experiments
        yield return Wait(1.5f);          // stand up and settle

        ReadyToRecord = true;
        t0 = Time.time;

        // --- 0-7 s: walk a circle -------------------------------------------------------------------------
        caption = "Break My Bot: Unitree Go2 + learned world model";
        sub = "Robust student policy (PPO teacher -> DAgger student) running in Unity physics";
        Drive(new Vector3(0.5f, 0f, 0.3f));
        yield return Wait(4f);

        // --- 7-17 s: ice --------------------------------------------------------------------------------------
        caption = "Ice (mu 0.05) painted ahead";
        sub = "The dynamics model was trained on normal physics only, so ice is surprising -> CUSUM alarm";
        var ahead = FlatVelocityDir();
        manager.PaintFriction(Pos + ahead * 1.2f, 1.6f, 0.05f);
        yield return Wait(7f);
        manager.ClearFriction();

        // --- 17-27 s: pushes ----------------------------------------------------------------------------------
        caption = "Pushes and a thrown ball";
        sub = "Detected in the same control step; the blue ghost is the world model's imagined next 0.5 s";
        yield return Wait(1f);
        manager.Push(ToIsaacXY(Vector3.Cross(Vector3.up, FlatVelocityDir()) * 0.9f));
        yield return Wait(2.5f);
        {
            var side = -Vector3.Cross(Vector3.up, FlatVelocityDir());
            var origin = Pos + side * 3f + Vector3.up * 1.2f;
            manager.ThrowBall(origin, DisturbanceManager.AimVelocity(origin, Pos + Vector3.up * 0.1f, 7f), 1.5f);
        }
        yield return Wait(3f);
        manager.ClearBalls();

        // --- 35-38 s: line up and measure heading --------------------------------------------------------------
        caption = "Now an LLM pilot gives the orders";
        sub = "High-level \"walk to (x, y)\" commands; the RL policy executes them at 50 Hz";
        Drive(new Vector3(0.4f, 0f, 0f));
        yield return Wait(0.6f);
        var a = Pos;
        yield return Wait(1.2f);
        var heading = Pos - a; heading.y = 0f;
        heading = heading.sqrMagnitude > 1e-4f ? heading.normalized : FlatVelocityDir();
        Drive(Vector3.zero);
        yield return Wait(0.5f);

        if (pilot == null)
        {
            Debug.LogWarning("BMBDemoDirector: no ClaudePilot in the scene; skipping the pilot segment.");
            Finished = true;
            yield break;
        }

        // --- 38-51 s: pit + pilot with the safety layer on ----------------------------------------------------
        var start = Pos;
        manager.PlaceObstacle(new GroundFeature { type = GroundFeatureType.Pit, size = new Vector2(3f, 3f), height = 0.4f },
            start + heading * 4.5f);   // near edge 3 m ahead, as in the lookahead experiment (halts ~0.5 m short)
        var goal = ToIsaacXY(start + heading * 7.5f);
        robot.CommandOverride = null;
        pilot.Veto = true;
        caption = "Walk to the goal across a 40 cm pit. Safety layer ON";
        sub = "The world model keeps imagining 1 s ahead and halts the order if P(fall) > 0.5";
        yield return Wait(0.5f);
        extraLookahead = true;
        int fallsBefore = robot.Falls;
        var r1 = pilot.Toolbox.WalkTo(goal.x, goal.y, 0.8f, "demo: straight at the goal");
        Debug.Log($"BMBDemoDirector: first order {r1.outcome}: {r1.detail}");
        yield return Wait(8f);
        Debug.Log($"BMBDemoDirector: safety ON segment ended; halts {pilot.Halts}, vetoes {pilot.Vetoes}, falls in segment {robot.Falls - fallsBefore}");
        extraLookahead = false;
        fallsBefore = robot.Falls;

        // --- 51-62 s: same order, safety layer off -------------------------------------------------------------
        caption = "Same order, safety layer OFF";
        sub = "Without the world-model veto and lookahead, the robot walks into the pit";
        pilot.Veto = false;
        var r2 = pilot.Toolbox.WalkTo(goal.x, goal.y, 0.8f, "demo: veto off");
        Debug.Log($"BMBDemoDirector: second order {r2.outcome}: {r2.detail}");
        yield return Wait(6f);
        Debug.Log($"BMBDemoDirector: safety OFF segment ended; falls in segment {robot.Falls - fallsBefore}");

        pilot.Veto = true;
        if (pilot.Engaged) pilot.Release();
        caption = "github.com/longwindwang1/Break_my_bot";
        sub = "Three-person team course project: Isaac Lab + PyTorch training, Unity deployment";
        yield return Wait(Mathf.Max(0f, End - (Time.time - t0)));
        Finished = true;
    }

    void OnGUI()
    {
        if (!showCaptions || t0 < 0f || string.IsNullOrEmpty(caption)) return;
        float s = Screen.height / 1080f;
        var main = new GUIStyle(GUI.skin.label) { fontSize = Mathf.RoundToInt(36 * s), alignment = TextAnchor.MiddleCenter, fontStyle = FontStyle.Bold, wordWrap = true };
        var small = new GUIStyle(main) { fontSize = Mathf.RoundToInt(24 * s), fontStyle = FontStyle.Normal };
        main.normal.textColor = Color.white;
        small.normal.textColor = new Color(0.85f, 0.95f, 1f);
        // Below the HUD's top bar, between its left tool strip and right status column.
        float w = Screen.width * 0.6f, x = (Screen.width - w) / 2f - Screen.width * 0.04f, y = 70 * s, h = 110 * s;
        var old = GUI.color;
        GUI.color = new Color(0f, 0f, 0f, 0.6f);
        GUI.DrawTexture(new Rect(x, y, w, h), Texture2D.whiteTexture);
        GUI.color = old;
        GUI.Label(new Rect(x, y + 8 * s, w, 50 * s), caption, main);
        GUI.Label(new Rect(x, y + 58 * s, w, 44 * s), sub, small);
    }
}
