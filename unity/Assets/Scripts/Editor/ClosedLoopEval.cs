using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace BMB.Editor
{
    /// <summary>
    /// Experiment 1 in Unity physics (docs/unity_handoff.md §13.2): does answering a world-model alarm with the
    /// cautious gait reduce falls after a physics change, and is it the alarm's timing or only walking slower?
    /// Same protocol as the Isaac harness (isaac/eval_risk_slowdown.py); the summary is isaac/closed_loop_summary.py.
    /// - One headless world per (seed, event, arm): v1 and v2, N robots each, on flat + random-rough Isaac tiles.
    /// - Episode: 1000 policy steps; the event just before step 250 (all feet to μ 0.1 / 0.05, or +1 m/s in a random
    ///   horizontal direction); a fall ends the robot's run (it is retired).
    /// - One command per episode: vx U(0.3, 1), vy U(−0.2, 0.2), heading mode with |wz| ≤ 0.5.
    /// - Robot e gets the same tile, spawn, payload, COM, gains, command and push direction in every arm of a seed.
    /// - Arms: none (shadow world model), always, oracle-latch, surprisal-hold, yoked-hold (+ optional
    ///   surprisal-latch, surprisal-reset for v2).
    /// Output: experiments/w8_closed_loop/unity/runs/&lt;run_id&gt;/{per_env.csv, alarms.csv, args.json}.
    /// </summary>
    public static class ClosedLoopEval
    {
        public static string OutputDir => Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", "w8_closed_loop", "unity"));

        /// <summary>The columns of isaac/closed_loop_summary.py's per_env.csv, in order.</summary>
        public static readonly string[] Columns =
        {
            "run_id", "engine", "terrain", "seed", "mode", "response", "hold_s", "latency", "policy", "env", "event",
            "alive_at_event", "fell_after_event", "fall_step", "post_steps", "dist_post_m", "cautious_steps_post",
            "first_alarm_step", "n_alarms_post", "falls_total", "dist_total_m", "cautious_steps_total", "alarms_total",
            "falls_ice_none", "falls_ice_visible", "falls_ice_hidden",
        };

        public static readonly string[] Events = { "none", "mu_0.1", "mu_0.05", "push_1.0" };
        public static readonly string[] RequiredArms = { "none", "always", "oracle-latch", "surprisal-hold", "yoked-hold" };
        public static readonly string[] OptionalArms = { "surprisal-latch", "surprisal-reset" };

        const float HoldSeconds = 2f;
        const float PushSpeed = 1f;
        const float HeadingStiffness = 0.5f, MaxTurn = 0.5f;

        public sealed class Options
        {
            public int RobotsPerPolicy = 128;
            public int Steps = 1000;
            public int EventStep = 250;
            public int[] Seeds = { 0, 1, 2 };
            public string[] Events = ClosedLoopEval.Events;
            public string[] Arms = RequiredArms;
            public int TilesPerSide = 6;
            public float Border = 20f;
            /// <summary>Share of flat tiles; the rest is random rough at difficulty 0–0.5.</summary>
            public float FlatShare = 0.5f;
            public EvalPolicy[] Policies = { EvalPolicy.V1, EvalPolicy.V2 };
            /// <summary>Output root (runs/ is created below it).</summary>
            public string OutDir = OutputDir;
        }

        /// <summary>One robot's draws (shared by every arm of a seed).</summary>
        public struct EnvCommand
        {
            public float Vx, Vy, Heading;
            /// <summary>Push direction (Isaac world, rad).</summary>
            public float PushAngle;

            public static EnvCommand Sample(UnityEval.EnvDraw draw)
            {
                var rng = new System.Random(draw.CommandSeed);
                var c = new EnvCommand
                {
                    Vx = UnityEval.Uniform(rng, 0.3f, 1f),
                    Vy = UnityEval.Uniform(rng, -0.2f, 0.2f),
                    Heading = UnityEval.Uniform(rng, -Mathf.PI, Mathf.PI),
                };
                c.PushAngle = UnityEval.Uniform(new System.Random(draw.PushSeed), -Mathf.PI, Mathf.PI);
                return c;
            }

            /// <summary>Isaac's heading mode: wz = clip(stiffness · wrap(target − heading), ±0.5).</summary>
            public Vector3 At(float heading) =>
                new Vector3(Vx, Vy, Mathf.Clamp(HeadingStiffness * PilotDrive.Wrap(Heading - heading), -MaxTurn, MaxTurn));
        }

        sealed class Robot
        {
            public Go2Controller C;
            public int Policy, Env;
            public EnvCommand Command;
            public bool Alive = true;
            public int FallStep = -1;
            public int PostSteps, CautiousPost, CautiousTotal, AlarmsPost, AlarmsTotal, FirstAlarm = -1;
            public double DistPost, DistTotal;
            public Vector3 LastPos;
            public readonly List<(int step, bool cusum)> AlarmTrain = new List<(int, bool)>();
            public List<(int step, bool cusum)> Replay;
            public int ReplayNext;
        }

        static (string mode, string response, string hold, string latency) ArmFields(string arm) => arm switch
        {
            "none" => ("none", "", "", ""),
            "always" => ("always", "", "", ""),
            "oracle-latch" => ("oracle", "latch", "", "1"),
            "surprisal-hold" => ("surprisal", "hold", "2", "1"),
            "surprisal-latch" => ("surprisal", "latch", "2", "1"),
            "surprisal-reset" => ("surprisal", "reset", "", "1"),
            "yoked-hold" => ("yoked", "hold", "2", "1"),
            _ => throw new ArgumentException($"unknown arm {arm}"),
        };

        static bool NeedsWorldModel(string arm) => arm != "always" && arm != "oracle-latch";

        public static string RunId(string arm, string ev, int seed) => $"unity_{arm}_{ev}_s{seed}";

        /// <summary>
        /// Yoked replay: within one (event, policy) group, a seeded random order of the robots; each robot takes its
        /// successor's alarm train. Returns successor[env].
        /// </summary>
        public static int[] YokedSuccessor(int count, int seed, int policy)
        {
            var order = Enumerable.Range(0, count).ToArray();
            var rng = new System.Random(unchecked(seed * 31337 + policy * 977 + 5));
            for (var i = order.Length - 1; i > 0; i--)
            {
                var j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
            var successor = new int[count];
            for (var i = 0; i < count; i++)
                successor[order[i]] = order[(i + 1) % count];
            return successor;
        }

        /// <summary>
        /// Runs one arm of one (seed, event); yields progress 0–1 per policy step. Alarm trains of a surprisal-hold run
        /// go to <paramref name="trains"/> (key: policy, env), and a yoked-hold run replays them from there.
        /// </summary>
        public static IEnumerator<float> RunArm(string arm, string ev, int seed, Options o,
                                                Dictionary<(int, int), List<(int, bool)>> trains)
        {
            var (mode, response, hold, latency) = ArmFields(arm);
            var runId = RunId(arm, ev, seed);
            var world = HeadlessWorld.Create(flatGround: false);
            var policies = new List<PolicyRunner>();
            WorldModelRunner wm = null;
            try
            {
                var itf = world.Interface;
                UnityEval.BuildTileArena(world, o.TilesPerSide, o.Border, seed, new[] { (IsaacTileType.RandomRough, 1f) },
                                         new Vector2(0f, 0.5f), out var tiles, o.FlatShare);
                var order = UnityEval.TileOrder(tiles.Count, seed);
                var useWm = NeedsWorldModel(arm);
                if (useWm)
                    wm = WorldModelRunner.Load(itf);
                foreach (var p in o.Policies)
                    policies.Add(PolicyRunner.Load(p.Variant, itf));

                var robots = new List<Robot>();
                for (var p = 0; p < o.Policies.Length; p++)
                {
                    if (arm == "surprisal-reset" && o.Policies[p].Variant != "v2")
                        continue;
                    var successor = arm == "yoked-hold" ? YokedSuccessor(o.RobotsPerPolicy, seed, p) : null;
                    for (var e = 0; e < o.RobotsPerPolicy; e++)
                    {
                        var draw = UnityEval.EnvDraw.Sample(seed, e, itf.NumJoints);
                        var tile = tiles[order[e % order.Length]];
                        var centre = new Vector3(tile.centre.x, 0f, tile.centre.y);
                        var c = world.AddRobot(o.Policies[p].Variant, centre + draw.Offset, draw.Yaw, footFriction: 1f,
                                               resetOnFall: false, sharedPolicy: policies[p], sharedWorldModel: wm);
                        c.SetFallCriteria(0f, 0f);  // base contact only, as Isaac's eval
                        draw.ApplyDynamics(c);
                        var r = new Robot { C = c, Policy = p, Env = e, Command = EnvCommand.Sample(draw), LastPos = c.Body.BasePosition };
                        var resp = c.Response;
                        resp.HoldSeconds = HoldSeconds;
                        switch (arm)
                        {
                            case "none":
                                resp.ListenToMonitor = false;
                                break;
                            case "always":
                                resp.ForceCautious(0);
                                break;
                            case "oracle-latch":
                                if (ev.StartsWith("mu_"))
                                    resp.ForceCautious(o.EventStep + 1);
                                else if (ev.StartsWith("push"))
                                    resp.ForceCautious(o.EventStep + 1, o.EventStep + resp.HoldSteps);
                                break;
                            case "surprisal-hold":
                                resp.Mode = AlarmResponseMode.Hold;
                                break;
                            case "surprisal-latch":
                                resp.Mode = AlarmResponseMode.Latch;
                                break;
                            case "surprisal-reset":
                                resp.Mode = AlarmResponseMode.Reset;
                                break;
                            case "yoked-hold":
                                resp.Mode = AlarmResponseMode.Hold;
                                resp.ListenToMonitor = false;
                                if (trains == null || !trains.TryGetValue((p, successor[e]), out r.Replay))
                                    throw new InvalidOperationException($"{runId}: run surprisal-hold of seed {seed}, {ev} first (no alarm train for env {successor[e]})");
                                break;
                        }
                        c.SurpriseAlarm += (_, m) => r.AlarmTrain.Add((m.EpisodeStep, m.Detector.CusumAlarm));
                        robots.Add(r);
                    }
                }

                var terrainMask = LayerMask.GetMask(SimSettings.TerrainLayer);
                var decimation = itf.Timing.Decimation;
                for (var k = 0; k < o.Steps; k++)
                {
                    foreach (var r in robots)
                    {
                        if (!r.Alive)
                            continue;
                        var body = r.C.Body;
                        if (k == o.EventStep)
                        {
                            if (ev == "mu_0.1")
                                r.C.FootFriction.SetFootMu(0.1f);
                            else if (ev == "mu_0.05")
                                r.C.FootFriction.SetFootMu(0.05f);
                            else if (ev == "push_1.0")
                            {
                                var dv = new Vector3(Mathf.Cos(r.Command.PushAngle), Mathf.Sin(r.Command.PushAngle), 0f) * PushSpeed;
                                body.Root.linearVelocity += IsaacFrame.PolarFromIsaac(dv);
                            }
                        }
                        r.C.CommandOverride = r.Command.At(CommandSampler.Heading(body.BaseRotation));
                        var cautious = r.C.Response.IsCautious(k);
                        r.CautiousTotal += cautious ? 1 : 0;
                        if (k >= o.EventStep)
                            r.CautiousPost += cautious ? 1 : 0;
                    }
                    for (var i = 0; i < decimation; i++)
                        world.Step();

                    foreach (var r in robots)
                    {
                        if (!r.Alive)
                            continue;
                        // replayed alarms of step k act from step k + 1, like the monitor's own
                        if (r.Replay != null)
                            while (r.ReplayNext < r.Replay.Count && r.Replay[r.ReplayNext].step <= k)
                            {
                                var (s, cusum) = r.Replay[r.ReplayNext++];
                                if (s == k)
                                    r.C.Response.OnAlarm(k, cusum);
                            }
                        var body = r.C.Body;
                        var pos = body.BasePosition;
                        var d = new Vector2(pos.x - r.LastPos.x, pos.z - r.LastPos.z).magnitude;
                        r.LastPos = pos;
                        r.DistTotal += d;
                        if (k >= o.EventStep)
                        {
                            r.DistPost += d;
                            r.PostSteps++;
                        }
                        if (body.BaseTouches(world.Physics, terrainMask) || pos.y < -5f)
                        {
                            r.Alive = false;
                            r.FallStep = k;
                            world.Retire(r.C);
                        }
                    }
                    yield return (k + 1f) / o.Steps;
                }

                foreach (var r in robots)
                {
                    r.AlarmsTotal = r.AlarmTrain.Count;
                    foreach (var (s, _) in r.AlarmTrain)
                        if (s >= o.EventStep)
                        {
                            r.AlarmsPost++;
                            if (r.FirstAlarm < 0)
                                r.FirstAlarm = s;
                        }
                    if (arm == "surprisal-hold" && trains != null)
                        trains[(r.Policy, r.Env)] = r.AlarmTrain;
                }
                Write(runId, arm, ev, seed, o, robots, mode, response, hold, latency);
            }
            finally
            {
                world.Dispose();
                foreach (var p in policies)
                    p.Dispose();
                wm?.Dispose();
            }
        }

        static string I(int v) => v.ToString(CultureInfo.InvariantCulture);
        static string F(double v) => v.ToString("0.####", CultureInfo.InvariantCulture);

        static void Write(string runId, string arm, string ev, int seed, Options o, List<Robot> robots,
                          string mode, string response, string hold, string latency)
        {
            var dir = Path.Combine(o.OutDir, "runs", runId);
            Directory.CreateDirectory(dir);
            var csv = new StringBuilder(string.Join(",", Columns)).Append('\n');
            var alarms = new StringBuilder("run_id,env,step,kind,policy\n");
            foreach (var r in robots)
            {
                var policy = o.Policies[r.Policy].Name;
                var aliveAtEvent = r.FallStep < 0 || r.FallStep >= o.EventStep;
                var fellAfter = r.FallStep >= o.EventStep;
                var fell = r.FallStep >= 0 ? 1 : 0;
                csv.Append(string.Join(",", runId, "unity", "unity_flat_rough", I(seed), mode, response, hold, latency, policy, I(r.Env), ev,
                    aliveAtEvent ? "1" : "0", fellAfter ? "1" : "0", I(r.FallStep), I(r.PostSteps), F(r.DistPost), I(r.CautiousPost),
                    I(r.FirstAlarm), I(r.AlarmsPost), I(fell), F(r.DistTotal), I(r.CautiousTotal), I(r.AlarmsTotal),
                    I(fell), "0", "0")).Append('\n');
                // §13.2 columns, plus the policy: env ids repeat across the two policies of a run
                foreach (var (s, cusum) in r.AlarmTrain)
                    alarms.Append($"{runId},{r.Env},{s},{(cusum ? "cusum" : "spike")},{policy}\n");
            }
            File.WriteAllText(Path.Combine(dir, "per_env.csv"), csv.ToString());
            File.WriteAllText(Path.Combine(dir, "alarms.csv"), alarms.ToString());
            File.WriteAllText(Path.Combine(dir, "args.json"),
                $"{{\"steps\": {o.Steps}, \"event_step\": {o.EventStep}, \"robots_per_policy\": {o.RobotsPerPolicy}, \"arm\": \"{arm}\", " +
                $"\"event\": \"{ev}\", \"seed\": {seed}, \"engine\": \"unity\", \"solver\": \"{UnityEval.SolverName}\"}}\n");
        }

        /// <summary>All (seed, event, arm) runs in protocol order (surprisal-hold before yoked-hold).</summary>
        public static IEnumerator<float> RunAll(Options o)
        {
            var arms = RequiredArms.Concat(OptionalArms).Where(o.Arms.Contains).ToList();
            if (arms.Contains("yoked-hold") && !arms.Contains("surprisal-hold"))
                throw new ArgumentException("yoked-hold needs surprisal-hold in the same run");
            var total = o.Seeds.Length * o.Events.Length * arms.Count;
            var done = 0;
            var clock = Stopwatch.StartNew();
            foreach (var seed in o.Seeds)
            foreach (var ev in o.Events)
            {
                var trains = new Dictionary<(int, int), List<(int, bool)>>();
                foreach (var arm in arms)
                {
                    // resume: a run whose per_env.csv exists is kept (yoked-hold reads surprisal-hold's alarms.csv)
                    var doneDir = Path.Combine(o.OutDir, "runs", RunId(arm, ev, seed));
                    if (File.Exists(Path.Combine(doneDir, "per_env.csv")))
                    {
                        if (arm == "surprisal-hold")
                            LoadTrains(Path.Combine(doneDir, "alarms.csv"), o, trains);
                        done++;
                        Debug.Log($"[BMB] experiment 1: {RunId(arm, ev, seed)} exists, skipped ({done}/{total})");
                        continue;
                    }
                    var armClock = Stopwatch.StartNew();
                    using (var it = RunArm(arm, ev, seed, o, trains))
                        while (it.MoveNext())
                        {
                            Report((done + it.Current) / total, $"{arm} {ev} seed {seed} ({done + 1}/{total})");
                            yield return (done + it.Current) / total;
                        }
                    done++;
                    Debug.Log($"[BMB] experiment 1: {RunId(arm, ev, seed)} done in {armClock.Elapsed.TotalMinutes:F1} min " +
                              $"({done}/{total}, {clock.Elapsed.TotalMinutes:F0} min so far)");
                }
            }
            Debug.Log($"[BMB] experiment 1 done in {clock.Elapsed.TotalMinutes:F1} min: {o.OutDir}");
        }

        /// <summary>Alarm trains of a finished surprisal-hold run, from its alarms.csv (key: policy index, env).</summary>
        public static void LoadTrains(string alarmsCsv, Options o, Dictionary<(int, int), List<(int, bool)>> trains)
        {
            for (var p = 0; p < o.Policies.Length; p++)
                for (var e = 0; e < o.RobotsPerPolicy; e++)
                    trains[(p, e)] = new List<(int, bool)>();
            foreach (var line in File.ReadLines(alarmsCsv).Skip(1))
            {
                var f = line.Split(',');
                if (f.Length < 5)
                    continue;
                var p = Array.FindIndex(o.Policies, x => x.Name == f[4]);
                if (p < 0)
                    throw new InvalidDataException($"unknown policy '{f[4]}' in {alarmsCsv}");
                trains[(p, int.Parse(f[1], CultureInfo.InvariantCulture))]
                    .Add((int.Parse(f[2], CultureInfo.InvariantCulture), f[3] == "cusum"));
            }
        }

        public static void RunSync(Options o)
        {
            var it = RunAll(o);
            while (it.MoveNext()) { }
        }

        // --- background job + menus --------------------------------------------------------------------------------

        static IEnumerator<float> job;
        static int progressId = -1;
        static Stopwatch jobClock;

        static void Report(float progress, string what)
        {
            if (progressId >= 0 && Progress.Exists(progressId))
                Progress.Report(progressId, progress, what);
        }

        public static bool Running => job != null;

        public static void Start(Options o, string title)
        {
            if (job != null || UnityEval.Running)
            {
                Debug.LogWarning("[BMB] an evaluation is already running");
                return;
            }
            job = RunAll(o);
            jobClock = Stopwatch.StartNew();
            progressId = Progress.Start("BMB experiment 1", title);
            Progress.RegisterCancelCallback(progressId, () => { Stop("cancelled"); return true; });
            EditorApplication.update += Tick;
            AssemblyReloadEvents.beforeAssemblyReload += OnReload;
            Debug.Log($"[BMB] experiment 1 started ({UnityEval.SolverName}): {title}");
        }

        static void Tick()
        {
            if (job == null)
                return;
            var budget = Stopwatch.StartNew();
            try
            {
                while (budget.ElapsedMilliseconds < 300)
                    if (!job.MoveNext())
                    {
                        Stop(null);
                        return;
                    }
            }
            catch (Exception ex)
            {
                Debug.LogException(ex);
                Stop("failed");
            }
        }

        static void OnReload() => Stop("interrupted by a script reload");

        static void Stop(string reason)
        {
            EditorApplication.update -= Tick;
            AssemblyReloadEvents.beforeAssemblyReload -= OnReload;
            job?.Dispose();
            job = null;
            if (progressId >= 0 && Progress.Exists(progressId))
                Progress.Finish(progressId, reason == null ? Progress.Status.Succeeded : reason == "cancelled" ? Progress.Status.Canceled : Progress.Status.Failed);
            progressId = -1;
            if (reason != null)
                Debug.LogWarning($"[BMB] experiment 1 {reason} after {jobClock?.Elapsed.TotalMinutes:F1} min");
        }

        [MenuItem("BMB/Eval/Experiment 1 (closed loop)")]
        static void FullMenu() => Start(new Options(), "required arms × 4 events × seeds 0-2, 128 robots per policy");

        [MenuItem("BMB/Eval/Experiment 1: optional arms (latch, reset)")]
        static void OptionalMenu() => Start(new Options { Arms = OptionalArms, Events = new[] { "mu_0.1", "mu_0.05" } }, "surprisal-latch, surprisal-reset");

        [MenuItem("BMB/Eval/Experiment 1: time one arm")]
        static void TimeMenu() => Start(new Options { Arms = new[] { "surprisal-hold" }, Events = new[] { "mu_0.1" }, Seeds = new[] { 0 },
                                                      OutDir = Path.Combine(OutputDir, "timing") }, "surprisal-hold mu_0.1 seed 0 (timing)");

        [MenuItem("BMB/Eval/Experiment 1: quick check")]
        static void QuickMenu() => Start(new Options { RobotsPerPolicy = 4, Steps = 100, EventStep = 25, Seeds = new[] { 0 },
                                                       OutDir = Path.Combine(OutputDir, "quick") }, "quick check: 4 robots, 100 steps");

        [MenuItem("BMB/Eval/Experiment 1: cancel")]
        static void CancelMenu() => Stop("cancelled");

        [MenuItem("BMB/Eval/Experiment 1: cancel", true)]
        static bool CancelValidate() => Running;
    }
}
