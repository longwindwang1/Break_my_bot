using System.Collections.Generic;
using System.IO;
using System.Linq;
using BMB.Editor;
using NUnit.Framework;
using UnityEngine;

namespace BMB.Tests
{
    /// <summary>docs/unity_handoff.md §13.2: the experiment 1 harness (small runs).</summary>
    public class ClosedLoopEvalTests
    {
        string outDir;

        [SetUp]
        public void SetUp() => outDir = Path.Combine(Path.GetTempPath(), "bmb_closed_loop_" + System.Guid.NewGuid().ToString("N"));

        [TearDown]
        public void TearDown()
        {
            if (Directory.Exists(outDir))
                Directory.Delete(outDir, true);
        }

        ClosedLoopEval.Options Small(params string[] arms) => new ClosedLoopEval.Options
        {
            RobotsPerPolicy = 2, Steps = 60, EventStep = 20, Seeds = new[] { 0 }, Events = new[] { "mu_0.05" },
            Arms = arms, TilesPerSide = 2, Border = 4f, OutDir = outDir,
        };

        static List<Dictionary<string, string>> ReadCsv(string path)
        {
            var lines = File.ReadAllLines(path);
            var head = lines[0].Split(',');
            return lines.Skip(1).Select(l => head.Zip(l.Split(','), (h, v) => (h, v)).ToDictionary(x => x.h, x => x.v)).ToList();
        }

        [Test]
        public void Yoked_successor_is_a_single_cycle_without_fixed_points()
        {
            var s = ClosedLoopEval.YokedSuccessor(16, 3, 1);
            Assert.AreEqual(16, s.Distinct().Count(), "a permutation");
            var seen = new HashSet<int>();
            var i = 0;
            for (var k = 0; k < 16; k++)
            {
                Assert.AreNotEqual(i, s[i]);
                seen.Add(i);
                i = s[i];
            }
            Assert.AreEqual(16, seen.Count, "one cycle through every robot");
            CollectionAssert.AreEqual(s, ClosedLoopEval.YokedSuccessor(16, 3, 1), "seeded");
        }

        [Test]
        public void Command_is_paired_and_in_range()
        {
            var draw = UnityEval.EnvDraw.Sample(1, 5, 12);
            var a = ClosedLoopEval.EnvCommand.Sample(draw);
            var b = ClosedLoopEval.EnvCommand.Sample(UnityEval.EnvDraw.Sample(1, 5, 12));
            Assert.AreEqual(a.Vx, b.Vx);
            Assert.AreEqual(a.PushAngle, b.PushAngle);
            Assert.That(a.Vx, Is.InRange(0.3f, 1f));
            Assert.That(a.Vy, Is.InRange(-0.2f, 0.2f));
            var c = a.At(a.Heading + 3f);
            Assert.AreEqual(-0.5f, c.z, 1e-6f, "turn clipped to 0.5 rad/s");
            Assert.AreEqual(0f, a.At(a.Heading).z, 1e-6f);
        }

        [Test]
        public void Small_run_writes_the_summary_format()
        {
            ClosedLoopEval.RunSync(Small("none", "always", "surprisal-hold", "yoked-hold"));
            foreach (var arm in new[] { "none", "always", "surprisal-hold", "yoked-hold" })
            {
                var dir = Path.Combine(outDir, "runs", ClosedLoopEval.RunId(arm, "mu_0.05", 0));
                var header = File.ReadLines(Path.Combine(dir, "per_env.csv")).First();
                Assert.AreEqual(string.Join(",", ClosedLoopEval.Columns), header, arm);
                var rows = ReadCsv(Path.Combine(dir, "per_env.csv"));
                Assert.AreEqual(4, rows.Count, "2 robots × v1, v2");
                CollectionAssert.AreEquivalent(new[] { "v1", "v1", "v2", "v2" }, rows.Select(r => r["policy"]));
                Assert.IsTrue(rows.All(r => r["engine"] == "unity" && r["terrain"] == "unity_flat_rough"));
                StringAssert.Contains("\"event_step\": 20", File.ReadAllText(Path.Combine(dir, "args.json")));
                StringAssert.StartsWith("run_id,env,step,kind", File.ReadLines(Path.Combine(dir, "alarms.csv")).First());
                foreach (var r in rows)
                {
                    if (r["alive_at_event"] == "1" && r["fell_after_event"] == "0")
                        Assert.AreEqual("40", r["post_steps"], "steps 20..59");
                    if (arm == "always")
                    {
                        var alive = r["fall_step"] == "-1" ? 60 : int.Parse(r["fall_step"]) + 1;
                        Assert.AreEqual(alive.ToString(), r["cautious_steps_total"], "always cautious");
                        Assert.AreEqual("0", r["alarms_total"], "no world model");
                    }
                    if (arm == "none")
                        Assert.AreEqual("0", r["cautious_steps_total"], "shadow: never acts");
                }
                var fields = rows[0];
                switch (arm)
                {
                    case "surprisal-hold":
                        Assert.AreEqual(("surprisal", "hold", "2", "1"), (fields["mode"], fields["response"], fields["hold_s"], fields["latency"]));
                        break;
                    case "yoked-hold":
                        Assert.AreEqual(("yoked", "hold"), (fields["mode"], fields["response"]));
                        break;
                }
            }
        }

        [Test]
        public void Yoked_without_its_donor_fails()
        {
            Assert.Throws<System.ArgumentException>(() => ClosedLoopEval.RunSync(Small("yoked-hold")));
        }
    }
}
