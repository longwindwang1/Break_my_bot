using BMB.Editor;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.UIElements;

namespace BMB.Tests
{
    /// <summary>docs/unity_handoff.md §13.1: the alarm response filter and its place in the controller's policy step.</summary>
    public class AlarmResponseTests
    {
        static AlarmResponse New(AlarmResponseMode mode) =>
            new AlarmResponse(0.02f, new CautiousGaitSpec { MaxLinVel = 0.3f, MaxAngVel = 0.5f }) { Mode = mode };

        static readonly Vector3 Fast = new Vector3(0.8f, 0.6f, 1.0f);

        [Test]
        public void Hold_lasts_two_seconds_from_the_next_step_and_extends()
        {
            var r = New(AlarmResponseMode.Hold);
            Assert.AreEqual(Fast, r.Filter(Fast, 10));
            r.OnAlarm(10, cusum: false);
            Assert.IsTrue(r.IsCautious(11));
            Assert.IsTrue(r.IsCautious(110));
            Assert.IsFalse(r.IsCautious(111), "100 steps = 2 s");
            Assert.AreEqual(1f, r.SecondsLeft(60), 1e-5f);
            r.OnAlarm(50, cusum: true);
            Assert.IsTrue(r.IsCautious(150));
            Assert.IsFalse(r.IsCautious(151));
        }

        [Test]
        public void Latch_holds_for_cusum_until_cleared_and_spikes_hold()
        {
            var r = New(AlarmResponseMode.Latch);
            r.OnAlarm(5, cusum: false);
            Assert.IsTrue(r.IsCautious(105));
            Assert.IsFalse(r.IsCautious(106), "a spike (push) holds 2 s");
            r.OnAlarm(200, cusum: true);
            Assert.IsTrue(r.Latched);
            Assert.IsTrue(r.IsCautious(100000));
            Assert.IsTrue(float.IsPositiveInfinity(r.SecondsLeft(300)));
            r.Clear();
            Assert.IsFalse(r.IsCautious(300), "a reset clears the latch");
        }

        [Test]
        public void Off_and_reset_modes_never_slow_down()
        {
            foreach (var mode in new[] { AlarmResponseMode.Off, AlarmResponseMode.Reset })
            {
                var r = New(mode);
                r.OnAlarm(3, cusum: true);
                Assert.IsFalse(r.IsCautious(4), mode.ToString());
                Assert.AreEqual(1, r.Alarms);
                Assert.AreEqual(mode == AlarmResponseMode.Reset, r.PendingHistoryReset);
            }
        }

        [Test]
        public void Filter_caps_speed_keeps_direction_and_clamps_turn()
        {
            var r = New(AlarmResponseMode.Off);
            r.ForceCautious(0);
            var c = r.Filter(Fast, 0);
            Assert.AreEqual(0.3f, new Vector2(c.x, c.y).magnitude, 1e-5f);
            Assert.AreEqual(0.8f / 0.6f, c.x / c.y, 1e-4f);
            Assert.AreEqual(0.5f, c.z, 1e-6f);
            r.ForceCautious(251, 350);
            Assert.AreEqual(Fast, r.Filter(Fast, 250));
            Assert.AreNotEqual(Fast, r.Filter(Fast, 251));
            Assert.AreEqual(Fast, r.Filter(Fast, 351));
        }

        [Test]
        public void Controller_applies_an_alarm_from_the_next_policy_step()
        {
            using var world = HeadlessWorld.Create();
            var robot = world.AddRobot("v2", Vector3.zero);
            robot.CommandOverride = Fast;
            var decimation = robot.Interface.Timing.Decimation;
            void PolicyStep()
            {
                for (var i = 0; i < decimation; i++)
                    world.Step();
            }

            robot.Response.Mode = AlarmResponseMode.Hold;
            PolicyStep();
            Assert.AreEqual(Fast, robot.Command, "no alarm: unchanged");
            robot.Response.OnAlarm(robot.EpisodeStep - 1, cusum: false);  // as if the monitor alarmed at that step
            PolicyStep();
            Assert.AreEqual(0.3f, new Vector2(robot.Command.x, robot.Command.y).magnitude, 1e-5f);
            Assert.AreEqual(Fast, robot.RawCommand);

            robot.ResetRobot();
            PolicyStep();
            Assert.AreEqual(Fast, robot.Command, "a reset clears the hold");
        }

        [Test]
        public void Hud_toggle_and_cautious_label()
        {
            using var world = HeadlessWorld.Create(flatGround: false);
            var level = world.AddLevelGround(new Vector2(10f, 10f));
            var robot = world.AddRobot("v2", Vector3.zero, worldModel: true);
            var manager = world.AddDisturbances(robot, level: level);
            var root = UnityEditor.AssetDatabase.LoadAssetAtPath<UnityEngine.UIElements.VisualTreeAsset>(PlaygroundScene.HudPath).CloneTree();
            var commands = world.Add(new GameObject("Commands")).AddComponent<CommandSource>();
            var ui = world.Add(new GameObject("UI")).AddComponent<GameUI>();
            ui.Bind(root, manager, commands);
            for (var i = 0; i < robot.Interface.Timing.Decimation; i++)
                world.Step();

            Assert.AreEqual(AlarmResponseMode.Off, robot.Response.Mode, "off by default");
            ui.ToggleAutoCaution();
            Assert.AreEqual(AlarmResponseMode.Hold, robot.Response.Mode);
            var label = root.Q<UnityEngine.UIElements.Label>("wm-caution");
            ui.Refresh();
            Assert.AreEqual(UnityEngine.UIElements.DisplayStyle.None, label.style.display.value);
            robot.Response.OnAlarm(robot.EpisodeStep - 1, cusum: false);
            ui.Refresh();
            Assert.AreEqual(UnityEngine.UIElements.DisplayStyle.Flex, label.style.display.value);
            StringAssert.StartsWith("CAUTIOUS 2.0", label.text);
            ui.ToggleAutoCaution();
            Assert.AreEqual(AlarmResponseMode.Off, robot.Response.Mode);
        }

        [Test]
        public void Reset_mode_refills_the_observation_history()
        {
            using var world = HeadlessWorld.Create();
            var robot = world.AddRobot("v2", Vector3.zero);
            robot.CommandOverride = new Vector3(0.5f, 0f, 0f);
            for (var i = 0; i < 40 * robot.Interface.Timing.Decimation; i++)
                world.Step();
            robot.Response.Mode = AlarmResponseMode.Reset;
            robot.Response.OnAlarm(robot.EpisodeStep - 1, cusum: true);
            for (var i = 0; i < robot.Interface.Timing.Decimation; i++)
                world.Step();
            Assert.IsFalse(robot.Response.PendingHistoryReset, "consumed by the next policy step");
            Assert.AreEqual(0.5f, robot.Command.x, 1e-6f, "no cautious gait in reset mode");
            for (var i = 0; i < 20 * robot.Interface.Timing.Decimation; i++)
                world.Step();
            Assert.AreEqual(0, robot.Falls, "the policy keeps walking on the refilled history");
        }
    }
}
