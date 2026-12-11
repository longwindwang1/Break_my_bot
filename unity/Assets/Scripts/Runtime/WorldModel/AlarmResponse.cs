using UnityEngine;

namespace BMB
{
    public enum AlarmResponseMode
    {
        /// <summary>Alarms are recorded, nothing else.</summary>
        Off,
        /// <summary>Cautious gait for HoldSeconds after an alarm; a later alarm extends it.</summary>
        Hold,
        /// <summary>A CUSUM alarm: cautious until the next robot reset; a spike-only alarm (a push): as Hold.</summary>
        Latch,
        /// <summary>v2: refill the policy's observation history at the next step; no cautious gait.</summary>
        Reset,
    }

    /// <summary>
    /// The robot's answer to world-model alarms (docs/unity_handoff.md §13.1): a filter on the velocity command, applied
    /// in <see cref="Go2Controller"/>'s policy step, the only place the command is decided. Steps are policy steps of
    /// the current episode. An alarm raised at step t (the monitor runs after the policy) acts from step t+1.
    /// Cautious gait = policies.v2.cautious_gait: |(vx, vy)| scaled down to MaxLinVel, |wz| clamped to MaxAngVel.
    /// </summary>
    public sealed class AlarmResponse
    {
        public const float DefaultHoldSeconds = 2f;

        readonly float policyDt;
        int holdUntil = -1;
        int forcedFrom = int.MaxValue, forcedUntil = -1;

        public AlarmResponseMode Mode { get; set; }
        public float HoldSeconds { get; set; } = DefaultHoldSeconds;
        public float MaxLinVel { get; }
        public float MaxAngVel { get; }
        /// <summary>False: monitor alarms are only counted (shadow arms; replayed alarms call OnAlarm directly).</summary>
        public bool ListenToMonitor { get; set; } = true;
        /// <summary>A CUSUM alarm latched the cautious gait (Latch mode) until the next reset.</summary>
        public bool Latched { get; private set; }
        /// <summary>Set by a Reset-mode alarm; the controller refills the observation history and clears it.</summary>
        public bool PendingHistoryReset { get; set; }
        /// <summary>Alarms handled since the last reset.</summary>
        public int Alarms { get; private set; }

        public AlarmResponse(float policyDt, CautiousGaitSpec cautious)
        {
            this.policyDt = policyDt;
            MaxLinVel = cautious.MaxLinVel;
            MaxAngVel = cautious.MaxAngVel;
        }

        public int HoldSteps => Mathf.Max(1, Mathf.RoundToInt(HoldSeconds / policyDt));

        /// <summary>An alarm at policy step <paramref name="step"/>; <paramref name="cusum"/> = a CUSUM alarm (else a spike only).</summary>
        public void OnAlarm(int step, bool cusum)
        {
            Alarms++;
            switch (Mode)
            {
                case AlarmResponseMode.Hold:
                    holdUntil = Mathf.Max(holdUntil, step + HoldSteps);
                    break;
                case AlarmResponseMode.Latch:
                    if (cusum)
                        Latched = true;
                    else
                        holdUntil = Mathf.Max(holdUntil, step + HoldSteps);
                    break;
                case AlarmResponseMode.Reset:
                    PendingHistoryReset = true;
                    break;
            }
        }

        /// <summary>Cautious for steps from..until (inclusive) whatever the mode (evaluation arms `always`, `oracle-latch`).</summary>
        public void ForceCautious(int fromStep, int untilStep = int.MaxValue)
        {
            forcedFrom = fromStep;
            forcedUntil = untilStep;
        }

        public bool IsCautious(int step) =>
            Latched || step <= holdUntil || (step >= forcedFrom && step <= forcedUntil);

        /// <summary>Seconds of cautious gait left after <paramref name="step"/> (infinite if latched or forced to the end).</summary>
        public float SecondsLeft(int step)
        {
            if (!IsCautious(step))
                return 0f;
            var until = holdUntil;
            if (step >= forcedFrom && step <= forcedUntil)
                until = Mathf.Max(until, forcedUntil);
            if (Latched || until == int.MaxValue)
                return float.PositiveInfinity;
            return (until - step) * policyDt;
        }

        public Vector3 Filter(Vector3 command, int step) =>
            IsCautious(step) ? PilotDrive.Cautious(command, MaxLinVel, MaxAngVel) : command;

        /// <summary>Robot reset: hold, latch and pending history reset cleared (forced windows are kept: they belong to the run).</summary>
        public void Clear()
        {
            holdUntil = -1;
            Latched = false;
            PendingHistoryReset = false;
            Alarms = 0;
        }
    }
}
