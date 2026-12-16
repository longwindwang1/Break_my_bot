using System.IO;
using UnityEditor;
using UnityEditor.Recorder;
using UnityEditor.Recorder.Encoder;
using UnityEditor.Recorder.Input;
using UnityEngine;

/// <summary>
/// Menu "BMB Demo/Record Playground": enters Play mode, adds BMBDemoDirector, records the Game view
/// to MP4 (1920x1080, 30 fps, constant frame rate) with Unity Recorder, then exits Play mode.
/// Output: D:\toolkits\claude\intuitive-motion-portfolio\videos\break-my-bot-playground.mp4
/// </summary>
[InitializeOnLoad]
public static class BMBDemoRecorder
{
    const string PendingKey = "BMBDemo.pending";
    const string OutputDir = @"D:\toolkits\claude\intuitive-motion-portfolio\videos";
    const string OutputName = "break-my-bot-playground";

    static RecorderController controller;
    static BMBDemoDirector director;

    static BMBDemoRecorder()
    {
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
        if (SessionState.GetBool(PendingKey + ".afterCompile", false))
        {
            SessionState.SetBool(PendingKey + ".afterCompile", false);
            EditorApplication.delayCall += () =>
            {
                if (EditorApplication.isPlaying || EditorApplication.isCompiling) return;
                SessionState.SetBool(PendingKey, true);
                EditorApplication.EnterPlaymode();
            };
        }
    }

    [MenuItem("BMB Demo/Record Playground")]
    static void Record()
    {
        if (EditorApplication.isPlaying)
        {
            Debug.LogWarning("BMB Demo: stop Play mode first.");
            return;
        }
        // Pick up edited scripts first. If that starts a compile, the domain reloads and the static
        // constructor below starts the recording once the new code is loaded.
        AssetDatabase.Refresh();
        if (EditorApplication.isCompiling)
        {
            SessionState.SetBool(PendingKey + ".afterCompile", true);
            Debug.Log("BMB Demo: scripts changed, compiling first; recording starts automatically afterwards.");
            return;
        }
        SessionState.SetBool(PendingKey, true);
        EditorApplication.EnterPlaymode();
    }

    [MenuItem("BMB Demo/Preview without recording")]
    static void Preview()
    {
        if (EditorApplication.isPlaying) return;
        SessionState.SetBool(PendingKey + ".preview", true);
        EditorApplication.EnterPlaymode();
    }

    static void OnPlayModeChanged(PlayModeStateChange change)
    {
        if (change == PlayModeStateChange.EnteredPlayMode)
        {
            bool record = SessionState.GetBool(PendingKey, false);
            bool preview = SessionState.GetBool(PendingKey + ".preview", false);
            SessionState.SetBool(PendingKey, false);
            SessionState.SetBool(PendingKey + ".preview", false);
            if (!record && !preview) return;

            director = new GameObject("BMBDemoDirector").AddComponent<BMBDemoDirector>();
            if (record) EditorApplication.update += Tick;
            else EditorApplication.update += PreviewTick;
        }
        else if (change == PlayModeStateChange.ExitingPlayMode)
        {
            StopIfRecording();
            EditorApplication.update -= Tick;
            EditorApplication.update -= PreviewTick;
        }
    }

    static void PreviewTick()
    {
        if (director == null || !director.Finished) return;
        EditorApplication.update -= PreviewTick;
        EditorApplication.ExitPlaymode();
    }

    static void Tick()
    {
        if (director == null) { EditorApplication.update -= Tick; return; }

        if (controller == null && director.ReadyToRecord && !director.Finished)
            StartRecording();

        if (director.Finished)
        {
            EditorApplication.update -= Tick;
            StopIfRecording();
            EditorApplication.ExitPlaymode();
        }
    }

    static void StartRecording()
    {
        Directory.CreateDirectory(OutputDir);

        var settings = ScriptableObject.CreateInstance<RecorderControllerSettings>();
        var movie = ScriptableObject.CreateInstance<MovieRecorderSettings>();
        movie.name = "Break My Bot Playground";
        movie.Enabled = true;
        movie.EncoderSettings = new CoreEncoderSettings
        {
            Codec = CoreEncoderSettings.OutputCodec.MP4,
            EncodingQuality = CoreEncoderSettings.VideoEncodingQuality.High,
        };
        movie.ImageInputSettings = new GameViewInputSettings { OutputWidth = 1920, OutputHeight = 1080 };
        movie.CaptureAudio = false;
        movie.OutputFile = Path.Combine(OutputDir, OutputName);   // Recorder adds .mp4

        settings.AddRecorderSettings(movie);
        settings.SetRecordModeToManual();
        settings.FrameRatePlayback = FrameRatePlayback.Constant;
        settings.FrameRate = 30f;
        settings.CapFrameRate = true;

        controller = new RecorderController(settings);
        controller.PrepareRecording();
        controller.StartRecording();
        Debug.Log($"BMB Demo: recording to {movie.OutputFile}.mp4");
    }

    static void StopIfRecording()
    {
        if (controller == null) return;
        if (controller.IsRecording()) controller.StopRecording();
        controller = null;
        Debug.Log($"BMB Demo: saved {Path.Combine(OutputDir, OutputName)}.mp4");
    }
}
