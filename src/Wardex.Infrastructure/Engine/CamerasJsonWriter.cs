using System.Text.Json;
using Wardex.Core.Interfaces;
using Wardex.Core.Models;
using Wardex.Core.Utilities;

namespace Wardex.Infrastructure.Engine;

public sealed class CamerasJsonWriter
{
    private readonly ISecretProtector _protector;

    public CamerasJsonWriter(ISecretProtector protector)
    {
        _protector = protector;
    }

    public void WriteConfigAtomic(string targetPath, AppSettingsModel settings, IEnumerable<CameraConfig> cameras)
    {
        var dir = Path.GetDirectoryName(targetPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        var payload = new
        {
            config_version = 2,
            engine = new
            {
                device = settings.Device,
                target_fps = settings.TargetFps,
                clip_pre_sec = settings.ClipPreSec,
                clip_post_sec = settings.ClipPostSec,
                retention_days = settings.RetentionDays,
                max_evidence_gb = settings.MaxEvidenceGb,
                evidence_dir = "evidence",
                logs_dir = "logs",
                vlm_audit_dir = "vlm_audit",
                models_dir = "models",
                pose_conf = 0.25,
                pose_model = string.IsNullOrWhiteSpace(settings.PoseModel) ? "yolo11n-pose.onnx" : settings.PoseModel.Trim(),
                bag_model = "yolo11n.onnx",
                bag_infer_stride = Math.Clamp(settings.BagInferStride, 1, 6),
                vlm = new
                {
                    provider = settings.VlmProvider,
                    base_url = settings.VlmBaseUrl,
                    model_name = settings.VlmModelName,
                    api_key = _protector.Unprotect(settings.EncryptedVlmApiKey),
                    timeout_sec = Math.Clamp(settings.VlmTimeoutSec <= 0 ? 60.0 : settings.VlmTimeoutSec, 15.0, 180.0),
                    media_resolution = NormalizeMediaResolution(settings.VlmMediaResolution),
                    thinking_level = NormalizeThinkingLevel(settings.VlmThinkingLevel),
                    alert_threshold_pct = settings.AlertThresholdPct,
                    use_native_video = settings.VlmUseNativeVideo,
                    video_fps = 2.0,
                    max_sequence_frames = 14,
                    decision_gate = new
                    {
                        enabled = settings.DecisionGateEnabled,
                        provider = string.IsNullOrWhiteSpace(settings.DecisionGateProvider) ? "google" : settings.DecisionGateProvider.Trim().ToLowerInvariant(),
                        model_name = string.IsNullOrWhiteSpace(settings.DecisionGateModelName) ? "gemini-decision-1" : settings.DecisionGateModelName.Trim(),
                        api_key = _protector.Unprotect(settings.EncryptedDecisionGateApiKey),
                        resolution = NormalizeDecisionResolution(settings.DecisionGateResolution),
                        noul_threshold = Math.Clamp(settings.DecisionGateNoulThreshold, 0.05, 0.99),
                        score_threshold = Math.Clamp(settings.DecisionGateScoreThreshold, 0.10, 3.00),
                        fail_open = settings.DecisionGateFailOpen,
                        noul_instructions = (settings.DecisionGateNoulInstructions ?? string.Empty).Trim(),
                        score_instructions = (settings.DecisionGateScoreInstructions ?? string.Empty).Trim(),
                        score_rubric = ParseRubricLines(settings.DecisionGateScoreRubric),
                    },
                },
            },
            cameras = cameras.Select(c => new
            {
                camera_id = c.Id,
                name = c.Name,
                rtsp_url = _protector.Unprotect(c.EncryptedRtspUrl),
                sub_stream_url = _protector.Unprotect(c.EncryptedSubStreamUrl),
                enabled = c.Enabled,
                preview_only = c.PreviewOnly,
                dwell_sec = c.DwellSec,
                release_wait_sec = c.ReleaseWaitSec,
                cooldown_sec = c.CooldownSec,
                zones = c.Zones.Select(RoiCoordinateConverter.ToDto).ToList(),
            }).ToList(),
        };

        var json = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
        var tmp = targetPath + ".tmp";
        File.WriteAllText(tmp, json);
        File.Move(tmp, targetPath, overwrite: true);
    }

    private static string NormalizeMediaResolution(string? val)
        => (val ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "low" => "low",
            "high" => "high",
            _ => "medium",
        };

    private static string NormalizeThinkingLevel(string? val)
        => (val ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "off" or "none" => "off",
            "minimal" => "minimal",
            "medium" => "medium",
            "high" => "high",
            _ => "low",
        };

    private static string NormalizeDecisionResolution(string? val)
        => (val ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "low" => "low",
            "medium" => "medium",
            _ => "high",
        };

    private static List<string> ParseRubricLines(string? raw)
    {
        var lines = (raw ?? string.Empty)
            .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .ToList();
        return lines.Count >= 2 ? lines : new List<string>();
    }
}
