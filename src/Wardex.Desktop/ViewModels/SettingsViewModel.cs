using System.Net.Http;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Wardex.Core.Interfaces;
using Wardex.Core.Models;
using Wardex.Infrastructure.Services;

namespace Wardex.Desktop.ViewModels;

public sealed record DeviceOption(string Value, string Label)
{
    public override string ToString() => Label;
}

public sealed partial class SettingsViewModel : ObservableObject
{
    private static readonly IReadOnlyDictionary<string, string> ProviderDefaultModels =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["gemini"] = "gemini-2.5-flash",
            ["openai"] = "gpt-4o-mini",
            ["deepseek"] = "deepseek-chat",
            ["anthropic"] = "claude-sonnet-4-20250514",
            ["openrouter"] = "openai/gpt-4o-mini",
            ["ollama"] = "llama3.2-vision",
            ["lmstudio"] = "local-model",
            ["custom"] = "custom-model",
            ["dry_run"] = "dry-run",
        };

    private static readonly HashSet<string> KnownDefaultModelNames =
        new(ProviderDefaultModels.Values, StringComparer.OrdinalIgnoreCase);

    private readonly IEventRepository _repo;
    private readonly ISecretProtector _protector;
    private readonly INotifier _notifier;
    private readonly Func<Task> _syncAndReloadEngineAsync;
    private readonly AppFileLogger? _logger;
    private readonly Func<HttpMessageHandler?>? _vlmProbeHandlerFactory;
    private bool _isLoading;
    private bool _suppressThemeRequest;

    public event EventHandler? OwnerPinUpdated;
    public event EventHandler<string>? ThemeRequested;

    public IReadOnlyList<DeviceOption> DeviceChoices { get; } =
    [
        new("auto", "Auto (Prefer GPU)"),
        new("cpu", "CPU Only"),
        new("cuda:0", "NVIDIA GPU (CUDA 0)"),
    ];
    public IReadOnlyList<string> ProviderChoices { get; } = new[] { "gemini", "openai", "deepseek", "anthropic", "openrouter", "ollama", "lmstudio", "custom", "dry_run" };
    public IReadOnlyList<string> PoseModelChoices { get; } = new[] { "yolo11n-pose.onnx", "yolo11s-pose.onnx", "yolo11m-pose.onnx" };
    public IReadOnlyList<int> BagStrideChoices { get; } = new[] { 1, 2, 3, 4, 5, 6 };
    public IReadOnlyList<DeviceOption> MediaResolutionChoices { get; } =
    [
        new("low", "Low (512px · Cheapest)"),
        new("medium", "Medium (768px · Balanced)"),
        new("high", "High (1024px · Sharpest)"),
    ];
    public IReadOnlyList<DeviceOption> ThinkingLevelChoices { get; } =
    [
        new("off", "Off (Fastest / No Thinking)"),
        new("minimal", "Minimal"),
        new("low", "Low (Recommended)"),
        new("medium", "Medium"),
        new("high", "High (Deepest)"),
    ];
    public IReadOnlyList<DeviceOption> DecisionProviderChoices { get; } =
    [
        new("google", "Google (Gemini Decisions API)"),
    ];
    public IReadOnlyList<string> DecisionModelChoices { get; } = new[] { "gemini-decision-1" };
    public IReadOnlyList<DeviceOption> DecisionResolutionChoices { get; } =
    [
        new("low", "Low (512px · Fastest / Cheapest)"),
        new("medium", "Medium (1024px · Balanced)"),
        new("high", "High (Native Uncropped · Best Detail)"),
    ];

    private const string DefaultDecisionNoulInstructions =
        "Does this video clip show a shopper concealing a store item into a personal bag, pocket, or clothing without returning it to the shelf or placing it into a store basket?";
    private const string DefaultDecisionScoreInstructions =
        "Rate the likelihood of active shoplifting concealment visible in this video clip.";
    private const string DefaultDecisionScoreRubric =
        "Normal browsing, empty hands, or placing item in store basket/cart\nAmbiguous or occluded hand movement near body with no clear item concealment\nStore item held near personal bag or clothing with plausible concealment motion\nClear removal of store item and physical concealment into personal bag, pocket, or clothing";

    [ObservableProperty] private string _device = "auto";
    [ObservableProperty] private string _poseModel = "yolo11n-pose.onnx";
    [ObservableProperty] private int _bagInferStride = 3;
    [ObservableProperty] private string _activeHardwareNote = "Resolving device...";
    [ObservableProperty] private int _targetFps = 8;
    [ObservableProperty] private int _retentionDays = 30;
    [ObservableProperty] private double _maxEvidenceGb = 20.0;
    [ObservableProperty] private string _vlmProvider = "gemini";
    [ObservableProperty] private string _vlmBaseUrl = string.Empty;
    [ObservableProperty] private string _vlmModelName = "gemini-2.5-flash";
    [ObservableProperty] private string _vlmApiKey = string.Empty;
    [ObservableProperty] private double _alertThresholdPct = 65.0;
    [ObservableProperty] private double _vlmTimeoutSec = 60.0;
    [ObservableProperty] private string _vlmMediaResolution = "medium";
    [ObservableProperty] private string _vlmThinkingLevel = "low";
    [ObservableProperty] private bool _vlmUseNativeVideo = true;
    [ObservableProperty] private bool _decisionGateEnabled;
    [ObservableProperty] private string _decisionGateProvider = "google";
    [ObservableProperty] private string _decisionGateModelName = "gemini-decision-1";
    [ObservableProperty] private string _decisionGateApiKey = string.Empty;
    [ObservableProperty] private string _decisionGateResolution = "high";
    [ObservableProperty] private double _decisionGateNoulThreshold = 0.50;
    [ObservableProperty] private double _decisionGateScoreThreshold = 1.85;
    [ObservableProperty] private bool _decisionGateFailOpen;
    [ObservableProperty] private string _decisionGateNoulInstructions = DefaultDecisionNoulInstructions;
    [ObservableProperty] private string _decisionGateScoreInstructions = DefaultDecisionScoreInstructions;
    [ObservableProperty] private string _decisionGateScoreRubric = DefaultDecisionScoreRubric;
    [ObservableProperty] private string _telegramBotToken = string.Empty;
    [ObservableProperty] private string _telegramChatId = string.Empty;
    [ObservableProperty] private bool _telegramEnabled;
    [ObservableProperty] private string _newOwnerPin = string.Empty;
    [ObservableProperty] private string _confirmNewOwnerPin = string.Empty;
    [ObservableProperty] private string _statusMessage = string.Empty;
    [ObservableProperty] private string _theme = "dark";
    [ObservableProperty] private bool _hasUnsavedChanges;
    [ObservableProperty] private bool _isBusy;

    public bool IsGeminiProvider => string.Equals(VlmProvider, "gemini", StringComparison.OrdinalIgnoreCase);

    public bool SupportsNativeVideo =>
        IsGeminiProvider
        || (string.Equals(VlmProvider, "openrouter", StringComparison.OrdinalIgnoreCase)
            && (VlmModelName ?? string.Empty).Contains("gemini", StringComparison.OrdinalIgnoreCase));

    public SettingsViewModel(
        IEventRepository repo,
        ISecretProtector protector,
        INotifier notifier,
        Func<Task> syncAndReloadEngineAsync,
        AppFileLogger? logger = null,
        Func<HttpMessageHandler?>? vlmProbeHandlerFactory = null)
    {
        _repo = repo;
        _protector = protector;
        _notifier = notifier;
        _syncAndReloadEngineAsync = syncAndReloadEngineAsync;
        _logger = logger;
        _vlmProbeHandlerFactory = vlmProbeHandlerFactory;
    }

    partial void OnDeviceChanged(string value) => MarkDirty();
    partial void OnPoseModelChanged(string value) => MarkDirty();
    partial void OnBagInferStrideChanged(int value) => MarkDirty();
    partial void OnTargetFpsChanged(int value) => MarkDirty();
    partial void OnRetentionDaysChanged(int value) => MarkDirty();
    partial void OnMaxEvidenceGbChanged(double value) => MarkDirty();
    partial void OnVlmBaseUrlChanged(string value) => MarkDirty();
    partial void OnVlmModelNameChanged(string value)
    {
        OnPropertyChanged(nameof(SupportsNativeVideo));
        MarkDirty();
    }
    partial void OnVlmApiKeyChanged(string value) => MarkDirty();
    partial void OnAlertThresholdPctChanged(double value) => MarkDirty();
    partial void OnVlmTimeoutSecChanged(double value) => MarkDirty();
    partial void OnVlmMediaResolutionChanged(string value) => MarkDirty();
    partial void OnVlmThinkingLevelChanged(string value) => MarkDirty();
    partial void OnVlmUseNativeVideoChanged(bool value) => MarkDirty();
    partial void OnDecisionGateEnabledChanged(bool value) => MarkDirty();
    partial void OnDecisionGateProviderChanged(string value) => MarkDirty();
    partial void OnDecisionGateModelNameChanged(string value) => MarkDirty();
    partial void OnDecisionGateApiKeyChanged(string value) => MarkDirty();
    partial void OnDecisionGateResolutionChanged(string value) => MarkDirty();
    partial void OnDecisionGateNoulThresholdChanged(double value) => MarkDirty();
    partial void OnDecisionGateScoreThresholdChanged(double value) => MarkDirty();
    partial void OnDecisionGateFailOpenChanged(bool value) => MarkDirty();
    partial void OnDecisionGateNoulInstructionsChanged(string value) => MarkDirty();
    partial void OnDecisionGateScoreInstructionsChanged(string value) => MarkDirty();
    partial void OnDecisionGateScoreRubricChanged(string value) => MarkDirty();
    partial void OnTelegramBotTokenChanged(string value) => MarkDirty();
    partial void OnTelegramChatIdChanged(string value) => MarkDirty();
    partial void OnTelegramEnabledChanged(bool value) => MarkDirty();

    partial void OnVlmProviderChanged(string value)
    {
        OnPropertyChanged(nameof(IsGeminiProvider));
        OnPropertyChanged(nameof(SupportsNativeVideo));
        if (!_isLoading
            && ProviderDefaultModels.TryGetValue((value ?? string.Empty).Trim(), out var suggested)
            && (string.IsNullOrWhiteSpace(VlmModelName) || KnownDefaultModelNames.Contains(VlmModelName.Trim())))
        {
            VlmModelName = suggested;
        }
        MarkDirty();
    }

    partial void OnThemeChanged(string value)
    {
        if (!_isLoading && !_suppressThemeRequest)
            ThemeRequested?.Invoke(this, value);
    }

    /// <summary>
    /// Mirrors the persisted theme into the settings model without re-raising
    /// <see cref="ThemeRequested"/> (the caller already applied and persisted it), which would
    /// otherwise make every theme toggle write the SETTINGS row twice.
    /// </summary>
    public void SetThemeWithoutRequest(string? theme)
    {
        _suppressThemeRequest = true;
        try
        {
            Theme = string.Equals(theme, "light", StringComparison.OrdinalIgnoreCase) ? "light" : "dark";
        }
        finally
        {
            _suppressThemeRequest = false;
        }
    }

    private void MarkDirty()
    {
        if (!_isLoading)
            HasUnsavedChanges = true;
    }

    public async Task LoadAsync()
    {
        _isLoading = true;
        try
        {
            var s = await _repo.GetSettingsAsync();
            Device = s.Device;
            PoseModel = string.IsNullOrWhiteSpace(s.PoseModel) ? "yolo11n-pose.onnx" : s.PoseModel;
            BagInferStride = Math.Clamp(s.BagInferStride, 1, 6);
            TargetFps = s.TargetFps;
            RetentionDays = s.RetentionDays;
            MaxEvidenceGb = s.MaxEvidenceGb;
            VlmProvider = s.VlmProvider;
            VlmBaseUrl = s.VlmBaseUrl;
            VlmModelName = s.VlmModelName;
            VlmApiKey = _protector.Unprotect(s.EncryptedVlmApiKey);
            AlertThresholdPct = s.AlertThresholdPct;
            VlmTimeoutSec = s.VlmTimeoutSec > 0 ? Math.Clamp(s.VlmTimeoutSec, 15.0, 180.0) : 60.0;
            VlmMediaResolution = NormalizeMediaResolution(s.VlmMediaResolution);
            VlmThinkingLevel = NormalizeThinkingLevel(s.VlmThinkingLevel);
            VlmUseNativeVideo = s.VlmUseNativeVideo;
            DecisionGateEnabled = s.DecisionGateEnabled;
            DecisionGateProvider = string.IsNullOrWhiteSpace(s.DecisionGateProvider) ? "google" : s.DecisionGateProvider;
            DecisionGateModelName = string.IsNullOrWhiteSpace(s.DecisionGateModelName) ? "gemini-decision-1" : s.DecisionGateModelName;
            DecisionGateApiKey = _protector.Unprotect(s.EncryptedDecisionGateApiKey);
            DecisionGateResolution = string.Equals(s.DecisionGateResolution, "low", StringComparison.OrdinalIgnoreCase)
                ? "low"
                : (string.Equals(s.DecisionGateResolution, "medium", StringComparison.OrdinalIgnoreCase) ? "medium" : "high");
            DecisionGateNoulThreshold = s.DecisionGateNoulThreshold > 0 ? Math.Clamp(s.DecisionGateNoulThreshold, 0.05, 0.99) : 0.50;
            DecisionGateScoreThreshold = s.DecisionGateScoreThreshold > 0 ? Math.Clamp(s.DecisionGateScoreThreshold, 0.10, 3.00) : 1.85;
            DecisionGateFailOpen = s.DecisionGateFailOpen;
            DecisionGateNoulInstructions = string.IsNullOrWhiteSpace(s.DecisionGateNoulInstructions) ? DefaultDecisionNoulInstructions : s.DecisionGateNoulInstructions;
            DecisionGateScoreInstructions = string.IsNullOrWhiteSpace(s.DecisionGateScoreInstructions) ? DefaultDecisionScoreInstructions : s.DecisionGateScoreInstructions;
            DecisionGateScoreRubric = string.IsNullOrWhiteSpace(s.DecisionGateScoreRubric) ? DefaultDecisionScoreRubric : s.DecisionGateScoreRubric;
            TelegramBotToken = _protector.Unprotect(s.EncryptedTelegramBotToken);
            TelegramChatId = s.TelegramChatId;
            TelegramEnabled = s.TelegramEnabled;
            Theme = string.Equals(s.Theme, "light", StringComparison.OrdinalIgnoreCase) ? "light" : "dark";
            HasUnsavedChanges = false;
        }
        finally
        {
            _isLoading = false;
        }
    }

    [RelayCommand]
    private async Task DiscardSettingsAsync()
    {
        try
        {
            await LoadAsync();
        }
        catch (Exception ex)
        {
            _logger?.Error("Failed to reload settings from storage", ex);
            StatusMessage = $"Could not reload saved settings: {ex.Message}";
            return;
        }
        StatusMessage = "Reverted unsaved settings changes.";
    }

    [RelayCommand]
    private async Task SaveSettingsAsync()
    {
        try
        {
            await SaveSettingsCoreAsync();
        }
        catch (Exception ex)
        {
            _logger?.Error("Failed to save settings", ex);
            StatusMessage = $"Could not save settings: {ex.Message}";
        }
    }

    private async Task SaveSettingsCoreAsync()
    {
        var existing = await _repo.GetSettingsAsync();
        var model = new AppSettingsModel
        {
            Id = 1,
            Device = Device,
            PoseModel = string.IsNullOrWhiteSpace(PoseModel) ? "yolo11n-pose.onnx" : PoseModel.Trim(),
            BagInferStride = Math.Clamp(BagInferStride, 1, 6),
            TargetFps = Math.Clamp(TargetFps, 1, 30),
            ClipPreSec = existing.ClipPreSec,
            ClipPostSec = existing.ClipPostSec,
            RetentionDays = Math.Max(1, RetentionDays),
            MaxEvidenceGb = Math.Max(0.5, MaxEvidenceGb),
            VlmProvider = VlmProvider,
            VlmBaseUrl = VlmBaseUrl.Trim(),
            VlmModelName = VlmModelName.Trim(),
            EncryptedVlmApiKey = _protector.Protect(VlmApiKey.Trim()),
            AlertThresholdPct = Math.Clamp(AlertThresholdPct, 10.0, 99.0),
            VlmTimeoutSec = Math.Clamp(VlmTimeoutSec <= 0 ? 60.0 : VlmTimeoutSec, 15.0, 180.0),
            VlmMediaResolution = NormalizeMediaResolution(VlmMediaResolution),
            VlmThinkingLevel = NormalizeThinkingLevel(VlmThinkingLevel),
            VlmUseNativeVideo = VlmUseNativeVideo,
            DecisionGateEnabled = DecisionGateEnabled,
            DecisionGateProvider = string.IsNullOrWhiteSpace(DecisionGateProvider) ? "google" : DecisionGateProvider.Trim().ToLowerInvariant(),
            DecisionGateModelName = string.IsNullOrWhiteSpace(DecisionGateModelName) ? "gemini-decision-1" : DecisionGateModelName.Trim(),
            EncryptedDecisionGateApiKey = _protector.Protect(DecisionGateApiKey.Trim()),
            DecisionGateResolution = string.Equals(DecisionGateResolution, "low", StringComparison.OrdinalIgnoreCase)
                ? "low"
                : (string.Equals(DecisionGateResolution, "medium", StringComparison.OrdinalIgnoreCase) ? "medium" : "high"),
            DecisionGateNoulThreshold = Math.Clamp(DecisionGateNoulThreshold, 0.05, 0.99),
            DecisionGateScoreThreshold = Math.Clamp(DecisionGateScoreThreshold, 0.10, 3.00),
            DecisionGateFailOpen = DecisionGateFailOpen,
            DecisionGateNoulInstructions = string.IsNullOrWhiteSpace(DecisionGateNoulInstructions) ? DefaultDecisionNoulInstructions : DecisionGateNoulInstructions.Trim(),
            DecisionGateScoreInstructions = string.IsNullOrWhiteSpace(DecisionGateScoreInstructions) ? DefaultDecisionScoreInstructions : DecisionGateScoreInstructions.Trim(),
            DecisionGateScoreRubric = string.IsNullOrWhiteSpace(DecisionGateScoreRubric) ? DefaultDecisionScoreRubric : DecisionGateScoreRubric.Trim(),
            EncryptedTelegramBotToken = _protector.Protect(TelegramBotToken.Trim()),
            TelegramChatId = TelegramChatId.Trim(),
            TelegramEnabled = TelegramEnabled,
            SoundMuted = existing.SoundMuted,
            Theme = string.Equals(Theme, "light", StringComparison.OrdinalIgnoreCase) ? "light" : "dark",
        };
        await _repo.SaveSettingsAsync(model);
        await _syncAndReloadEngineAsync();
        HasUnsavedChanges = false;
        _logger?.Info($"Settings saved: device={model.Device}, pose={model.PoseModel}, stride={model.BagInferStride}, fps={model.TargetFps}, provider={model.VlmProvider}, model={model.VlmModelName}, timeout={model.VlmTimeoutSec:F0}s, res={model.VlmMediaResolution}, thinking={model.VlmThinkingLevel}, native_video={model.VlmUseNativeVideo}, threshold={model.AlertThresholdPct}, telegram={model.TelegramEnabled}, theme={model.Theme}");
        StatusMessage = "Settings saved and pushed to AI engine.";
    }

    [RelayCommand]
    private async Task TestVlmConnectionAsync()
    {
        var provider = (VlmProvider ?? string.Empty).Trim().ToLowerInvariant();
        if (provider == "dry_run")
        {
            StatusMessage = "VLM Test OK: dry_run active (local simulation without API calls).";
            return;
        }

        var key = (VlmApiKey ?? string.Empty).Trim();
        var baseUrl = (VlmBaseUrl ?? string.Empty).Trim().TrimEnd('/');
        if (provider is "gemini" or "openai" or "deepseek" or "anthropic" or "openrouter" && string.IsNullOrWhiteSpace(key))
        {
            StatusMessage = $"VLM Test blocked: enter an API key for '{provider}' first.";
            return;
        }

        string probeUrl = provider switch
        {
            "gemini" => string.IsNullOrWhiteSpace(baseUrl)
                ? "https://generativelanguage.googleapis.com/v1beta/models"
                : $"{baseUrl}/models",
            "openai" => string.IsNullOrWhiteSpace(baseUrl)
                ? "https://api.openai.com/v1/models"
                : $"{baseUrl}/models",
            "deepseek" => string.IsNullOrWhiteSpace(baseUrl)
                ? "https://api.deepseek.com/models"
                : $"{baseUrl}/models",
            "anthropic" => string.IsNullOrWhiteSpace(baseUrl)
                ? "https://api.anthropic.com/v1/models"
                : $"{baseUrl}/v1/models",
            "openrouter" => string.IsNullOrWhiteSpace(baseUrl)
                ? "https://openrouter.ai/api/v1/models"
                : $"{baseUrl}/models",
            "ollama" => string.IsNullOrWhiteSpace(baseUrl)
                ? "http://127.0.0.1:11434/api/tags"
                : $"{baseUrl}/api/tags",
            "lmstudio" => string.IsNullOrWhiteSpace(baseUrl)
                ? "http://127.0.0.1:1234/v1/models"
                : $"{baseUrl}/models",
            _ => string.IsNullOrWhiteSpace(baseUrl) ? string.Empty : $"{baseUrl}/models",
        };

        if (string.IsNullOrWhiteSpace(probeUrl))
        {
            StatusMessage = "VLM Test blocked: provide a Custom Base URL for custom provider.";
            return;
        }

        StatusMessage = $"Testing {provider} connection...";
        try
        {
            var customHandler = _vlmProbeHandlerFactory?.Invoke();
            using var http = customHandler is not null
                ? new HttpClient(customHandler, disposeHandler: false) { Timeout = TimeSpan.FromSeconds(8) }
                : new HttpClient { Timeout = TimeSpan.FromSeconds(8) };

            using var req = new HttpRequestMessage(HttpMethod.Get, probeUrl);
            if (provider == "gemini" && !string.IsNullOrWhiteSpace(key))
                req.Headers.Add("x-goog-api-key", key);
            else if (provider == "anthropic" && !string.IsNullOrWhiteSpace(key))
            {
                req.Headers.Add("x-api-key", key);
                req.Headers.Add("anthropic-version", "2023-06-01");
            }
            else if (!string.IsNullOrWhiteSpace(key))
            {
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", key);
            }

            using var resp = await http.SendAsync(req, CancellationToken.None);
            _logger?.Info($"VLM connection probe for provider={provider}: HTTP {(int)resp.StatusCode}");
            StatusMessage = resp.IsSuccessStatusCode
                ? $"VLM Test OK ({provider}): HTTP {(int)resp.StatusCode} reachable."
                : $"VLM Test Failed ({provider}): HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}).";
        }
        catch (Exception ex)
        {
            _logger?.Warn($"VLM connection probe failed for provider={provider}: {ex.Message}");
            StatusMessage = $"VLM Test Error ({provider}): {ex.Message}";
        }
    }

    [RelayCommand]
    private void ResetDecisionGateDefaults()
    {
        DecisionGateProvider = "google";
        DecisionGateModelName = "gemini-decision-1";
        DecisionGateResolution = "high";
        DecisionGateNoulThreshold = 0.50;
        DecisionGateScoreThreshold = 1.85;
        DecisionGateFailOpen = false;
        DecisionGateNoulInstructions = DefaultDecisionNoulInstructions;
        DecisionGateScoreInstructions = DefaultDecisionScoreInstructions;
        DecisionGateScoreRubric = DefaultDecisionScoreRubric;
        StatusMessage = "Decision Gate thresholds & rubrics reset to defaults (save to apply).";
    }

    [RelayCommand]
    private async Task TestDecisionGateConnectionAsync()
    {
        var key = (DecisionGateApiKey ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(key) && IsGeminiProvider)
            key = (VlmApiKey ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(key))
        {
            StatusMessage = "Decision Gate Test blocked: enter a Google Gemini API key (or set Stage 2 VLM provider to gemini).";
            return;
        }
        var model = string.IsNullOrWhiteSpace(DecisionGateModelName) ? "gemini-decision-1" : DecisionGateModelName.Trim();
        var probeUrl = $"https://generativelanguage.googleapis.com/v1beta/models/{Uri.EscapeDataString(model)}";
        StatusMessage = $"Testing Decision Gate ({model})...";
        try
        {
            var customHandler = _vlmProbeHandlerFactory?.Invoke();
            using var http = customHandler is not null
                ? new HttpClient(customHandler, disposeHandler: false) { Timeout = TimeSpan.FromSeconds(8) }
                : new HttpClient { Timeout = TimeSpan.FromSeconds(8) };
            using var req = new HttpRequestMessage(HttpMethod.Get, probeUrl);
            req.Headers.Add("x-goog-api-key", key);
            using var resp = await http.SendAsync(req, CancellationToken.None);
            _logger?.Info($"Decision Gate probe model={model}: HTTP {(int)resp.StatusCode}");
            StatusMessage = resp.IsSuccessStatusCode
                ? $"Decision Gate OK ({model}): HTTP {(int)resp.StatusCode} reachable."
                : $"Decision Gate Failed ({model}): HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}).";
        }
        catch (Exception ex)
        {
            _logger?.Warn($"Decision Gate probe failed: {ex.Message}");
            StatusMessage = $"Decision Gate Test Error: {ex.Message}";
        }
    }

    [RelayCommand]
    private async Task SendTestTelegramAsync()
    {
        try
        {
            var (ok, msg) = await _notifier.SendTestMessageAsync(TelegramBotToken, TelegramChatId, CancellationToken.None);
            _logger?.Info($"Telegram test notification: ok={ok}, msg={msg}");
            StatusMessage = ok ? $"Telegram OK: {msg}" : $"Telegram Failed: {msg}";
        }
        catch (Exception ex)
        {
            _logger?.Error("Telegram test message failed", ex);
            StatusMessage = $"Telegram Test Error: {ex.Message}";
        }
    }

    [RelayCommand]
    private async Task ChangeOwnerPinAsync()
    {
        var pin = (NewOwnerPin ?? string.Empty).Trim();
        var confirmation = (ConfirmNewOwnerPin ?? string.Empty).Trim();

        if (pin.Length < 4)
        {
            StatusMessage = "Admin PIN must be at least 4 characters.";
            return;
        }

        // There is no PIN reset path in the app: a typo would lock Admin Settings permanently,
        // so the PIN has to be typed twice and both entries must match exactly.
        if (!string.Equals(pin, confirmation, StringComparison.Ordinal))
        {
            StatusMessage = "PIN confirmation does not match — re-enter the same PIN in both fields.";
            return;
        }

        try
        {
            await _repo.UpdateOwnerPinAsync(pin);
        }
        catch (Exception ex)
        {
            _logger?.Error("Failed to update Admin PIN", ex);
            StatusMessage = $"Could not update Admin PIN: {ex.Message}";
            return;
        }

        NewOwnerPin = string.Empty;
        ConfirmNewOwnerPin = string.Empty;
        _logger?.Info("Admin PIN updated.");
        StatusMessage = "Admin PIN updated.";
        OwnerPinUpdated?.Invoke(this, EventArgs.Empty);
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
}
