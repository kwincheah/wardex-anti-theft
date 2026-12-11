using System.Collections.ObjectModel;
using System.ComponentModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Wardex.Core.Interfaces;
using Wardex.Core.Models;
using Wardex.Core.Utilities;
using Wardex.Infrastructure.Services;

namespace Wardex.Desktop.ViewModels;

public sealed partial class CameraSetupViewModel : ObservableObject
{
    private readonly IEventRepository _repo;
    private readonly ISecretProtector _protector;
    private readonly IEngineClient _client;
    private readonly Func<Task> _syncAndReloadEngineAsync;
    private readonly Func<Task>? _writeCamerasJsonAsync;
    private readonly AppFileLogger? _logger;
    private readonly Func<string, string, string, bool, bool>? _confirmDialog;
    private readonly Stack<List<CameraZone>> _zoneUndoStack = new();

    private CancellationTokenSource? _snapshotCts;
    private bool _preserveSnapshotOnNextSelect;
    private bool _isLoadingSelection;
    private bool _isRevertingSelection;
    private bool _isConfirmingSwitch;
    private CameraConfig? _committedSelection;

    public ObservableCollection<CameraConfig> Cameras { get; } = new();
    public ObservableCollection<EditableZoneViewModel> Zones { get; } = new();

    /// <summary>Drives the "no cameras configured" empty state on the Cameras pane.</summary>
    public bool HasCameras => Cameras.Count > 0;

    /// <summary>Drives the "select a camera" placeholder instead of an empty editor.</summary>
    public bool HasSelectedCamera => SelectedCamera is not null;

    /// <summary>Drives the "no ROI zones drawn" hint under the zone list.</summary>
    public bool HasZones => Zones.Count > 0;

    public IReadOnlyList<string> ZoneRoles { get; } = new[] { "shelf", "aisle" };

    [ObservableProperty] private CameraConfig? _selectedCamera;
    [ObservableProperty] private EditableZoneViewModel? _selectedZone;
    [ObservableProperty] private string _editCameraId = string.Empty;
    [ObservableProperty] private string _editName = string.Empty;
    [ObservableProperty] private string _editRtspUrl = string.Empty;
    [ObservableProperty] private bool _editEnabled = true;
    [ObservableProperty] private bool _editPreviewOnly;
    [ObservableProperty] private bool _hasUnsavedChanges;
    [ObservableProperty] private bool _isBusy;

    partial void OnEditCameraIdChanged(string value) => MarkDirtyIfInteractive();
    partial void OnEditNameChanged(string value) => MarkDirtyIfInteractive();
    partial void OnEditEnabledChanged(bool value) => MarkDirtyIfInteractive();
    partial void OnEditPreviewOnlyChanged(bool value) => MarkDirtyIfInteractive();
    partial void OnEditDwellSecChanged(double value) => MarkDirtyIfInteractive();
    partial void OnEditReleaseWaitSecChanged(double value) => MarkDirtyIfInteractive();
    partial void OnEditCooldownSecChanged(double value) => MarkDirtyIfInteractive();

    partial void OnEditRtspUrlChanged(string value)
    {
        OnPropertyChanged(nameof(IsLocalVideoSource));
        OnPropertyChanged(nameof(IsRtspSource));
        OnPropertyChanged(nameof(SourceKindBadge));
        MarkDirtyIfInteractive();
    }

    public bool IsLocalVideoSource
    {
        get
        {
            var raw = (EditRtspUrl ?? string.Empty).Trim();
            if (string.IsNullOrEmpty(raw)) return false;
            return raw.StartsWith("file://", StringComparison.OrdinalIgnoreCase)
                || !raw.Contains("://", StringComparison.Ordinal);
        }
    }

    public bool IsRtspSource => !string.IsNullOrWhiteSpace(EditRtspUrl) && !IsLocalVideoSource;

    public string SourceKindBadge
    {
        get
        {
            if (string.IsNullOrWhiteSpace(EditRtspUrl)) return "NO SOURCE";
            return IsLocalVideoSource ? "LOCAL VIDEO LOOP" : "RTSP STREAM";
        }
    }

    [ObservableProperty] private double _editDwellSec = 3.0;
    [ObservableProperty] private double _editReleaseWaitSec = 3.5;
    [ObservableProperty] private double _editCooldownSec = 25.0;

    [ObservableProperty] private string _selectedDrawRole = "shelf";
    [ObservableProperty] private string _selectedDrawShape = "rect";
    [ObservableProperty] private string _newZoneName = "shelf_1";

    public bool IsDrawShelf => !string.Equals(SelectedDrawRole, "aisle", StringComparison.OrdinalIgnoreCase);
    public bool IsDrawAisle => string.Equals(SelectedDrawRole, "aisle", StringComparison.OrdinalIgnoreCase);
    public bool IsDrawRect => !string.Equals(SelectedDrawShape, "polygon", StringComparison.OrdinalIgnoreCase);
    public bool IsDrawPolygon => string.Equals(SelectedDrawShape, "polygon", StringComparison.OrdinalIgnoreCase);
    public bool CanUndoZoneEdit => _zoneUndoStack.Count > 0;

    partial void OnSelectedDrawShapeChanged(string value)
    {
        OnPropertyChanged(nameof(IsDrawRect));
        OnPropertyChanged(nameof(IsDrawPolygon));
    }

    [RelayCommand]
    private void SelectDrawShape(string shape)
    {
        SelectedDrawShape = string.Equals(shape, "polygon", StringComparison.OrdinalIgnoreCase) ? "polygon" : "rect";
    }

    partial void OnSelectedDrawRoleChanged(string value)
    {
        OnPropertyChanged(nameof(IsDrawShelf));
        OnPropertyChanged(nameof(IsDrawAisle));
        var role = IsDrawAisle ? "aisle" : "shelf";
        var cur = (NewZoneName ?? string.Empty).Trim();
        if (string.IsNullOrEmpty(cur)
            || cur.StartsWith("shelf_", StringComparison.OrdinalIgnoreCase)
            || cur.StartsWith("aisle_", StringComparison.OrdinalIgnoreCase))
        {
            int nextIdx = Zones.Count(z => string.Equals(z.Role, role, StringComparison.OrdinalIgnoreCase)) + 1;
            NewZoneName = $"{role}_{nextIdx}";
        }
    }

    [RelayCommand]
    private void SelectDrawRole(string role)
    {
        SelectedDrawRole = string.Equals(role, "aisle", StringComparison.OrdinalIgnoreCase) ? "aisle" : "shelf";
    }

    [ObservableProperty] private byte[]? _snapshotBytes;
    [ObservableProperty] private string _statusMessage = string.Empty;

    // Uniview Quick-Add fields
    [ObservableProperty] private string _unvIp = "192.168.1.50";
    [ObservableProperty] private int _unvPort = 554;
    [ObservableProperty] private string _unvUser = "admin";
    [ObservableProperty] private string _unvPassword = string.Empty;
    [ObservableProperty] private int _unvChannelStart = 1;
    [ObservableProperty] private int _unvChannelEnd = 10;

    public CameraSetupViewModel(
        IEventRepository repo,
        ISecretProtector protector,
        IEngineClient client,
        Func<Task> syncAndReloadEngineAsync,
        Func<Task>? writeCamerasJsonAsync = null,
        AppFileLogger? logger = null,
        Func<string, string, string, bool, bool>? confirmDialog = null)
    {
        _repo = repo;
        _protector = protector;
        _client = client;
        _syncAndReloadEngineAsync = syncAndReloadEngineAsync;
        _writeCamerasJsonAsync = writeCamerasJsonAsync;
        _logger = logger;
        _confirmDialog = confirmDialog;

        Cameras.CollectionChanged += (_, _) => OnPropertyChanged(nameof(HasCameras));
        Zones.CollectionChanged += (_, _) => OnPropertyChanged(nameof(HasZones));
    }

    private string DisplayCameraLabel
        => string.IsNullOrWhiteSpace(EditName)
            ? (string.IsNullOrWhiteSpace(EditCameraId) ? "camera" : EditCameraId.Trim())
            : EditName.Trim();

    private void MarkDirtyIfInteractive()
    {
        if (!_isLoadingSelection)
            HasUnsavedChanges = true;
    }

    private void AttachZone(EditableZoneViewModel z) => z.PropertyChanged += OnZoneItemPropertyChanged;
    private void DetachAllZones()
    {
        foreach (var z in Zones)
            z.PropertyChanged -= OnZoneItemPropertyChanged;
    }

    private void OnZoneItemPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName is nameof(EditableZoneViewModel.Name)
            or nameof(EditableZoneViewModel.Role)
            or nameof(EditableZoneViewModel.XNorm)
            or nameof(EditableZoneViewModel.YNorm)
            or nameof(EditableZoneViewModel.WNorm)
            or nameof(EditableZoneViewModel.HNorm)
            or nameof(EditableZoneViewModel.PointsNorm))
        {
            MarkDirtyIfInteractive();
        }
    }

    public void PushZoneUndoSnapshot()
    {
        var snap = Zones.Select(z => new CameraZone
        {
            CameraId = EditCameraId,
            Name = z.Name,
            Role = z.Role,
            XNorm = z.XNorm,
            YNorm = z.YNorm,
            WNorm = z.WNorm,
            HNorm = z.HNorm,
            PointsJson = RoiCoordinateConverter.SerializePointsNorm(z.PointsNorm),
        }).ToList();
        _zoneUndoStack.Push(snap);
        OnPropertyChanged(nameof(CanUndoZoneEdit));
    }

    private void ClearUndoStack()
    {
        _zoneUndoStack.Clear();
        OnPropertyChanged(nameof(CanUndoZoneEdit));
    }

    public async Task LoadAsync(string? preserveCameraId = null, bool preserveSnapshot = false)
    {
        var savedSnapshot = preserveSnapshot ? SnapshotBytes : null;
        _preserveSnapshotOnNextSelect = preserveSnapshot;
        _isLoadingSelection = true;
        try
        {
            var list = await _repo.GetCamerasAsync();
            Cameras.Clear();
            foreach (var c in list) Cameras.Add(c);

            var match = !string.IsNullOrWhiteSpace(preserveCameraId)
                ? Cameras.FirstOrDefault(c => string.Equals(c.Id, preserveCameraId.Trim(), StringComparison.OrdinalIgnoreCase))
                : null;
            var next = match ?? Cameras.FirstOrDefault();
            if (match is null && preserveSnapshot)
                SnapshotBytes = null;

            HasUnsavedChanges = false;
            // Setting SelectedCamera already applies the selection (see OnSelectedCameraChanged);
            // only fall back to a direct apply when the reference did not change.
            bool selectionChanged = !ReferenceEquals(SelectedCamera, next);
            SelectedCamera = next;
            if (!selectionChanged)
                ApplyCameraSelection(next);
            if (preserveSnapshot && match is not null && SnapshotBytes is null && savedSnapshot is not null)
                SnapshotBytes = savedSnapshot;
        }
        finally
        {
            _preserveSnapshotOnNextSelect = false;
            _isLoadingSelection = false;
        }
    }

    partial void OnSelectedCameraChanged(CameraConfig? value)
    {
        OnPropertyChanged(nameof(HasSelectedCamera));
        if (_isRevertingSelection || _isConfirmingSwitch) return;

        if (!_isLoadingSelection && HasUnsavedChanges && _confirmDialog is not null && _committedSelection is not null && !ReferenceEquals(value, _committedSelection))
        {
            var currentLabel = string.IsNullOrWhiteSpace(EditName) ? _committedSelection.Name : EditName;
            bool discard;
            _isConfirmingSwitch = true;
            try
            {
                discard = _confirmDialog(
                    "Discard Unsaved Changes",
                    $"'{currentLabel}' has unsaved camera or ROI edits. Switch away and discard them?",
                    "Discard Edits",
                    true);
            }
            finally
            {
                _isConfirmingSwitch = false;
            }
            if (!discard)
            {
                _isRevertingSelection = true;
                SelectedCamera = _committedSelection;
                var disp = System.Windows.Application.Current?.Dispatcher;
                if (disp is not null && !disp.HasShutdownStarted && !disp.HasShutdownFinished)
                {
                    _ = disp.BeginInvoke(System.Windows.Threading.DispatcherPriority.Normal, new Action(() =>
                    {
                        _isRevertingSelection = true;
                        try
                        {
                            SelectedCamera = _committedSelection;
                            OnPropertyChanged(nameof(SelectedCamera));
                        }
                        finally
                        {
                            _isRevertingSelection = false;
                        }
                    }));
                }
                else
                {
                    _isRevertingSelection = false;
                }
                return;
            }
        }

        ApplyCameraSelection(value);
    }

    private void ApplyCameraSelection(CameraConfig? value)
    {
        _snapshotCts?.Cancel();
        _snapshotCts?.Dispose();
        _snapshotCts = null;

        _isLoadingSelection = true;
        try
        {
            _committedSelection = value;
            DetachAllZones();
            Zones.Clear();
            SelectedZone = null;
            ClearUndoStack();
            if (!_preserveSnapshotOnNextSelect)
                SnapshotBytes = null;
            if (value is null)
            {
                HasUnsavedChanges = false;
                return;
            }

            EditCameraId = value.Id;
            EditName = value.Name;
            EditRtspUrl = _protector.Unprotect(value.EncryptedRtspUrl);
            EditEnabled = value.Enabled;
            EditPreviewOnly = value.PreviewOnly;
            EditDwellSec = value.DwellSec;
            EditReleaseWaitSec = value.ReleaseWaitSec;
            EditCooldownSec = value.CooldownSec;
            foreach (var z in value.Zones)
            {
                var ez = new EditableZoneViewModel
                {
                    Name = z.Name,
                    Role = z.Role,
                    XNorm = z.XNorm,
                    YNorm = z.YNorm,
                    WNorm = z.WNorm,
                    HNorm = z.HNorm,
                    PointsNorm = RoiCoordinateConverter.ParsePointsNorm(z.PointsJson),
                };
                AttachZone(ez);
                Zones.Add(ez);
            }
            HasUnsavedChanges = false;
        }
        finally
        {
            _isLoadingSelection = false;
        }

        if (value is not null && value.Enabled && !string.IsNullOrWhiteSpace(EditRtspUrl) && SnapshotBytes is null)
            _ = AutoGrabSnapshotAsync(value.Id, maxAttempts: 4, delayMs: 300);
    }

    [RelayCommand]
    private void NewBlankCamera()
    {
        int nextNum = Cameras.Count + 1;
        while (Cameras.Any(c => string.Equals(c.Id, $"cam_{nextNum:D2}", StringComparison.OrdinalIgnoreCase)))
            nextNum++;
        var cam = new CameraConfig
        {
            Id = $"cam_{nextNum:D2}",
            Name = $"Aisle {nextNum}",
            Enabled = true,
        };
        Cameras.Add(cam);
        SelectedCamera = cam;
        HasUnsavedChanges = true;
    }

    [RelayCommand]
    private void DiscardUnsavedChanges()
    {
        if (_committedSelection is null) return;
        ApplyCameraSelection(_committedSelection);
        StatusMessage = $"Reverted unsaved changes for {DisplayCameraLabel}.";
    }

    [RelayCommand]
    private async Task QuickAddUniviewChannelsAsync()
    {
        var ip = (UnvIp ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(ip))
        {
            StatusMessage = "Enter NVR IP address before generating channels.";
            return;
        }

        int start = Math.Max(1, UnvChannelStart);
        int end = UnvChannelEnd;
        if (end < start)
        {
            StatusMessage = $"Invalid channel range: end channel ({end}) is below start channel ({start}).";
            return;
        }

        const int maxChannelsPerBatch = 32;
        int requested = end - start + 1;
        if (requested > maxChannelsPerBatch)
        {
            StatusMessage = $"Uniview batch add supports up to {maxChannelsPerBatch} channels per run; {start}–{end} is {requested}. Generate the range in smaller batches.";
            return;
        }

        // Credentials must be percent-encoded: an NVR password containing @ : / ? # would
        // otherwise corrupt every generated RTSP URL.
        var user = Uri.EscapeDataString((UnvUser ?? string.Empty).Trim());
        var password = Uri.EscapeDataString(UnvPassword ?? string.Empty);

        var targetIds = Enumerable.Range(start, requested).Select(ch => $"cam_{ch:D2}").ToHashSet(StringComparer.OrdinalIgnoreCase);
        int existingOverlap = Cameras.Count(c => targetIds.Contains(c.Id));
        if (existingOverlap > 0 && _confirmDialog is not null)
        {
            bool proceed = _confirmDialog(
                "Overwrite Existing Cameras",
                $"Generating Uniview channels {start}..{end} will overwrite {existingOverlap} existing camera configuration(s) and their drawn ROI zones. Continue?",
                "Overwrite & Save",
                true);
            if (!proceed) return;
        }

        try
        {
            for (int ch = start; ch <= end; ch++)
            {
                string cid = $"cam_{ch:D2}";
                string url = $"rtsp://{user}:{password}@{ip}:{UnvPort}/unicast/c{ch}/s1/live";
                var cam = new CameraConfig
                {
                    Id = cid,
                    Name = $"UNV Channel {ch}",
                    EncryptedRtspUrl = _protector.Protect(url),
                    Enabled = true,
                };
                await _repo.SaveCameraAsync(cam);
            }

            await LoadAsync();
            await _syncAndReloadEngineAsync();
        }
        catch (Exception ex)
        {
            _logger?.Error($"Uniview batch add failed for channels {start}..{end}", ex);
            StatusMessage = $"Uniview batch add failed: {ex.Message}";
            return;
        }

        StatusMessage = $"Saved Uniview channels {start}–{end} and reloaded engine.";
    }

    [RelayCommand]
    private void BrowseLocalVideo()
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Filter = "Video Files (*.mp4;*.mkv;*.avi)|*.mp4;*.mkv;*.avi|All Files (*.*)|*.*",
        };
        if (dlg.ShowDialog() == true)
        {
            EditRtspUrl = dlg.FileName;
        }
    }

    private async Task AutoGrabSnapshotAsync(string cameraId, int maxAttempts, int delayMs)
    {
        var cts = new CancellationTokenSource();
        _snapshotCts?.Cancel();
        _snapshotCts?.Dispose();
        _snapshotCts = cts;
        try
        {
            var bytes = await TryGrabSnapshotWithRetryAsync(cameraId, maxAttempts, delayMs, cts.Token);
            if (bytes is not null && !cts.IsCancellationRequested &&
                string.Equals(EditCameraId.Trim(), cameraId, StringComparison.OrdinalIgnoreCase))
            {
                SnapshotBytes = bytes;
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch
        {
        }
    }

    private async Task<byte[]?> TryGrabSnapshotWithRetryAsync(string cameraId, int maxAttempts, int delayMs, CancellationToken ct)
    {
        int tries = Math.Max(1, maxAttempts);
        for (int i = 0; i < tries && !ct.IsCancellationRequested; i++)
        {
            byte[]? bytes = null;
            try
            {
                bytes = await _client.GetSnapshotAsync(cameraId, overlays: false, ct);
            }
            catch (OperationCanceledException)
            {
                return null;
            }
            if (bytes is { Length: > 0 })
                return bytes;
            if (i + 1 < tries && !ct.IsCancellationRequested)
            {
                try
                {
                    await Task.Delay(delayMs, ct);
                }
                catch (OperationCanceledException)
                {
                    return null;
                }
            }
        }
        return null;
    }

    [RelayCommand]
    private async Task GrabSnapshotAsync()
    {
        var cid = EditCameraId.Trim();
        if (string.IsNullOrWhiteSpace(cid)) return;
        var cts = new CancellationTokenSource();
        _snapshotCts?.Cancel();
        _snapshotCts?.Dispose();
        _snapshotCts = cts;

        try
        {
            StatusMessage = $"Grabbing snapshot for {DisplayCameraLabel}...";
            var bytes = await TryGrabSnapshotWithRetryAsync(cid, maxAttempts: 4, delayMs: 300, cts.Token);
            if (cts.IsCancellationRequested || !string.Equals(EditCameraId.Trim(), cid, StringComparison.OrdinalIgnoreCase))
                return;
            if (bytes is null)
            {
                StatusMessage = $"No frame available yet for {DisplayCameraLabel}. Click 'Save Camera & Reload' first so the stream starts.";
                return;
            }
            SnapshotBytes = bytes;
            StatusMessage = $"Grabbed live frame for {DisplayCameraLabel}. Drag on frame to draw ROI zones.";
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            if (!cts.IsCancellationRequested)
                StatusMessage = $"Snapshot failed: {ex.Message}";
        }
    }

    public void AddDrawnZone(double[] rectNorm)
    {
        PushZoneUndoSnapshot();
        var role = SelectedDrawRole == "aisle" ? "aisle" : "shelf";
        var baseName = string.IsNullOrWhiteSpace(NewZoneName) ? $"{role}_{Zones.Count + 1}" : NewZoneName.Trim();
        if (Zones.Any(z => z.Name.Equals(baseName, StringComparison.OrdinalIgnoreCase)))
            baseName = $"{role}_{Zones.Count + 1}";

        var zone = new EditableZoneViewModel
        {
            Name = baseName,
            Role = role,
            XNorm = rectNorm[0],
            YNorm = rectNorm[1],
            WNorm = rectNorm[2],
            HNorm = rectNorm[3],
        };
        AttachZone(zone);
        Zones.Add(zone);
        SelectedZone = zone;
        NewZoneName = $"{role}_{Zones.Count(z => string.Equals(z.Role, role, StringComparison.OrdinalIgnoreCase)) + 1}";
        HasUnsavedChanges = true;
        _logger?.Info($"ROI zone added: {baseName} ({role}) rect=[{rectNorm[0]:F2},{rectNorm[1]:F2},{rectNorm[2]:F2},{rectNorm[3]:F2}]");
    }

    public void AddDrawnPolygonZone(IReadOnlyList<double[]> pointsNorm)
    {
        if (pointsNorm is null || pointsNorm.Count < 3) return;
        PushZoneUndoSnapshot();
        var role = SelectedDrawRole == "aisle" ? "aisle" : "shelf";
        var baseName = string.IsNullOrWhiteSpace(NewZoneName) ? $"{role}_{Zones.Count + 1}" : NewZoneName.Trim();
        if (Zones.Any(z => z.Name.Equals(baseName, StringComparison.OrdinalIgnoreCase)))
            baseName = $"{role}_{Zones.Count + 1}";

        var cleaned = pointsNorm
            .Where(p => p is { Length: >= 2 })
            .Select(p => new[] { Math.Round(RoiCoordinateConverter.Clamp01(p[0]), 6), Math.Round(RoiCoordinateConverter.Clamp01(p[1]), 6) })
            .ToList();
        if (cleaned.Count < 3) return;
        var rectNorm = RoiCoordinateConverter.ComputeBoundingRectNorm(cleaned);

        var zone = new EditableZoneViewModel
        {
            Name = baseName,
            Role = role,
            XNorm = rectNorm[0],
            YNorm = rectNorm[1],
            WNorm = rectNorm[2],
            HNorm = rectNorm[3],
            PointsNorm = cleaned,
        };
        AttachZone(zone);
        Zones.Add(zone);
        SelectedZone = zone;
        NewZoneName = $"{role}_{Zones.Count(z => string.Equals(z.Role, role, StringComparison.OrdinalIgnoreCase)) + 1}";
        HasUnsavedChanges = true;
        _logger?.Info($"Polygon ROI zone added: {baseName} ({role}) pts={cleaned.Count}");
    }

    public void NotifyZoneEditedFromCanvas()
    {
        HasUnsavedChanges = true;
    }

    [RelayCommand]
    private void RemoveZone(EditableZoneViewModel? zone)
    {
        if (zone is null) return;
        PushZoneUndoSnapshot();
        zone.PropertyChanged -= OnZoneItemPropertyChanged;
        Zones.Remove(zone);
        if (ReferenceEquals(SelectedZone, zone))
            SelectedZone = Zones.LastOrDefault();
        HasUnsavedChanges = true;
    }

    [RelayCommand]
    private void UndoZoneEdit()
    {
        if (_zoneUndoStack.Count == 0) return;
        var prev = _zoneUndoStack.Pop();
        OnPropertyChanged(nameof(CanUndoZoneEdit));

        DetachAllZones();
        Zones.Clear();
        foreach (var z in prev)
        {
            var ez = new EditableZoneViewModel
            {
                Name = z.Name,
                Role = z.Role,
                XNorm = z.XNorm,
                YNorm = z.YNorm,
                WNorm = z.WNorm,
                HNorm = z.HNorm,
                PointsNorm = RoiCoordinateConverter.ParsePointsNorm(z.PointsJson),
            };
            AttachZone(ez);
            Zones.Add(ez);
        }
        SelectedZone = Zones.LastOrDefault();
        HasUnsavedChanges = true;
        StatusMessage = "Reverted last ROI zone change.";
    }

    [RelayCommand]
    private async Task ImportApexAsync()
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Filter = "Apex Solution (*.apex;*.xml)|*.apex;*.xml|All Files (*.*)|*.*",
        };
        if (dlg.ShowDialog() != true) return;

        // Only create the pending camera row once the user actually picked a file,
        // so cancelling the dialog no longer leaves a phantom camera in the list.
        if (string.IsNullOrWhiteSpace(EditCameraId))
            NewBlankCamera();

        var (streamUrl, solutionName, zones) = ApexProjectImporter.ParseApexFile(dlg.FileName, EditCameraId);
        ApplyParsedApex(streamUrl, solutionName, zones, System.IO.Path.GetFileName(dlg.FileName), "Click Save Camera to apply.");
    }

    public void ApplyParsedApex(
        string streamUrl,
        string solutionName,
        List<CameraZone> zones,
        string sourceLabel,
        string suffix = "Click Save Camera to persist.")
    {
        PushZoneUndoSnapshot();
        if (!string.IsNullOrWhiteSpace(streamUrl)) EditRtspUrl = streamUrl;
        if (string.IsNullOrWhiteSpace(EditName)) EditName = solutionName;
        DetachAllZones();
        Zones.Clear();
        foreach (var z in zones)
        {
            var ez = new EditableZoneViewModel
            {
                Name = z.Name,
                Role = z.Role,
                XNorm = z.XNorm,
                YNorm = z.YNorm,
                WNorm = z.WNorm,
                HNorm = z.HNorm,
                PointsNorm = RoiCoordinateConverter.ParsePointsNorm(z.PointsJson),
            };
            AttachZone(ez);
            Zones.Add(ez);
        }
        HasUnsavedChanges = true;
        StatusMessage = $"Imported {zones.Count} zone(s) from {sourceLabel}. {suffix}";
    }

    [RelayCommand]
    private async Task SaveZonesOnlyHotReloadAsync()
    {
        var cid = (EditCameraId ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(cid))
        {
            StatusMessage = "Camera ID is required before saving ROI zones.";
            return;
        }

        try
        {
            // CAMERA_ZONES.CameraId is a cascade FK, so writing zones for a camera that has
            // not been persisted yet (new/renamed, not saved) fails inside SQLite.
            if (!await CameraExistsAsync(cid))
            {
                StatusMessage = $"Save camera '{cid}' first — ROI zones can only be hot-reloaded for a saved camera.";
                return;
            }

            var entityZones = Zones.Select(z => new CameraZone
            {
                CameraId = cid,
                Name = z.Name,
                Role = z.Role,
                XNorm = z.XNorm,
                YNorm = z.YNorm,
                WNorm = z.WNorm,
                HNorm = z.HNorm,
                PointsJson = RoiCoordinateConverter.SerializePointsNorm(z.PointsNorm),
            }).ToList();

            await _repo.ReplaceCameraZonesAsync(cid, entityZones);
            if (_writeCamerasJsonAsync is not null)
                await _writeCamerasJsonAsync();
            var dtos = entityZones.Select(RoiCoordinateConverter.ToDto).ToList();
            bool ok = await _client.UpdateCameraZonesAsync(cid, dtos, CancellationToken.None);
            _logger?.Info($"Hot-reload zones for {cid}: count={dtos.Count}, engineSynced={ok}");
            StatusMessage = ok
                ? $"Hot-reloaded {dtos.Count} ROI zone(s) live for {DisplayCameraLabel}."
                : $"Saved {dtos.Count} zone(s) for {DisplayCameraLabel} (applies on engine start).";
            HasUnsavedChanges = false;
            await LoadAsync(preserveCameraId: cid, preserveSnapshot: true);
        }
        catch (Exception ex)
        {
            _logger?.Error($"Hot-reload zones failed for camera '{cid}'", ex);
            StatusMessage = $"Could not save ROI zones for '{cid}': {ex.Message}";
        }
    }

    private async Task<bool> CameraExistsAsync(string cameraId)
    {
        var all = await _repo.GetCamerasAsync();
        return all.Any(c => string.Equals(c.Id, cameraId, StringComparison.OrdinalIgnoreCase));
    }

    [RelayCommand]
    private async Task SaveCameraAsync()
    {
        var cid = (EditCameraId ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(cid))
        {
            StatusMessage = "Camera ID is required before saving.";
            return;
        }

        // The camera ID is the primary key. Renaming therefore has to move the row instead of
        // leaving the previous camera behind (which would stream the same feed twice), and the
        // new ID must not collide with another camera (which would silently overwrite it).
        var originalId = (_committedSelection?.Id ?? string.Empty).Trim();
        bool isRename = !string.IsNullOrEmpty(originalId)
            && !string.Equals(originalId, cid, StringComparison.Ordinal);
        if (isRename && Cameras.Any(c => !ReferenceEquals(c, SelectedCamera)
                                         && string.Equals(c.Id, cid, StringComparison.OrdinalIgnoreCase)))
        {
            StatusMessage = $"Camera ID '{cid}' is already used by another camera. Choose a unique camera ID.";
            return;
        }

        var entity = new CameraConfig
        {
            Id = cid,
            Name = string.IsNullOrWhiteSpace(EditName) ? cid : EditName.Trim(),
            EncryptedRtspUrl = _protector.Protect(EditRtspUrl.Trim()),
            Enabled = EditEnabled,
            PreviewOnly = EditPreviewOnly,
            DwellSec = Math.Clamp(EditDwellSec, 0.5, 30.0),
            ReleaseWaitSec = Math.Clamp(EditReleaseWaitSec, 0.5, 30.0),
            CooldownSec = Math.Clamp(EditCooldownSec, 1.0, 120.0),
            Zones = Zones.Select(z => new CameraZone
            {
                CameraId = cid,
                Name = z.Name,
                Role = z.Role,
                XNorm = z.XNorm,
                YNorm = z.YNorm,
                WNorm = z.WNorm,
                HNorm = z.HNorm,
                PointsJson = RoiCoordinateConverter.SerializePointsNorm(z.PointsNorm),
            }).ToList(),
        };

        try
        {
            await _repo.SaveCameraAsync(entity);
            // Save the new row first, then remove the stale one, so an interrupted rename is
            // recoverable (a duplicate is visible, silent data loss is not).
            if (isRename)
                await _repo.DeleteCameraAsync(originalId);
            await _syncAndReloadEngineAsync();
        }
        catch (Exception ex)
        {
            _logger?.Error($"Failed to save camera '{cid}'", ex);
            StatusMessage = $"Could not save camera '{cid}': {ex.Message}";
            return;
        }

        _logger?.Info($"Camera saved & reloaded: id={entity.Id}, enabled={entity.Enabled}, zones={entity.Zones.Count}");
        HasUnsavedChanges = false;
        await LoadAsync(preserveCameraId: entity.Id, preserveSnapshot: true);

        if (entity.Enabled && !string.IsNullOrWhiteSpace(EditRtspUrl))
        {
            var cts = new CancellationTokenSource();
            _snapshotCts?.Cancel();
            _snapshotCts?.Dispose();
            _snapshotCts = cts;
            try
            {
                var bytes = await TryGrabSnapshotWithRetryAsync(entity.Id, maxAttempts: 8, delayMs: 350, cts.Token);
                if (bytes is not null && !cts.IsCancellationRequested &&
                    string.Equals((EditCameraId ?? string.Empty).Trim(), entity.Id, StringComparison.OrdinalIgnoreCase))
                    SnapshotBytes = bytes;
            }
            catch (OperationCanceledException)
            {
            }
        }

        StatusMessage = SnapshotBytes is not null
            ? $"Saved {entity.Name}, reloaded AI engine, and refreshed preview."
            : $"Saved {entity.Name} and reloaded AI engine.";
    }

    [RelayCommand]
    private async Task ToggleCameraEnabledAsync(CameraConfig? cam)
    {
        if (cam is null) return;

        bool nextEnabled = !cam.Enabled;
        var updated = new CameraConfig
        {
            Id = cam.Id,
            Name = cam.Name,
            EncryptedRtspUrl = cam.EncryptedRtspUrl,
            EncryptedSubStreamUrl = cam.EncryptedSubStreamUrl,
            Enabled = nextEnabled,
            PreviewOnly = cam.PreviewOnly,
            DwellSec = cam.DwellSec,
            ReleaseWaitSec = cam.ReleaseWaitSec,
            CooldownSec = cam.CooldownSec,
            Zones = cam.Zones.Select(z => new CameraZone
            {
                CameraId = cam.Id,
                Name = z.Name,
                Role = z.Role,
                XNorm = z.XNorm,
                YNorm = z.YNorm,
                WNorm = z.WNorm,
                HNorm = z.HNorm,
                PointsJson = z.PointsJson,
            }).ToList(),
        };

        try
        {
            await _repo.SaveCameraAsync(updated);
        }
        catch (Exception ex)
        {
            _logger?.Error($"Failed to toggle camera '{cam.Id}'", ex);
            StatusMessage = $"Could not change state for '{cam.Name}': {ex.Message}";
            return;
        }

        // Update the list item in place instead of reloading every camera: a reload would reset
        // the pending edits of the camera currently selected in the detail pane without asking.
        cam.Enabled = nextEnabled;
        bool wasSelected = SelectedCamera is not null &&
            string.Equals(SelectedCamera.Id, cam.Id, StringComparison.OrdinalIgnoreCase);
        if (wasSelected)
        {
            _isLoadingSelection = true;
            try
            {
                EditEnabled = nextEnabled;
            }
            finally
            {
                _isLoadingSelection = false;
            }
        }

        try
        {
            await _syncAndReloadEngineAsync();
        }
        catch (Exception ex)
        {
            _logger?.Error($"Engine reload after toggling camera '{cam.Id}' failed", ex);
            StatusMessage = $"Camera '{cam.Name}' state saved, but the AI engine reload failed: {ex.Message}";
            return;
        }

        _logger?.Info($"Camera '{updated.Id}' ({updated.Name}) {(nextEnabled ? "activated" : "deactivated")}.");
        StatusMessage = nextEnabled
            ? $"Activated '{updated.Name}' and reloaded AI engine."
            : $"Deactivated '{updated.Name}' (stream stopped).";
    }

    [RelayCommand]
    private async Task DeleteCameraAsync()
    {
        if (SelectedCamera is null)
        {
            StatusMessage = "Select a camera before deleting.";
            return;
        }

        var cid = SelectedCamera.Id;
        var label = string.IsNullOrWhiteSpace(SelectedCamera.Name) ? cid : SelectedCamera.Name;
        if (_confirmDialog is not null)
        {
            bool confirmed = _confirmDialog(
                "Delete Camera",
                $"Delete '{label}' and all {Zones.Count} drawn ROI zone(s)? This immediately reloads the AI engine.",
                "Delete Camera",
                true);
            if (!confirmed) return;
        }

        try
        {
            await _repo.DeleteCameraAsync(cid);
            HasUnsavedChanges = false;
            await LoadAsync();
            await _syncAndReloadEngineAsync();
        }
        catch (Exception ex)
        {
            _logger?.Error($"Failed to delete camera '{cid}'", ex);
            StatusMessage = $"Could not delete '{label}': {ex.Message}";
            return;
        }

        _logger?.Info($"Camera deleted: id={cid}");
        StatusMessage = $"Deleted {label}.";
    }
}
