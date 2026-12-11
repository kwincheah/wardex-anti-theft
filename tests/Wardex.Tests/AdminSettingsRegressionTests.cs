using System.ComponentModel;
using Wardex.Core.Models;
using Wardex.Desktop.ViewModels;
using Wardex.Infrastructure.Engine;
using Wardex.Infrastructure.Notifications;
using Wardex.Infrastructure.Persistence;
using Wardex.Infrastructure.Security;
using Xunit;

namespace Wardex.Tests;

/// <summary>
/// Regression tests for Admin Settings defects: camera rename/move, unsaved-edit loss on
/// activate/deactivate, ROI hot-reload against an unsaved camera, Uniview URL escaping,
/// PIN confirmation and Apex editor IO failures.
/// </summary>
public sealed class AdminSettingsRegressionTests : IDisposable
{
    private readonly string _tempDir;
    private readonly EventRepository _repo;
    private readonly DpapiSecretProtector _protector = new();
    private readonly TheftEngineClient _client = new("http://127.0.0.1:1");

    public AdminSettingsRegressionTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"sg_admin_reg_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
        _repo = new EventRepository(new TestDbFactory(Path.Combine(_tempDir, "admin.db")));
        _repo.InitializeAsync().GetAwaiter().GetResult();
    }

    public void Dispose()
    {
        Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
        try
        {
            if (Directory.Exists(_tempDir))
                Directory.Delete(_tempDir, recursive: true);
        }
        catch
        {
        }
    }

    private CameraSetupViewModel CreateCameraVm(Func<string, string, string, bool, bool>? confirmDialog = null)
        => new(_repo, _protector, _client, () => Task.CompletedTask, null, null, confirmDialog);

    private SettingsViewModel CreateSettingsVm()
        => new(_repo, _protector, new TelegramNotifier(_repo, _protector), () => Task.CompletedTask);

    private async Task SeedCameraAsync(string id, string name, bool enabled = false)
        => await _repo.SaveCameraAsync(new CameraConfig { Id = id, Name = name, Enabled = enabled });

    [Fact]
    public async Task RenameCamera_MovesRowAndZones_WithoutLeavingOrphan()
    {
        await SeedCameraAsync("cam_01", "Aisle 1");
        var vm = CreateCameraVm((_, _, _, _) => true);
        await vm.LoadAsync();
        Assert.Equal("cam_01", vm.SelectedCamera!.Id);

        vm.EditName = "Aisle 1 — Cosmetics";
        vm.AddDrawnZone([0.10, 0.20, 0.30, 0.40]);
        await vm.SaveCameraCommand.ExecuteAsync(null);

        await vm.LoadAsync();
        vm.EditCameraId = "cam_99";
        await vm.SaveCameraCommand.ExecuteAsync(null);

        var persisted = await _repo.GetCamerasAsync();
        Assert.Single(persisted);
        Assert.Equal("cam_99", persisted[0].Id);
        Assert.Equal("Aisle 1 — Cosmetics", persisted[0].Name);
        var zone = Assert.Single(persisted[0].Zones);
        Assert.Equal("cam_99", zone.CameraId);
        Assert.Equal(vm.Zones[0].Name, zone.Name);
        Assert.Equal("cam_99", vm.SelectedCamera!.Id);
        Assert.False(vm.HasUnsavedChanges);
    }

    [Fact]
    public async Task RenameCamera_ToIdAlreadyInUse_IsRejectedWithoutOverwriting()
    {
        await SeedCameraAsync("cam_01", "Aisle 1");
        await SeedCameraAsync("cam_02", "Aisle 2");
        var vm = CreateCameraVm((_, _, _, _) => true);
        await vm.LoadAsync();
        Assert.Equal("cam_01", vm.SelectedCamera!.Id);

        vm.EditCameraId = "cam_02";
        await vm.SaveCameraCommand.ExecuteAsync(null);

        Assert.Contains("already used", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        var persisted = await _repo.GetCamerasAsync();
        Assert.Equal(2, persisted.Count);
        Assert.Equal("Aisle 2", persisted.Single(c => c.Id == "cam_02").Name);
        Assert.Equal("Aisle 1", persisted.Single(c => c.Id == "cam_01").Name);
    }

    [Fact]
    public async Task ToggleAnotherCamera_PreservesUnsavedEditsOnSelectedCamera()
    {
        await SeedCameraAsync("cam_01", "Aisle 1");
        await SeedCameraAsync("cam_02", "Aisle 2");
        var vm = CreateCameraVm((_, _, _, _) => true);
        await vm.LoadAsync();

        vm.EditName = "Edited Aisle 1";
        vm.EditDwellSec = 9.5;
        Assert.True(vm.HasUnsavedChanges);

        var other = vm.Cameras.First(c => c.Id == "cam_02");
        await vm.ToggleCameraEnabledCommand.ExecuteAsync(other);

        Assert.True(vm.HasUnsavedChanges, "Activating another camera must not clear the dirty flag.");
        Assert.Equal("Edited Aisle 1", vm.EditName);
        Assert.Equal(9.5, vm.EditDwellSec);
        Assert.Equal("cam_01", vm.SelectedCamera!.Id);

        // The list item is updated in place (no reload): it stays the same instance and now
        // reports the new enabled state to the bound row.
        Assert.Same(other, vm.Cameras.First(c => c.Id == "cam_02"));
        Assert.True(other.Enabled);

        var persisted = await _repo.GetCamerasAsync();
        Assert.True(persisted.Single(c => c.Id == "cam_02").Enabled);
        Assert.False(persisted.Single(c => c.Id == "cam_01").Enabled);
    }

    [Fact]
    public void CameraConfig_RaisesChangeNotificationForEnabledAndName()
    {
        var cam = new CameraConfig { Id = "cam_01", Name = "Aisle 1", Enabled = true };
        var raised = new List<string?>();
        ((INotifyPropertyChanged)cam).PropertyChanged += (_, e) => raised.Add(e.PropertyName);

        cam.Enabled = false;
        cam.Name = "Aisle 1 (renamed)";
        cam.Enabled = false; // no-op, must not raise

        Assert.Equal(new[] { nameof(CameraConfig.Enabled), nameof(CameraConfig.Name) }, raised);
    }

    [Fact]
    public async Task HotReloadZones_ForUnsavedCamera_ReportsMessageInsteadOfThrowing()
    {
        await SeedCameraAsync("cam_01", "Aisle 1");
        var vm = CreateCameraVm((_, _, _, _) => true);
        await vm.LoadAsync();

        vm.EditCameraId = "cam_99"; // not persisted yet
        vm.AddDrawnZone([0.15, 0.15, 0.25, 0.25]);

        // Must not raise DbUpdateException (CAMERA_ZONES.CameraId -> CAMERAS.Id FK).
        await vm.SaveZonesOnlyHotReloadCommand.ExecuteAsync(null);

        Assert.Contains("Save camera", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        var persisted = await _repo.GetCamerasAsync();
        Assert.Single(persisted);
        Assert.Empty(persisted[0].Zones);
    }

    [Fact]
    public async Task UniviewBatchAdd_PercentEncodesNvrCredentials()
    {
        var vm = CreateCameraVm();
        vm.UnvIp = "192.168.1.50";
        vm.UnvUser = "admin";
        vm.UnvPassword = "p@ss:w/rd";
        vm.UnvChannelStart = 1;
        vm.UnvChannelEnd = 2;

        await vm.QuickAddUniviewChannelsCommand.ExecuteAsync(null);

        var cameras = await _repo.GetCamerasAsync();
        Assert.Equal(2, cameras.Count);
        var url = _protector.Unprotect(cameras.Single(c => c.Id == "cam_01").EncryptedRtspUrl);
        Assert.Equal("rtsp://admin:p%40ss%3Aw%2Frd@192.168.1.50:554/unicast/c1/s1/live", url);
    }

    [Fact]
    public async Task UniviewBatchAdd_RejectsInvertedAndOversizedChannelRanges()
    {
        var vm = CreateCameraVm();
        vm.UnvIp = "10.0.0.10";

        vm.UnvChannelStart = 8;
        vm.UnvChannelEnd = 3;
        await vm.QuickAddUniviewChannelsCommand.ExecuteAsync(null);
        Assert.Contains("Invalid channel range", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        Assert.Empty(await _repo.GetCamerasAsync());

        vm.UnvChannelStart = 1;
        vm.UnvChannelEnd = 40;
        await vm.QuickAddUniviewChannelsCommand.ExecuteAsync(null);
        Assert.Contains("up to 32", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        Assert.Empty(await _repo.GetCamerasAsync());
    }

    [Fact]
    public async Task SaveCamera_WithBlankId_ReportsMessage()
    {
        await SeedCameraAsync("cam_01", "Aisle 1");
        var vm = CreateCameraVm((_, _, _, _) => true);
        await vm.LoadAsync();

        vm.EditCameraId = "   ";
        await vm.SaveCameraCommand.ExecuteAsync(null);

        Assert.Contains("Camera ID is required", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        Assert.Single(await _repo.GetCamerasAsync());
    }

    [Fact]
    public async Task ChangeOwnerPin_RequiresMatchingConfirmation()
    {
        var vm = CreateSettingsVm();
        await vm.LoadAsync();
        Assert.True(await _repo.VerifyOwnerPinAsync("1234"));

        vm.NewOwnerPin = "5678";
        vm.ConfirmNewOwnerPin = "5679";
        await vm.ChangeOwnerPinCommand.ExecuteAsync(null);

        Assert.Contains("does not match", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        Assert.True(await _repo.VerifyOwnerPinAsync("1234"), "Mismatched confirmation must not change the PIN.");
        Assert.Equal("5678", vm.NewOwnerPin);

        vm.ConfirmNewOwnerPin = "5678";
        await vm.ChangeOwnerPinCommand.ExecuteAsync(null);

        Assert.True(await _repo.VerifyOwnerPinAsync("5678"));
        Assert.Equal(string.Empty, vm.NewOwnerPin);
        Assert.Equal(string.Empty, vm.ConfirmNewOwnerPin);
        Assert.False(vm.HasUnsavedChanges);
    }

    [Fact]
    public void ApexSaveAs_WriteFailure_SetsStatusInsteadOfThrowing()
    {
        // A directory with the target file name makes File.Move(..., overwrite: true) fail.
        var blockedPath = Path.Combine(_tempDir, "blocked.apex");
        Directory.CreateDirectory(blockedPath);

        var vm = new ApexFlowEditorViewModel(
            () => true,
            pickSaveFile: _ => blockedPath);

        vm.XmlContent = """<?xml version="1.0" encoding="utf-8"?><ApexSolution version="1.0"><Flows><ApexFlow name="f" /></Flows></ApexSolution>""";
        Assert.True(vm.IsValidXml);

        vm.SaveAsCommand.Execute(null);

        Assert.Contains("Save failed", vm.StatusMessage, StringComparison.OrdinalIgnoreCase);
        Assert.Empty(vm.FilePath);
        Assert.True(vm.IsDirty);
    }
}
