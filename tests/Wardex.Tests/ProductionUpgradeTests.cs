using System.Net.Http;
using Microsoft.EntityFrameworkCore;
using Wardex.Core.Interfaces;
using Wardex.Core.Models;
using Wardex.Desktop.ViewModels;
using Wardex.Infrastructure.Engine;
using Wardex.Infrastructure.Notifications;
using Wardex.Infrastructure.Persistence;
using Wardex.Infrastructure.Security;
using Wardex.Infrastructure.Services;
using Xunit;

namespace Wardex.Tests;

public sealed class ProductionUpgradeTests : IDisposable
{
    private readonly string _tempRoot;

    public ProductionUpgradeTests()
    {
        _tempRoot = Path.Combine(Path.GetTempPath(), $"wardex_upgrade_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempRoot);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRoot))
                Directory.Delete(_tempRoot, recursive: true);
        }
        catch
        {
        }
    }

    [Fact]
    public void AppDataPaths_DevVsPackagedAndLegacyMigration_WorksWithoutDataLoss()
    {
        var devRoot = Path.Combine(_tempRoot, "dev_repo");
        Directory.CreateDirectory(Path.Combine(devRoot, "ai_engine"));
        File.WriteAllText(Path.Combine(devRoot, "Wardex.sln"), "");

        var devPaths = AppDataPaths.Resolve(devRoot, Path.Combine(_tempRoot, "localapp"), dataDirEnvOverride: "");
        Assert.False(devPaths.IsPackagedMode);
        Assert.Equal(Path.Combine(devRoot, "runtime_data"), devPaths.DataRootDir);

        var pkgRoot = Path.Combine(_tempRoot, "installed_app", "current");
        Directory.CreateDirectory(Path.Combine(pkgRoot, "ai_engine"));
        var localApp = Path.Combine(_tempRoot, "local_appdata");

        var pkgPaths = AppDataPaths.Resolve(pkgRoot, localApp, dataDirEnvOverride: "");
        Assert.True(pkgPaths.IsPackagedMode);
        Assert.Equal(Path.Combine(localApp, "WardexData", "runtime_data"), pkgPaths.DataRootDir);

        // Seed legacy runtime_data with cameras.json, wardex.db, wardex.apex, and evidence
        var legacyDir = Path.Combine(pkgRoot, "runtime_data");
        Directory.CreateDirectory(Path.Combine(legacyDir, "evidence", "clips"));
        Directory.CreateDirectory(Path.Combine(legacyDir, "logs"));
        File.WriteAllText(Path.Combine(legacyDir, "cameras.json"), "{\"cameras\":[]}");
        File.WriteAllText(Path.Combine(legacyDir, "wardex.db"), "sqlite-bytes");
        File.WriteAllText(Path.Combine(legacyDir, "wardex.apex"), "<ApexSolution />");
        File.WriteAllText(Path.Combine(legacyDir, "evidence", "clips", "ev1.mp4"), "clip");
        File.WriteAllText(Path.Combine(legacyDir, "logs", "vlm.jsonl"), "{}");

        var mig1 = pkgPaths.MigrateLegacyRuntimeDataIfNeeded();
        Assert.True(mig1.Migrated);
        Assert.Equal(5, mig1.FilesCopied);
        Assert.True(File.Exists(pkgPaths.DbPath));
        Assert.True(File.Exists(pkgPaths.CamerasJsonPath));
        Assert.True(File.Exists(pkgPaths.SolutionPath));
        Assert.True(File.Exists(Path.Combine(pkgPaths.ClipsDir, "ev1.mp4")));
        Assert.True(File.Exists(Path.Combine(pkgPaths.LogsDir, "vlm.jsonl")));

        // Second call is idempotent
        var mig2 = pkgPaths.MigrateLegacyRuntimeDataIfNeeded();
        Assert.False(mig2.Migrated);
    }

    [Fact]
    public void AppDataPaths_MigratesLegacyVelopackInstallData_AndSurvivesInstallDirWipe()
    {
        var localApp = Path.Combine(_tempRoot, "local_appdata");
        var pkgRoot = Path.Combine(localApp, "Wardex", "current");
        Directory.CreateDirectory(Path.Combine(pkgRoot, "ai_engine"));

        // Seed previous Velopack runtime_data inside %LOCALAPPDATA%\Wardex\runtime_data
        var oldVelopackData = Path.Combine(localApp, "Wardex", "runtime_data");
        Directory.CreateDirectory(Path.Combine(oldVelopackData, "evidence", "clips"));
        File.WriteAllText(Path.Combine(oldVelopackData, "wardex.db"), "existing-cameras-and-rois");
        File.WriteAllText(Path.Combine(oldVelopackData, "cameras.json"), "{\"cameras\":[{\"camera_id\":\"cam_25\"}]}");
        File.WriteAllText(Path.Combine(oldVelopackData, "evidence", "clips", "clip1.mp4"), "mp4");

        var paths = AppDataPaths.Resolve(pkgRoot, localApp, dataDirEnvOverride: "");
        Assert.Equal(Path.Combine(localApp, "WardexData", "runtime_data"), paths.DataRootDir);

        var mig = paths.MigrateLegacyRuntimeDataIfNeeded();
        Assert.True(mig.Migrated);
        Assert.Equal(3, mig.FilesCopied);

        // Simulate Setup.exe wiping the entire %LOCALAPPDATA%\Wardex\ install root
        Directory.Delete(Path.Combine(localApp, "Wardex"), recursive: true);

        Assert.True(File.Exists(paths.DbPath));
        Assert.Equal("existing-cameras-and-rois", File.ReadAllText(paths.DbPath));
        Assert.True(File.Exists(paths.CamerasJsonPath));
        Assert.True(File.Exists(Path.Combine(paths.ClipsDir, "clip1.mp4")));
    }

    [Fact]
    public async Task SqliteSchemaMigrator_UpgradesLegacyDatabase_CreatesBackupAndPreservesRows()
    {
        var dbPath = Path.Combine(_tempRoot, "legacy_wardex.db");
        var options = new DbContextOptionsBuilder<AppDbContext>()
            .UseSqlite($"Data Source={dbPath}")
            .Options;

        // Create legacy v1 schema missing PoseModel, Theme, BagInferStride, PreviewOnly, PointsJson
        await using (var rawDb = new AppDbContext(options))
        {
            var conn = rawDb.Database.GetDbConnection();
            await conn.OpenAsync();
            await using var cmd = conn.CreateCommand();
            cmd.CommandText = """
                CREATE TABLE USERS (Id INTEGER PRIMARY KEY AUTOINCREMENT, Username TEXT NOT NULL UNIQUE, DisplayName TEXT NOT NULL, Role TEXT NOT NULL, PinHash TEXT NOT NULL, IsActive INTEGER NOT NULL);
                CREATE TABLE CAMERAS (Id TEXT PRIMARY KEY, Name TEXT NOT NULL, EncryptedRtspUrl TEXT NOT NULL, Enabled INTEGER NOT NULL, DwellSec REAL NOT NULL, ReleaseWaitSec REAL NOT NULL, CooldownSec REAL NOT NULL);
                CREATE TABLE CAMERA_ZONES (Id INTEGER PRIMARY KEY AUTOINCREMENT, CameraId TEXT NOT NULL, Name TEXT NOT NULL, Role TEXT NOT NULL, XNorm REAL NOT NULL, YNorm REAL NOT NULL, WNorm REAL NOT NULL, HNorm REAL NOT NULL);
                CREATE TABLE EVENTS (Id TEXT PRIMARY KEY, CameraId TEXT NOT NULL, CameraName TEXT NOT NULL, TrackId INTEGER NOT NULL, BehaviorCategory TEXT NOT NULL, ConfidencePct REAL NOT NULL, BehaviorsJson TEXT NOT NULL, Justification TEXT NOT NULL, GridPath TEXT NOT NULL, ClipPath TEXT NOT NULL, AlertMessage TEXT NOT NULL, CreatedAtUtc TEXT NOT NULL);
                CREATE TABLE EVENT_REVIEWS (Id INTEGER PRIMARY KEY AUTOINCREMENT, EventId TEXT NOT NULL UNIQUE, Verdict TEXT NOT NULL, ReviewedBy TEXT NOT NULL, Notes TEXT NOT NULL, ReviewedAtUtc TEXT NOT NULL);
                CREATE TABLE SETTINGS (Id INTEGER PRIMARY KEY, Device TEXT NOT NULL, TargetFps INTEGER NOT NULL, ClipPreSec REAL NOT NULL, ClipPostSec REAL NOT NULL, RetentionDays INTEGER NOT NULL, MaxEvidenceGb REAL NOT NULL, VlmProvider TEXT NOT NULL, VlmBaseUrl TEXT NOT NULL, VlmModelName TEXT NOT NULL, EncryptedVlmApiKey TEXT NOT NULL, AlertThresholdPct REAL NOT NULL, EncryptedTelegramBotToken TEXT NOT NULL, TelegramChatId TEXT NOT NULL, TelegramEnabled INTEGER NOT NULL, SoundMuted INTEGER NOT NULL);
                INSERT INTO CAMERAS (Id, Name, EncryptedRtspUrl, Enabled, DwellSec, ReleaseWaitSec, CooldownSec) VALUES ('cam_01', 'Aisle 1', 'enc-url', 1, 3.0, 3.5, 12.0);
                INSERT INTO SETTINGS (Id, Device, TargetFps, ClipPreSec, ClipPostSec, RetentionDays, MaxEvidenceGb, VlmProvider, VlmBaseUrl, VlmModelName, EncryptedVlmApiKey, AlertThresholdPct, EncryptedTelegramBotToken, TelegramChatId, TelegramEnabled, SoundMuted) VALUES (1, 'auto', 8, 6.0, 4.0, 30, 20.0, 'gemini', '', 'gemini-2.5-flash', '', 65.0, '', '', 0, 0);
                """;
            await cmd.ExecuteNonQueryAsync();
        }

        var factory = new SimpleDbContextFactory(options);
        var repo = new EventRepository(factory);
        await repo.InitializeAsync();

        var cams = await repo.GetCamerasAsync();
        Assert.Single(cams);
        Assert.Equal("Aisle 1", cams[0].Name);
        Assert.False(cams[0].PreviewOnly);

        var settings = await repo.GetSettingsAsync();
        Assert.Equal("yolo11n-pose.onnx", settings.PoseModel);
        Assert.Equal(3, settings.BagInferStride);
        Assert.Equal("dark", settings.Theme);
        Assert.Equal(60.0, settings.VlmTimeoutSec);
        Assert.Equal("medium", settings.VlmMediaResolution);
        Assert.Equal("low", settings.VlmThinkingLevel);
        Assert.False(settings.DecisionGateEnabled);
        Assert.Equal("google", settings.DecisionGateProvider);
        Assert.Equal("gemini-decision-1", settings.DecisionGateModelName);
        Assert.Equal("low", settings.DecisionGateResolution);

        // Verify CamerasJsonWriter writes configured VlmTimeoutSec, media_resolution, thinking_level, and decision_gate
        var writer = new CamerasJsonWriter(new DpapiSecretProtector());
        var cfgOut = Path.Combine(_tempRoot, "written_cameras.json");
        settings.VlmTimeoutSec = 90.0;
        settings.VlmMediaResolution = "high";
        settings.VlmThinkingLevel = "medium";
        settings.DecisionGateEnabled = true;
        settings.DecisionGateResolution = "medium";
        settings.DecisionGateNoulThreshold = 0.60;
        writer.WriteConfigAtomic(cfgOut, settings, cams);
        var json = File.ReadAllText(cfgOut);
        Assert.Contains("\"timeout_sec\": 90", json);
        Assert.Contains("\"media_resolution\": \"high\"", json);
        Assert.Contains("\"thinking_level\": \"medium\"", json);
        Assert.Contains("\"decision_gate\"", json);
        Assert.Contains("\"gemini-decision-1\"", json);
        Assert.Contains("\"noul_threshold\": 0.6", json);

        await using (var checkDb = factory.CreateDbContext())
        {
            int ver = await SqliteSchemaMigrator.GetAppliedVersionAsync(checkDb);
            Assert.Equal(SqliteSchemaMigrator.CurrentSchemaVersion, ver);
        }

        var backups = Directory.GetFiles(_tempRoot, "legacy_wardex.db.pre_v*.bak");
        Assert.NotEmpty(backups);
    }

    [Fact]
    public async Task CameraSetupViewModel_ToggleCameraEnabled_PersistsAndReloadsEngine()
    {
        var dbPath = Path.Combine(_tempRoot, "toggle.db");
        var options = new DbContextOptionsBuilder<AppDbContext>()
            .UseSqlite($"Data Source={dbPath}")
            .Options;
        var factory = new SimpleDbContextFactory(options);
        var repo = new EventRepository(factory);
        await repo.InitializeAsync();

        var protector = new DpapiSecretProtector();
        await repo.SaveCameraAsync(new CameraConfig
        {
            Id = "cam_01",
            Name = "Front Aisle",
            EncryptedRtspUrl = protector.Protect("rtsp://demo"),
            Enabled = true,
        });

        int reloadCalls = 0;
        var vm = new CameraSetupViewModel(
            repo,
            protector,
            new TheftEngineClient("http://127.0.0.1:8799"),
            () => { reloadCalls++; return Task.CompletedTask; });

        await vm.LoadAsync();
        Assert.Single(vm.Cameras);
        Assert.True(vm.Cameras[0].Enabled);
        Assert.True(vm.EditEnabled);

        await vm.ToggleCameraEnabledCommand.ExecuteAsync(vm.Cameras[0]);
        Assert.Equal(1, reloadCalls);
        Assert.False(vm.Cameras[0].Enabled);
        Assert.False(vm.EditEnabled);

        var persisted = await repo.GetCamerasAsync();
        Assert.False(persisted[0].Enabled);

        await vm.ToggleCameraEnabledCommand.ExecuteAsync(vm.Cameras[0]);
        Assert.Equal(2, reloadCalls);
        Assert.True(vm.Cameras[0].Enabled);
        Assert.True(vm.EditEnabled);
    }

    [Fact]
    public async Task MainViewModel_ApplyUpdateAndRestart_StopsEngineBeforeUpdate()
    {
        var dbPath = Path.Combine(_tempRoot, "update.db");
        var cfgPath = Path.Combine(_tempRoot, "cameras.json");
        var options = new DbContextOptionsBuilder<AppDbContext>()
            .UseSqlite($"Data Source={dbPath}")
            .Options;
        var factory = new SimpleDbContextFactory(options);
        var repo = new EventRepository(factory);
        var protector = new DpapiSecretProtector();
        var client = new TheftEngineClient("http://127.0.0.1:8799");
        var host = new PythonProcessHost(_tempRoot, cfgPath, dataDir: _tempRoot);
        var fakeUpdater = new FakeUpdateService();

        var mainVm = new MainViewModel(
            repo,
            protector,
            client,
            new TelegramNotifier(repo, protector),
            new CamerasJsonWriter(protector),
            host,
            new SoundAlertService(),
            cfgPath,
            updateService: fakeUpdater);

        await mainVm.CheckForUpdatesCommand.ExecuteAsync(null);
        Assert.True(mainVm.IsUpdateAvailable);
        Assert.Equal("1.2.0", mainVm.AvailableUpdateVersion);

        await mainVm.ApplyUpdateAndRestartCommand.ExecuteAsync(null);
        Assert.True(fakeUpdater.AppliedCalled);
        Assert.True(fakeUpdater.PrepareCallbackInvoked);

        // Verify SettingsViewModel.SupportsNativeVideo for Gemini & OpenRouter Gemini
        mainVm.Settings.VlmProvider = "gemini";
        Assert.True(mainVm.Settings.SupportsNativeVideo);
        mainVm.Settings.VlmProvider = "openrouter";
        mainVm.Settings.VlmModelName = "google/gemini-2.5-flash";
        Assert.True(mainVm.Settings.SupportsNativeVideo);
        mainVm.Settings.VlmModelName = "openai/gpt-4o-mini";
        Assert.False(mainVm.Settings.SupportsNativeVideo);
    }

    [Fact]
    public async Task CameraSetupViewModel_GrabSnapshotCancelledOnSwitch_DoesNotThrowTaskCanceled()
    {
        var dbPath = Path.Combine(_tempRoot, "snap_cancel.db");
        var options = new DbContextOptionsBuilder<AppDbContext>()
            .UseSqlite($"Data Source={dbPath}")
            .Options;
        var factory = new SimpleDbContextFactory(options);
        var repo = new EventRepository(factory);
        await repo.InitializeAsync();

        var protector = new DpapiSecretProtector();
        var cam1 = new CameraConfig { Id = "cam_01", Name = "Aisle 1", EncryptedRtspUrl = protector.Protect("rtsp://demo1"), Enabled = true };
        var cam2 = new CameraConfig { Id = "cam_02", Name = "Aisle 2", EncryptedRtspUrl = protector.Protect("rtsp://demo2"), Enabled = true };
        await repo.SaveCameraAsync(cam1);
        await repo.SaveCameraAsync(cam2);

        var vm = new CameraSetupViewModel(
            repo,
            protector,
            new TheftEngineClient("http://127.0.0.1:1"),
            () => Task.CompletedTask);

        await vm.LoadAsync();
        var grabTask = vm.GrabSnapshotCommand.ExecuteAsync(null);
        await Task.Delay(30);
        vm.SelectedCamera = vm.Cameras.First(c => c.Id == "cam_02");
        await grabTask; // Must complete cleanly without throwing TaskCanceledException
    }

    [Fact]
    public async Task CameraSetupViewModel_SingleCancelOnUnsavedRoi_PromptsOnceAndKeepsSelection()
    {
        var dbPath = Path.Combine(_tempRoot, "single_cancel.db");
        var options = new DbContextOptionsBuilder<AppDbContext>()
            .UseSqlite($"Data Source={dbPath}")
            .Options;
        var factory = new SimpleDbContextFactory(options);
        var repo = new EventRepository(factory);
        await repo.InitializeAsync();

        var protector = new DpapiSecretProtector();
        await repo.SaveCameraAsync(new CameraConfig { Id = "cam_01", Name = "Aisle 1", EncryptedRtspUrl = protector.Protect("rtsp://demo1"), Enabled = true });
        await repo.SaveCameraAsync(new CameraConfig { Id = "cam_02", Name = "Aisle 2", EncryptedRtspUrl = protector.Protect("rtsp://demo2"), Enabled = true });

        int promptCount = 0;
        var vm = new CameraSetupViewModel(
            repo,
            protector,
            new TheftEngineClient("http://127.0.0.1:1"),
            () => Task.CompletedTask,
            confirmDialog: (_, _, _, _) => { promptCount++; return false; });

        await vm.LoadAsync();
        Assert.Equal("cam_01", vm.SelectedCamera?.Id);

        vm.AddDrawnZone([0.1, 0.1, 0.3, 0.3]);
        Assert.True(vm.HasUnsavedChanges);

        vm.SelectedCamera = vm.Cameras.First(c => c.Id == "cam_02");
        Assert.Equal(1, promptCount);
        Assert.Equal("cam_01", vm.SelectedCamera?.Id);
        Assert.True(vm.HasUnsavedChanges);
    }

    [Fact]
    public void WardexTime_ConvertsUtcToGmt8Accurately()
    {
        var utc = new DateTime(2026, 11, 30, 0, 15, 30, DateTimeKind.Utc);
        var gmt8 = Wardex.Core.Utilities.WardexTime.ToGmt8(utc);
        Assert.Equal(new DateTime(2026, 11, 30, 8, 15, 30), gmt8);
        Assert.Equal("08:15:30 · 30 Nov 2026 (GMT+8)", Wardex.Core.Utilities.WardexTime.FormatTelegram(utc));
    }

    private sealed class SimpleDbContextFactory : IDbContextFactory<AppDbContext>
    {
        private readonly DbContextOptions<AppDbContext> _options;
        public SimpleDbContextFactory(DbContextOptions<AppDbContext> options) => _options = options;
        public AppDbContext CreateDbContext() => new(_options);
    }

    private sealed class FakeUpdateService : IAppUpdateService
    {
        public bool IsInstalled => true;
        public string CurrentVersion => "1.0.0-beta.1";
        public bool AppliedCalled { get; private set; }
        public bool PrepareCallbackInvoked { get; private set; }

        public Task<AppUpdateCheckResult> CheckForUpdatesAsync(CancellationToken ct = default)
            => Task.FromResult(new AppUpdateCheckResult(true, true, CurrentVersion, "1.2.0", "Update v1.2.0 available"));

        public async Task DownloadAndApplyUpdateAsync(Func<Task> prepareForRestartAsync, Action<int>? onProgress = null, CancellationToken ct = default)
        {
            onProgress?.Invoke(50);
            await prepareForRestartAsync();
            PrepareCallbackInvoked = true;
            AppliedCalled = true;
        }
    }
}
