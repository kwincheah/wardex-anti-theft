using System.Reflection;
using Wardex.Core.Interfaces;
using Wardex.Infrastructure.Services;
using Velopack;
using Velopack.Exceptions;
using Velopack.Sources;

namespace Wardex.Desktop.Services;

public sealed class VelopackUpdateService : IAppUpdateService
{
    public const string DefaultGithubRepoUrl = "https://github.com/kwincheah/wardex";

    private readonly AppFileLogger? _logger;
    private readonly UpdateManager _manager;
    private UpdateInfo? _pendingUpdate;

    public VelopackUpdateService(AppFileLogger? logger = null, string? githubRepoUrl = null)
    {
        _logger = logger;
        var repoUrl = string.IsNullOrWhiteSpace(githubRepoUrl) ? DefaultGithubRepoUrl : githubRepoUrl;
        _manager = new UpdateManager(new GithubSource(repoUrl, null, false));
    }

    public bool IsInstalled => _manager.IsInstalled;

    public string CurrentVersion
    {
        get
        {
            if (_manager.IsInstalled && _manager.CurrentVersion is not null)
                return _manager.CurrentVersion.ToString();

            var infoVer = Assembly.GetEntryAssembly()
                ?.GetCustomAttribute<AssemblyInformationalVersionAttribute>()
                ?.InformationalVersion;
            if (!string.IsNullOrWhiteSpace(infoVer))
            {
                var plusIdx = infoVer.IndexOf('+');
                return plusIdx >= 0 ? infoVer[..plusIdx] : infoVer;
            }
            return "1.0.0-beta.1";
        }
    }

    public async Task<AppUpdateCheckResult> CheckForUpdatesAsync(CancellationToken ct = default)
    {
        if (!_manager.IsInstalled)
        {
            return new AppUpdateCheckResult(
                IsInstalled: false,
                IsUpdateAvailable: false,
                CurrentVersion: CurrentVersion,
                AvailableVersion: null,
                StatusMessage: $"v{CurrentVersion} (dev/portable mode — auto-update active in installed builds)");
        }

        try
        {
            var info = await _manager.CheckForUpdatesAsync();
            _pendingUpdate = info;
            if (info is null)
            {
                return new AppUpdateCheckResult(
                    IsInstalled: true,
                    IsUpdateAvailable: false,
                    CurrentVersion: CurrentVersion,
                    AvailableVersion: null,
                    StatusMessage: $"Up to date (v{CurrentVersion})");
            }

            var targetVer = info.TargetFullRelease.Version.ToString();
            _logger?.Info($"Velopack update available: current={CurrentVersion}, target={targetVer}");
            return new AppUpdateCheckResult(
                IsInstalled: true,
                IsUpdateAvailable: true,
                CurrentVersion: CurrentVersion,
                AvailableVersion: targetVer,
                StatusMessage: $"Update v{targetVer} available");
        }
        catch (NotInstalledException)
        {
            return new AppUpdateCheckResult(
                IsInstalled: false,
                IsUpdateAvailable: false,
                CurrentVersion: CurrentVersion,
                AvailableVersion: null,
                StatusMessage: $"v{CurrentVersion} (dev/portable mode — auto-update active in installed builds)");
        }
        catch (Exception ex)
        {
            _logger?.Warn($"Velopack update check failed: {ex.Message}");
            return new AppUpdateCheckResult(
                IsInstalled: _manager.IsInstalled,
                IsUpdateAvailable: false,
                CurrentVersion: CurrentVersion,
                AvailableVersion: null,
                StatusMessage: $"Update check failed: {ex.Message}");
        }
    }

    public async Task DownloadAndApplyUpdateAsync(
        Func<Task> prepareForRestartAsync,
        Action<int>? onProgress = null,
        CancellationToken ct = default)
    {
        if (!_manager.IsInstalled)
            return;

        if (_pendingUpdate is null)
        {
            var res = await CheckForUpdatesAsync(ct);
            if (!res.IsUpdateAvailable || _pendingUpdate is null)
                return;
        }

        var target = _pendingUpdate;
        _logger?.Info($"Downloading Velopack update v{target.TargetFullRelease.Version}...");
        await _manager.DownloadUpdatesAsync(target, progress => onProgress?.Invoke(progress), ct);

        _logger?.Info("Preparing application shutdown before applying Velopack update...");
        await prepareForRestartAsync();
        await Task.Delay(300, CancellationToken.None);

        _logger?.Info($"Applying Velopack update v{target.TargetFullRelease.Version} and restarting...");
        _manager.ApplyUpdatesAndRestart(target);
    }
}
