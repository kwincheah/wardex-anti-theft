namespace Wardex.Core.Interfaces;

public sealed record AppUpdateCheckResult(
    bool IsInstalled,
    bool IsUpdateAvailable,
    string CurrentVersion,
    string? AvailableVersion,
    string StatusMessage);

public interface IAppUpdateService
{
    bool IsInstalled { get; }
    string CurrentVersion { get; }
    Task<AppUpdateCheckResult> CheckForUpdatesAsync(CancellationToken ct = default);
    Task DownloadAndApplyUpdateAsync(
        Func<Task> prepareForRestartAsync,
        Action<int>? onProgress = null,
        CancellationToken ct = default);
}
