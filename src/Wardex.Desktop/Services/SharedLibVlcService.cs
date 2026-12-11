using LibVLCSharp.Shared;

namespace Wardex.Desktop.Services;

/// <summary>
/// Pre-warms and shares a single LibVLC instance across views so clicking
/// "Play 10s Clip" or switching tabs never blocks the WPF UI thread.
/// </summary>
public sealed class SharedLibVlcService : IDisposable
{
    private readonly Lazy<Task<LibVLC?>> _initTask;
    private LibVLC? _instance;
    private bool _disposed;

    public SharedLibVlcService()
    {
        _initTask = new Lazy<Task<LibVLC?>>(InitializeAsync);
    }

    public void PreWarm()
    {
        _ = _initTask.Value;
    }

    public Task<LibVLC?> GetLibVlcAsync() => _initTask.Value;

    private Task<LibVLC?> InitializeAsync()
    {
        return Task.Run<LibVLC?>(() =>
        {
            if (_disposed) return null;
            try
            {
                LibVLCSharp.Shared.Core.Initialize();
                var vlc = new LibVLC("--no-video-title-show", "--avcodec-hw=any", "--quiet");
                if (_disposed)
                {
                    vlc.Dispose();
                    return null;
                }
                _instance = vlc;
                return vlc;
            }
            catch
            {
                return null;
            }
        });
    }

    public void Dispose()
    {
        _disposed = true;
        try
        {
            _instance?.Dispose();
        }
        catch
        {
        }
        _instance = null;
    }
}
