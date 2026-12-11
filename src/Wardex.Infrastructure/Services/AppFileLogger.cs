using System.Collections.Concurrent;
using System.IO;
using System.Text;
using Wardex.Core.Utilities;

namespace Wardex.Infrastructure.Services;

/// <summary>Non-blocking thread-safe rotating file logger writing GMT+8 desktop diagnostics to runtime_data/logs/desktop_app.log.</summary>
public sealed class AppFileLogger : IDisposable
{
    private const long MaxBytes = 10 * 1024 * 1024;
    private readonly string _logPath;
    private readonly BlockingCollection<string> _queue = new(4096);
    private readonly Thread _writerThread;
    private volatile bool _disposed;

    public string LogPath => _logPath;

    public AppFileLogger(string logDir)
    {
        Directory.CreateDirectory(logDir);
        _logPath = Path.Combine(logDir, "desktop_app.log");
        _writerThread = new Thread(DrainLoop)
        {
            IsBackground = true,
            Name = "wardex-logger",
        };
        _writerThread.Start();
    }

    public void Info(string message) => Write("INFO", message, null);

    public void Warn(string message) => Write("WARN", message, null);

    public void Error(string message, Exception? ex = null) => Write("ERROR", message, ex);

    private void Write(string level, string message, Exception? ex)
    {
        if (_disposed) return;
        var sb = new StringBuilder();
        sb.Append(WardexTime.FormatLogNow())
          .Append(" [").Append(level).Append("] ")
          .AppendLine(message);
        if (ex is not null)
            sb.AppendLine(ex.ToString());

        try
        {
            _queue.TryAdd(sb.ToString());
        }
        catch
        {
            // Ignore if logger is already shutting down
        }
    }

    private void DrainLoop()
    {
        var batch = new StringBuilder();
        foreach (var first in _queue.GetConsumingEnumerable())
        {
            batch.Clear();
            batch.Append(first);
            while (batch.Length < 32768 && _queue.TryTake(out var next))
                batch.Append(next);
            AppendBatchToDisk(batch.ToString());
        }
    }

    private void AppendBatchToDisk(string text)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_logPath)!);
            if (File.Exists(_logPath) && new FileInfo(_logPath).Length >= MaxBytes)
            {
                var backup = _logPath + ".1";
                File.Move(_logPath, backup, overwrite: true);
            }
            File.AppendAllText(_logPath, text, Encoding.UTF8);
        }
        catch
        {
            // Avoid secondary crashes if disk/log handle is temporarily unavailable
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _queue.CompleteAdding();
            _writerThread.Join(1200);
        }
        catch
        {
        }
        _queue.Dispose();
    }
}
