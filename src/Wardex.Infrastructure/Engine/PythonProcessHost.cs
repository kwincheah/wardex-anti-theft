using System.Diagnostics;
using System.Net.Http;

namespace Wardex.Infrastructure.Engine;

public sealed class PythonProcessHost : IAsyncDisposable
{
    private readonly string _workingDir;
    private readonly string _dataDir;
    private readonly string _configPath;
    private readonly string _solutionPath;
    private readonly string _pythonExe;
    private readonly string _logDir;
    private readonly int _port;
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromSeconds(2) };
    private readonly object _gate = new();
    private readonly Queue<string> _recentStderr = new();

    private Process? _process;
    private CancellationTokenSource? _watchdogCts;
    private Task? _watchdogTask;
    private StreamWriter? _logWriter;
    private volatile bool _stopping;

    public event Action<string>? OnStatusMessage;

    public PythonProcessHost(
        string workingDir,
        string configPath,
        int port = 8700,
        string? pythonExe = null,
        string? logDir = null,
        string? solutionPath = null,
        string? dataDir = null)
    {
        _workingDir = workingDir;
        _configPath = configPath;
        _dataDir = !string.IsNullOrWhiteSpace(dataDir)
            ? dataDir
            : (Path.GetDirectoryName(configPath) ?? Path.Combine(_workingDir, "runtime_data"));
        _port = port;
        _pythonExe = pythonExe ?? ResolvePythonExecutable(workingDir);
        _logDir = logDir ?? Path.Combine(_dataDir, "logs");
        _solutionPath = !string.IsNullOrWhiteSpace(solutionPath)
            ? solutionPath
            : Path.Combine(_dataDir, "wardex.apex");
    }

    public string SolutionPath => _solutionPath;
    public string DataDir => _dataDir;

    public static string ResolvePythonExecutable(string workingDir)
    {
        var bundledPy = Path.Combine(workingDir, "python", "python.exe");
        if (File.Exists(bundledPy))
            return bundledPy;
        var venvPy = Path.Combine(workingDir, ".venv", "Scripts", "python.exe");
        return File.Exists(venvPy) ? venvPy : "python";
    }

    public async Task StartAndMonitorAsync(CancellationToken ct = default)
    {
        _stopping = false;
        _watchdogCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        await EnsurePortClearedAsync(_watchdogCts.Token);
        if (_stopping || ct.IsCancellationRequested)
            return;
        LaunchProcess();
        _watchdogTask = Task.Run(() => MonitorLoopAsync(_watchdogCts.Token), _watchdogCts.Token);
    }

    private async Task EnsurePortClearedAsync(CancellationToken ct)
    {
        bool existingHealthy = false;
        try
        {
            using var probeCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            probeCts.CancelAfter(700);
            using var resp = await _http.GetAsync($"http://127.0.0.1:{_port}/health", probeCts.Token);
            existingHealthy = resp.IsSuccessStatusCode;
        }
        catch
        {
            return;
        }

        if (!existingHealthy)
            return;

        OnStatusMessage?.Invoke($"Stopping stale AI engine on port {_port}...");
        try
        {
            using var shutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            shutCts.CancelAfter(1200);
            await _http.PostAsync($"http://127.0.0.1:{_port}/shutdown", null, shutCts.Token);
        }
        catch
        {
            // Continue polling until port closes
        }

        var deadline = DateTime.UtcNow + TimeSpan.FromMilliseconds(2500);
        while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested && !_stopping)
        {
            await Task.Delay(250, ct);
            try
            {
                using var checkCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                checkCts.CancelAfter(400);
                using var check = await _http.GetAsync($"http://127.0.0.1:{_port}/health", checkCts.Token);
                if (!check.IsSuccessStatusCode)
                    return;
            }
            catch
            {
                return;
            }
        }
    }

    public async Task<bool> WaitForHealthyAsync(TimeSpan timeout, CancellationToken ct)
    {
        var deadline = DateTime.UtcNow + timeout;
        while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
        {
            try
            {
                using var resp = await _http.GetAsync($"http://127.0.0.1:{_port}/health", ct);
                if (resp.IsSuccessStatusCode)
                    return true;
            }
            catch
            {
                // Keep polling while engine loads ONNX models
            }
            await Task.Delay(500, ct);
        }
        return false;
    }

    private void LaunchProcess()
    {
        lock (_gate)
        {
            if (_process is { HasExited: false })
                return;

            Directory.CreateDirectory(_logDir);
            _recentStderr.Clear();
            _logWriter?.Dispose();
            var logPath = Path.Combine(_logDir, "ai_engine.log");
            RotateLogIfNeeded(logPath);
            var fs = new FileStream(logPath, FileMode.Append, FileAccess.Write, FileShare.ReadWrite);
            _logWriter = new StreamWriter(fs) { AutoFlush = true };

            var psi = new ProcessStartInfo
            {
                FileName = _pythonExe,
                Arguments = $"-m ai_engine.main --host 127.0.0.1 --port {_port} --config \"{_configPath}\" --solution \"{_solutionPath}\" --data-dir \"{_dataDir}\"",
                WorkingDirectory = _workingDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            };
            psi.Environment["WARDEX_DATA_DIR"] = _dataDir;
            if (Path.IsPathRooted(_pythonExe) && _pythonExe.StartsWith(_workingDir, StringComparison.OrdinalIgnoreCase))
                psi.Environment["PYTHONNOUSERSITE"] = "1";
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("APEX_VISION_PATH")))
            {
                var apexDir = ResolveSiblingApexVisionDir(_workingDir);
                if (!string.IsNullOrWhiteSpace(apexDir))
                    psi.Environment["APEX_VISION_PATH"] = apexDir;
            }

            var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
            proc.OutputDataReceived += (_, e) => { if (e.Data is not null) SafeLog("[OUT] " + e.Data); };
            proc.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null) return;
                SafeLog("[ERR] " + e.Data);
                var trimmed = e.Data.Trim();
                if (!string.IsNullOrEmpty(trimmed))
                {
                    lock (_gate)
                    {
                        if (_recentStderr.Count >= 8)
                            _recentStderr.Dequeue();
                        _recentStderr.Enqueue(trimmed.Length > 220 ? trimmed[..220] + "..." : trimmed);
                    }
                }
            };
            proc.Start();
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
            _process = proc;
            OnStatusMessage?.Invoke($"AI engine started (PID {proc.Id})");
        }
    }

    private void SafeLog(string line)
    {
        lock (_gate)
        {
            try
            {
                if (_logWriter is null) return;
                _logWriter.WriteLine($"{Wardex.Core.Utilities.WardexTime.NowGmt8:yyyy-MM-dd HH:mm:ss} {line}");
                if (_logWriter.BaseStream.Length >= 5L * 1024 * 1024)
                {
                    _logWriter.Dispose();
                    var logPath = Path.Combine(_logDir, "ai_engine.log");
                    RotateLogIfNeeded(logPath);
                    var fs = new FileStream(logPath, FileMode.Append, FileAccess.Write, FileShare.ReadWrite);
                    _logWriter = new StreamWriter(fs) { AutoFlush = true };
                }
            }
            catch { }
        }
    }

    private static void RotateLogIfNeeded(string logPath, long maxBytes = 5L * 1024 * 1024, int backups = 3)
    {
        try
        {
            var fi = new FileInfo(logPath);
            if (!fi.Exists || fi.Length < maxBytes) return;
            for (int i = backups; i >= 1; i--)
            {
                string src = $"{logPath}.{i}";
                if (i == backups && File.Exists(src))
                    File.Delete(src);
                else if (File.Exists(src))
                    File.Move(src, $"{logPath}.{i + 1}", overwrite: true);
            }
            File.Move(logPath, $"{logPath}.1", overwrite: true);
        }
        catch { }
    }

    private async Task MonitorLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && !_stopping)
        {
            await Task.Delay(1500, ct);
            bool exited = false;
            int? exitCode = null;
            string lastErr = string.Empty;
            lock (_gate)
            {
                exited = _process is null || _process.HasExited;
                if (exited)
                {
                    try { exitCode = _process?.ExitCode; } catch { }
                    if (_recentStderr.Count > 0)
                        lastErr = _recentStderr.LastOrDefault(s => !string.IsNullOrWhiteSpace(s)) ?? string.Empty;
                }
            }
            if (exited && !_stopping && !ct.IsCancellationRequested)
            {
                string codePart = exitCode.HasValue
                    ? $"exitCode={exitCode.Value} / 0x{unchecked((uint)exitCode.Value):X8}"
                    : "exitCode=unknown";
                string errPart = string.IsNullOrWhiteSpace(lastErr) ? string.Empty : $", lastErr={lastErr}";
                string msg = $"AI engine exited unexpectedly ({codePart}{errPart}); restarting in 3s...";
                SafeLog("[HOST] " + msg);
                OnStatusMessage?.Invoke(msg);
                await Task.Delay(3000, ct);
                if (!_stopping && !ct.IsCancellationRequested)
                    LaunchProcess();
            }
        }
    }

    public void StopSync()
    {
        _stopping = true;
        try { _watchdogCts?.Cancel(); } catch { }

        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(1));
            _http.PostAsync($"http://127.0.0.1:{_port}/shutdown", null, cts.Token).GetAwaiter().GetResult();
        }
        catch
        {
            // Fall through to tree kill
        }

        Process? proc;
        lock (_gate)
        {
            proc = _process;
            _process = null;
        }
        if (proc is not null)
        {
            try
            {
                if (!proc.HasExited && !proc.WaitForExit(1500))
                    proc.Kill(entireProcessTree: true);
            }
            catch
            {
                // Ignore if already exited
            }
            try { proc.Dispose(); } catch { }
        }

        lock (_gate)
        {
            try { _logWriter?.Dispose(); } catch { }
            _logWriter = null;
        }
    }

    public async ValueTask DisposeAsync()
    {
        _stopping = true;
        _watchdogCts?.Cancel();

        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(2));
            await _http.PostAsync($"http://127.0.0.1:{_port}/shutdown", null, cts.Token);
        }
        catch
        {
            // Fall through to tree kill
        }

        Process? proc;
        lock (_gate)
        {
            proc = _process;
            _process = null;
        }
        if (proc is not null)
        {
            try
            {
                if (!proc.HasExited && !proc.WaitForExit(2500))
                    proc.Kill(entireProcessTree: true);
            }
            catch
            {
                // Ignore if already exited
            }
            try { proc.Dispose(); } catch { }
        }

        if (_watchdogTask is not null)
        {
            try { await _watchdogTask; } catch { }
        }
        lock (_gate)
        {
            try { _logWriter?.Dispose(); } catch { }
            _logWriter = null;
        }
        _http.Dispose();
    }

    private static bool IsApexVisionRoot(string dir)
        => File.Exists(Path.Combine(dir, "apex_vision", "sdk", "__init__.py"))
        || File.Exists(Path.Combine(dir, "apex_vision", "__init__.py"));

    private static string? ResolveSiblingApexVisionDir(string workingDir)
    {
        try
        {
            if (IsApexVisionRoot(workingDir))
                return workingDir;

            var cur = new DirectoryInfo(Path.GetFullPath(workingDir));
            for (int i = 0; i < 6 && cur is not null; i++, cur = cur.Parent)
            {
                foreach (var folder in new[] { "ApexVision", "VMClone" })
                {
                    var cand = Path.Combine(cur.FullName, folder);
                    if (IsApexVisionRoot(cand))
                        return cand;
                }
            }
        }
        catch
        {
        }
        return null;
    }
}
