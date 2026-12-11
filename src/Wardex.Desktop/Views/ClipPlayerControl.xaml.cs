using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Threading;
using LibVLCSharp.Shared;
using Wardex.Desktop.Services;

namespace Wardex.Desktop.Views;

public partial class ClipPlayerControl : UserControl
{
    private MediaPlayer? _player;
    private string? _currentPath;
    private long _durationMs;
    private bool _ended;
    private bool _isDraggingSeek;
    private bool _updatingSlider;
    private int _playSeq;
    private readonly DispatcherTimer _timer;
    private static SharedLibVlcService? _fallbackVlc;

    public ClipPlayerControl()
    {
        InitializeComponent();
        _timer = new DispatcherTimer(DispatcherPriority.Background)
        {
            Interval = TimeSpan.FromMilliseconds(150),
        };
        _timer.Tick += OnTimerTick;
        IsVisibleChanged += OnIsVisibleChanged;
        Unloaded += OnUnloaded;
    }

    private SharedLibVlcService ResolveVlcService()
    {
        if (Application.Current is App app && app.SharedLibVlc is not null)
            return app.SharedLibVlc;
        return _fallbackVlc ??= new SharedLibVlcService();
    }

    public async void PlayFile(string clipPath)
    {
        if (string.IsNullOrWhiteSpace(clipPath) || !File.Exists(clipPath))
        {
            StopPlayback();
            return;
        }

        var seq = Interlocked.Increment(ref _playSeq);
        _currentPath = clipPath;
        _ended = false;
        _durationMs = 0;

        var svc = ResolveVlcService();
        var libVlc = await svc.GetLibVlcAsync();
        if (libVlc is null || seq != _playSeq) return;

        if (_player is null)
        {
            _player = new MediaPlayer(libVlc);
            _player.EndReached += OnPlayerEndReached;
            _player.LengthChanged += OnPlayerLengthChanged;
            VideoSurface.MediaPlayer = _player;
        }

        var player = _player;
        PlayPauseBtn.Content = "Pause";
        _timer.Start();

        await Task.Run(() =>
        {
            if (seq != _playSeq) return;
            try
            {
                using var media = new Media(libVlc, clipPath, FromType.FromPath);
                player.Play(media);
            }
            catch
            {
            }
        });
    }

    public void StopPlayback()
    {
        Interlocked.Increment(ref _playSeq);
        _timer.Stop();
        _ended = false;
        _updatingSlider = true;
        SeekSlider.Value = 0;
        _updatingSlider = false;
        TimeText.Text = "00:00 / 00:00";
        PlayPauseBtn.Content = "Play";

        var player = _player;
        if (player is not null)
        {
            _ = Task.Run(() =>
            {
                try { player.Stop(); } catch { }
            });
        }
    }

    private void OnPlayerLengthChanged(object? sender, MediaPlayerLengthChangedEventArgs e)
    {
        _durationMs = Math.Max(0, e.Length);
    }

    private void OnPlayerEndReached(object? sender, EventArgs e)
    {
        _ended = true;
        Dispatcher.BeginInvoke(() =>
        {
            PlayPauseBtn.Content = "Play";
            _updatingSlider = true;
            SeekSlider.Value = 1000;
            _updatingSlider = false;
            var total = FormatMs(_durationMs);
            TimeText.Text = $"{total} / {total}";
        });
    }

    private void OnTimerTick(object? sender, EventArgs e)
    {
        var player = _player;
        if (player is null || _isDraggingSeek || _ended) return;

        var len = player.Length > 0 ? player.Length : _durationMs;
        if (len <= 0) return;
        _durationMs = len;

        var cur = Math.Clamp(player.Time, 0, len);
        var pos = (double)cur / len * 1000.0;

        _updatingSlider = true;
        SeekSlider.Value = pos;
        _updatingSlider = false;
        TimeText.Text = $"{FormatMs(cur)} / {FormatMs(len)}";
        PlayPauseBtn.Content = player.IsPlaying ? "Pause" : "Play";
    }

    private void PlayPauseBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_ended && !string.IsNullOrWhiteSpace(_currentPath))
        {
            PlayFile(_currentPath);
            return;
        }
        var player = _player;
        if (player is null) return;
        var playing = player.IsPlaying;
        PlayPauseBtn.Content = playing ? "Play" : "Pause";
        _ = Task.Run(() =>
        {
            try { player.SetPause(playing); } catch { }
        });
    }

    private void ReplayBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrWhiteSpace(_currentPath))
            PlayFile(_currentPath);
    }

    private void SeekSlider_PreviewMouseDown(object sender, MouseButtonEventArgs e) => _isDraggingSeek = true;

    private void SeekSlider_PreviewMouseUp(object sender, MouseButtonEventArgs e)
    {
        _isDraggingSeek = false;
        SeekToSlider();
    }

    private void SeekSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_updatingSlider || !_isDraggingSeek) return;
        if (_durationMs > 0)
        {
            var targetMs = (long)(SeekSlider.Value / 1000.0 * _durationMs);
            TimeText.Text = $"{FormatMs(targetMs)} / {FormatMs(_durationMs)}";
        }
    }

    private void SeekToSlider()
    {
        var player = _player;
        if (player is null) return;
        var targetPos = (float)Math.Clamp(SeekSlider.Value / 1000.0, 0.0, 1.0);
        if (_ended && !string.IsNullOrWhiteSpace(_currentPath))
        {
            PlayFile(_currentPath);
            return;
        }
        _ = Task.Run(() =>
        {
            try { player.Position = targetPos; } catch { }
        });
    }

    private void OnIsVisibleChanged(object sender, DependencyPropertyChangedEventArgs e)
    {
        if (e.NewValue is false)
            StopPlayback();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _timer.Stop();
        Interlocked.Increment(ref _playSeq);
        var player = _player;
        _player = null;
        if (player is not null)
        {
            VideoSurface.MediaPlayer = null;
            player.EndReached -= OnPlayerEndReached;
            player.LengthChanged -= OnPlayerLengthChanged;
            _ = Task.Run(() =>
            {
                try { player.Stop(); } catch { }
                try { player.Dispose(); } catch { }
            });
        }
    }

    private static string FormatMs(long ms)
    {
        var ts = TimeSpan.FromMilliseconds(Math.Max(0, ms));
        return $"{(int)ts.TotalMinutes:00}:{ts.Seconds:00}";
    }
}
