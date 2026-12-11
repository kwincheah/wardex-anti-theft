using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;

namespace Wardex.Core.Models;

public sealed class CameraZone
{
    public int Id { get; set; }
    public string CameraId { get; set; } = string.Empty;
    public string Name { get; set; } = "zone";
    public string Role { get; set; } = "shelf"; // "shelf" | "aisle"
    public double XNorm { get; set; }
    public double YNorm { get; set; }
    public double WNorm { get; set; }
    public double HNorm { get; set; }
    public string PointsJson { get; set; } = string.Empty;
}

public sealed class CameraZoneDto
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "zone";

    [JsonPropertyName("role")]
    public string Role { get; set; } = "shelf";

    [JsonPropertyName("rect_norm")]
    public double[] RectNorm { get; set; } = [0, 0, 0, 0];

    [JsonPropertyName("points_norm")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<double[]>? PointsNorm { get; set; }
}

public sealed class CameraConfig : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;

    private string _name = string.Empty;
    private bool _enabled = true;
    private bool _previewOnly;

    public string Id { get; set; } = string.Empty;

    /// <summary>
    /// Raises change notification because the camera list binds this property and the
    /// "Activate / Deactivate" chip mutates the list item in place.
    /// </summary>
    public string Name
    {
        get => _name;
        set
        {
            if (string.Equals(_name, value, StringComparison.Ordinal)) return;
            _name = value;
            OnPropertyChanged();
        }
    }

    public string EncryptedRtspUrl { get; set; } = string.Empty;
    public string EncryptedSubStreamUrl { get; set; } = string.Empty;

    public bool Enabled
    {
        get => _enabled;
        set
        {
            if (_enabled == value) return;
            _enabled = value;
            OnPropertyChanged();
        }
    }

    public bool PreviewOnly
    {
        get => _previewOnly;
        set
        {
            if (_previewOnly == value) return;
            _previewOnly = value;
            OnPropertyChanged();
        }
    }

    public double DwellSec { get; set; } = 3.0;
    public double ReleaseWaitSec { get; set; } = 3.5;
    public double CooldownSec { get; set; } = 25.0;
    public List<CameraZone> Zones { get; set; } = new();

    private void OnPropertyChanged([CallerMemberName] string? propertyName = null)
        => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
}
