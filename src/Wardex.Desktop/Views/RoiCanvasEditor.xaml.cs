using System.Collections.ObjectModel;
using System.Collections.Specialized;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using Wardex.Core.Models;
using Wardex.Core.Utilities;
using Wardex.Desktop.ViewModels;

namespace Wardex.Desktop.Views;

public partial class RoiCanvasEditor : UserControl
{
    private enum DragMode { None, DrawNew, DrawPolygon, MoveZone, ResizeCorner, MoveVertex }
    private enum CornerHandle { None, TopLeft, TopRight, BottomLeft, BottomRight }

    public static readonly DependencyProperty SnapshotBytesProperty =
        DependencyProperty.Register(nameof(SnapshotBytes), typeof(byte[]), typeof(RoiCanvasEditor),
            new PropertyMetadata(null, OnSnapshotBytesChanged));

    public static readonly DependencyProperty ZonesProperty =
        DependencyProperty.Register(nameof(Zones), typeof(ObservableCollection<EditableZoneViewModel>), typeof(RoiCanvasEditor),
            new PropertyMetadata(null, OnZonesChanged));

    public static readonly DependencyProperty SelectedZoneProperty =
        DependencyProperty.Register(nameof(SelectedZone), typeof(EditableZoneViewModel), typeof(RoiCanvasEditor),
            new FrameworkPropertyMetadata(null, FrameworkPropertyMetadataOptions.BindsTwoWayByDefault, OnSelectedZoneChanged));

    public static readonly DependencyProperty ActiveDrawRoleProperty =
        DependencyProperty.Register(nameof(ActiveDrawRole), typeof(string), typeof(RoiCanvasEditor),
            new PropertyMetadata("shelf"));

    public static readonly DependencyProperty ActiveDrawShapeProperty =
        DependencyProperty.Register(nameof(ActiveDrawShape), typeof(string), typeof(RoiCanvasEditor),
            new PropertyMetadata("rect", OnActiveDrawShapeChanged));

    public event Action<double[]>? ZoneDrawn;
    public event Action<List<double[]>>? PolygonZoneDrawn;
    public event Action? BeforeZoneMutation;
    public event Action? ZoneModified;

    private static readonly SolidColorBrush ShelfStrokeBrush = Freeze(new SolidColorBrush(Color.FromRgb(255, 140, 0)));
    private static readonly SolidColorBrush AisleStrokeBrush = Freeze(new SolidColorBrush(Color.FromRgb(255, 195, 25)));
    private static readonly SolidColorBrush ShelfFillBrush = Freeze(new SolidColorBrush(Color.FromArgb(38, 255, 140, 0)));
    private static readonly SolidColorBrush ShelfSelectedFillBrush = Freeze(new SolidColorBrush(Color.FromArgb(54, 255, 140, 0)));
    private static readonly SolidColorBrush AisleFillBrush = Freeze(new SolidColorBrush(Color.FromArgb(24, 255, 195, 25)));
    private static readonly SolidColorBrush AisleSelectedFillBrush = Freeze(new SolidColorBrush(Color.FromArgb(54, 255, 195, 25)));
    private static readonly SolidColorBrush LabelBgBrush = Freeze(new SolidColorBrush(Color.FromArgb(232, 8, 9, 10)));
    private static readonly SolidColorBrush WhiteBrush = Freeze(new SolidColorBrush(Colors.White));
    private static readonly DoubleCollection ShelfDash = Freeze(new DoubleCollection { 6, 3 });
    private static readonly DoubleCollection AisleDash = Freeze(new DoubleCollection { 8, 4 });

    private static T Freeze<T>(T freezable) where T : Freezable
    {
        if (freezable.CanFreeze)
            freezable.Freeze();
        return freezable;
    }

    private DragMode _dragMode = DragMode.None;
    private CornerHandle _activeCorner = CornerHandle.None;
    private int _activeVertexIdx = -1;
    private Point? _dragStart;
    private EditableZoneViewModel? _dragTargetZone;
    private double[]? _dragOrigRectPx;
    private List<Point>? _dragOrigPolyPx;
    private readonly List<Point> _inProgressPolyPx = new();
    private Polyline? _activePolyLine;
    private Point _hoverPosPx;
    private bool _pushedUndoForCurrentDrag;
    private readonly Stopwatch _dragRedrawSw = Stopwatch.StartNew();
    private Rectangle? _previewRect;
    private Border? _previewTag;
    private double _imgW = 1280;
    private double _imgH = 720;

    public byte[]? SnapshotBytes
    {
        get => (byte[]?)GetValue(SnapshotBytesProperty);
        set => SetValue(SnapshotBytesProperty, value);
    }

    public ObservableCollection<EditableZoneViewModel>? Zones
    {
        get => (ObservableCollection<EditableZoneViewModel>?)GetValue(ZonesProperty);
        set => SetValue(ZonesProperty, value);
    }

    public EditableZoneViewModel? SelectedZone
    {
        get => (EditableZoneViewModel?)GetValue(SelectedZoneProperty);
        set => SetValue(SelectedZoneProperty, value);
    }

    public string ActiveDrawRole
    {
        get => (string)(GetValue(ActiveDrawRoleProperty) ?? "shelf");
        set => SetValue(ActiveDrawRoleProperty, value);
    }

    public string ActiveDrawShape
    {
        get => (string)(GetValue(ActiveDrawShapeProperty) ?? "rect");
        set => SetValue(ActiveDrawShapeProperty, value);
    }

    private static void OnActiveDrawShapeChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
        => ((RoiCanvasEditor)d).CancelActivePolygon();

    public bool CancelActivePolygon()
    {
        if (_inProgressPolyPx.Count == 0 && _dragMode != DragMode.DrawPolygon)
            return false;
        _inProgressPolyPx.Clear();
        _activePolyLine = null;
        if (_dragMode == DragMode.DrawPolygon)
            _dragMode = DragMode.None;
        ClearPreviewArtifacts();
        RedrawZones();
        return true;
    }

    public RoiCanvasEditor()
    {
        InitializeComponent();
        UpdateEmptyHint();
    }

    private void UpdateEmptyHint()
    {
        EmptyHintOverlay.Visibility = (SnapshotImg.Source is not null || (Zones is not null && Zones.Count > 0))
            ? Visibility.Collapsed
            : Visibility.Visible;
    }

    private static void OnSnapshotBytesChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
        => ((RoiCanvasEditor)d).LoadSnapshot(e.NewValue as byte[]);

    private static void OnSelectedZoneChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
        => ((RoiCanvasEditor)d).RedrawZones();

    private static void OnZonesChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        var ed = (RoiCanvasEditor)d;
        if (e.OldValue is INotifyCollectionChanged oldCol)
            oldCol.CollectionChanged -= ed.Zones_CollectionChanged;
        if (e.NewValue is INotifyCollectionChanged newCol)
            newCol.CollectionChanged += ed.Zones_CollectionChanged;
        ed.RedrawZones();
    }

    private void Zones_CollectionChanged(object? sender, NotifyCollectionChangedEventArgs e) => RedrawZones();

    private void LoadSnapshot(byte[]? bytes)
    {
        if (bytes is null || bytes.Length == 0)
        {
            SnapshotImg.Source = null;
            _imgW = 1280;
            _imgH = 720;
        }
        else
        {
            try
            {
                using var ms = new MemoryStream(bytes);
                var bmp = new BitmapImage();
                bmp.BeginInit();
                bmp.CacheOption = BitmapCacheOption.OnLoad;
                bmp.StreamSource = ms;
                bmp.EndInit();
                bmp.Freeze();
                SnapshotImg.Source = bmp;
                _imgW = Math.Max(1, bmp.PixelWidth);
                _imgH = Math.Max(1, bmp.PixelHeight);
            }
            catch
            {
                SnapshotImg.Source = null;
                _imgW = 1280;
                _imgH = 720;
            }
        }
        ImageSurface.Width = _imgW;
        ImageSurface.Height = _imgH;
        RedrawZones();
        UpdateEmptyHint();
    }

    private void RedrawZones()
    {
        OverlayCanvas.Children.Clear();
        _activePolyLine = null;
        UpdateEmptyHint();
        if (Zones is null) return;

        double scale = Math.Clamp(_imgW / 1280.0, 0.55, 1.5);
        double strokeWidth = Math.Max(2.0, 2.5 * scale);
        double labelFontSize = Math.Round(18.0 * scale);
        double pillTopThreshold = 38.0 * scale;
        double pillTopOffset = 34.0 * scale;
        double pillBottomPad = 6.0 * scale;

        foreach (var z in Zones.OrderBy(item => item.IsShelf ? 1 : 0))
        {
            bool isShelf = z.IsShelf;
            bool isSelected = ReferenceEquals(z, SelectedZone);
            var strokeBrush = isShelf ? ShelfStrokeBrush : AisleStrokeBrush;
            var fillBrush = isShelf
                ? (isSelected ? ShelfSelectedFillBrush : ShelfFillBrush)
                : (isSelected ? AisleSelectedFillBrush : AisleFillBrush);
            string rolePrefix = isShelf ? "SHELF" : "AISLE";

            double labelX;
            double labelY;

            if (z.IsPolygon)
            {
                var polyPts = RoiCoordinateConverter.NormalizedPolygonToPixels(z.PointsNorm, _imgW, _imgH);
                if (polyPts.Count < 3) continue;
                var polyShape = new Polygon
                {
                    Points = new PointCollection(polyPts.Select(p => new Point(p.X, p.Y))),
                    Stroke = strokeBrush,
                    StrokeThickness = isSelected ? strokeWidth + 1.5 : strokeWidth,
                    Fill = fillBrush,
                };
                if (!isShelf)
                    polyShape.StrokeDashArray = AisleDash;
                OverlayCanvas.Children.Add(polyShape);

                var topPt = polyPts.OrderBy(p => p.Y).ThenBy(p => p.X).First();
                labelX = topPt.X;
                labelY = topPt.Y;

                if (isSelected)
                {
                    double hr = Math.Max(6.0, 7.0 * scale);
                    foreach (var (hx, hy) in polyPts)
                    {
                        var handle = new Ellipse
                        {
                            Width = hr * 2,
                            Height = hr * 2,
                            Fill = WhiteBrush,
                            Stroke = strokeBrush,
                            StrokeThickness = 2.0,
                        };
                        Canvas.SetLeft(handle, hx - hr);
                        Canvas.SetTop(handle, hy - hr);
                        OverlayCanvas.Children.Add(handle);
                    }
                }
            }
            else
            {
                var (x, y, w, h) = RoiCoordinateConverter.NormalizedToPixels(
                    new CameraZone { XNorm = z.XNorm, YNorm = z.YNorm, WNorm = z.WNorm, HNorm = z.HNorm },
                    _imgW,
                    _imgH);
                var rect = new Rectangle
                {
                    Width = w,
                    Height = h,
                    Stroke = strokeBrush,
                    StrokeThickness = isSelected ? strokeWidth + 1.5 : strokeWidth,
                    Fill = fillBrush,
                };
                if (!isShelf)
                    rect.StrokeDashArray = AisleDash;
                Canvas.SetLeft(rect, x);
                Canvas.SetTop(rect, y);
                OverlayCanvas.Children.Add(rect);

                labelX = x;
                labelY = y;

                if (isSelected)
                {
                    double hr = Math.Max(6.0, 7.0 * scale);
                    foreach (var (hx, hy) in new[] { (x, y), (x + w, y), (x, y + h), (x + w, y + h) })
                    {
                        var handle = new Ellipse
                        {
                            Width = hr * 2,
                            Height = hr * 2,
                            Fill = WhiteBrush,
                            Stroke = strokeBrush,
                            StrokeThickness = 2.0,
                        };
                        Canvas.SetLeft(handle, hx - hr);
                        Canvas.SetTop(handle, hy - hr);
                        OverlayCanvas.Children.Add(handle);
                    }
                }
            }

            var pill = new Border
            {
                Background = LabelBgBrush,
                BorderBrush = isSelected ? WhiteBrush : strokeBrush,
                BorderThickness = new Thickness(4, 1, 1, 1),
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(9, 3, 10, 3),
                Child = new TextBlock
                {
                    Text = $"[{rolePrefix}] {z.Name}",
                    Foreground = strokeBrush,
                    FontSize = labelFontSize,
                    FontWeight = FontWeights.SemiBold,
                },
            };
            Canvas.SetLeft(pill, Math.Clamp(labelX, 0, Math.Max(0, _imgW - 160)));
            Canvas.SetTop(pill, labelY >= pillTopThreshold ? labelY - pillTopOffset : labelY + pillBottomPad);
            OverlayCanvas.Children.Add(pill);
        }

        if (_inProgressPolyPx.Count > 0)
        {
            bool isShelf = !string.Equals(ActiveDrawRole, "aisle", StringComparison.OrdinalIgnoreCase);
            var strokeBrush = isShelf ? ShelfStrokeBrush : AisleStrokeBrush;
            var pts = new PointCollection(_inProgressPolyPx) { _hoverPosPx };
            var line = new Polyline
            {
                Points = pts,
                Stroke = strokeBrush,
                StrokeThickness = Math.Max(2.0, 3.0 * scale),
                StrokeDashArray = ShelfDash,
            };
            _activePolyLine = line;
            OverlayCanvas.Children.Add(line);

            double vr = Math.Max(5.5, 6.5 * scale);
            for (int i = 0; i < _inProgressPolyPx.Count; i++)
            {
                var pt = _inProgressPolyPx[i];
                bool isFirstCloseable = i == 0 && _inProgressPolyPx.Count >= 3;
                var dot = new Ellipse
                {
                    Width = (isFirstCloseable ? vr * 2.6 : vr * 2.0),
                    Height = (isFirstCloseable ? vr * 2.6 : vr * 2.0),
                    Fill = isFirstCloseable ? strokeBrush : WhiteBrush,
                    Stroke = isFirstCloseable ? WhiteBrush : strokeBrush,
                    StrokeThickness = 2.0,
                };
                double r = dot.Width * 0.5;
                Canvas.SetLeft(dot, pt.X - r);
                Canvas.SetTop(dot, pt.Y - r);
                OverlayCanvas.Children.Add(dot);
            }

            var tag = new Border
            {
                Background = LabelBgBrush,
                BorderBrush = strokeBrush,
                BorderThickness = new Thickness(3, 1, 1, 1),
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(8, 3, 9, 3),
                Child = new TextBlock
                {
                    Text = _inProgressPolyPx.Count >= 3
                        ? $"POLY ({_inProgressPolyPx.Count} pts) · Click 1st pt or dbl-click to close (Esc cancel)"
                        : $"POLY ({_inProgressPolyPx.Count} pts) · Click next vertex (Esc cancel)",
                    Foreground = strokeBrush,
                    FontSize = Math.Round(15.0 * scale),
                    FontWeight = FontWeights.Bold,
                },
            };
            Canvas.SetLeft(tag, Math.Clamp(_inProgressPolyPx[0].X, 0, Math.Max(0, _imgW - 360)));
            Canvas.SetTop(tag, _inProgressPolyPx[0].Y >= 34.0 * scale ? _inProgressPolyPx[0].Y - 32.0 * scale : _inProgressPolyPx[0].Y + 8.0 * scale);
            OverlayCanvas.Children.Add(tag);
        }
    }

    private (EditableZoneViewModel? Zone, CornerHandle Corner, int VertexIdx) HitTestZones(Point pt)
    {
        if (Zones is null || Zones.Count == 0) return (null, CornerHandle.None, -1);
        double scale = Math.Clamp(_imgW / 1280.0, 0.55, 1.5);
        double hitRadius = 16.0 * scale;

        if (SelectedZone is not null && Zones.Contains(SelectedZone))
        {
            if (SelectedZone.IsPolygon)
            {
                var polyPts = RoiCoordinateConverter.NormalizedPolygonToPixels(SelectedZone.PointsNorm, _imgW, _imgH);
                for (int i = 0; i < polyPts.Count; i++)
                {
                    if ((pt - new Point(polyPts[i].X, polyPts[i].Y)).Length <= hitRadius)
                        return (SelectedZone, CornerHandle.None, i);
                }
            }
            else
            {
                var (sx, sy, sw, sh) = RoiCoordinateConverter.NormalizedToPixels(
                    new CameraZone { XNorm = SelectedZone.XNorm, YNorm = SelectedZone.YNorm, WNorm = SelectedZone.WNorm, HNorm = SelectedZone.HNorm },
                    _imgW,
                    _imgH);
                if ((pt - new Point(sx, sy)).Length <= hitRadius) return (SelectedZone, CornerHandle.TopLeft, -1);
                if ((pt - new Point(sx + sw, sy)).Length <= hitRadius) return (SelectedZone, CornerHandle.TopRight, -1);
                if ((pt - new Point(sx, sy + sh)).Length <= hitRadius) return (SelectedZone, CornerHandle.BottomLeft, -1);
                if ((pt - new Point(sx + sw, sy + sh)).Length <= hitRadius) return (SelectedZone, CornerHandle.BottomRight, -1);
            }
        }

        // Check foreground zones first (Shelf over Aisle)
        foreach (var z in Zones.OrderByDescending(item => item.IsShelf ? 1 : 0))
        {
            if (z.IsPolygon)
            {
                var polyPts = RoiCoordinateConverter.NormalizedPolygonToPixels(z.PointsNorm, _imgW, _imgH);
                if (RoiCoordinateConverter.PointInPolygon(pt.X, pt.Y, polyPts))
                    return (z, CornerHandle.None, -1);
            }
            else
            {
                var (zx, zy, zw, zh) = RoiCoordinateConverter.NormalizedToPixels(
                    new CameraZone { XNorm = z.XNorm, YNorm = z.YNorm, WNorm = z.WNorm, HNorm = z.HNorm },
                    _imgW,
                    _imgH);
                if (pt.X >= zx && pt.X <= zx + zw && pt.Y >= zy && pt.Y <= zy + zh)
                    return (z, CornerHandle.None, -1);
            }
        }
        return (null, CornerHandle.None, -1);
    }

    private void ClearPreviewArtifacts()
    {
        if (_previewRect is not null)
        {
            OverlayCanvas.Children.Remove(_previewRect);
            _previewRect = null;
        }
        if (_previewTag is not null)
        {
            OverlayCanvas.Children.Remove(_previewTag);
            _previewTag = null;
        }
    }

    private void CommitActivePolygon()
    {
        if (_inProgressPolyPx.Count < 3)
        {
            CancelActivePolygon();
            return;
        }
        var normPts = _inProgressPolyPx
            .Select(p => new[]
            {
                Math.Round(RoiCoordinateConverter.Clamp01(p.X / Math.Max(1.0, _imgW)), 6),
                Math.Round(RoiCoordinateConverter.Clamp01(p.Y / Math.Max(1.0, _imgH)), 6),
            })
            .ToList();
        _inProgressPolyPx.Clear();
        _dragMode = DragMode.None;
        RedrawZones();
        PolygonZoneDrawn?.Invoke(normPts);
    }

    private void Surface_MouseRightButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (_inProgressPolyPx.Count >= 3)
        {
            e.Handled = true;
            CommitActivePolygon();
        }
        else if (_inProgressPolyPx.Count > 0)
        {
            e.Handled = true;
            CancelActivePolygon();
        }
    }

    private void Surface_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        e.Handled = true;
        ClearPreviewArtifacts();

        var raw = e.GetPosition(ImageSurface);
        var start = new Point(Math.Clamp(raw.X, 0, _imgW), Math.Clamp(raw.Y, 0, _imgH));
        _hoverPosPx = start;

        // If already drawing a polygon, continue adding vertices or close it
        if (_dragMode == DragMode.DrawPolygon || _inProgressPolyPx.Count > 0)
        {
            double scalePoly = Math.Clamp(_imgW / 1280.0, 0.55, 1.5);
            if (_inProgressPolyPx.Count >= 3)
            {
                if ((start - _inProgressPolyPx[0]).Length <= 16.0 * scalePoly || e.ClickCount >= 2)
                {
                    CommitActivePolygon();
                    return;
                }
            }
            if (_inProgressPolyPx.Count == 0 || (start - _inProgressPolyPx[^1]).Length >= 4.0)
                _inProgressPolyPx.Add(start);
            _dragMode = DragMode.DrawPolygon;
            RedrawZones();
            return;
        }

        _dragStart = start;
        _pushedUndoForCurrentDrag = false;

        var (hitZone, hitCorner, hitVertex) = HitTestZones(start);
        if (hitZone is not null)
        {
            SelectedZone = hitZone;
            _dragTargetZone = hitZone;
            _activeCorner = hitCorner;
            _activeVertexIdx = hitVertex;
            if (hitZone.IsPolygon)
            {
                _dragOrigPolyPx = RoiCoordinateConverter.NormalizedPolygonToPixels(hitZone.PointsNorm, _imgW, _imgH)
                    .Select(p => new Point(p.X, p.Y))
                    .ToList();
                _dragOrigRectPx = null;
                _dragMode = hitVertex >= 0 ? DragMode.MoveVertex : DragMode.MoveZone;
            }
            else
            {
                var (zx, zy, zw, zh) = RoiCoordinateConverter.NormalizedToPixels(
                    new CameraZone { XNorm = hitZone.XNorm, YNorm = hitZone.YNorm, WNorm = hitZone.WNorm, HNorm = hitZone.HNorm },
                    _imgW,
                    _imgH);
                _dragOrigRectPx = [zx, zy, zw, zh];
                _dragOrigPolyPx = null;
                _dragMode = hitCorner == CornerHandle.None ? DragMode.MoveZone : DragMode.ResizeCorner;
            }
            ImageSurface.CaptureMouse();
            return;
        }

        SelectedZone = null;
        _dragTargetZone = null;
        _activeVertexIdx = -1;

        if (string.Equals(ActiveDrawShape, "polygon", StringComparison.OrdinalIgnoreCase))
        {
            _dragStart = null;
            _dragMode = DragMode.DrawPolygon;
            _inProgressPolyPx.Add(start);
            RedrawZones();
            return;
        }

        _dragMode = DragMode.DrawNew;

        bool isShelf = !string.Equals(ActiveDrawRole, "aisle", StringComparison.OrdinalIgnoreCase);
        var stroke = isShelf ? Color.FromRgb(255, 140, 0) : Color.FromRgb(255, 195, 25);
        var fill = isShelf ? Color.FromArgb(48, 255, 140, 0) : Color.FromArgb(42, 255, 195, 25);
        double scale = Math.Clamp(_imgW / 1280.0, 0.55, 1.5);

        _previewRect = new Rectangle
        {
            Stroke = new SolidColorBrush(stroke),
            StrokeThickness = Math.Max(2.0, 3.0 * scale),
            StrokeDashArray = isShelf ? new DoubleCollection { 6, 3 } : new DoubleCollection { 10, 4 },
            Fill = new SolidColorBrush(fill),
        };
        Canvas.SetLeft(_previewRect, start.X);
        Canvas.SetTop(_previewRect, start.Y);
        OverlayCanvas.Children.Add(_previewRect);

        _previewTag = new Border
        {
            Background = new SolidColorBrush(Color.FromArgb(235, 8, 9, 10)),
            BorderBrush = new SolidColorBrush(stroke),
            BorderThickness = new Thickness(3, 1, 1, 1),
            CornerRadius = new CornerRadius(4),
            Padding = new Thickness(8, 3, 9, 3),
            Child = new TextBlock
            {
                Text = isShelf ? "DRAWING SHELF" : "DRAWING AISLE",
                Foreground = new SolidColorBrush(stroke),
                FontSize = Math.Round(16.0 * scale),
                FontWeight = FontWeights.Bold,
            },
        };
        Canvas.SetLeft(_previewTag, start.X);
        Canvas.SetTop(_previewTag, Math.Max(0, start.Y - 30.0 * scale));
        OverlayCanvas.Children.Add(_previewTag);

        ImageSurface.CaptureMouse();
    }

    private void Surface_MouseMove(object sender, MouseEventArgs e)
    {
        var cur = e.GetPosition(ImageSurface);
        double cx = Math.Clamp(cur.X, 0, _imgW);
        double cy = Math.Clamp(cur.Y, 0, _imgH);
        _hoverPosPx = new Point(cx, cy);

        if (_dragMode == DragMode.DrawPolygon && _inProgressPolyPx.Count > 0)
        {
            if (_activePolyLine is not null && _activePolyLine.Points.Count > _inProgressPolyPx.Count)
                _activePolyLine.Points[_activePolyLine.Points.Count - 1] = _hoverPosPx;
            else
                RedrawZones();
            return;
        }

        if (_dragStart is not Point start) return;

        if (_dragMode == DragMode.DrawNew && _previewRect is not null)
        {
            double x = Math.Min(start.X, cx);
            double y = Math.Min(start.Y, cy);
            double x2 = Math.Max(start.X, cx);
            double y2 = Math.Max(start.Y, cy);
            Canvas.SetLeft(_previewRect, x);
            Canvas.SetTop(_previewRect, y);
            _previewRect.Width = Math.Max(1, x2 - x);
            _previewRect.Height = Math.Max(1, y2 - y);

            if (_previewTag is not null)
            {
                double scale = Math.Clamp(_imgW / 1280.0, 0.55, 1.5);
                Canvas.SetLeft(_previewTag, x);
                Canvas.SetTop(_previewTag, y >= 34.0 * scale ? y - 30.0 * scale : y + 6.0 * scale);
            }
            return;
        }

        if (_dragTargetZone is not null && _dragTargetZone.IsPolygon && _dragOrigPolyPx is { Count: >= 3 } origPoly)
        {
            double dx = cx - start.X;
            double dy = cy - start.Y;
            if (!_pushedUndoForCurrentDrag && (Math.Abs(dx) >= 3 || Math.Abs(dy) >= 3))
            {
                BeforeZoneMutation?.Invoke();
                _pushedUndoForCurrentDrag = true;
            }
            if (!_pushedUndoForCurrentDrag) return;

            var updatedNorm = new List<double[]>(origPoly.Count);
            if (_dragMode == DragMode.MoveVertex && _activeVertexIdx >= 0 && _activeVertexIdx < origPoly.Count)
            {
                for (int i = 0; i < origPoly.Count; i++)
                {
                    var pt = i == _activeVertexIdx ? new Point(cx, cy) : origPoly[i];
                    updatedNorm.Add([
                        Math.Round(RoiCoordinateConverter.Clamp01(pt.X / Math.Max(1.0, _imgW)), 6),
                        Math.Round(RoiCoordinateConverter.Clamp01(pt.Y / Math.Max(1.0, _imgH)), 6),
                    ]);
                }
            }
            else
            {
                double minX = origPoly.Min(p => p.X), maxX = origPoly.Max(p => p.X);
                double minY = origPoly.Min(p => p.Y), maxY = origPoly.Max(p => p.Y);
                double cdx = Math.Clamp(dx, -minX, Math.Max(0, _imgW - maxX));
                double cdy = Math.Clamp(dy, -minY, Math.Max(0, _imgH - maxY));
                foreach (var pt in origPoly)
                {
                    updatedNorm.Add([
                        Math.Round(RoiCoordinateConverter.Clamp01((pt.X + cdx) / Math.Max(1.0, _imgW)), 6),
                        Math.Round(RoiCoordinateConverter.Clamp01((pt.Y + cdy) / Math.Max(1.0, _imgH)), 6),
                    ]);
                }
            }
            var bNorm = RoiCoordinateConverter.ComputeBoundingRectNorm(updatedNorm);
            _dragTargetZone.PointsNorm = updatedNorm;
            _dragTargetZone.XNorm = bNorm[0];
            _dragTargetZone.YNorm = bNorm[1];
            _dragTargetZone.WNorm = bNorm[2];
            _dragTargetZone.HNorm = bNorm[3];
            if (_dragRedrawSw.ElapsedMilliseconds >= 16)
            {
                _dragRedrawSw.Restart();
                RedrawZones();
            }
            return;
        }

        if (_dragTargetZone is not null && _dragOrigRectPx is { Length: 4 } orig)
        {
            double dx = cx - start.X;
            double dy = cy - start.Y;
            if (!_pushedUndoForCurrentDrag && (Math.Abs(dx) >= 3 || Math.Abs(dy) >= 3))
            {
                BeforeZoneMutation?.Invoke();
                _pushedUndoForCurrentDrag = true;
            }
            if (!_pushedUndoForCurrentDrag) return;

            double ox = orig[0], oy = orig[1], ow = orig[2], oh = orig[3];
            double nx = ox, ny = oy, nw = ow, nh = oh;
            const double minPx = 16.0;

            if (_dragMode == DragMode.MoveZone)
            {
                nx = Math.Clamp(ox + dx, 0, Math.Max(0, _imgW - ow));
                ny = Math.Clamp(oy + dy, 0, Math.Max(0, _imgH - oh));
            }
            else if (_dragMode == DragMode.ResizeCorner)
            {
                double left = ox, top = oy, right = ox + ow, bottom = oy + oh;
                switch (_activeCorner)
                {
                    case CornerHandle.TopLeft:
                        left = Math.Min(cx, right - minPx);
                        top = Math.Min(cy, bottom - minPx);
                        break;
                    case CornerHandle.TopRight:
                        right = Math.Max(cx, left + minPx);
                        top = Math.Min(cy, bottom - minPx);
                        break;
                    case CornerHandle.BottomLeft:
                        left = Math.Min(cx, right - minPx);
                        bottom = Math.Max(cy, top + minPx);
                        break;
                    case CornerHandle.BottomRight:
                        right = Math.Max(cx, left + minPx);
                        bottom = Math.Max(cy, top + minPx);
                        break;
                }
                nx = Math.Clamp(left, 0, _imgW - minPx);
                ny = Math.Clamp(top, 0, _imgH - minPx);
                nw = Math.Clamp(right - nx, minPx, _imgW - nx);
                nh = Math.Clamp(bottom - ny, minPx, _imgH - ny);
            }

            var norm = RoiCoordinateConverter.PixelsToNormalized(nx, ny, nw, nh, _imgW, _imgH);
            _dragTargetZone.XNorm = norm[0];
            _dragTargetZone.YNorm = norm[1];
            _dragTargetZone.WNorm = norm[2];
            _dragTargetZone.HNorm = norm[3];
            if (_dragRedrawSw.ElapsedMilliseconds >= 16)
            {
                _dragRedrawSw.Restart();
                RedrawZones();
            }
        }
    }

    private void Surface_MouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        // Copy and clear _dragStart BEFORE ReleaseMouseCapture(), which synchronously fires LostMouseCapture.
        if (_dragStart is not Point start) return;
        _dragStart = null;
        var mode = _dragMode;
        bool didMutate = _pushedUndoForCurrentDrag;
        _dragMode = DragMode.None;
        _activeCorner = CornerHandle.None;
        _activeVertexIdx = -1;
        _dragTargetZone = null;
        _dragOrigRectPx = null;
        _dragOrigPolyPx = null;
        _pushedUndoForCurrentDrag = false;

        var cur = e.GetPosition(ImageSurface);
        ClearPreviewArtifacts();
        if (ImageSurface.IsMouseCaptured)
            ImageSurface.ReleaseMouseCapture();

        if (mode == DragMode.DrawNew)
        {
            double x = Math.Clamp(Math.Min(start.X, cur.X), 0, _imgW);
            double y = Math.Clamp(Math.Min(start.Y, cur.Y), 0, _imgH);
            double w = Math.Clamp(Math.Abs(cur.X - start.X), 0, _imgW - x);
            double h = Math.Clamp(Math.Abs(cur.Y - start.Y), 0, _imgH - y);

            if (w >= 8 && h >= 8)
            {
                var norm = RoiCoordinateConverter.PixelsToNormalized(x, y, w, h, _imgW, _imgH);
                ZoneDrawn?.Invoke(norm);
            }
        }
        else if (didMutate)
        {
            RedrawZones();
            ZoneModified?.Invoke();
        }
    }

    private void Surface_LostMouseCapture(object sender, MouseEventArgs e)
    {
        ClearPreviewArtifacts();
        _dragStart = null;
        if (_dragMode != DragMode.DrawPolygon)
            _dragMode = DragMode.None;
        _activeVertexIdx = -1;
        _dragTargetZone = null;
        _dragOrigRectPx = null;
        _dragOrigPolyPx = null;
        _pushedUndoForCurrentDrag = false;
    }
}
