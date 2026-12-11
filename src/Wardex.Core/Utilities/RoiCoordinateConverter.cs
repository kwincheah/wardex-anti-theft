using System.Text.Json;
using Wardex.Core.Models;

namespace Wardex.Core.Utilities;

public static class RoiCoordinateConverter
{
    public static double Clamp01(double value) => Math.Clamp(value, 0.0, 1.0);

    public static List<double[]> ParsePointsNorm(string? pointsJson)
    {
        if (string.IsNullOrWhiteSpace(pointsJson))
            return new List<double[]>();
        try
        {
            var raw = JsonSerializer.Deserialize<List<double[]>>(pointsJson);
            if (raw is null || raw.Count < 3)
                return new List<double[]>();
            var cleaned = new List<double[]>(raw.Count);
            foreach (var pt in raw)
            {
                if (pt is { Length: >= 2 })
                    cleaned.Add([Math.Round(Clamp01(pt[0]), 6), Math.Round(Clamp01(pt[1]), 6)]);
            }
            return cleaned.Count >= 3 ? cleaned : new List<double[]>();
        }
        catch
        {
            return new List<double[]>();
        }
    }

    public static string SerializePointsNorm(IReadOnlyList<double[]>? points)
    {
        if (points is null || points.Count < 3)
            return string.Empty;
        var cleaned = points
            .Where(p => p is { Length: >= 2 })
            .Select(p => new[] { Math.Round(Clamp01(p[0]), 6), Math.Round(Clamp01(p[1]), 6) })
            .ToList();
        return cleaned.Count >= 3 ? JsonSerializer.Serialize(cleaned) : string.Empty;
    }

    public static double[] ComputeBoundingRectNorm(IReadOnlyList<double[]> points)
    {
        if (points is null || points.Count == 0)
            return [0, 0, 0, 0];
        double minX = 1.0, minY = 1.0, maxX = 0.0, maxY = 0.0;
        foreach (var p in points)
        {
            if (p is not { Length: >= 2 }) continue;
            double x = Clamp01(p[0]);
            double y = Clamp01(p[1]);
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
        }
        return
        [
            Math.Round(minX, 6),
            Math.Round(minY, 6),
            Math.Round(Math.Max(0.0, maxX - minX), 6),
            Math.Round(Math.Max(0.0, maxY - minY), 6),
        ];
    }

    public static List<(double X, double Y)> NormalizedPolygonToPixels(IReadOnlyList<double[]> pointsNorm, double displayWidth, double displayHeight)
    {
        var result = new List<(double X, double Y)>(pointsNorm?.Count ?? 0);
        if (pointsNorm is null || displayWidth <= 0 || displayHeight <= 0)
            return result;
        foreach (var p in pointsNorm)
        {
            if (p is { Length: >= 2 })
                result.Add((Clamp01(p[0]) * displayWidth, Clamp01(p[1]) * displayHeight));
        }
        return result;
    }

    public static bool PointInPolygon(double x, double y, IReadOnlyList<(double X, double Y)> poly)
    {
        if (poly is null || poly.Count < 3)
            return false;
        bool inside = false;
        int n = poly.Count;
        for (int i = 0, j = n - 1; i < n; j = i++)
        {
            double xi = poly[i].X, yi = poly[i].Y;
            double xj = poly[j].X, yj = poly[j].Y;
            bool intersect = ((yi > y) != (yj > y))
                && (x < (xj - xi) * (y - yi) / ((yj - yi) == 0 ? 1e-12 : (yj - yi)) + xi);
            if (intersect)
                inside = !inside;
        }
        return inside;
    }

    public static double[] PixelsToNormalized(double x, double y, double w, double h, double imageWidth, double imageHeight)
    {
        if (imageWidth <= 0 || imageHeight <= 0 || w <= 0 || h <= 0)
            return [0, 0, 0, 0];

        var nx = Clamp01(x / imageWidth);
        var ny = Clamp01(y / imageHeight);
        var nw = Clamp01(w / imageWidth);
        var nh = Clamp01(h / imageHeight);

        if (nx + nw > 1.0) nw = Math.Max(0.0, 1.0 - nx);
        if (ny + nh > 1.0) nh = Math.Max(0.0, 1.0 - ny);

        return
        [
            Math.Round(nx, 6),
            Math.Round(ny, 6),
            Math.Round(nw, 6),
            Math.Round(nh, 6),
        ];
    }

    public static (double X, double Y, double W, double H) NormalizedToPixels(CameraZone zone, double displayWidth, double displayHeight)
    {
        if (displayWidth <= 0 || displayHeight <= 0)
            return (0, 0, 0, 0);

        return (
            Clamp01(zone.XNorm) * displayWidth,
            Clamp01(zone.YNorm) * displayHeight,
            Clamp01(zone.WNorm) * displayWidth,
            Clamp01(zone.HNorm) * displayHeight
        );
    }

    public static CameraZoneDto ToDto(CameraZone zone)
    {
        var pts = ParsePointsNorm(zone.PointsJson);
        double[] rectNorm = pts.Count >= 3
            ? ComputeBoundingRectNorm(pts)
            : [Math.Round(Clamp01(zone.XNorm), 6), Math.Round(Clamp01(zone.YNorm), 6), Math.Round(Clamp01(zone.WNorm), 6), Math.Round(Clamp01(zone.HNorm), 6)];
        return new CameraZoneDto
        {
            Name = zone.Name,
            Role = zone.Role,
            RectNorm = rectNorm,
            PointsNorm = pts.Count >= 3 ? pts : null,
        };
    }
}
