namespace Wardex.Core.Utilities;

public static class WardexTime
{
    public static readonly TimeSpan GmtPlus8Offset = TimeSpan.FromHours(8);

    public static DateTime NowGmt8 => DateTime.UtcNow + GmtPlus8Offset;

    public static DateTime TodayGmt8 => NowGmt8.Date;

    public static DateTime ToGmt8(DateTime dt)
    {
        var utc = dt.Kind switch
        {
            DateTimeKind.Utc => dt,
            DateTimeKind.Local => dt.ToUniversalTime(),
            _ => DateTime.SpecifyKind(dt, DateTimeKind.Utc),
        };
        return DateTime.SpecifyKind(utc + GmtPlus8Offset, DateTimeKind.Unspecified);
    }

    public static DateTime Gmt8DateStartToUtc(DateTime gmt8Date)
        => DateTime.SpecifyKind(gmt8Date.Date - GmtPlus8Offset, DateTimeKind.Utc);

    public static DateTime Gmt8DateEndToUtc(DateTime gmt8Date)
        => DateTime.SpecifyKind(gmt8Date.Date.AddDays(1).AddTicks(-1) - GmtPlus8Offset, DateTimeKind.Utc);

    public static string FormatFull(DateTime dt)
        => $"{ToGmt8(dt):yyyy-MM-dd HH:mm:ss} (GMT+8)";

    public static string FormatShort(DateTime dt)
        => $"{ToGmt8(dt):yyyy-MM-dd HH:mm} GMT+8";

    public static string FormatTelegram(DateTime dt)
        => $"{ToGmt8(dt):HH:mm:ss · dd MMM yyyy} (GMT+8)";

    public static string FormatLogNow()
        => $"{NowGmt8:yyyy-MM-dd HH:mm:ss.fff}";
}
