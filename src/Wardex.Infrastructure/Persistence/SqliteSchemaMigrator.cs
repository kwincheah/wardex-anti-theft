using System.Data;
using System.Data.Common;
using Microsoft.EntityFrameworkCore;

namespace Wardex.Infrastructure.Persistence;

public static class SqliteSchemaMigrator
{
    public const int CurrentSchemaVersion = 7;

    private sealed record SqliteMigration(
        int Version,
        string Name,
        Func<AppDbContext, DbConnection, CancellationToken, Task> ApplyAsync);

    private static readonly IReadOnlyList<SqliteMigration> Migrations =
    [
        new(1, "baseline_tables", static (_, _, _) => Task.CompletedTask),
        new(2, "settings_v2_columns", ApplySettingsV2ColumnsAsync),
        new(3, "cameras_v3_columns", ApplyCamerasV3ColumnsAsync),
        new(4, "camera_zones_polygon_points", ApplyCameraZonesV4ColumnsAsync),
        new(5, "settings_v5_vlm_timeout", ApplySettingsV5ColumnsAsync),
        new(6, "settings_v6_vlm_res_and_thinking", ApplySettingsV6ColumnsAsync),
        new(7, "settings_v7_decision_gate", ApplySettingsV7ColumnsAsync),
    ];

    public static async Task MigrateAsync(AppDbContext db, CancellationToken ct = default)
    {
        await db.Database.EnsureCreatedAsync(ct);

        try
        {
            await db.Database.ExecuteSqlRawAsync("PRAGMA journal_mode=WAL;", ct);
        }
        catch
        {
            // Ignore in-memory or non-WAL providers
        }

        try
        {
            var conn = db.Database.GetDbConnection();
            bool wasClosed = conn.State != ConnectionState.Open;
            if (wasClosed)
                await conn.OpenAsync(ct);

            try
            {
                await EnsureMigrationTableAsync(conn, ct);
                int applied = await GetAppliedVersionInternalAsync(conn, ct);

                if (applied < CurrentSchemaVersion)
                    CreatePreMigrationBackup(conn.DataSource, CurrentSchemaVersion);

                foreach (var mig in Migrations)
                {
                    if (mig.Version <= applied)
                        continue;

                    await using var tx = await conn.BeginTransactionAsync(ct);
                    try
                    {
                        await mig.ApplyAsync(db, conn, ct);
                        await RecordMigrationAsync(conn, tx, mig.Version, mig.Name, ct);
                        await tx.CommitAsync(ct);
                    }
                    catch
                    {
                        await tx.RollbackAsync(ct);
                        throw;
                    }
                }
            }
            finally
            {
                if (wasClosed)
                    await conn.CloseAsync();
            }
        }
        catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException)
        {
            // Ignore non-SQLite providers
        }
    }

    public static async Task<int> GetAppliedVersionAsync(AppDbContext db, CancellationToken ct = default)
    {
        var conn = db.Database.GetDbConnection();
        bool wasClosed = conn.State != ConnectionState.Open;
        if (wasClosed)
            await conn.OpenAsync(ct);

        try
        {
            await EnsureMigrationTableAsync(conn, ct);
            return await GetAppliedVersionInternalAsync(conn, ct);
        }
        finally
        {
            if (wasClosed)
                await conn.CloseAsync();
        }
    }

    private static async Task EnsureMigrationTableAsync(DbConnection conn, CancellationToken ct)
    {
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = """
            CREATE TABLE IF NOT EXISTS SCHEMA_MIGRATIONS (
                Version INTEGER PRIMARY KEY,
                Name TEXT NOT NULL,
                AppliedAtUtc TEXT NOT NULL
            );
            """;
        await cmd.ExecuteNonQueryAsync(ct);
    }

    private static async Task<int> GetAppliedVersionInternalAsync(DbConnection conn, CancellationToken ct)
    {
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = "SELECT COALESCE(MAX(Version), 0) FROM SCHEMA_MIGRATIONS;";
        var scalar = await cmd.ExecuteScalarAsync(ct);
        return scalar is null or DBNull ? 0 : Convert.ToInt32(scalar);
    }

    private static async Task RecordMigrationAsync(
        DbConnection conn,
        DbTransaction tx,
        int version,
        string name,
        CancellationToken ct)
    {
        await using var cmd = conn.CreateCommand();
        cmd.Transaction = tx;
        cmd.CommandText = """
            INSERT OR REPLACE INTO SCHEMA_MIGRATIONS (Version, Name, AppliedAtUtc)
            VALUES ($ver, $name, $ts);
            """;

        var pVer = cmd.CreateParameter();
        pVer.ParameterName = "$ver";
        pVer.Value = version;
        cmd.Parameters.Add(pVer);

        var pName = cmd.CreateParameter();
        pName.ParameterName = "$name";
        pName.Value = name;
        cmd.Parameters.Add(pName);

        var pTs = cmd.CreateParameter();
        pTs.ParameterName = "$ts";
        pTs.Value = DateTime.UtcNow.ToString("O");
        cmd.Parameters.Add(pTs);

        await cmd.ExecuteNonQueryAsync(ct);
    }

    private static async Task ApplySettingsV2ColumnsAsync(AppDbContext db, DbConnection conn, CancellationToken ct)
    {
        var cols = await GetTableColumnsAsync(conn, "SETTINGS", ct);
        if (!cols.Contains("PoseModel"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN PoseModel TEXT NOT NULL DEFAULT 'yolo11n-pose.onnx';", ct);
        if (!cols.Contains("VlmUseNativeVideo"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN VlmUseNativeVideo INTEGER NOT NULL DEFAULT 1;", ct);
        if (!cols.Contains("Theme"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN Theme TEXT NOT NULL DEFAULT 'dark';", ct);
        if (!cols.Contains("BagInferStride"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN BagInferStride INTEGER NOT NULL DEFAULT 3;", ct);
    }

    private static async Task ApplyCamerasV3ColumnsAsync(AppDbContext db, DbConnection conn, CancellationToken ct)
    {
        var cols = await GetTableColumnsAsync(conn, "CAMERAS", ct);
        if (!cols.Contains("EncryptedSubStreamUrl"))
            await ExecAsync(conn, "ALTER TABLE CAMERAS ADD COLUMN EncryptedSubStreamUrl TEXT NOT NULL DEFAULT '';", ct);
        if (!cols.Contains("PreviewOnly"))
            await ExecAsync(conn, "ALTER TABLE CAMERAS ADD COLUMN PreviewOnly INTEGER NOT NULL DEFAULT 0;", ct);
    }

    private static async Task ApplyCameraZonesV4ColumnsAsync(AppDbContext db, DbConnection conn, CancellationToken ct)
    {
        var cols = await GetTableColumnsAsync(conn, "CAMERA_ZONES", ct);
        if (!cols.Contains("PointsJson"))
            await ExecAsync(conn, "ALTER TABLE CAMERA_ZONES ADD COLUMN PointsJson TEXT NOT NULL DEFAULT '';", ct);
    }

    private static async Task ApplySettingsV5ColumnsAsync(AppDbContext db, DbConnection conn, CancellationToken ct)
    {
        var cols = await GetTableColumnsAsync(conn, "SETTINGS", ct);
        if (!cols.Contains("VlmTimeoutSec"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN VlmTimeoutSec REAL NOT NULL DEFAULT 60.0;", ct);
    }

    private static async Task ApplySettingsV6ColumnsAsync(AppDbContext db, DbConnection conn, CancellationToken ct)
    {
        var cols = await GetTableColumnsAsync(conn, "SETTINGS", ct);
        if (!cols.Contains("VlmMediaResolution"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN VlmMediaResolution TEXT NOT NULL DEFAULT 'medium';", ct);
        if (!cols.Contains("VlmThinkingLevel"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN VlmThinkingLevel TEXT NOT NULL DEFAULT 'low';", ct);
    }

    private static async Task ApplySettingsV7ColumnsAsync(AppDbContext db, DbConnection conn, CancellationToken ct)
    {
        var cols = await GetTableColumnsAsync(conn, "SETTINGS", ct);
        if (!cols.Contains("DecisionGateEnabled"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateEnabled INTEGER NOT NULL DEFAULT 0;", ct);
        if (!cols.Contains("DecisionGateProvider"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateProvider TEXT NOT NULL DEFAULT 'google';", ct);
        if (!cols.Contains("DecisionGateModelName"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateModelName TEXT NOT NULL DEFAULT 'gemini-decision-1';", ct);
        if (!cols.Contains("EncryptedDecisionGateApiKey"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN EncryptedDecisionGateApiKey TEXT NOT NULL DEFAULT '';", ct);
        if (!cols.Contains("DecisionGateResolution"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateResolution TEXT NOT NULL DEFAULT 'low';", ct);
        if (!cols.Contains("DecisionGateNoulThreshold"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateNoulThreshold REAL NOT NULL DEFAULT 0.50;", ct);
        if (!cols.Contains("DecisionGateScoreThreshold"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateScoreThreshold REAL NOT NULL DEFAULT 1.50;", ct);
        if (!cols.Contains("DecisionGateFailOpen"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateFailOpen INTEGER NOT NULL DEFAULT 0;", ct);
        if (!cols.Contains("DecisionGateNoulInstructions"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateNoulInstructions TEXT NOT NULL DEFAULT 'Does this video clip show a shopper concealing a store item into a personal bag, pocket, or clothing without returning it to the shelf or placing it into a store basket?';", ct);
        if (!cols.Contains("DecisionGateScoreInstructions"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateScoreInstructions TEXT NOT NULL DEFAULT 'Rate the likelihood of active shoplifting concealment visible in this video clip.';", ct);
        if (!cols.Contains("DecisionGateScoreRubric"))
            await ExecAsync(conn, "ALTER TABLE SETTINGS ADD COLUMN DecisionGateScoreRubric TEXT NOT NULL DEFAULT '';", ct);
    }

    private static async Task<HashSet<string>> GetTableColumnsAsync(DbConnection conn, string tableName, CancellationToken ct)
    {
        var cols = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = $"PRAGMA table_info({tableName});";
        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            if (reader.FieldCount > 1 && !reader.IsDBNull(1))
                cols.Add(reader.GetString(1));
        }
        return cols;
    }

    private static async Task ExecAsync(DbConnection conn, string sql, CancellationToken ct)
    {
        await using var cmd = conn.CreateCommand();
        cmd.CommandText = sql;
        await cmd.ExecuteNonQueryAsync(ct);
    }

    private static void CreatePreMigrationBackup(string? dataSource, int targetVersion)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(dataSource)
                || string.Equals(dataSource, ":memory:", StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            var dbFile = new FileInfo(dataSource);
            if (!dbFile.Exists || dbFile.Length <= 0 || dbFile.DirectoryName is null)
                return;

            var stamp = DateTime.UtcNow.ToString("yyyyMMddHHmmss");
            var backupPath = Path.Combine(
                dbFile.DirectoryName,
                $"{dbFile.Name}.pre_v{targetVersion}_{stamp}.bak");
            File.Copy(dbFile.FullName, backupPath, overwrite: true);

            var oldBackups = Directory
                .GetFiles(dbFile.DirectoryName, $"{dbFile.Name}.pre_v*.bak")
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.CreationTimeUtc)
                .Skip(5);
            foreach (var old in oldBackups)
            {
                try { old.Delete(); } catch { }
            }
        }
        catch
        {
            // Backup best-effort only; never block startup
        }
    }
}
