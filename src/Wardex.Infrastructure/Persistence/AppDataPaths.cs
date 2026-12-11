namespace Wardex.Infrastructure.Persistence;

public sealed record LegacyMigrationResult(
    bool Migrated,
    string? SourceDir,
    int FilesCopied,
    string Message);

public sealed class AppDataPaths
{
    private const string MigrationMarkerFileName = ".migrated_v1";

    /// <summary>
    /// Runtime files that were renamed together with the product (StoreGuard -> Wardex).
    /// Existing installs keep working because the old names are migrated in place.
    /// </summary>
    private static readonly (string OldName, string NewName)[] RenamedDataFiles =
    [
        ("storeguard.db", "wardex.db"),
        ("storeguard.db-wal", "wardex.db-wal"),
        ("storeguard.db-shm", "wardex.db-shm"),
        ("storeguard.apex", "wardex.apex"),
    ];

    private static readonly string[] MutableTopLevelFiles =
    [
        "wardex.db",
        "wardex.db-wal",
        "wardex.db-shm",
        "cameras.json",
        "wardex.apex",
    ];

    private static readonly string[] MutableSubDirectories =
    [
        "evidence",
        "clips",
        "grids",
        "vlm_audit",
        "logs",
    ];

    private const string LegacyDataDirEnvVar = "STOREGUARD_DATA_DIR";

    private readonly string? _legacyLocalAppDataDir;
    private readonly string? _legacyStoreGuardDataDir;

    private AppDataPaths(
        string appRootDir,
        string dataRootDir,
        bool isPackagedMode,
        string? legacyLocalAppDataDir = null,
        string? legacyStoreGuardDataDir = null)
    {
        AppRootDir = appRootDir;
        DataRootDir = dataRootDir;
        IsPackagedMode = isPackagedMode;
        _legacyLocalAppDataDir = legacyLocalAppDataDir;
        _legacyStoreGuardDataDir = legacyStoreGuardDataDir;
    }

    public string AppRootDir { get; }
    public string DataRootDir { get; }
    public bool IsPackagedMode { get; }

    public string DbPath => Path.Combine(DataRootDir, "wardex.db");
    public string CamerasJsonPath => Path.Combine(DataRootDir, "cameras.json");
    public string SolutionPath => Path.Combine(DataRootDir, "wardex.apex");
    public string EvidenceDir => Path.Combine(DataRootDir, "evidence");
    public string ClipsDir => Path.Combine(EvidenceDir, "clips");
    public string GridsDir => Path.Combine(EvidenceDir, "grids");
    public string VlmAuditDir => Path.Combine(DataRootDir, "vlm_audit");
    public string LogsDir => Path.Combine(DataRootDir, "logs");

    public static AppDataPaths Resolve(
        string? baseDirectory = null,
        string? localAppDataOverride = null,
        string? dataDirEnvOverride = null)
    {
        var startDir = string.IsNullOrWhiteSpace(baseDirectory)
            ? AppContext.BaseDirectory
            : Path.GetFullPath(baseDirectory);

        var appRootDir = ResolveAppRootDir(startDir);
        bool isPackagedMode = !HasDevRepoMarkers(appRootDir);

        var envDataDir = dataDirEnvOverride
            ?? Environment.GetEnvironmentVariable("WARDEX_DATA_DIR")
            ?? Environment.GetEnvironmentVariable(LegacyDataDirEnvVar);
        string dataRootDir;
        string? legacyLocalAppDataDir = null;
        string? legacyStoreGuardDataDir = null;
        if (!string.IsNullOrWhiteSpace(envDataDir))
        {
            dataRootDir = Path.GetFullPath(envDataDir.Trim());
        }
        else if (isPackagedMode)
        {
            var localAppData = string.IsNullOrWhiteSpace(localAppDataOverride)
                ? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
                : localAppDataOverride;
            dataRootDir = Path.Combine(localAppData, "WardexData", "runtime_data");
            // Data folders written by the pre-rename product builds.
            legacyLocalAppDataDir = Path.Combine(localAppData, "StoreGuardData", "runtime_data");
            legacyStoreGuardDataDir = Path.Combine(localAppData, "StoreGuard", "runtime_data");
        }
        else
        {
            dataRootDir = Path.Combine(appRootDir, "runtime_data");
        }

        return new AppDataPaths(
            appRootDir,
            dataRootDir,
            isPackagedMode,
            legacyLocalAppDataDir,
            legacyStoreGuardDataDir);
    }

    public void EnsureDirectoriesExist()
    {
        Directory.CreateDirectory(DataRootDir);
        Directory.CreateDirectory(EvidenceDir);
        Directory.CreateDirectory(ClipsDir);
        Directory.CreateDirectory(GridsDir);
        Directory.CreateDirectory(VlmAuditDir);
        Directory.CreateDirectory(LogsDir);
    }

    public LegacyMigrationResult MigrateLegacyRuntimeDataIfNeeded(string? explicitLegacyDir = null)
    {
        // 1) Same-folder rename from an older install (storeguard.* -> wardex.*).
        int renamed = MigrateRenamedDataFiles();
        if (renamed > 0 && File.Exists(DbPath))
        {
            return new LegacyMigrationResult(
                true,
                DataRootDir,
                renamed,
                $"Renamed {renamed} legacy StoreGuard data file(s) to Wardex names in {DataRootDir}");
        }

        var markerPath = Path.Combine(DataRootDir, MigrationMarkerFileName);
        if (File.Exists(markerPath) || File.Exists(DbPath))
            return new LegacyMigrationResult(false, null, 0, "Data directory already initialized.");

        if (!IsPackagedMode && string.IsNullOrWhiteSpace(explicitLegacyDir))
            return new LegacyMigrationResult(false, null, 0, "Dev mode uses local runtime_data directly.");

        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(explicitLegacyDir))
            candidates.Add(Path.GetFullPath(explicitLegacyDir));
        if (!string.IsNullOrWhiteSpace(_legacyLocalAppDataDir))
            candidates.Add(Path.GetFullPath(_legacyLocalAppDataDir));
        if (!string.IsNullOrWhiteSpace(_legacyStoreGuardDataDir))
            candidates.Add(Path.GetFullPath(_legacyStoreGuardDataDir));

        candidates.Add(Path.Combine(AppRootDir, "runtime_data"));
        var parent = Directory.GetParent(AppRootDir);
        if (parent is not null)
            candidates.Add(Path.Combine(parent.FullName, "runtime_data"));

        string targetFull = NormalizeDir(DataRootDir);
        string? qualifyingSource = null;

        foreach (var cand in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!Directory.Exists(cand))
                continue;
            if (string.Equals(NormalizeDir(cand), targetFull, StringComparison.OrdinalIgnoreCase))
                continue;
            if (HasMutableDataFiles(cand))
            {
                qualifyingSource = cand;
                break;
            }
        }

        if (qualifyingSource is null)
            return new LegacyMigrationResult(false, null, 0, "No legacy runtime_data found to migrate.");

        EnsureDirectoriesExist();
        int copied = 0;

        foreach (var fileName in MutableTopLevelFiles)
        {
            var src = Path.Combine(qualifyingSource, fileName);
            var dst = Path.Combine(DataRootDir, fileName);
            if (File.Exists(src) && !File.Exists(dst))
            {
                File.Copy(src, dst, overwrite: false);
                copied++;
            }
        }

        foreach (var subDir in MutableSubDirectories)
        {
            var srcSub = Path.Combine(qualifyingSource, subDir);
            if (!Directory.Exists(srcSub))
                continue;
            var dstSub = Path.Combine(DataRootDir, subDir);
            copied += CopyDirectoryNonDestructive(srcSub, dstSub);
        }

        File.WriteAllText(
            markerPath,
            $"migrated_utc={DateTime.UtcNow:O}{Environment.NewLine}source={qualifyingSource}{Environment.NewLine}files_copied={copied}{Environment.NewLine}");

        return new LegacyMigrationResult(
            true,
            qualifyingSource,
            copied,
            $"Migrated {copied} file(s) from {qualifyingSource} to {DataRootDir}");
    }

    private static string ResolveAppRootDir(string startDir)
    {
        var cur = new DirectoryInfo(startDir);
        while (cur is not null)
        {
            if (Directory.Exists(Path.Combine(cur.FullName, "ai_engine")))
                return cur.FullName;
            cur = cur.Parent;
        }
        return startDir;
    }

    private static bool HasDevRepoMarkers(string appRootDir)
    {
        var cur = new DirectoryInfo(appRootDir);
        for (int i = 0; i < 4 && cur is not null; i++, cur = cur.Parent)
        {
            if (File.Exists(Path.Combine(cur.FullName, "Wardex.sln"))
                || Directory.Exists(Path.Combine(cur.FullName, ".git")))
            {
                return true;
            }
        }
        return false;
    }

    private static bool HasMutableDataFiles(string dir)
        => File.Exists(Path.Combine(dir, "wardex.db"))
        || File.Exists(Path.Combine(dir, "storeguard.db"))
        || File.Exists(Path.Combine(dir, "cameras.json"))
        || File.Exists(Path.Combine(dir, "wardex.apex"))
        || File.Exists(Path.Combine(dir, "storeguard.apex"));

    /// <summary>
    /// Moves runtime files that carry the previous product name onto the new names.
    /// Never overwrites an existing Wardex file, so it is safe to call on every start.
    /// </summary>
    public int MigrateRenamedDataFiles()
    {
        int moved = 0;
        foreach (var (oldName, newName) in RenamedDataFiles)
        {
            var oldPath = Path.Combine(DataRootDir, oldName);
            var newPath = Path.Combine(DataRootDir, newName);
            if (!File.Exists(oldPath) || File.Exists(newPath))
                continue;
            try
            {
                File.Move(oldPath, newPath);
                moved++;
            }
            catch
            {
                // Locked file: leave it in place, the next start retries.
            }
        }
        return moved;
    }

    private static int CopyDirectoryNonDestructive(string srcDir, string dstDir)
    {
        int copied = 0;
        Directory.CreateDirectory(dstDir);

        foreach (var file in Directory.GetFiles(srcDir))
        {
            var dstFile = Path.Combine(dstDir, Path.GetFileName(file));
            if (!File.Exists(dstFile))
            {
                File.Copy(file, dstFile, overwrite: false);
                copied++;
            }
        }

        foreach (var sub in Directory.GetDirectories(srcDir))
        {
            var dstSub = Path.Combine(dstDir, Path.GetFileName(sub));
            copied += CopyDirectoryNonDestructive(sub, dstSub);
        }

        return copied;
    }

    private static string NormalizeDir(string path)
        => Path.GetFullPath(path).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
}
