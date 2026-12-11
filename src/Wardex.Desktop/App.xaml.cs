using System.IO;
using System.Windows;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Wardex.Core.Interfaces;
using Wardex.Desktop.Services;
using Wardex.Desktop.ViewModels;
using Wardex.Desktop.Views;
using Wardex.Infrastructure.Engine;
using Wardex.Infrastructure.Notifications;
using Wardex.Infrastructure.Persistence;
using Wardex.Infrastructure.Sdk;
using Wardex.Infrastructure.Security;
using Wardex.Infrastructure.Services;

namespace Wardex.Desktop;

public partial class App : Application
{
    private ServiceProvider? _sp;
    private MainViewModel? _mainVm;
    private AppFileLogger? _appLogger;
    private readonly CancellationTokenSource _appCts = new();
    public SharedLibVlcService? SharedLibVlc { get; private set; }

    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        var paths = AppDataPaths.Resolve(AppContext.BaseDirectory);
        paths.EnsureDirectoriesExist();
        var migration = paths.MigrateLegacyRuntimeDataIfNeeded();

        _appLogger = new AppFileLogger(paths.LogsDir);
        SharedLibVlc = new SharedLibVlcService();
        SharedLibVlc.PreWarm();
        _appLogger.Info($"Wardex Desktop starting... packaged={paths.IsPackagedMode}, appRoot={paths.AppRootDir}, dataRoot={paths.DataRootDir}");
        if (migration.Migrated)
            _appLogger.Info(migration.Message);

        DispatcherUnhandledException += (_, exArgs) =>
        {
            _appLogger?.Error("Unhandled WPF Dispatcher exception", exArgs.Exception);
            MessageBox.Show(
                $"An unexpected UI error occurred (logged to desktop_app.log):\n{exArgs.Exception.Message}",
                "Wardex",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            exArgs.Handled = true;
        };
        AppDomain.CurrentDomain.UnhandledException += (_, exArgs) =>
        {
            if (exArgs.ExceptionObject is Exception ex)
                _appLogger?.Error("AppDomain unhandled exception", ex);
        };
        TaskScheduler.UnobservedTaskException += (_, exArgs) =>
        {
            _appLogger?.Error("Unobserved background task exception", exArgs.Exception);
            exArgs.SetObserved();
        };

        var dbPath = paths.DbPath;
        var cfgPath = paths.CamerasJsonPath;
        var solPath = paths.SolutionPath;

        var services = new ServiceCollection();
        services.AddSingleton(_appLogger);
        services.AddSingleton(paths);
        services.AddSingleton<IAppUpdateService>(sp => new VelopackUpdateService(sp.GetRequiredService<AppFileLogger>()));
        services.AddDbContextFactory<AppDbContext>(opt => opt.UseSqlite($"Data Source={dbPath}"));
        services.AddSingleton<ISecretProtector, DpapiSecretProtector>();
        services.AddSingleton<IEventRepository, EventRepository>();
        services.AddSingleton<CamerasJsonWriter>();
        services.AddSingleton(_ => new TheftEngineClient("http://127.0.0.1:8700"));
        services.AddSingleton<IEngineClient>(sp => sp.GetRequiredService<TheftEngineClient>());
        services.AddSingleton<IApexSolutionClient>(sp => sp.GetRequiredService<TheftEngineClient>());
        services.AddSingleton<ApexSolution>();
        services.AddSingleton<INotifier, TelegramNotifier>();
        services.AddSingleton(_ => new SoundAlertService());
        services.AddSingleton(_ => new PythonProcessHost(
            paths.AppRootDir,
            cfgPath,
            port: 8700,
            logDir: paths.LogsDir,
            solutionPath: solPath,
            dataDir: paths.DataRootDir));
        MainWindow? windowRef = null;
        bool ShowConfirmDialog(string title, string message, string confirmText, bool isDestructive)
        {
            if (windowRef is null) return true;
            return windowRef.Dispatcher.Invoke(() =>
            {
                var dlg = new ConfirmDialog(title, message, confirmText, isDestructive) { Owner = windowRef };
                return dlg.ShowDialog() == true;
            });
        }

        services.AddSingleton(sp => new MainViewModel(
            sp.GetRequiredService<IEventRepository>(),
            sp.GetRequiredService<ISecretProtector>(),
            sp.GetRequiredService<IEngineClient>(),
            sp.GetRequiredService<INotifier>(),
            sp.GetRequiredService<CamerasJsonWriter>(),
            sp.GetRequiredService<PythonProcessHost>(),
            sp.GetRequiredService<SoundAlertService>(),
            cfgPath,
            sp.GetRequiredService<AppFileLogger>(),
            ShowConfirmDialog,
            sp.GetRequiredService<ApexSolution>(),
            solPath,
            sp.GetRequiredService<IAppUpdateService>()));
        services.AddSingleton<MainWindow>();

        _sp = services.BuildServiceProvider();
        _mainVm = _sp.GetRequiredService<MainWindow>() is var _ ? _sp.GetRequiredService<MainViewModel>() : null;
        var window = _sp.GetRequiredService<MainWindow>();
        windowRef = window;
        window.DataContext = _mainVm;
        _mainVm!.RequestOwnerUnlockAsync += (verifyAsync, showHint) =>
        {
            var dlg = new OwnerPinDialog(verifyAsync, showHint) { Owner = window };
            return Task.FromResult(dlg.ShowDialog() == true);
        };
        _mainVm.RequestOwnerPinAsync += () =>
        {
            var dlg = new OwnerPinDialog { Owner = window };
            return Task.FromResult(dlg.ShowDialog() == true ? dlg.EnteredPin : null);
        };
        _mainVm.BeginStartupSequence();
        window.Show();

        try
        {
            await _mainVm.InitializeAsync(_appCts.Token);
            _appLogger.Info("Wardex Desktop initialized cleanly.");
        }
        catch (Exception ex)
        {
            _appLogger.Error("Wardex startup error", ex);
            _mainVm.EngineBanner = $"Startup error: {ex.Message}";
            _mainVm.IsInitializing = false;
        }
    }

    protected override void OnExit(ExitEventArgs e)
    {
        _appLogger?.Info("Wardex Desktop exiting...");
        _appCts.Cancel();
        if (_mainVm is not null)
        {
            try { Task.Run(() => _mainVm.ShutdownAsync()).Wait(TimeSpan.FromSeconds(3)); } catch { }
        }
        try { _sp?.GetService<PythonProcessHost>()?.StopSync(); } catch { }
        if (_sp is not null)
        {
            try { Task.Run(() => _sp.DisposeAsync().AsTask()).Wait(TimeSpan.FromSeconds(2)); } catch { }
        }
        try { SharedLibVlc?.Dispose(); } catch { }
        try { _appLogger?.Dispose(); } catch { }
        base.OnExit(e);
    }
}
