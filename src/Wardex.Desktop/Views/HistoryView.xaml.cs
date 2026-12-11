using System.Windows;
using System.Windows.Controls;
using Wardex.Desktop.ViewModels;

namespace Wardex.Desktop.Views;

public partial class HistoryView : UserControl
{
    private HistoryViewModel? _boundVm;

    public HistoryView()
    {
        InitializeComponent();
        DataContextChanged += OnDataContextChanged;
        Unloaded += OnUnloaded;
    }

    private void OnDataContextChanged(object sender, DependencyPropertyChangedEventArgs e)
    {
        if (_boundVm is not null)
            _boundVm.ClipPlaybackRequested -= PlayClipFile;

        _boundVm = e.NewValue as HistoryViewModel;
        if (_boundVm is not null)
            _boundVm.ClipPlaybackRequested += PlayClipFile;
    }

    private void PlayClipFile(string clipPath) => HistoryClipPlayer.PlayFile(clipPath);

    private void OnUnloaded(object sender, RoutedEventArgs e) => HistoryClipPlayer.StopPlayback();
}
