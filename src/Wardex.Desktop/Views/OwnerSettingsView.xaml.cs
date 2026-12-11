using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using Wardex.Desktop.ViewModels;

namespace Wardex.Desktop.Views;

public partial class OwnerSettingsView : UserControl
{
    private MainViewModel? _boundMainVm;

    public OwnerSettingsView()
    {
        InitializeComponent();

        RoiEditor.ZoneDrawn += norm =>
        {
            if (DataContext is MainViewModel vm)
                vm.CameraSetup.AddDrawnZone(norm);
            else if (RoiEditor.DataContext is CameraSetupViewModel camVm)
                camVm.AddDrawnZone(norm);
        };
        RoiEditor.PolygonZoneDrawn += pts =>
        {
            if (DataContext is MainViewModel vm)
                vm.CameraSetup.AddDrawnPolygonZone(pts);
            else if (RoiEditor.DataContext is CameraSetupViewModel camVm)
                camVm.AddDrawnPolygonZone(pts);
        };
        RoiEditor.BeforeZoneMutation += () =>
        {
            if (DataContext is MainViewModel vm)
                vm.CameraSetup.PushZoneUndoSnapshot();
            else if (RoiEditor.DataContext is CameraSetupViewModel camVm)
                camVm.PushZoneUndoSnapshot();
        };
        RoiEditor.ZoneModified += () =>
        {
            if (DataContext is MainViewModel vm)
                vm.CameraSetup.NotifyZoneEditedFromCanvas();
            else if (RoiEditor.DataContext is CameraSetupViewModel camVm)
                camVm.NotifyZoneEditedFromCanvas();
        };

        DataContextChanged += (_, e) =>
        {
            if (_boundMainVm is not null)
                _boundMainVm.ApexFlowEditor.ScrollToNodeRequested -= OnScrollToNodeRequested;
            _boundMainVm = e.NewValue as MainViewModel;
            if (_boundMainVm is not null)
                _boundMainVm.ApexFlowEditor.ScrollToNodeRequested += OnScrollToNodeRequested;
        };

        // The pane host has no header strip of its own, so nothing selects a pane for us:
        // without this the whole settings area renders blank on first open.
        SelectSubTab(0);
        UpdateSidebarState(0);
    }

    public void SelectSubTab(int index)
    {
        if (index >= 0 && index < OwnerSubTabs.Items.Count)
            OwnerSubTabs.SelectedIndex = index;
    }

    private void SidebarNav_Click(object sender, RoutedEventArgs e)
    {
        if (sender is RadioButton rb && rb.Tag is string tagStr && int.TryParse(tagStr, out int idx))
            SelectSubTab(idx);
    }

    private void OwnerSubTabs_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!ReferenceEquals(e.Source, OwnerSubTabs))
            return;
        UpdateSidebarState(OwnerSubTabs.SelectedIndex);
    }

    private void UpdateSidebarState(int idx)
    {
        if (NavCamBtn is null) return;
        NavCamBtn.IsChecked = idx == 0;
        NavComputeBtn.IsChecked = idx == 1;
        NavVlmBtn.IsChecked = idx == 2;
        NavTelegramBtn.IsChecked = idx == 3;
        NavStorageBtn.IsChecked = idx == 4;
        NavApexBtn.IsChecked = idx == 5;
    }

    private void OnScrollToNodeRequested(object? sender, string instanceId)
    {
        if (string.IsNullOrWhiteSpace(instanceId) || string.IsNullOrEmpty(ApexXmlBox.Text))
            return;

        var marker = $"instance_id=\"{instanceId}\"";
        int idx = ApexXmlBox.Text.IndexOf(marker, StringComparison.Ordinal);
        if (idx < 0) return;

        int lineStart = ApexXmlBox.Text.LastIndexOf('\n', idx);
        lineStart = lineStart < 0 ? 0 : lineStart + 1;
        int lineEnd = ApexXmlBox.Text.IndexOf('\n', idx);
        int len = (lineEnd < 0 ? ApexXmlBox.Text.Length : lineEnd) - lineStart;

        int lineIdx = ApexXmlBox.GetLineIndexFromCharacterIndex(lineStart);
        if (lineIdx >= 0)
            ApexXmlBox.ScrollToLine(lineIdx);
        ApexXmlBox.Select(lineStart, Math.Max(0, len));
    }

    private void UserControl_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (OwnerSubTabs.SelectedIndex != 0 || _boundMainVm is null)
            return;
        if (e.Key == Key.Escape)
        {
            if (RoiEditor.CancelActivePolygon())
            {
                e.Handled = true;
                return;
            }
        }
        if (Keyboard.Modifiers == ModifierKeys.Control && e.Key == Key.Z && Keyboard.FocusedElement is not TextBoxBase)
        {
            if (_boundMainVm.CameraSetup.UndoZoneEditCommand.CanExecute(null))
            {
                _boundMainVm.CameraSetup.UndoZoneEditCommand.Execute(null);
                e.Handled = true;
            }
        }
    }
}
