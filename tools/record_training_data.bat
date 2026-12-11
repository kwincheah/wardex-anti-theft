@echo off
setlocal
cd /d "%~dp0.."
echo ============================================================
echo  Wardex Standalone Action-Recognition Training Recorder
echo ============================================================
echo  Press Enter to trigger a manual sample, or type:
echo    r cam_24 concealment   (record specific camera + label)
echo    l normal_browsing      (switch active label)
echo    q                      (stop recording)
echo ============================================================
python tools\record_training_data.py %*
endlocal
