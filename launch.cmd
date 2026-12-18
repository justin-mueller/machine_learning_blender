@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1" %*
if errorlevel 1 (
    echo Experiment failed. See the error above.
    pause
    exit /b 1
)
if "%~1"=="" (
    echo Training complete. Opening output\replay.blend in Blender.
    echo Press Space in Blender to play the animation.
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1" view
    if errorlevel 1 (
        echo Could not open the replay. See the error above.
        pause
        exit /b 1
    )
)
