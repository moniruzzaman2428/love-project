@echo off
chcp 65001 >nul
set "PHOTO=%~f1"
cd /d "%~dp0"
python -c "import cv2, numpy, PIL, imageio_ffmpeg; cv2.CascadeClassifier" >nul 2>nul
if errorlevel 1 python -m pip install -r requirements.txt
if errorlevel 1 goto end
if "%~1"=="" (python love.py --pick) else (python love.py "%PHOTO%")
:end
pause
