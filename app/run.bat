@echo off
setlocal
cd /d "%~dp0"
set ENV=capsule
set PYEXE=

rem ---- find the python.exe of the "capsule" conda environment ----
for %%B in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\mambaforge" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "C:\anaconda3" "C:\miniconda3") do (
  if not defined PYEXE if exist "%%~B\envs\%ENV%\python.exe" set "PYEXE=%%~B\envs\%ENV%\python.exe"
)
if not defined PYEXE if exist "%USERPROFILE%\.conda\envs\%ENV%\python.exe" set "PYEXE=%USERPROFILE%\.conda\envs\%ENV%\python.exe"
if not defined PYEXE (
  for /f "delims=" %%P in ('conda run -n %ENV% python -c "import sys;print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
)
if not defined PYEXE (
  echo Could not find the conda environment "%ENV%".
  echo Open Anaconda Prompt and run:  conda env list   and tell Claude where it is.
  pause & exit /b 1
)
echo Using %PYEXE%
"%PYEXE%" -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available, using CPU')"
"%PYEXE%" server.py
pause
