@echo off
cd /d "%~dp0"
call conda activate capsule 2>nul || call "%USERPROFILE%\anaconda3\Scripts\activate.bat" capsule
pip install -q torchinfo
python endovit_summary.py
pause
