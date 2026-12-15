@echo off
rem Runs the RT-DETR detector on the six Galar test videos and scores each one.
rem Use inside the "rtdetr" conda env:  conda activate rtdetr  then  run_rtdetr_all.bat
cd /d "%~dp0"
del rtdetr_results.txt 2>nul
for %%v in (61 62 63 64 65 69) do (
  echo ===== video %%v =====
  python rtdetr_runner.py "..\sample videos\galar_%%v.mp4"
  echo ##### %%v >> rtdetr_results.txt
  python evaluate_video.py reviews\galar_%%v_rtdetr_candidates.json ..\Labels\%%v.csv >> rtdetr_results.txt
)
echo Done. Results in app\rtdetr_results.txt
