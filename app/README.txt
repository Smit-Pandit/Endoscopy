Capsule review app (runs on this computer only)

1. Double-click run.bat. The first run installs everything into app\.venv (about 3-4 GB, 10-15 min)
   and downloads BiomedCLIP (~800 MB). Later runs start in seconds.
2. Your browser opens http://localhost:8765. Choose the capsule video and click "Analyse video".
3. When analysis finishes, the review page opens: Confirm / Reject / Unsure each candidate (keys C / X / U),
   then "Generate report". The review page is also saved in app\reviews\.

Model files are read from ..\cv2024_biomedclip_results\ (best.pt, and calibration.json / thresholds.json if present;
otherwise the defaults in config.json are used). Settings such as thresholds and frame sampling are in config.json.
Test without a GPU or model: set CAPSULE_DUMMY_MODEL=1 before running server.py (random predictions).

New model (fine-tuned DINOv3 + TCN): put final_model.pt from notebook 08 in ..\dinov3_final\ and install timm once
(Anaconda Prompt:  conda activate capsule  then  pip install "timm>=1.0.20"). The app then uses it automatically.
It shows the most suspicious 10% of each video as clips ("review_share" in config.json). Set "engine": "old" to go back to the BiomedCLIP models.
