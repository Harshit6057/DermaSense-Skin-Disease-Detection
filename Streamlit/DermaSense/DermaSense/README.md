# DermaSense
Extract the ZIP and open PowerShell in the folder containing app.py. Copy your notebook’s vit_base/best_ema.pth into models/best_ema.pth. Each architecture used the same checkpoint filename.
```powershell
conda create -n dermasense python=3.11 -y
conda activate dermasense
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Standard CPU inference is the default. Use DERMASENSE_THREADS to change the four-thread default. CUDA is selected when available. The app keeps uploads in process memory. Only run the app locally if the inputs should stay on your laptop. Checkpoint loading is strict and accepts the notebook's EMA state dictionary. Standard mode uses one view. Eight-view mode averages softmax probabilities across four rotations and horizontal flips. Benchmarks describe eight-view test evaluation. No checkpoint is bundled.
