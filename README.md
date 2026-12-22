# Stride | Standing and walking from RGB video

**EyeROV AI/ML internship assessment · Vyshnav T V**

Open [demo/annotated.mp4](demo/annotated.mp4) for the 15.5-second result. Pause at 12.60 s to see the per-frame score fall while the filtered prediction stays on walking. See [Report.pdf](Report.pdf) for the experiment and error analysis. The input, labels, trained network, detector, plots, logs and 200 training/validation photos are included. No weights or datasets are downloaded at runtime.

## Reproduce

Use a desktop with Python 3.12 x64, a CPU and internet for the first package installation. Extract the whole folder. Run commands from the folder containing this file. Avoid installing other OpenCV wheels in this environment.

On Windows, use these PowerShell commands. If the Python launcher is unavailable, use a Python 3.12 executable in the first command.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe infer.py --show
.\.venv\Scripts\python.exe infer.py --source 0 --show
~~~

On Linux x86-64, use the commands below. A desktop is only needed for the display window. On minimal Debian installations, OpenCV may require libgl1 and libglib2.0-0, and sounddevice may need libportaudio2.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python infer.py --output runs/replay.mp4
~~~

Below, use the virtual environment's Python. On Windows replace python with .\.venv\Scripts\python.exe. Q or Esc closes the display. Use a stationary camera and keep one upright person's shoulders, hips and both feet visible. Keep other people outside the shot. Use index 1 if another camera occupies 0.

~~~bash
python -m unittest -v
python classify.py data/val/walking/crop_p1_08350_person0.jpg --features
python train.py
python train.py --cached --out runs/fast
python infer.py --weights runs/retrained/activity.pt --output runs/replay.mp4
python infer.py --source 0 --show
~~~

The bundled example photo above is an intentional error case. The ground truth is walking, but the model scores it near 0.04. For a new recording, set --source to a quoted path or OpenCV-supported stream URL. Choose a fresh .mp4 output path because it and its matching .csv are overwritten. Use --limit 100 to bound a stream. If your player cannot decode the OpenCV MPEG-4 export, use VLC or transcode with FFmpeg. The included demo has been transcoded for H.264 compatibility. A live recording uses nominal camera FPS, so playback time can differ if processing falls behind.

## System

1. **pose.py** converts OpenCV BGR to RGB. Frozen MediaPipe Pose Landmarker Lite finds one body and estimates 33 landmarks in image and world coordinates. Each frame is evaluated independently in IMAGE mode. Tight training crops receive 15% height padding around the box. Full video frames retain their scene context.
2. **pose.py** computes the same 12 geometrical cues twice, in pixel XY and estimated XYZ space, giving 24 features. Distances use torso length as the scale. Left/right swaps leave the cues unchanged. The input order is fixed in NAMES.
3. **model.py** standardizes using training-only buffers, clips to ±4 and applies a PyTorch multilayer perceptron with widths 24, 16, 8 and 1. ReLU follows each hidden layer. Dropout 0.20 follows the first ReLU during training. The sigmoid of the final logit is the walking score. Standing is class 0 and walking is class 1.
4. **train.py** verifies hashes and identifiers, fits the head on CPU with seed 42 and saves the minimum validation binary cross-entropy checkpoint over 60 epochs. AdamW uses learning rate 0.003, weight decay 0.01 and batches of 16. A comparison rule chooses a threshold on estimated 3D ankle gap using training accuracy alone.
5. **infer.py** uses the saved model in evaluation mode. The filter uses a 0.18 s exponential time constant, 0.30 s warm-up and switching thresholds 0.45 / 0.55. Missing poses clear history. Warm-up and missing pose are display states. **overlay.py** draws the skeleton and score history. Neither input filenames nor timestamps encode activity labels.

## Evidence and limits

| Split | Standing / walking | Classifier accuracy | Ankle rule |
|---|---:|---:|---:|
| Train | 80 / 80 | 83.75% | — |
| Validation | 20 / 20 | 80.0% | 57.5% |
| Extra test, eligible crops | 427 / 359 | 77.0% | 58.4% |

Validation selected epoch 12. Each validation example is worth 2.5 percentage points. The additional test had 786 eligible crops among 1,577 candidates (49.8% coverage). The test accuracy is conditional on eligibility. Size/aspect checks removed 162 and pose checks removed 629. Do not generalize to every camera frame. The 310 frames in the separate demo illustrate predictions and have no independent frame-by-frame ground truth.

**data/manifest.csv** records original archive paths, labels, source-image IDs and SHA-256 hashes. No original image ID or exact file repeats within the sample. People can still recur in different photos. Label ambiguity, fashion poses, occlusion, viewpoint, errors in estimated depth and static photos of motion limit accuracy. This is a one-person, two-class proof of concept. Other actions may be assigned either class. It has no identity tracker or learned temporal representation.

**results/** contains the checkpoint, training history, cached features, validation predictions, test audit and metrics. The quick retrain matches features by image hash. Fresh runs use runs/ so the original results stay intact. Platform and library differences can change landmark estimates slightly. On the verified Linux run, a fresh installation and retraining reproduced the metrics. The webcam and Windows commands require local hardware testing.

## Optional source audit

See [SOURCES.md](SOURCES.md) to obtain cropped.zip (about 407 MB). This is optional for training and inference. The sampling script creates a new folder and the audit script evaluates the bundled checkpoint on the extra test partition. Test images are read from the archive and are excluded from the submission. Their hash, inclusion status and predictions are logged in results/test.csv.

~~~bash
python sample.py cropped.zip --out new_sample
python holdout.py cropped.zip --out runs/audit
~~~

The sampler shuffles each source split and class with a seeded generator. It keeps one crop per source image, checks minimum height and aspect ratio, and requires high visibility and in-bounds full-body landmarks. Eight photos were excluded in a pre-training visual review, listed in sample.py. Original labels are retained. Test selection applies the automatic criteria without visual exclusions. Live inference uses the more permissive checks in pose.detect to support different framing.

All third-party attributions and license links are in SOURCES.md. The project uses AI-assisted development.
