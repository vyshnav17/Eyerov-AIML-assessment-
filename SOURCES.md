# Sources and redistribution notes

## Person crops

Wentao Ma and Shuang Liang (2021), [POLAR: Posture-level Action Recognition Dataset](https://doi.org/10.17632/hvnsh7rwz7.1), Mendeley Data, V1, Tongji University. The original record lists [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). No endorsement is implied.

The selected files come from [mathewsaji's reorganized POLAR release](https://huggingface.co/datasets/mathewsaji/POLAR-Posture-Level-Action-Recognition-Dataset), [cropped.zip at revision 87d5a2d](https://huggingface.co/datasets/mathewsaji/POLAR-Posture-Level-Action-Recognition-Dataset/resolve/87d5a2d94405d023b63ed69de54ae125d919b4e1/cropped.zip). The mirror provides person crops. This project subsets the standing and walking folders, keeps the JPEG bytes, uses their train/val/test partitions, adds a manifest and derives pose features. The test archive is external. The attribution for both the dataset and mirror applies to the example photographs in the report.

Archive SHA-256 is e234f867d6ea6c709effcb31896dcd5a98442f728a3647c3456b254eb73fce83.

## Demo video

[Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos), [worker-zone-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/worker-zone-detection.mp4), [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). A continuous excerpt from 14.5 to 30.0 seconds was trimmed, muted, resized and resampled. The output adds the skeleton, predicted labels and score plots. Report stills use the same footage. The source has no role in training.

~~~bash
ffmpeg -ss 14.5 -i worker-zone-detection.mp4 -t 15.5 -vf "fps=20,scale=960:540" -an -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart demo/input.mp4
python infer.py --output runs/annotated.mp4
ffmpeg -i runs/annotated.mp4 -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart demo/annotated.mp4
~~~

Original SHA-256 is b8b58b8100a81600bc42ee7ee082ced777b12a32a3619139ef289d27cbdcd284.

## Model and type

- Google / MediaPipe Authors, [Pose Landmarker Lite](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker), [unmodified model asset](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task). See [model information](https://developers.google.com/edge/tensor-sdk/model-garden) and licenses/Apache-2.0.txt. SHA-256 is 59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a.
- [Inter](https://github.com/rsms/inter), copyright 2020 The Inter Project Authors, licensed under the SIL Open Font License 1.1. Both bundled font files are unmodified. See licenses/Inter-OFL.txt.
- The full Creative Commons license is included in licenses/CC-BY-4.0.txt. Python dependencies are installed separately. The activity classifier weights in results/activity.pt were trained for this project.
