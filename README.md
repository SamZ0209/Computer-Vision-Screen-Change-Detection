Computer Vision-Based Screen Change Detection
A standalone, local Python + OpenCV project that detects where a desktop screen changed between two screenshots. It compares a simple baseline detector against a morphology-filtered detector, evaluates bounding boxes against manual labels, and can monitor the screen for confirmed change events over time.

This is the final project for CSc I6716 - Computer Vision (Fall 2026) at The City College of New York. The current implementation localizes pixel changes; it does not identify what an error message means or classify the type of screen event.
Features
- Compare: run baseline and improved detection on the same before/after screenshots; save annotated images and intermediate masks.
- Evaluate: read hand-labeled bounding boxes from CSV, use one-to-one IoU matching, and calculate precision, recall, F1, false-positive counts, and detection processing time.
- Monitor: periodically capture a screen or selected region, require overlapping detections on consecutive checks, and save confirmed event screenshots.
- No external API, AI model, or V.E.D.A. dependency is required.
Requirements
- Python 3.10 or newer recommended
- opencv-python, numpy, mss
- On macOS, allow Screen Recording permission for the terminal/editor when using monitor.

Setup
python3 -m venv .venv
source .venv/bin/activate    # macOS / Linux
python -m pip install -r requirements.txt
On Windows, activate with .venv\Scripts\activate instead.
Quick start
Run commands from the folder containing screen_change_final.py.
1. Compare two screenshots
python screen_change_final.py compare \
  --before samples/editor_before.png \
  --after samples/editor_after.png
The script runs both methods, then saves these files in results/:
- baseline_annotated.png
- improved_annotated.png
- difference.png (grayscale absolute difference)
- mask.png (binary threshold mask)
- filtered_mask.png (improved closing/opening mask)
Other test pairs can be used in place of the included synthetic examples. Each compare run overwrites these same result filenames, so rename results you want to keep.

2. Evaluate manual annotations

python screen_change_final.py evaluate \
  --csv pairs_example.csv \
  --iou 0.3
pairs_example.csv and the samples/ images are synthetic demonstration data, not the real screenshots from the project's reported evaluation.

To evaluate your own images, create a CSV next to your images or source folder:
before,after,boxes
samples/unchanged_before.png,samples/unchanged_after.png,
samples/editor_before.png,samples/editor_after.png,"130,165,175,35"
- Header names must be before,after,boxes.
- Boxes are specified as x,y,width,height in full-resolution screenshot coordinates.
- Separate multiple boxes in a single cell with | (e.g., "10,20,50,30|100,200,70,40").
- Leave the boxes field blank if there is no meaningful change.
- Image paths are resolved relative to the CSV file's folder.
- Create the annotations independently of predicted boxes for an unbiased evaluation.
The evaluator writes results/evaluation_details.csv and prints aggregate precision, recall, F1, total unmatched predicted boxes, and average detection time.

3. Live monitoring
python screen_change_final.py monitor --interval 0.5 --confirm-frames 2
The default is the primary display. After a confirmed change, the script saves results/event_001_annotated.png, results/event_001_mask.png, and subsequent numbered events. Press Ctrl+C to stop.

To monitor only part of the screen:
python screen_change_final.py monitor \
  --region 50 80 850 540 \
  --interval 0.5 --confirm-frames 2 --preview
--region uses X Y WIDTH HEIGHT. Keep the preview window outside the captured region or the preview may cause a self-detection loop. In preview mode, press Q to quit and R to reset the reference.

How the detector works

1. Validate that both images are present and the same size.
2. Convert both images to grayscale.
3. Calculate pixel-wise absolute differences with cv2.absdiff().
4. Apply a brightness-difference threshold (25 by default) to create a binary mask.
5. Baseline: extract contours from the original mask and reject only contours with area below 1.
6. Improved: apply morphological closing (11×5 kernel), then opening (2×2 kernel); extract contours and reject contours with area below 150 by default.
7. Convert retained contours into bounding boxes; return boxes, masks, and percentage of changed pixels.
Morphology edits the mask before contour detection; it does not merge boxes from the baseline. The changed-pixel percentage comes from the original threshold mask, not the filtered mask.
Important parameters
Argument	Default	Purpose
--threshold	25	Minimum pixel-brightness difference counted as changed
--min-area	150	Improved-method minimum contour area (pixels²)
--iou	0.3	Evaluation box-matching threshold
--interval	0.5	Seconds between live captures
--confirm-frames	2	Successive checks needed to confirm an event
--region	entire primary display	Optional capture coordinates X Y W H

Evaluation terminology
- IoU (Intersection over Union) = overlapping area / combined box area.
- TP: a predicted box matches a distinct labeled box at or above the IoU threshold.
- FP: an unmatched predicted box; it is not necessarily an unchanged-pixel region.
- FN: a manually labeled region with no matched prediction.
- Precision: TP / (TP + FP).
- Recall: TP / (TP + FN).
- F1: harmonic mean of precision and recall.
- Processing time: the time spent in the detect() routine; it does not include screenshot capture, file loading or output writing.
Exploratory results reported for the final project
The manual-label evaluation in the project report yielded the following results at IoU ≥ 0.30:
Metric	Baseline	Improved
Precision	0.001	0.028
Recall	0.091	0.273
F1	0.002	0.051
Unmatched predicted boxes	903	104
Mean detection time	35.80 ms	9.16 ms

These findings come from a small exploratory evaluation. The manual annotations were revised during debugging, and the larger human-selected regions often did not align with the smaller word-level predicted regions. They should not be presented as general benchmark accuracy. Re-running on other machines or screenshots will give different results.

Current limitations and future work
- Unrelated UI changes (cursor blinks, animations, title/tab changes) can create extra boxes.
- Small genuine changes can be filtered out.
- The detector identifies where pixels changed, not what the change means.
- Live monitoring confirms overlapping changed regions; it does not compute optical flow or track object identity.
- The algorithm does not currently classify terminal errors, notifications, dialogs, or screen brightness changes.
- A future targeted-event classifier could analyze signed, large-scale screenshot-luminance changes or route detected regions to OCR/a vision model. Physical monitor backlight changes do not necessarily alter screenshot pixels.

Suggested project layout
screen-change-detection/
├── screen_change_final.py
├── README.md
├── requirements.txt
├── pairs_example.csv
├── samples/             # synthetic demo screenshots
├── results/             # generated locally (not tracked)
└── .gitignore

Source and acknowledgments
- OpenCV documentation: https://docs.opencv.org/4.x/
- M. Piccardi (2004), Background Subtraction Techniques: A Review.
- CSc I6716 Computer Vision lecture materials, Prof. Zhigang Zhu, CCNY.
