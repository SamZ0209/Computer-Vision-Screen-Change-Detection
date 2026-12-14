"""Standalone screen-change detector: compare, monitor, and evaluate modes.
No V.E.D.A., cloud API, or language model required.
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"


def detect(before, after, method="improved", threshold=25, min_area=150):
    if before is None or after is None or before.shape != after.shape:
        raise ValueError("Both images must exist and have identical dimensions.")

    gray1 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(gray1, gray2)
    _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)

    if method == "baseline":
        filtered = mask.copy()
        area_limit = 1
    else:
        # Close nearby changed pixels, then remove isolated dots.
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        filtered = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        filtered = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, open_kernel)
        area_limit = min_area

    contours, _ = cv2.findContours(
        filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < area_limit:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: (b[1], b[0]))
    changed_pct = 100 * np.count_nonzero(mask) / mask.size
    return difference, mask, filtered, boxes, changed_pct


def annotate(image, boxes):
    output = image.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return output


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def compare(args):
    before = read_image(args.before)
    after = read_image(args.after)
    OUTPUT.mkdir(exist_ok=True)

    for method in ("baseline", "improved"):
        start = time.perf_counter()
        diff, mask, filtered, boxes, changed = detect(
            before, after, method, args.threshold, args.min_area
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        cv2.imwrite(str(OUTPUT / f"{method}_annotated.png"), annotate(after, boxes))
        if method == "improved":
            cv2.imwrite(str(OUTPUT / "difference.png"), diff)
            cv2.imwrite(str(OUTPUT / "mask.png"), mask)
            cv2.imwrite(str(OUTPUT / "filtered_mask.png"), filtered)
        print(f"{method}: {len(boxes)} boxes, {changed:.2f}% changed pixels, "
              f"{elapsed_ms:.1f} ms")
    print(f"Saved outputs in {OUTPUT}")


def parse_boxes(text):
    """Ground truth format: x,y,w,h|x,y,w,h ; blank means no boxes."""
    if not text or not text.strip():
        return []
    boxes = []
    for group in text.split("|"):
        parts = [int(v.strip()) for v in group.split(",")]
        if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
            raise ValueError(f"Invalid ground-truth box: {group}")
        boxes.append(tuple(parts))
    return boxes


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def counts(predicted, truth, min_iou=0.3):
    """One-to-one matching; each ground truth box is used once."""
    candidates = sorted(
        ((iou(p, g), pi, gi)
         for pi, p in enumerate(predicted)
         for gi, g in enumerate(truth)),
        reverse=True,
    )
    matched_p, matched_g = set(), set()
    for overlap, pi, gi in candidates:
        if overlap < min_iou:
            break
        if pi not in matched_p and gi not in matched_g:
            matched_p.add(pi)
            matched_g.add(gi)
    tp = len(matched_p)
    return tp, len(predicted) - tp, len(truth) - tp


def evaluate(args):
    """Evaluate both methods on manually labeled screenshot pairs."""
    csv_path = Path(args.csv).resolve()
    if not csv_path.is_file():
        raise ValueError(f"CSV file not found: {csv_path}")
    OUTPUT.mkdir(exist_ok=True)
    totals = {name: {"tp": 0, "fp": 0, "fn": 0, "ms": 0.0, "n": 0}
              for name in ("baseline", "improved")}
    rows_out = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for pair in csv.DictReader(handle):
            before = read_image(csv_path.parent / pair["before"])
            after = read_image(csv_path.parent / pair["after"])
            truth = parse_boxes(pair.get("boxes", ""))
            for method in totals:
                start = time.perf_counter()
                _, _, _, predicted, _ = detect(
                    before, after, method, args.threshold, args.min_area
                )
                elapsed_ms = (time.perf_counter() - start) * 1000
                tp, fp, fn = counts(predicted, truth, args.iou)
                stat = totals[method]
                stat["tp"] += tp
                stat["fp"] += fp
                stat["fn"] += fn
                stat["ms"] += elapsed_ms
                stat["n"] += 1
                rows_out.append({"before": pair["before"], "after": pair["after"],
                                 "method": method, "tp": tp, "fp": fp, "fn": fn,
                                 "processing_ms": f"{elapsed_ms:.3f}"})
    with (OUTPUT / "evaluation_details.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]) if rows_out else
                                ["before", "after", "method", "tp", "fp", "fn", "processing_ms"])
        writer.writeheader()
        writer.writerows(rows_out)

    for method, s in totals.items():
        precision = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        recall = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ms = s["ms"] / s["n"] if s["n"] else 0.0
        print(f"{method}: precision={precision:.3f}, recall={recall:.3f}, "
              f"F1={f1:.3f}, false positives={s['fp']}, average={ms:.2f} ms")
    print(f"Saved per-pair results to {OUTPUT / 'evaluation_details.csv'}")


def capture(sct, region):
    shot = np.asarray(sct.grab(region))
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)


def monitor(args):
    try:
        import mss
    except ImportError as exc:
        raise SystemExit("Install screen capture support: pip install mss") from exc

    OUTPUT.mkdir(exist_ok=True)
    with mss.mss() as sct:
        if args.region:
            left, top, width, height = args.region
            region = {"left": left, "top": top, "width": width, "height": height}
        else:
            region = sct.monitors[1]
        reference = capture(sct, region)
        consecutive = 0
        previous_candidates = []
        event_number = 0
        print("Monitoring started. Ctrl+C to stop; preview mode: Q quits, R resets baseline.")
        print("Do not place the preview over the monitored region (self-detection loop).")
        try:
            while True:
                time.sleep(args.interval)
                current = capture(sct, region)
                start = time.perf_counter()
                diff, mask, filtered, boxes, percentage = detect(
                    reference, current, "improved", args.threshold, args.min_area
                )
                elapsed_ms = (time.perf_counter() - start) * 1000
                # Require a changed area in a similar location across samples.
                overlaps_previous = any(
                    iou(new, old) >= 0.1
                    for new in boxes for old in previous_candidates
                )
                if not boxes:
                    consecutive = 0
                elif overlaps_previous:
                    consecutive += 1
                else:
                    consecutive = 1
                previous_candidates = boxes
                event = bool(boxes) and consecutive >= args.confirm_frames
                if event:
                    event_number += 1
                    prefix = OUTPUT / f"event_{event_number:03d}"
                    cv2.imwrite(str(prefix) + "_annotated.png", annotate(current, boxes))
                    cv2.imwrite(str(prefix) + "_mask.png", filtered)
                    print(f"{datetime.now().isoformat(timespec='seconds')} | "
                          f"event {event_number} | {len(boxes)} regions | "
                          f"{percentage:.2f}% pixels | {elapsed_ms:.1f} ms")
                    reference = current.copy()  # Consume confirmed change once.
                    consecutive = 0
                    previous_candidates = []
                if args.preview:
                    display = annotate(current, boxes) if event else current
                    # Keep preview compact and avoid changing the actual capture.
                    height, width = display.shape[:2]
                    scale = min(1.0, 720 / width, 450 / height)
                    if scale < 1:
                        display = cv2.resize(display, None, fx=scale, fy=scale)
                    cv2.imshow("Screen changes - move this OUTSIDE the captured region", display)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("r"):
                        reference = current.copy()
                        consecutive = 0
                        previous_candidates = []
        except KeyboardInterrupt:
            pass
        finally:
            if args.preview:
                cv2.destroyAllWindows()
            print(f"Stopped. {event_number} events saved in {OUTPUT}")


def main():
    parser = argparse.ArgumentParser(description="Standalone computer screen change detection")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("compare", "evaluate", "monitor"):
        command = sub.add_parser(name)
        command.add_argument("--threshold", type=int, default=25)
        command.add_argument("--min-area", type=int, default=150)
        if name == "compare":
            command.add_argument("--before", default=str(ROOT / "before.png"))
            command.add_argument("--after", default=str(ROOT / "after.png"))
        if name == "evaluate":
            command.add_argument("--csv", default=str(ROOT / "pairs_example.csv"))
            command.add_argument("--iou", type=float, default=0.3)
        if name == "monitor":
            command.add_argument("--interval", type=float, default=0.5)
            command.add_argument("--confirm-frames", type=int, default=2)
            command.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
            command.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255 or args.min_area < 1:
        parser.error("Threshold must be 0-255; min-area must be >=1")
    if args.command == "monitor" and (args.interval <= 0 or args.confirm_frames < 1 or
                                       (args.region and (args.region[2] <= 0 or args.region[3] <= 0))):
        parser.error("Interval, confirm-frames, region width and height must be positive")
    if args.command == "compare":
        compare(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        monitor(args)


if __name__ == "__main__":
    main()
