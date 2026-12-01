"""E04: selective person crop re-inference, compared with frozen E02.
Run from project root: uv run python -m src.evaluate_crop
Ground truth is used only after predictions, for evaluation.
"""
from math import floor, ceil
from time import perf_counter

import cv2
import pandas as pd
from ultralytics import YOLO

from src.association import association_candidates, select_person
from src.compliance import predict_compliance
from src.evaluate_compliance import (
    ROOT, ANNOT, DETECT, CONF, MIN_IOA, image_key, parse_box,
    class_name, match_persons, summarize,
)

DATASET = ROOT / 'data' / 'construction-ppe'
MODEL = ROOT / 'models' / 'buildvision-hazards-v0.3.onnx'
OUT = ROOT / 'outputs' / 'crop_experiment'
PADDING = 0.10  # Fraction of person width / height on each side.


def crop_person(image, bbox, padding=PADDING):
    """Return original-resolution crop and its origin in the full image."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    ih, iw = image.shape[:2]
    left = max(0, min(iw, floor(x1 - padding * w)))
    top = max(0, min(ih, floor(y1 - padding * h)))
    right = max(0, min(iw, ceil(x2 + padding * w)))
    bottom = max(0, min(ih, ceil(y2 + padding * h)))
    if right <= left or bottom <= top:
        raise ValueError(f'Empty crop for box {bbox}')
    return image[top:bottom, left:right].copy(), (left, top, right, bottom)


def global_box(box, crop_bounds):
    # Ultralytics xyxy is already in pixels of the original crop.
    left, top, _, _ = crop_bounds
    x1, y1, x2, y2 = map(float, box)
    return [x1 + left, y1 + top, x2 + left, y2 + top]


def recover_from_crop(model, image, persons, person):
    """Only accept a hardhat whose E02 association is the target person."""
    start = perf_counter()
    crop, bounds = crop_person(image, person['bbox'])
    t = perf_counter()
    result = model.predict(source=crop, imgsz=640, conf=CONF, iou=0.70,
                           max_det=300, classes=[0, 1, 2], device='cpu',
                           rect=False, verbose=False)[0]
    inference_ms = (perf_counter() - t) * 1000
    evidence = []
    recovered = False
    for cls, conf, box in zip(result.boxes.cls.cpu().tolist(),
                              result.boxes.conf.cpu().tolist(),
                              result.boxes.xyxy.cpu().tolist()):
        if int(cls) not in (1, 2):
            continue
        mapped = global_box(box, bounds)
        candidates = association_candidates(mapped, persons, use_head=True)
        selected = select_person(candidates, min_ioa=MIN_IOA, use_distance=True)
        target_ioa = next(c['ioa'] for c in candidates
                          if c['person_id'] == person['person_id'])
        accepted = int(cls) == 1 and conf >= CONF and selected == person['person_id']
        recovered |= accepted
        evidence.append(dict(object_class='hardhat' if int(cls) == 1 else 'no-hardhat',
                             confidence=conf, crop_bbox=box, full_bbox=mapped,
                             selected_person=selected or '', target_head_ioa=target_ioa,
                             accepted=accepted))
    return recovered, bounds, crop.shape[:2], inference_ms, (perf_counter()-start)*1000, evidence


def main():
    manifest = pd.read_csv(ANNOT / 'manifest.csv')
    predictions = pd.read_csv(DETECT / 'predictions.csv')
    processed = set(pd.read_csv(DETECT / 'latency.csv')['image'].map(image_key))
    expected = set(manifest.source_image.map(image_key))
    if expected - processed:
        raise ValueError(f'Missing detector results: {expected - processed}')
    predictions['image'] = predictions['image'].map(image_key)
    predictions = predictions[predictions.image.isin(expected) & (predictions.confidence >= CONF)].copy()
    predictions['class'] = predictions['class'].map(class_name)
    predictions['bbox'] = predictions['bbox'].map(parse_box)
    # Warm up outside timing. This also verifies the ONNX model loads.
    import numpy as np
    model = YOLO(str(MODEL), task='detect')
    model.predict(source=np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640,
                  conf=CONF, iou=0.70, max_det=300, classes=[0, 1, 2],
                  device='cpu', rect=False, verbose=False)
    OUT.mkdir(parents=True, exist_ok=True)
    logs, boxes, image_logs, predictions_by_image = [], [], [], []
    # No GT person/helmet boxes or compliance labels are loaded here.
    for m in manifest.itertuples(index=False):
        key = image_key(m.source_image)
        det = predictions[predictions.image.eq(key)]
        pp = det[det['class'].eq('person')].sort_values('confidence', ascending=False, kind='stable')
        persons = [{'person_id': f'D{i:03d}', 'bbox': box}
                   for i, box in enumerate(pp.bbox, 1)]
        hardhats = det.loc[det['class'].eq('hardhat'), 'bbox'].tolist()
        no_hardhats = det.loc[det['class'].eq('no-hardhat'), 'bbox'].tolist()
        baseline = predict_compliance(persons, hardhats, no_hardhats,
                                      experiment='E02', min_ioa=MIN_IOA)
        e04 = {k: v['status'] for k, v in baseline.items()}
        targets = [p for p in persons if e04[p['person_id']] == 'violation']
        image_start = perf_counter()
        if targets:
            image = cv2.imread(str(DATASET / key), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(DATASET / key)
        for p in targets:
            pid = p['person_id']
            recovered, bounds, shape, inference_ms, total_ms, evidence = recover_from_crop(model, image, persons, p)
            if recovered:
                e04[pid] = 'compliant'
            base = dict(image_id=m.image_id, group=m.group, pred_id=pid)
            logs.append(dict(**base, person_bbox=p['bbox'], crop_bounds=bounds,
                             crop_height=shape[0], crop_width=shape[1],
                             recovered=recovered, inference_ms=inference_ms,
                             total_crop_ms=total_ms, e02_status='violation', e04_status=e04[pid]))
            boxes.extend(dict(**base, **b) for b in evidence)
        image_logs.append(dict(image_id=m.image_id, group=m.group,
                               detected_persons=len(persons), crop_calls=len(targets),
                               extra_image_ms=(perf_counter()-image_start)*1000 if targets else 0.0))
        predictions_by_image.append((m, persons, {k:v['status'] for k,v in baseline.items()}, e04))
        print(f'{m.image_id}: persons={len(persons)}, crops={len(targets)}, '
              f'recovered={sum(e04[p["person_id"]]=="compliant" for p in targets)}')
    # Evaluation: only now load GT. Never use GT to trigger or accept a crop.
    gt_persons = pd.read_csv(ANNOT / 'persons.csv')
    gt_persons['bbox'] = gt_persons['bbox'].map(parse_box)
    rows = []
    for m, persons, baseline, e04 in predictions_by_image:
        gt = gt_persons[gt_persons.image_id.eq(m.image_id)].to_dict('records')
        if len(gt) != m.persons:
            raise ValueError(f'Manifest count mismatch: {m.image_id}')
        matched = match_persons(persons, gt)
        matched_ids = set(matched.values())
        for exp, statuses in [('E02', baseline), ('E04', e04)]:
            base = dict(image_id=m.image_id, group=m.group, experiment=exp)
            for p in gt:
                det_id = matched.get(p['person_id'])
                rows.append(dict(**base, gt_id=p['person_id'], pred_id=det_id or '',
                                 gt_status=p['compliance'], pred_status=statuses[det_id] if det_id else 'missed_person'))
            for p in persons:
                pid = p['person_id']
                if pid not in matched_ids:
                    rows.append(dict(**base, gt_id='', pred_id=pid,
                                     gt_status='unmatched_prediction', pred_status=statuses[pid]))
    details = pd.DataFrame(rows)
    metrics = []
    for group in ('all', 'random', 'challenge'):
        for exp in ('E02', 'E04'):
            subset = details[details.experiment.eq(exp)]
            if group != 'all':
                subset = subset[subset.group.eq(group)]
            metrics.append(dict(group=group, experiment=exp, **summarize(subset)))
    metrics = pd.DataFrame(metrics)
    # Check reproducibility against previous E02 results if available.
    previous_path = ROOT / 'outputs' / 'compliance_baseline' / 'person_results.csv'
    if previous_path.exists():
        previous = pd.read_csv(previous_path, keep_default_na=False)
        cols = ['image_id', 'group', 'experiment', 'gt_id', 'pred_id', 'gt_status', 'pred_status']
        old = previous[previous.experiment.eq('E02')][cols].sort_values(cols).reset_index(drop=True)
        new = details[details.experiment.eq('E02')][cols].sort_values(cols).reset_index(drop=True)
        pd.testing.assert_frame_equal(old, new, check_dtype=False)
        print('E02 baseline reproduced exactly.')
    else:
        print('WARNING: previous E02 person_results.csv unavailable for reproducibility check.')
    crop_log = pd.DataFrame(logs)
    box_log = pd.DataFrame(boxes, columns=['image_id','group','pred_id','object_class','confidence',
                                          'crop_bbox','full_bbox','selected_person','target_head_ioa','accepted'])
    image_log = pd.DataFrame(image_logs)
    for name, frame in [('compliance_metrics', metrics), ('person_results', details),
                        ('crop_log', crop_log), ('crop_detections', box_log), ('image_latency', image_log)]:
        frame.to_csv(OUT / f'{name}.csv', index=False)
    print('\n=== E02 vs E04 (known GT) ===')
    cols = ['experiment','tp','fp','fn','precision','recall','f1','unmatched_alerts']
    print(metrics[metrics.group.eq('all')][cols].round(4).to_string(index=False))
    print(f'Crop calls: {len(logs)} | Recovered: {sum(r["recovered"] for r in logs)}')
    if logs:
        print(f'Mean extra model call: {crop_log.inference_ms.mean():.2f} ms')
    print(f'Mean additional time/image (including no-crop images): {image_log.extra_image_ms.mean():.2f} ms')
    print(f'Saved to: {OUT}')


if __name__ == '__main__':
    main()
