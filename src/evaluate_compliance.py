"""Development-set evaluation: fixed thresholds, no model inference."""
from ast import literal_eval
from pathlib import Path
import pandas as pd
from src.association import association_candidates, select_person
from src.compliance import predict_compliance

ROOT = Path(__file__).resolve().parents[1]
ANNOT = ROOT / 'annotations' / 'dev'
DETECT = ROOT / 'outputs' / 'detector_baseline'
OUT = ROOT / 'outputs' / 'compliance_baseline'
EXPERIMENTS = ('B0', 'B1', 'E01', 'E02')
CONF = 0.25
MATCH_IOU = 0.5
MIN_IOA = 0.5


def image_key(value):
    return str(value).strip().replace('\\', '/')


def parse_box(value):
    return [float(x) for x in literal_eval(value)]


def class_name(value):
    key = str(value).strip().lower().replace('_', '-').replace(' ', '-')
    names = {'0': 'person', '0.0': 'person', '1': 'hardhat', '1.0': 'hardhat',
             '2': 'no-hardhat', '2.0': 'no-hardhat', 'person': 'person',
             'hardhat': 'hardhat', 'no-hardhat': 'no-hardhat',
             'helmet': 'hardhat', 'no-helmet': 'no-hardhat',
             'hard-hat': 'hardhat', 'no-hard-hat': 'no-hardhat'}
    if key not in names:
        raise ValueError(f'Unexpected detector class: {value!r}')
    return names[key]


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_persons(predicted, reference):
    # Predicted persons are already sorted by descending confidence.
    # One-to-one greedy IoU matching, independent of compliance decisions.
    remaining = {p['person_id']: p for p in reference}
    matches = {}
    for p in predicted:
        if not remaining:
            break
        gt_id = max(remaining, key=lambda k: iou(p['bbox'], remaining[k]['bbox']))
        if iou(p['bbox'], remaining[gt_id]['bbox']) >= MATCH_IOU:
            matches[gt_id] = p['person_id']
            del remaining[gt_id]
    return matches


def ratio(a, b):
    return a / b if b else float('nan')


def summarize(rows):
    known = rows[rows.gt_status.isin(['compliant', 'violation'])]
    alerts = known.pred_status.eq('violation')
    violations = known.gt_status.eq('violation')
    tp = int((alerts & violations).sum())
    fp = int((alerts & ~violations).sum())
    fn = int((~alerts & violations).sum())
    tn = int((~alerts & ~violations).sum())
    unmatched = rows[rows.gt_status.eq('unmatched_prediction')]
    unmatched_alerts = int(unmatched.pred_status.eq('violation').sum())
    uncertain = rows[rows.gt_status.eq('unknown')]
    matched_known = known[known.pred_status.ne('missed_person')]
    return dict(known_gt=len(known), tp=tp, fp=fp, fn=fn, tn_no_alert=tn,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn),
                missed_persons_known=int(known.pred_status.eq('missed_person').sum()),
                missed_persons_all=int(rows.pred_status.eq('missed_person').sum()),
                missed_person_violations=int((violations & known.pred_status.eq('missed_person')).sum()),
                unknown_matched=int(matched_known.pred_status.eq('unknown').sum()),
                unknown_rate_matched_known=ratio(int(matched_known.pred_status.eq('unknown').sum()), len(matched_known)),
                gt_unknown=len(uncertain), alerts_on_gt_unknown=int(uncertain.pred_status.eq('violation').sum()),
                unmatched_predictions=len(unmatched), unmatched_alerts=unmatched_alerts,
                precision_if_unmatched_alerts_fp=ratio(tp, tp+fp+unmatched_alerts))


def main():
    manifest = pd.read_csv(ANNOT / 'manifest.csv')
    persons = pd.read_csv(ANNOT / 'persons.csv')
    helmets = pd.read_csv(ANNOT / 'helmets.csv', keep_default_na=False)
    predictions = pd.read_csv(DETECT / 'predictions.csv')
    latency = pd.read_csv(DETECT / 'latency.csv')
    predictions['image'] = predictions['image'].map(image_key)
    processed = set(latency['image'].map(image_key))
    expected = set(manifest.source_image.map(image_key))
    if missing := expected - processed:
        raise ValueError(f'Images missing from detector evaluation: {sorted(missing)}')
    predictions = predictions[predictions.image.isin(expected)].copy()
    predictions['class'] = predictions['class'].map(class_name)
    predictions = predictions[predictions.confidence >= CONF]
    predictions['bbox'] = predictions['bbox'].map(parse_box)
    persons['bbox'] = persons['bbox'].map(parse_box)
    helmets['bbox'] = helmets['bbox'].map(parse_box)
    rows, oracle = [], []
    for m in manifest.itertuples(index=False):
        gt = persons[persons.image_id.eq(m.image_id)].to_dict('records')
        hh = helmets[helmets.image_id.eq(m.image_id)].to_dict('records')
        if len(gt) != m.persons or len(hh) != m.helmets:
            raise ValueError(f'Manifest count mismatch: {m.image_id}')
        det = predictions[predictions.image.eq(image_key(m.source_image))]
        pp = det[det['class'].eq('person')].sort_values('confidence', ascending=False, kind='stable')
        pred = [{'person_id': f'D{i:03d}', 'bbox': box} for i, box in enumerate(pp.bbox, 1)]
        hardhats = det.loc[det['class'].eq('hardhat'), 'bbox'].tolist()
        no_hardhats = det.loc[det['class'].eq('no-hardhat'), 'bbox'].tolist()
        matched = match_persons(pred, gt)
        matched_ids = set(matched.values())
        base = dict(image_id=m.image_id, group=m.group)
        for exp in EXPERIMENTS:
            result = predict_compliance(pred, hardhats, no_hardhats, experiment=exp, min_ioa=MIN_IOA)
            for p in gt:
                det_id = matched.get(p['person_id'])
                rows.append(dict(**base, experiment=exp, gt_id=p['person_id'], pred_id=det_id or '',
                                 gt_status=p['compliance'], pred_status=result[det_id]['status'] if det_id else 'missed_person'))
            for p in pred:
                if p['person_id'] not in matched_ids:
                    rows.append(dict(**base, experiment=exp, gt_id='', pred_id=p['person_id'],
                                     gt_status='unmatched_prediction', pred_status=result[p['person_id']]['status']))
        # Oracle: use annotated boxes, evaluate assignment as evidence of wearing,
        # not physical ownership. Unknown helmet states are excluded from scoring.
        for h in hh:
            state = h['helmet_state']
            if state == 'unknown':
                continue
            if state not in ('worn', 'held', 'ground', 'other'):
                raise ValueError(f'Unexpected helmet state: {state}')
            target = h['related_person_id'] if state == 'worn' else None
            if state == 'worn' and target not in {p['person_id'] for p in gt}:
                raise ValueError(f'Missing worn relationship: {m.image_id}, {h["helmet_id"]}')
            for exp in EXPERIMENTS[1:]:
                candidates = association_candidates(h['bbox'], gt, use_head=exp != 'B1')
                selected = select_person(candidates, min_ioa=MIN_IOA, use_distance=exp == 'E02')
                oracle.append(dict(**base, experiment=exp, helmet_id=h['helmet_id'], helmet_state=state,
                                   target=target or '', selected=selected or '', correct=selected == target))
    details = pd.DataFrame(rows)
    oracle_details = pd.DataFrame(oracle)
    metrics, relation_metrics = [], []
    for group in ('all', 'random', 'challenge'):
        for exp in EXPERIMENTS:
            subset = details[details.experiment.eq(exp)]
            if group != 'all':
                subset = subset[subset.group.eq(group)]
            metrics.append(dict(group=group, experiment=exp, **summarize(subset)))
            if exp == 'B0':
                continue
            o = oracle_details[oracle_details.experiment.eq(exp)]
            if group != 'all':
                o = o[o.group.eq(group)]
            worn = o[o.helmet_state.eq('worn')]
            nonworn = o[~o.helmet_state.eq('worn')]
            relation_metrics.append(dict(group=group, experiment=exp, known_helmets=len(o),
                correct_worn_links=int(worn.correct.sum()), worn_total=len(worn),
                wrong_worn_links=int((~worn.correct & worn.selected.ne('')).sum()),
                missed_worn_links=int(worn.selected.eq('').sum()),
                rejected_nonworn=int(nonworn.correct.sum()), nonworn_total=len(nonworn),
                false_worn_links=int((~nonworn.correct).sum()), accuracy=ratio(int(o.correct.sum()), len(o))))
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics)
    relation_metrics = pd.DataFrame(relation_metrics)
    for name, frame in [('person_results', details), ('compliance_metrics', metrics),
                        ('oracle_relationships', oracle_details), ('oracle_metrics', relation_metrics)]:
        frame.to_csv(OUT / f'{name}.csv', index=False)
    print(f'Images: {len(manifest)} | GT persons: {len(persons)} | GT helmets: {len(helmets)}')
    print(f'Confidence: {CONF} | Person match IoU: {MATCH_IOU} | Association IoA: {MIN_IOA}')
    print('\n=== END-TO-END (known GT, alert metrics) ===')
    print(metrics[metrics.group.eq('all')][['experiment','tp','fp','fn','precision','recall','f1','missed_persons_all','unknown_matched','unmatched_alerts']].round(3).to_string(index=False))
    print('\n=== ORACLE WORN-HELMET ASSOCIATION ===')
    print(relation_metrics[relation_metrics.group.eq('all')].round(3).to_string(index=False))
    print(f'\nSaved to: {OUT}')


if __name__ == '__main__':
    main()
