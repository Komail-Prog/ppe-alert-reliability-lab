"""Replay E04 and compare two conflict policies, without model inference.
Run: uv run python -m src.evaluate_conflicts
"""
import pandas as pd
from src.association import association_candidates, select_person
from src.evaluate_compliance import (ROOT, ANNOT, DETECT, CONF, MIN_IOA,
    image_key, parse_box, class_name, match_persons, summarize)

CROP = ROOT / 'outputs' / 'crop_experiment'
OUT = ROOT / 'outputs' / 'conflict_experiment'
EXPS = ('E04', 'E05-A', 'E05-B')


def resolve(hardhat, no_hardhat, policy):
    # Scores are maximum confidence among spatially associated detections.
    # None means no evidence above the fixed threshold.
    if hardhat is None:
        return 'violation'
    if no_hardhat is None or policy == 'E04':
        return 'compliant'
    if policy == 'E05-A':
        return 'violation'
    if policy == 'E05-B':
        return 'violation' if no_hardhat >= hardhat else 'compliant'
    raise ValueError(policy)


def main():
    manifest = pd.read_csv(ANNOT / 'manifest.csv')
    det = pd.read_csv(DETECT / 'predictions.csv')
    det['image'] = det.image.map(image_key)
    det = det[det.confidence >= CONF].copy()
    det['class'] = det['class'].map(class_name)
    det['bbox'] = det.bbox.map(parse_box)
    crop = pd.read_csv(CROP / 'crop_detections.csv', keep_default_na=False)
    calls = pd.read_csv(CROP / 'crop_log.csv', keep_default_na=False)
    previous = pd.read_csv(CROP / 'person_results.csv', keep_default_na=False)
    if calls.duplicated(['image_id', 'pred_id']).any():
        raise ValueError('Duplicate crop calls')
    evidence_rows, predictions = [], []
    for m in manifest.itertuples(index=False):
        d = det[det.image.eq(image_key(m.source_image))]
        pp = d[d['class'].eq('person')].sort_values('confidence', ascending=False, kind='stable')
        persons = [dict(person_id=f'D{i:03d}', bbox=b) for i, b in enumerate(pp.bbox, 1)]
        evidence = {p['person_id']: {'full_hardhat': [], 'full_no-hardhat': [],
                     'crop_hardhat': [], 'crop_no-hardhat': []} for p in persons}
        for cls, score, bbox in d[['class','confidence','bbox']].itertuples(index=False, name=None):
            if cls not in ('hardhat', 'no-hardhat'):
                continue
            pid = select_person(association_candidates(bbox, persons, use_head=True),
                                min_ioa=MIN_IOA, use_distance=True)
            if pid is not None:
                evidence[pid]['full_' + cls].append(float(score))
        targets = {pid for pid, e in evidence.items() if not e['full_hardhat']}
        logged = set(calls.loc[calls.image_id.eq(m.image_id), 'pred_id'])
        if targets != logged:
            raise ValueError(f'Crop targets differ from E04: {m.image_id}')
        # Only use crop evidence from the target's own crop, just as E04 did.
        for c in crop[crop.image_id.eq(m.image_id)].itertuples(index=False):
            if c.pred_id not in targets:
                raise ValueError(f'Unexpected crop: {m.image_id}, {c.pred_id}')
            if c.object_class not in ('hardhat', 'no-hardhat'):
                raise ValueError(c.object_class)
            if c.confidence >= CONF and c.selected_person == c.pred_id and c.target_head_ioa >= MIN_IOA:
                evidence[c.pred_id]['crop_' + c.object_class].append(float(c.confidence))
        statuses = {exp: {} for exp in EXPS}
        for pid, e in evidence.items():
            h = max(e['full_hardhat'] + e['crop_hardhat'], default=None)
            n = max(e['full_no-hardhat'] + e['crop_no-hardhat'], default=None)
            row = dict(image_id=m.image_id, group=m.group, pred_id=pid,
                       **{k.replace('-', '_') + '_conf': max(v, default=None) for k,v in e.items()},
                       hardhat_conf=h, no_hardhat_conf=n, conflict=h is not None and n is not None)
            for exp in EXPS:
                statuses[exp][pid] = resolve(h, n, exp)
                row[exp] = statuses[exp][pid]
            evidence_rows.append(row)
        predictions.append((m, persons, statuses))
    # Ground truth is loaded only after prediction decisions.
    gt = pd.read_csv(ANNOT / 'persons.csv')
    gt['bbox'] = gt.bbox.map(parse_box)
    rows = []
    for m, persons, statuses in predictions:
        reference = gt[gt.image_id.eq(m.image_id)].to_dict('records')
        matched = match_persons(persons, reference)
        for exp, decisions in statuses.items():
            base = dict(image_id=m.image_id, group=m.group, experiment=exp)
            for p in reference:
                pid = matched.get(p['person_id'])
                rows.append(dict(**base, gt_id=p['person_id'], pred_id=pid or '', gt_status=p['compliance'],
                                 pred_status=decisions[pid] if pid else 'missed_person'))
            for p in persons:
                pid = p['person_id']
                if pid not in matched.values():
                    rows.append(dict(**base, gt_id='', pred_id=pid, gt_status='unmatched_prediction', pred_status=decisions[pid]))
    details = pd.DataFrame(rows)
    cols = ['image_id','group','experiment','gt_id','pred_id','gt_status','pred_status']
    old = previous[previous.experiment.eq('E04')][cols].sort_values(cols).reset_index(drop=True)
    new = details[details.experiment.eq('E04')][cols].sort_values(cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(old, new, check_dtype=False)
    print('E04 reproduced exactly.')
    metrics = []
    for group in ('all','random','challenge'):
        for exp in EXPS:
            subset = details[details.experiment.eq(exp)]
            if group != 'all':
                subset = subset[subset.group.eq(group)]
            metrics.append(dict(group=group, experiment=exp, **summarize(subset)))
    metrics = pd.DataFrame(metrics)
    evidence = pd.DataFrame(evidence_rows)
    conflicts = evidence[evidence.conflict].merge(new.loc[new.pred_id.ne(''), ['image_id','pred_id','gt_id','gt_status']],
                   on=['image_id','pred_id'], how='left', validate='one_to_one')
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [('compliance_metrics', metrics), ('person_results', details),
                        ('person_evidence', evidence), ('conflicts', conflicts)]:
        frame.to_csv(OUT / f'{name}.csv', index=False)
    print(metrics[metrics.group.eq('all')][['experiment','tp','fp','fn','precision','recall','f1','unmatched_alerts']].round(4).to_string(index=False))
    print(f'Conflicts: {len(conflicts)}')
    print(conflicts[['image_id','gt_id','pred_id','gt_status','hardhat_conf','no_hardhat_conf','E04','E05-A','E05-B']].to_string(index=False))
    print(f'Saved to: {OUT}')


if __name__ == '__main__':
    main()
