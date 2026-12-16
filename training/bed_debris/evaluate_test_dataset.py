"""Score the published bed-debris test split as complete rising sweeps."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def frame_number(name: str) -> int:
    return int(Path(name).stem.rsplit('-', 1)[-1])


def confirmed_pairs(scores: list[float], threshold: float) -> list[tuple[int, int]]:
    return [(index - 1, index) for index in range(1, len(scores))
            if scores[index - 1] >= threshold and scores[index] >= threshold]


def elapsed(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 3)


def summarize(frame_names: list[str], scores: list[float], timestamps: list[str | None],
              first: str | None, reliable: str | None, threshold: float) -> dict:
    if not (len(frame_names) == len(scores) == len(timestamps)):
        raise ValueError('Frame, score, and timestamp counts differ')
    first_index = frame_names.index(first) if first is not None else None
    reliable_index = frame_names.index(reliable) if reliable is not None else None
    pairs = confirmed_pairs(scores, threshold)

    def names(pair: tuple[int, int] | None) -> list[str] | None:
        return [frame_names[pair[0]], frame_names[pair[1]]] if pair else None

    def after(index: int | None) -> tuple[int, int] | None:
        return next((pair for pair in pairs if index is not None and pair[0] >= index), None)

    visible_pair = after(first_index)
    reliable_pair = after(reliable_index)
    return {
        'threshold': threshold,
        'first_appearance': first,
        'first_reliable_appearance': reliable,
        'first_pair': names(pairs[0]) if pairs else None,
        'first_pair_after_appearance': names(visible_pair),
        'first_pair_after_reliable_appearance': names(reliable_pair),
        'pre_appearance_pairs': (sum(pair[0] < first_index for pair in pairs)
                                 if first_index is not None else None),
        'clear_false_alarm': bool(pairs) if first_index is None else None,
        'delay_from_first_appearance_seconds': (
            elapsed(timestamps[first_index], timestamps[visible_pair[1]])
            if visible_pair is not None and first_index is not None else None),
        'delay_from_reliable_appearance_seconds': (
            elapsed(timestamps[reliable_index], timestamps[reliable_pair[1]])
            if reliable_pair is not None and reliable_index is not None else None),
        'frames_after_first_appearance': (
            visible_pair[1] - first_index if visible_pair is not None else None),
    }


def evaluate(dataset: Path, checkpoint_path: Path, thresholds: list[float]) -> dict:
    import torch
    from PIL import Image

    from training.bed_debris.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, image_transform
    from training.bed_debris.model import create_model
    from training.bed_debris.stage_hf_dataset import verify

    manifest = verify(dataset)
    if not manifest.get('test_count'):
        raise ValueError('Dataset has no test split')
    rows = [json.loads(line) for line in (dataset / 'labels.jsonl').read_text().splitlines()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row['split'] == 'test':
            groups[str(Path(row['image']).parent)].append(row)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = create_model(pretrained=False, pooling=checkpoint.get('pooling', 'average'),
                         architecture=checkpoint.get('architecture', 'mobilenet_v3_small'))
    model.load_state_dict(checkpoint['state_dict'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    transform = image_transform(training=False,
                                image_size=tuple(checkpoint.get('image_size',
                                                               (IMAGE_WIDTH, IMAGE_HEIGHT))))
    results = []
    with torch.inference_mode():
        for folder, group in sorted(groups.items()):
            group.sort(key=lambda row: frame_number(row['image']))
            root = dataset / 'images' / folder
            breakdown = json.loads((root / 'breakdown.json').read_text())
            captures = [json.loads(line) for line in (root / 'manifest.jsonl').read_text().splitlines()]
            names = [Path(row['image']).name for row in group]
            if [row['file'] for row in captures] != names:
                raise ValueError(f'Capture manifest differs from labels: {folder}')
            scores = []
            for name in names:
                with Image.open(root / name) as image:
                    tensor = transform(image.convert('RGB')).unsqueeze(0).to(device)
                scores.append(float(torch.sigmoid(model(tensor)).item()))
            timestamps = [row.get('captured_utc') for row in captures]
            results.append({
                'plate': group[0]['physical_plate_id'], 'run': group[0]['run'],
                'path': folder, 'frames': names, 'scores': scores,
                'results': [summarize(names, scores, timestamps,
                                      breakdown['first_appearance'],
                                      breakdown.get('first_reliable_appearance'), threshold)
                            for threshold in thresholds],
            })
    return {'dataset_labels_sha256': manifest['labels_sha256'],
            'checkpoint': str(checkpoint_path), 'thresholds': thresholds, 'runs': results}


def markdown(report: dict) -> str:
    lines = ['# Bed-debris test results', '',
             f'Dataset labels SHA-256: `{report["dataset_labels_sha256"]}`', '',
             '| Threshold | Plate | Run | First partial | First reliable | First pair | '
             'First pair after partial | First pair after reliable | Delay (frames / seconds) | '
             'Pairs starting before appearance |',
             '| ---: | --- | --- | --- | --- | --- | --- | --- | --- | ---: |']
    for run in report['runs']:
        for item in run['results']:
            pair = lambda value: '–'.join(x.removeprefix('frame-').removesuffix('.jpg')
                                       for x in value) if value else 'none'
            delay = (f'{item["frames_after_first_appearance"]} / '
                     f'{item["delay_from_first_appearance_seconds"] if item["delay_from_first_appearance_seconds"] is not None else "n/a"}'
                     if item['first_appearance'] else 'n/a')
            lines.append(f'| {item["threshold"]:.2f} | {run["plate"]} | {run["run"]} | '
                         f'{item["first_appearance"] or "clear"} | '
                         f'{item["first_reliable_appearance"] or "—"} | '
                         f'{pair(item["first_pair"])} | '
                         f'{pair(item["first_pair_after_appearance"])} | '
                         f'{pair(item["first_pair_after_reliable_appearance"])} | '
                         f'{delay} | {item["pre_appearance_pairs"] if item["pre_appearance_pairs"] is not None else "—"} |')
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[0.6, 0.7, 0.75, 0.8, 0.9])
    args = parser.parse_args()
    if any(not 0 < value < 1 for value in args.thresholds):
        parser.error('Thresholds must be between zero and one')
    report = evaluate(args.dataset, args.checkpoint, args.thresholds)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + '\n')
    args.output_md.write_text(markdown(report))
    print(f'Scored {len(report["runs"])} test sweeps')


if __name__ == '__main__':
    main()
