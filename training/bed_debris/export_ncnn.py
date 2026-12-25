"""Export and qualify the bed-debris runtime model on the build host."""

import argparse
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import ncnn
from PIL import Image
import torch

from training.bed_debris.dataset import image_transform
from training.bed_debris.model import create_model


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_file(folder, record):
    path = folder / record['path']
    if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
        raise ValueError(f'Input does not match its manifest: {path}')
    return path


def check_exported_assets(folder, artifacts):
    """Reject an export that differs from the exact native-qualified pair."""
    for key, suffix in (("ncnn_weights", "bin"), ("ncnn_graph", "param")):
        record = dict(artifacts[key], path=f"model.ncnn.{suffix}")
        verified_file(folder, record)


def check_parity(model, folder, fixtures, width, height, contract):
    net = ncnn.Net()
    net.opt.num_threads = 1
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.use_fp16_packed = False
    net.opt.use_vulkan_compute = False
    if net.load_param(str(folder / 'model.ncnn.param')) or net.load_model(str(folder / 'model.ncnn.bin')):
        raise ValueError('NCNN cannot load the fresh export')
    transform = image_transform(training=False, image_size=(width, height))
    max_logit_delta = max_score_delta = count = 0
    with ZipFile(fixtures) as archive, torch.inference_mode():
        expected = json.loads(archive.read('expected-results.json'))
        threshold = expected['threshold']
        confirmation = expected['consecutive_frames']
        if (threshold, confirmation) != (contract['recommended_threshold'], contract['confirmation_frames']):
            raise ValueError('Model and fixture decision contracts differ')
        for sequence in expected['sequences']:
            streak = 0
            alarm = None
            for frame in sequence['frames']:
                path = frame['path']
                with Image.open(io.BytesIO(archive.read(path))) as image:
                    if image.mode != 'RGB' or image.size != (width, height):
                        raise ValueError(f'Unexpected fixture image: {path}')
                    tensor = transform(image).unsqueeze(0)
                pt = model(tensor).item()
                with net.create_extractor() as extractor:
                    if extractor.input('in0', ncnn.Mat(tensor.numpy(), batch_index=0).clone()):
                        raise ValueError('NCNN input rejected')
                    status, output = extractor.extract('out0')
                    if status or output.numpy().size != 1:
                        raise ValueError('NCNN must return one logit')
                    nc = float(output.numpy().item())
                if not all(map(math.isfinite, (pt, nc))):
                    raise ValueError(f"Non-finite inference result: {frame['path']}")
                pt_score, nc_score = torch.tensor([pt, nc]).sigmoid().tolist()
                check_reference(frame, pt, nc, pt_score, nc_score, expected)
                logit_delta, score_delta = abs(pt - nc), abs(pt_score - nc_score)
                above = nc_score >= threshold
                if (logit_delta > expected['recommended_abs_logit_tolerance']
                        or score_delta > expected['recommended_abs_score_tolerance']
                        or above != (pt_score >= threshold) or above != frame['above_threshold']):
                    raise ValueError(f"Parity failed for {frame['path']}: logits {pt}, {nc}")
                if 'native_score' in frame:
                    native_delta = abs(nc_score - frame['native_score'])
                    if native_delta > expected['recommended_abs_score_tolerance']:
                        raise ValueError(f'Native runner score differs for {path}: delta {native_delta}')
                eligible = frame.get('inspection_eligible', True)
                if not isinstance(eligible, bool):
                    raise ValueError(f'Inspection eligibility must be a boolean: {path}')
                # Ineligible captures still verify scores, but interrupt the
                # inspection stream and cannot confirm an obstruction alarm.
                streak = streak + 1 if eligible and above else 0
                if streak == confirmation and alarm is None:
                    alarm = frame['path']
                max_logit_delta = max(max_logit_delta, logit_delta)
                max_score_delta = max(max_score_delta, score_delta)
                count += 1
            if alarm != sequence['alarm_on_frame']:
                raise ValueError(f"Alarm frame differs for {sequence['id']}: {alarm}")
    return dict(frames=count, sequences=len(expected['sequences']), threshold=threshold,
                confirmation_frames=confirmation, max_abs_logit_delta=max_logit_delta,
                max_abs_score_delta=max_score_delta)


def check_reference(frame, pt, nc, pt_score, nc_score, expected):
    """Catch a changed checkpoint/export even when its decision stays the same."""
    for field, actual, tolerance in (
        ('pytorch_logit', pt, expected['recommended_abs_logit_tolerance']),
        ('ncnn_logit', nc, expected['recommended_abs_logit_tolerance']),
        ('pytorch_score', pt_score, expected['recommended_abs_score_tolerance']),
        ('ncnn_score', nc_score, expected['recommended_abs_score_tolerance']),
    ):
        if not math.isfinite(frame[field]) or abs(actual - frame[field]) > tolerance:
            raise ValueError(f"Stored {field} reference differs for {frame['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path('models/bed_debris')
    manifest = json.loads((source / 'manifest.json').read_text())
    checkpoint_path = verified_file(source, manifest['artifacts']['checkpoint'])
    fixtures = verified_file(source, manifest['ci_fixtures'])
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    native_reference = manifest.get('native_reference_checkpoint_sha256')
    if native_reference and checkpoint.get('qualification_checkpoint_sha256') != native_reference:
        raise ValueError('Checkpoint does not identify its native qualification source')
    model = create_model(pretrained=False, pooling=checkpoint['pooling'],
                         architecture=checkpoint['architecture'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    width, height = manifest['input']['width'], manifest['input']['height']
    if tuple(checkpoint['image_size']) != (width, height):
        raise ValueError('Checkpoint image size differs from the runtime contract')
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        example = torch.zeros(1, 3, height, width)
        with torch.no_grad():
            torch.jit.trace(model, example).save(str(folder / 'model.pt'))
        subprocess.run([sys.executable, str(Path(sys.executable).with_name('pnnx')), 'model.pt',
                        f'inputshape=[1,3,{height},{width}]', 'fp16=0'], cwd=folder, check=True)
        check_exported_assets(folder, manifest['artifacts'])
        results = check_parity(model, folder, fixtures, width, height, manifest['output'])
        args.output.mkdir(parents=True, exist_ok=False)
        assets = {}
        for suffix in ('param', 'bin'):
            path = args.output / f'bed-debris.{suffix}'
            shutil.copyfile(folder / f'model.ncnn.{suffix}', path)
            assets[path.name] = dict(sha256=sha256(path), bytes=path.stat().st_size)
        shutil.copyfile(source / 'LICENSE', args.output / 'LICENSE')
        receipt = dict(schema=1, model_id=manifest['model_id'], license=manifest['license'],
                       checkpoint_sha256=sha256(checkpoint_path), fixtures_sha256=sha256(fixtures),
                       toolchain={name: version(name) for name in ('torch', 'torchvision', 'pnnx', 'ncnn', 'pillow', 'numpy')},
                       input=manifest['input'], output=manifest['output'], runtime_io=manifest['runtime_io'],
                       assets=assets, parity=results)
        (args.output / 'model-manifest.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        print(json.dumps(results, sort_keys=True))


if __name__ == '__main__':
    main()
