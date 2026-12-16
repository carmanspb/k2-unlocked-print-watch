"""Image-level, multi-label failed-print research pipeline.

JSONL schema: image, source, contributor, printer, camera, sequence, split (optional),
labels {spaghetti|detachment|stringing|under_extrusion: 1|0|null,
        visible_failure: 1|0|null (optional)},
license_ok (bool), timestamp_s (optional), onset_s (optional).
Null means unreviewed/unknown and is masked from the loss and metrics.
All paths in the JSONL are outside Git; output must also be outside Git.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageOps, ImageEnhance

REQUIRED_CLASSES = ("spaghetti", "detachment", "stringing", "under_extrusion")
CLASSES = REQUIRED_CLASSES + ("visible_failure",)
SIZE = (640, 360)
MODEL = "mobilenetv4_conv_small"
CHECKPOINT_REPO = "timm/mobilenetv4_conv_small.e3600_r256_in1k"
CHECKPOINT_REVISION = "6a0bb3a4455f6cf6bd059ce91c78aaee22189931"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RELEASE_ALLOWED = frozenset({"bambu", "spaghetti3d", "k2_owned"})


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for row in rows:
        if not Path(row["image"]).is_file():
            raise FileNotFoundError(row["image"])
        if not all(row.get(k) for k in ("source", "contributor", "printer", "camera", "sequence")):
            raise ValueError(f"Missing grouping metadata: {row['image']}")
        if not set(REQUIRED_CLASSES).issubset(row.get("labels", {})) or not set(row["labels"]).issubset(CLASSES):
            raise ValueError(f"All classes require 0, 1, or null: {row['image']}")
        if any(v not in (0, 1, None) for v in row["labels"].values()):
            raise ValueError(f"Bad label: {row['image']}")
        row["labels"].setdefault("visible_failure", None)
    return rows


def ensure_chamber_sources(rows):
    if any(row["source"] == "skz_nozzle" for row in rows):
        raise ValueError("SKZ Nozzle is outside the chamber-camera task")


def group_key(row):
    return "|".join(str(row[k]) for k in ("source", "contributor", "printer", "camera", "sequence"))


def audit(rows):
    exact, groups, duplicates = {}, {}, []
    for row in rows:
        raw = Path(row["image"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        row["sha256"] = digest
        key = group_key(row)
        groups.setdefault(key, []).append(row)
        if digest in exact:
            duplicates.append((exact[digest], row["image"]))
        else:
            exact[digest] = row["image"]
    # Perceptual hashes are candidate duplicates requiring manual review.
    phashes = {}
    for row in rows:
        with Image.open(row["image"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("L").resize((9, 8))
            arr = np.asarray(rgb, dtype=np.int16)
        bits = tuple((arr[:, 1:] > arr[:, :-1]).flatten().tolist())
        phashes.setdefault(bits, []).append(row["image"])
    return {"images": len(rows), "groups": len(groups), "exact_duplicates": duplicates,
            "perceptual_duplicate_candidates": [v for v in phashes.values() if len(v) > 1],
            "source_counts": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})},
            "known_positive": {c: sum(r["labels"][c] == 1 for r in rows) for c in CLASSES},
            "known_negative": {c: sum(r["labels"][c] == 0 for r in rows) for c in CLASSES}}


def assign_splits(rows, seed=42):
    # Connect every sequence sharing a printer or contributor, then split components.
    by_group = {}
    for row in rows:
        by_group.setdefault(group_key(row), []).append(row)
    parent = {key: key for key in by_group}
    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(a, b): parent[root(a)] = root(b)
    seen = {}
    for key, group in by_group.items():
        row = group[0]
        for field in ("printer", "camera", "contributor"):
            identity = (field, row[field])
            if identity in seen: union(key, seen[identity])
            seen[identity] = key
    components = {}
    for key in by_group: components.setdefault(root(key), []).append(key)
    rng = random.Random(seed)
    roots = sorted(components)
    rng.shuffle(roots)
    for i, component in enumerate(roots):
        members = [r for key in components[component] for r in by_group[key]]
        existing = {r.get("split") for r in members if r.get("split")}
        if len(existing) > 1:
            raise ValueError(f"Identity component crosses preset splits: {component}")
        split = next(iter(existing)) if existing else ("test" if i % 10 == 0 else "val" if i % 10 == 1 else "train")
        for row in members: row["split"] = split
    return rows


def validate_splits(rows):
    identities = {}
    for row in rows:
        split = row.get("split")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Missing or invalid split: {row['image']}")
        for field in ("contributor", "printer", "camera", "sequence"):
            key = (field, row[field]) if field != "sequence" else (field, row["source"], row[field])
            identities.setdefault(key, set()).add(split)
    leaks = {str(k): sorted(v) for k, v in identities.items() if len(v) > 1}
    if leaks:
        raise ValueError(f"Identity or sequence crosses splits: {leaks}")


def preprocess(path, augment=False):
    import torch
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if augment:
            rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.8, 1.2))
            rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.8, 1.2))
            rgb = ImageEnhance.Color(rgb).enhance(random.uniform(0.8, 1.2))
            if random.random() < 0.5: rgb = ImageOps.mirror(rgb)
        if not 1.5 <= rgb.width / rgb.height <= 2.05:
            raise ValueError(f"Unsupported full-frame aspect ratio: {path} {rgb.size}")
        rgb = rgb.resize(SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class Data:
    def __init__(self, rows, classes, augment=False):
        self.rows, self.classes, self.augment = rows, classes, augment
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        import torch
        row = self.rows[i]
        target = torch.tensor([float(row["labels"][c] or 0) for c in self.classes])
        mask = torch.tensor([row["labels"][c] is not None for c in self.classes])
        return preprocess(row["image"], self.augment), target, mask


def make_model(classes, pretrained=True, pooling="avg"):
    import timm
    import torch
    if pooling == "avg":
        model = timm.create_model(MODEL, pretrained=False, num_classes=len(classes), in_chans=3)
        backbone = model
    elif pooling == "logsumexp":
        class SpatialModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = timm.create_model(MODEL, pretrained=False, num_classes=0,
                                                  global_pool="", in_chans=3)
                self.classifier = torch.nn.Linear(1280, len(classes))
                self.pool_temperature = 2.0

            def get_classifier(self):
                return self.classifier

            def forward(self, x):
                features = self.backbone(x)
                local_logits = torch.nn.functional.conv2d(
                    features, self.classifier.weight[:, :, None, None], self.classifier.bias)
                flat = local_logits.flatten(2)
                return torch.logsumexp(flat * self.pool_temperature, dim=2) / self.pool_temperature - \
                    math.log(flat.shape[2]) / self.pool_temperature

        model = SpatialModel()
        backbone = model.backbone
    else:
        raise ValueError(f"Unsupported pooling: {pooling}")
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        source_path = hf_hub_download(CHECKPOINT_REPO, "model.safetensors", revision=CHECKPOINT_REVISION)
        source = load_file(source_path)
        destination = backbone.state_dict()
        compatible = {k: v for k, v in source.items()
                      if k in destination and v.shape == destination[k].shape}
        missing, unexpected = backbone.load_state_dict(compatible, strict=False)
        if unexpected or any("classifier" not in k and "head" not in k for k in missing):
            raise RuntimeError(f"Checkpoint backbone mismatch: missing={missing}, unexpected={unexpected}")
        classifier = model.get_classifier()
        torch.nn.init.zeros_(classifier.weight)
        torch.nn.init.zeros_(classifier.bias)
    return model


def run_epoch(model, loader, optimizer, device, frozen_backbone=False):
    import torch
    model.train(optimizer is not None and not frozen_backbone)
    if optimizer is not None and not frozen_backbone:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    losses = []
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        if not mask.any(): continue
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none") * mask).sum() / mask.sum()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else math.nan


def train(args):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    rows = read_rows(args.manifest)
    ensure_chamber_sources(rows)
    if args.release or not args.research_shared_identities:
        validate_splits(rows)
    if args.release and args.research_shared_identities:
        raise ValueError("Shared-identity research split cannot be released")
    if args.release:
        for row in rows:
            if row["split"] == "train" and (not row.get("license_ok", False) or row["source"] not in RELEASE_ALLOWED):
                raise ValueError(f"Release run includes unapproved source: {row['source']}")
    audit_result = audit(rows)
    if audit_result["exact_duplicates"]:
        raise ValueError("Exact duplicate images: review audit before training")
    if not any(r["split"] == "train" for r in rows) or not any(r["split"] == "val" for r in rows):
        raise ValueError("Train and validation groups required")
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    classes = tuple(x.strip() for x in args.classes.split(",") if x.strip())
    if not classes or len(set(classes)) != len(classes) or any(c not in CLASSES for c in classes):
        raise ValueError("Choose distinct supported classes")
    for split in ("train", "val"):
        subset = [r for r in rows if r["split"] == split]
        for c in classes:
            counts = {v: sum(r["labels"][c] == v for r in subset) for v in (0, 1)}
            if min(counts.values()) == 0:
                raise ValueError(f"{split} lacks reviewed positive or negative examples for {c}: {counts}")
    model = make_model(classes, pooling=args.pooling).to(args.device)
    if args.stage == "head":
        for p in model.parameters(): p.requires_grad = False
        for p in model.get_classifier().parameters(): p.requires_grad = True
    elif args.stage == "finetune":
        if not args.initial: raise ValueError("Fine-tuning requires --initial frozen-head checkpoint")
        initial = torch.load(args.initial, map_location="cpu", weights_only=True)
        if args.release and not initial.get("release", False):
            raise ValueError("Cannot fine-tune release weights from a research-only checkpoint")
        if tuple(initial["classes"]) != classes:
            raise ValueError("Initial checkpoint classes differ")
        if initial.get("pooling", "avg") != args.pooling:
            raise ValueError("Initial checkpoint pooling differs")
        model.load_state_dict(initial["state_dict"])
    else: raise ValueError(args.stage)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(audit_result, indent=2))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    sampler = None
    if args.source_balanced:
        if len(classes) != 1:
            raise ValueError("Source-balanced sampling requires one output class")
        train_rows = [r for r in train_rows if r["labels"][classes[0]] is not None]
        buckets = {}
        for row in train_rows:
            key = (row["labels"][classes[0]], row["source"])
            buckets[key] = buckets.get(key, 0) + 1
        sources_per_label = {label: len({source for value, source in buckets if value == label})
                             for label in (0, 1)}
        weights = [1 / (2 * sources_per_label[row["labels"][classes[0]]] *
                        buckets[(row["labels"][classes[0]], row["source"])]) for row in train_rows]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    loaders = {
        "train": DataLoader(Data(train_rows, classes, augment=True), batch_size=args.batch,
                            shuffle=sampler is None, sampler=sampler, num_workers=0),
        "val": DataLoader(Data(val_rows, classes), batch_size=args.batch, num_workers=0),
    }
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    best = math.inf; history = []
    for epoch in range(args.epochs):
        tr = run_epoch(model, loaders["train"], opt, args.device, frozen_backbone=args.stage == "head")
        val = run_epoch(model, loaders["val"], None, args.device)
        history.append({"epoch": epoch + 1, "train_loss": tr, "val_loss": val})
        print(history[-1], flush=True)
        if val < best:
            best = val
            torch.save({"state_dict": model.cpu().state_dict(), "classes": classes, "size": SIZE,
                        "mean": MEAN, "std": STD, "stage": args.stage, "release": args.release,
                        "pooling": args.pooling,
                        "checkpoint_repo": CHECKPOINT_REPO, "checkpoint_revision": CHECKPOINT_REVISION,
                        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                        "training_sources": sorted({r["source"] for r in rows if r["split"] == "train"}),
                        "research_shared_identities": args.research_shared_identities,
                        "source_balanced": args.source_balanced}, out / "best.pt")
            model.to(args.device)
    (out / "history.json").write_text(json.dumps(history, indent=2))


def predict(args):
    import torch
    rows = [r for r in read_rows(args.manifest) if r["split"] == args.split]
    ensure_chamber_sources(rows)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["classes"])
    model = make_model(classes, pretrained=False, pooling=checkpoint.get("pooling", "avg"))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(args.device)
    output = []
    with torch.no_grad():
        for row in rows:
            t0 = time.perf_counter()
            prob = torch.sigmoid(model(preprocess(row["image"]).unsqueeze(0).to(args.device)))[0].cpu().tolist()
            output.append({"image": row["image"], "source": row["source"], "printer": row["printer"], "camera": row["camera"],
                           "contributor": row["contributor"], "sequence": row["sequence"],
                           "timestamp_s": row.get("timestamp_s"), "onset_s": row.get("onset_s"),
                           "labels": row["labels"], "probabilities": dict(zip(classes, prob)),
                           "elapsed_s": time.perf_counter() - t0})
    Path(args.output).write_text("".join(json.dumps(row) + "\n" for row in output))


def ranking_metrics(known, class_name):
    positives = [r["probabilities"][class_name] for r in known if r["labels"][class_name] == 1]
    negatives = [r["probabilities"][class_name] for r in known if r["labels"][class_name] == 0]
    if not positives or not negatives:
        return {"auroc": None, "average_precision": None}
    auroc = sum((a > b) + 0.5 * (a == b) for a in positives for b in negatives) / (len(positives) * len(negatives))
    sorted_rows = sorted(known, key=lambda r: r["probabilities"][class_name], reverse=True)
    hits = rank = 0
    precision_sum = 0.0
    for _, group in itertools.groupby(sorted_rows, key=lambda r: r["probabilities"][class_name]):
        tied_rows = list(group)
        tied_hits = sum(row["labels"][class_name] == 1 for row in tied_rows)
        hits += tied_hits
        rank += len(tied_rows)
        precision_sum += tied_hits * hits / rank
    return {"auroc": auroc, "average_precision": precision_sum / len(positives)}


def evaluate(args):
    rows = [json.loads(x) for x in Path(args.predictions).read_text().splitlines()]
    classes = tuple(rows[0]["probabilities"]) if rows else ()
    thresholds = {c: args.threshold for c in classes}
    report = {"samples": len(rows), "thresholds": thresholds, "per_class": {},
              "by_printer": {}, "sequence_rule": {}, "failure_examples": {}}
    for c in classes:
        known = [r for r in rows if r["labels"][c] is not None]
        tp = sum(r["labels"][c] == 1 and r["probabilities"][c] >= thresholds[c] for r in known)
        fp = sum(r["labels"][c] == 0 and r["probabilities"][c] >= thresholds[c] for r in known)
        fn = sum(r["labels"][c] == 1 and r["probabilities"][c] < thresholds[c] for r in known)
        errors = sorted((r for r in known if (r["probabilities"][c] >= thresholds[c]) != bool(r["labels"][c])),
                        key=lambda r: abs(r["probabilities"][c] - r["labels"][c]), reverse=True)
        report["failure_examples"][c] = [{"image": r.get("image"), "label": r["labels"][c],
                                          "probability": r["probabilities"][c]} for r in errors[:10]]
        bins = [[] for _ in range(10)]
        for r in known: bins[min(9, int(r["probabilities"][c] * 10))].append(r)
        ece = sum(len(b) / len(known) * abs(sum(r["probabilities"][c] for r in b) / len(b) -
                  sum(r["labels"][c] for r in b) / len(b)) for b in bins if b) if known else None
        report["per_class"][c] = {"known": len(known), "tp": tp, "fp": fp, "fn": fn,
                                   "ece_10_bin": ece, **ranking_metrics(known, c),
                                   "precision": tp / (tp + fp) if tp + fp else None,
                                   "recall": tp / (tp + fn) if tp + fn else None,
                                   "brier": sum((r["probabilities"][c] - r["labels"][c]) ** 2 for r in known) / len(known) if known else None}
    grouped = {}
    for r in rows: grouped.setdefault((r["printer"], r["contributor"], r["sequence"]), []).append(r)
    alarms, false_alarms, evaluable_prints, delays = 0, 0, 0, []
    by_printer = {}
    skipped_untimed = 0
    for key, seq in grouped.items():
        if any(r["timestamp_s"] is None for r in seq):
            skipped_untimed += 1
            continue
        seq.sort(key=lambda r: r["timestamp_s"])
        streak = 0; fired = None
        for r in seq:
            active = any(r["probabilities"][c] >= thresholds[c] for c in classes)
            streak = streak + 1 if active else 0
            if streak >= args.consecutive and fired is None: fired = r["timestamp_s"]
        if fired is not None: alarms += 1
        onset = next((r["onset_s"] for r in seq if r["onset_s"] is not None), None)
        all_reviewed_normal = all(all(r["labels"][c] == 0 for c in classes) for r in seq)
        if onset is not None or all_reviewed_normal:
            evaluable_prints += 1
            d = by_printer.setdefault(key[0], {"prints": 0, "false_alarms": 0})
            d["prints"] += 1
            if fired is not None and (onset is None or fired < onset):
                false_alarms += 1
                d["false_alarms"] += 1
            elif fired is not None and onset is not None:
                delays.append(fired - onset)
    report["by_printer"] = {k: {**v, "false_alarms_per_print": v["false_alarms"] / v["prints"]}
                            for k, v in by_printer.items()}
    report["sequence_rule"] = {"prints": len(grouped), "skipped_untimed_prints": skipped_untimed,
                               "evaluable_prints": evaluable_prints,
                               "alarms": alarms, "false_alarms_per_print":
                               false_alarms / evaluable_prints if evaluable_prints else None,
                               "detected_delay_s": delays}
    Path(args.output).write_text(json.dumps(report, indent=2))


def export(args):
    import torch
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["classes"])
    model = make_model(classes, pretrained=False, pooling=checkpoint.get("pooling", "avg"))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    example = torch.randn(1, 3, SIZE[1], SIZE[0])
    torch.onnx.export(model, example, args.output, input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    validation = preprocess(args.validation_image).unsqueeze(0) if args.validation_image else example
    logits_pt = model(validation).detach().numpy()
    logits_ort = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"]).run(None, {"image": validation.numpy()})[0]
    max_error = float(np.max(np.abs(logits_pt - logits_ort)))
    if max_error > 1e-3: raise RuntimeError(f"ONNX mismatch {max_error}")
    Path(str(args.output) + ".json").write_text(json.dumps({"classes": classes, "input_size_wh": SIZE,
        "color": "RGB", "exif_transpose": True, "resize": "bilinear_whole_frame_640x360",
        "scale": "uint8_to_float32_divide_255", "mean": MEAN, "std": STD,
        "output": "logits_then_sigmoid", "pooling": checkpoint.get("pooling", "avg"),
        "validation_image": args.validation_image,
        "onnx_max_abs_logit_error": max_error}, indent=2))
    print(f"ONNX max absolute logit error: {max_error}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit"); a.add_argument("manifest"); a.add_argument("output")
    a = sub.add_parser("split"); a.add_argument("manifest"); a.add_argument("output"); a.add_argument("--seed", type=int, default=42)
    a = sub.add_parser("train"); a.add_argument("manifest"); a.add_argument("output"); a.add_argument("--stage", choices=["head", "finetune"], required=True); a.add_argument("--classes", default="spaghetti"); a.add_argument("--pooling", choices=["avg", "logsumexp"], default="avg"); a.add_argument("--initial"); a.add_argument("--epochs", type=int, default=8); a.add_argument("--batch", type=int, default=8); a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--device", default="cuda"); a.add_argument("--seed", type=int, default=42); a.add_argument("--release", action="store_true"); a.add_argument("--research-shared-identities", action="store_true"); a.add_argument("--source-balanced", action="store_true")
    a = sub.add_parser("predict"); a.add_argument("manifest"); a.add_argument("weights"); a.add_argument("output"); a.add_argument("--split", default="test"); a.add_argument("--device", default="cpu")
    a = sub.add_parser("evaluate"); a.add_argument("predictions"); a.add_argument("output"); a.add_argument("--threshold", type=float, default=0.5); a.add_argument("--consecutive", type=int, default=3)
    a = sub.add_parser("export"); a.add_argument("weights"); a.add_argument("output"); a.add_argument("--validation-image")
    args = parser.parse_args()
    if args.command == "audit": Path(args.output).write_text(json.dumps(audit(read_rows(args.manifest)), indent=2))
    elif args.command == "split": Path(args.output).write_text("".join(json.dumps(r) + "\n" for r in assign_splits(read_rows(args.manifest), args.seed)))
    else: globals()[args.command](args)

if __name__ == "__main__": main()
