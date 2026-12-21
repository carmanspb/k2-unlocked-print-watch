![K2 Unlocked](https://raw.githubusercontent.com/carmanspb/k2-unlocked/main/assets/banner.png)

<h1 align="center">K2 Unlocked • Print Watch</h1>

K2 Unlocked Print Watch contains the tools, models, and model research for recognizing bed obstructions or failed prints in K2 chamber camera frames. The K2 Plus bed-debris model scores each frame as the bed rises. Failed-print detection uses a separate [MobileNetV4 model](models/failed_print/README.md).

The [K2 Plus Bed Debris Dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) contains the published images, labels, plate registry, and provenance under CC BY-SA 4.0. This repository contains the code to capture, review, train, evaluate, and export models. The printer service is a separate project.

## Start here

- [Bed-debris training](training/bed_debris/README.md): get the dataset, inspect labels, train, evaluate complete sweeps, and export a model.
- [Bed-debris model](models/bed_debris/README.md): selected weights, input contract, manifest, license, and known limits.
- [Model training guide](docs/model-training.md): start from random weights, continue a checkpoint, and compare a contender on held-out sweeps.
- [Documentation](docs/README.md): architecture, capture protocol, dataset design, and development guides.
- [Failed-print training](training/failed_print/README.md): scope of the separate future dataset and model.

## Repository layout

| Path | Contents |
| --- | --- |
| `training/bed_debris/` | K2 Plus capture, curation, training, evaluation, and export tools |
| `training/failed_print/` | Separate failed-print training path |
| `models/bed_debris/` | Selected checkpoint, runtime export, license, and manifest |
| `docs/` | Architecture and task-based guides |
| `tests/` | Host-side tests for the tools |

The published dataset is hosted on Hugging Face. Local dataset copies, research checkpoints, and generated reports are excluded from Git.

## Licenses and third-party notices

| Material | License status |
| --- | --- |
| This repository's source code | [GNU GPL version 3](LICENSE) |
| [K2 Plus Bed Debris Dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) | CC BY-SA 4.0 |
| Torchvision model implementation used by the training tools | [BSD-3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE) |
| [K2 Plus bed-debris model artifacts](models/bed_debris/README.md) | [CC BY-NC-SA 4.0](models/bed_debris/LICENSE) for noncommercial use; commercial use requires a separate paid license from the project owner. |
| [Failed-print MobileNetV4 weights](models/failed_print/mobilenetv4-640x360/README.md), derived from PrintGuard Light weights | [AGPL-3.0-only or a separate written commercial license from Oliver Bravery](models/failed_print/mobilenetv4-640x360/licenses/LICENSE.md); see the [third-party notices](models/failed_print/mobilenetv4-640x360/licenses/THIRD_PARTY_NOTICES.md). |
| MobileNetV4 ImageNet starting checkpoint from timm | [Apache-2.0](models/failed_print/mobilenetv4-640x360/licenses/APACHE-2.0.txt); see the [third-party notices](models/failed_print/mobilenetv4-640x360/licenses/THIRD_PARTY_NOTICES.md). |

Choose one model in **Prepare release assets**. Each model has its own
version history, release notes, NCNN archive, APK, manifest, and license files.

| Model | Release tag prefix | APK |
| --- | --- | --- |
| Bed debris | `bed-debris-v` | `k2-print-watch-model-bed-debris` |
| [Failed print](models/failed_print/mobilenetv4-640x360/README.md) | `failed-print-v` | `k2-print-watch-model-failed-print` |

Both packages install under `/usr/share/k2-unlocked/print-watch/`. The
failed-print package carries the PrintGuard and timm notices. Pair it with a
Print Watch service that reads the failure probability from the model
manifest. Older versions apply a second sigmoid and cannot reach the default
alert threshold. K2 Plus fixture checks verify export parity only.

The [model manifest](models/bed_debris/manifest.json) records file hashes and training provenance. CI assigns the release version. See [rights and dependencies](docs/licensing.md).

## Affiliation, risk, and warranty

K2 Unlocked is an independent open-source project for Creality K2 printers. Creality has no affiliation with K2 Unlocked and does not endorse it. This repository does not bundle proprietary Creality code or firmware.

Using an unvalidated obstruction score to control a printer can damage the printer or a print. To the extent permitted by law, the source code and other materials in this repository are provided “as is,” without warranty. The authors and contributors are not liable for loss or damage arising from their use, unless applicable law requires otherwise.
