<p align="center">
  <img src="https://raw.githubusercontent.com/carmanspb/k2-unlocked/main/assets/banner.png" alt="K2 Unlocked" width="830">
</p>

<p align="center">
  <a href="https://github.com/carmanspb/k2-unlocked-print-watch/releases?q=bed-debris-v"><img alt="Bed debris model release" src="https://img.shields.io/github/v/release/carmanspb/k2-unlocked-print-watch?filter=bed-debris-v%2A&amp;label=Bed%20debris&amp;color=238636"></a>
  &ensp;
  <a href="https://github.com/carmanspb/k2-unlocked-print-watch/releases?q=failed-print-v"><img alt="Failed print model release" src="https://img.shields.io/github/v/release/carmanspb/k2-unlocked-print-watch?filter=failed-print-v%2A&amp;label=Failed%20print&amp;color=238636"></a>
  &ensp;
  <a href="LICENSE"><img alt="Source code license GPL-3.0" src="https://img.shields.io/badge/Code%20license-GPL--3.0-0969DA?style=flat"></a>
  &ensp;
  <a href="https://github.com/sponsors/carmanspb"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/Sponsor%20Me!-white?style=social&amp;logo=github"></a>
  &ensp;
  <a href="https://ko-fi.com/k2unlocked"><img alt="Support K2 Unlocked on Ko-fi" src="https://img.shields.io/badge/Ko--fi-white?logo=kofi&amp;logoColor=F16061&amp;style=social"></a>
</p>

<h4 align="center">
  <a href="https://k2unlocked.org/install.html"><strong>Get K2 Unlocked</strong></a> &middot;
  <a href="https://k2unlocked.org/features/print-watch/index.html">Print Watch features</a> &middot;
  <a href="https://k2unlocked.org/features/performance-comparisons/index.html">Performance</a> &middot;
  <a href="https://k2unlocked.org/want-to-help.html">Contributing</a>
</h4>

### K2 Unlocked Print Watch

K2 Unlocked Print Watch contains the tools, models, and model research for recognizing bed obstructions or failed prints in K2 chamber camera frames. The K2 Plus bed-debris model scores each frame as the bed rises. Failed-print detection uses a separate [MobileNetV4 model](models/failed_print/README.md).

The [K2 Plus Bed Debris Dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) contains the published images, labels, plate registry, and provenance under CC BY-SA 4.0. This repository contains the code to capture, review, train, evaluate, and export models. The printer service is a separate project.

If you use Print Watch on your printer, see [how to respond to an alert](https://k2unlocked.org/walkthrough-print-watch.html) and the [Print Watch overview](https://k2unlocked.org/features/print-watch/index.html) ([Markdown source](https://github.com/carmanspb/k2-unlocked/blob/main/site/content/features/10-print-watch/overview.md)).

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

## Affiliation

K2 Unlocked is an independent open-source project for Creality K2 printers.
Creality has no affiliation with K2 Unlocked and does not endorse it.
K2 Unlocked does not bundle proprietary Creality code, scripts, or binaries.
The printer's controllers and MCUs continue to run the Creality firmware already installed on them.

## Risk and warranty

Using an unvalidated obstruction score to control a printer can damage the printer or a print. To the extent permitted by law, the source code and other materials in this repository are provided “as is,” without warranty. The authors and contributors are not liable for loss or damage arising from their use, unless applicable law requires otherwise.
