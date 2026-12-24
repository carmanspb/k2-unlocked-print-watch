# Documentation

For printer owners, see [how to respond to a Print Watch alert](https://k2unlocked.org/walkthrough-print-watch.html).

Use these guides to understand and reproduce the K2 Plus bed-obstruction research. The printer service is developed in a separate project.

## Understand the project

- [Architecture](architecture.md): frame input, obstruction output, alarm evaluation, and service boundary.
- [Dataset design](dataset.md): labels, saved image variations, plate surfaces, splits, and limitations.
- [Rights and dependencies](licensing.md): code, dataset, model, and third-party terms.

## Work with the data and model

- [Bed capture protocol](dataset-capture.md): collect and review light-on rising-bed sweeps.
- [Development](development.md): prepare an environment, verify the dataset, train, evaluate, and export.
- [Model training](model-training.md): reproduce a run from random weights, continue a checkpoint, and evaluate a contender.
- [Acceptance testing](acceptance.md): score complete test sweeps at several thresholds and interpret alarm timing.
- [Repository protection](repository-protection.md): set up `main` and `develop` without requiring CI checks that do not yet exist.
- [Bed-debris training](../training/bed_debris/README.md): entry points and reproduction path.
- [Bed-debris model](../models/bed_debris/README.md): weights, input contract, license, and manifest.
