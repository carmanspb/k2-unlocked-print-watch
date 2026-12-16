# Failed-print training

Failed-print detection is a separate model and dataset from the rising-bed obstruction check. This directory reserves its training path. It does not contain a reviewed failed-print dataset, trained model, or evaluation claim.

The bed-debris labels and checkpoint must not be used as failed-print ground truth. See the [architecture](../../docs/architecture.md#failed-print-check) for the boundary between the two checks.
