# Architecture

## Bed obstruction check

The camera service provides full chamber frames while the bed rises with the chamber light on. The bed model receives a 640 × 360 resized frame and returns one obstruction logit. A sigmoid converts it to an obstruction probability. It does not receive Z height, maximum travel, plate ID, or an object category. The K2 Unlocked Print Watch service uses two consecutive frames at or above 0.75 for an alarm. The motion controller remains responsible for bed movement. The printer service is part of K2 Unlocked Services.

The printer service loads the bed model for this check and unloads it afterward. Camera acquisition, decoding, inference, and Moonraker/Klipper actions are separate boundaries. Failure of any boundary needs an explicit service behavior. K2 Pro needs its own capture and resource validation because its camera view and bed travel differ.

## Failed-print check

Failed-print monitoring has separate data, weights, and evaluation. K2 Unlocked Print Watch service loads the model required for its current check, A failed-print decision must not be inferred from the bed-obstruction checkpoint.

## Evaluation contract

Score complete, untouched light-on rising-bed sweeps. Keep whole capture runs together when splitting data. Record first visible frame, first reliable visible frame, first pair of consecutive threshold crossings, and the last safe frame where known. Report missed runs, alarm delay, clear-run false pairs, and per-plate results together. A threshold crossing on the chamber wall before an object enters view is a false alarm, even when the same run later contains an object. Historical dark or light-off frames do not belong in the current training or acceptance set.

The research target is at least 98% obstruction-run detection and at most 1% clear-run false alarms on representative unseen K2 Plus captures, with alarms early enough to act. A complete safety claim additionally needs last-safe points, printer-side latency/CPU/RAM measurements, and pause-path integration tests. The current model has not established that full claim. Reflective plates, especially dark reflective surfaces, remain a known hard case.
