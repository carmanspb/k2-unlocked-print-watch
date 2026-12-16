# Print Watch agent instructions

Follow the shared K2 Unlocked guidelines in the sibling `k2-unlocked/AGENTS.md`
when working in the common workspace. Preserve raw captures, calibration,
printer identity, and user data. Live printer motion or service control needs
task-specific authorization.

Keep bed-debris and failed-print training paths separate in `training/`.
Keep datasets and generated artifacts outside this Git repository. Record model
license and provenance when a public model is selected; preserve research
checkpoints outside Git. Keep tests in `tests/`. The printer runtime service is a
separate project; do not add service or packaging code here. Raw capture
images, generated labels, and machine-specific configuration stay outside Git.

The required bed-check output is one obstruction alarm. Do not make object
categories or Z metadata prerequisites for it. Do not claim K2 Pro support
from K2 Plus images alone. Before proposing a model for the separate printer
service, verify its camera, Moonraker, and Klipper contracts and measure CPU/RAM.

Run `python -m unittest discover -s tests` for curation changes. For model
changes, run curation, training, held-out evaluation, export validation, and a
printer-side resource benchmark before proposing deployment.
