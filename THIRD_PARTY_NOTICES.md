# Third-Party Notices

## mjctrl

This project adapts controller structure from `kevinzakka/mjctrl`, especially:

- `diffik.py` / `diffik_nullspace.py` style damped least-squares differential IK
- `opspace.py` style operational-space control with task-space inertia, nullspace posture control, and MuJoCo bias-force compensation

Source: https://github.com/kevinzakka/mjctrl

License: Apache License 2.0

The adapted code is integrated into this repository's Panda peg-in-hole control modules rather than vendoring the original demo scripts directly.
