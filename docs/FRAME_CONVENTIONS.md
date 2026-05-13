# Frame Conventions

This project uses MuJoCo world-frame quantities for peg-in-hole validation and operational-space impedance control.

## World Frame

- MuJoCo world frame.
- `+z` points upward.
- The table top is horizontal in the world `xy` plane.

## Hole Frame

- The current primitive hole is fixed to the table.
- The hole center is the MuJoCo site named `hole_center`.
- The hole insertion axis is world `[0, 0, -1]`, meaning insertion moves downward into the table.

## Peg Frame

- The peg body is named `peg`.
- The peg tip site is named `peg_tip`.
- The peg local `+z` axis points from the peg body origin toward `peg_tip`.
- Successful axial alignment means peg local `+z` is parallel to the hole insertion axis.

## Hand Frame

- The Panda hand body comes from MuJoCo Menagerie and is named `hand`.
- For `peg.attachment: hand`, the scene renderer inserts the peg body as a child of `hand`.
- This keeps `peg_tip` inside the Panda kinematic tree, so translational and rotational Jacobians with respect to the seven arm joints are valid.

## Controller Convention

- Pose targets are expressed in the world frame.
- Translational error is `target_position - current_position`.
- Rotational error is computed from current and target site rotation matrices in world coordinates.
- The active impedance controller controls the `peg_tip` site pose, not the hand pose.
