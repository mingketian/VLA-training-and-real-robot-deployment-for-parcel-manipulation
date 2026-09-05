# Preserved originals

Nothing in this directory is used by the package. It is here so the numbers and the
conventions in `src/` can be checked against what actually ran on the robot.

| File | What it is |
|---|---|
| `original/whole_eval_0618_eef.py` | The deployed ROS 2 evaluation node. Duco connection, RealSense capture, the GR00T client call, the relative-EEF composition, the hand index conversion and `servoj_pose`. |
| `original/process_hand_rad.py` | The three hand calibration tables, 1001 entries each. `src/parcelvla/control/hand.py` generates these from their endpoints, and `tests/test_control.py` asserts the generated values match this file exactly. |
| `original/rad2du.py` | Radian-to-index helpers. |
| `original/benchmark_notes_zh.md` | The internship benchmark log (Chinese). Every table under `results/tables/` is transcribed from it. |
| `screenshots/eval_summary_output.png` | The evaluation summary console output. `EvaluationReport.summary()` reproduces this format. |
| `screenshots/eval_trajectory2_output.png` | Per-trajectory MSE/MAE for trajectory 2. |

The scripts are kept unmodified, hard-coded paths and commented-out experiments
included. They are a record of what ran, not an example of how to write it — the
cleaned-up, tested version of the same logic is in `src/parcelvla/`.
