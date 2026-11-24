# AGENTS.md: rules for automated contributors

1. **Oracle separation is a hard invariant.** Code under `perception/` (except `oracle_ablation.py`), `rendering/`, `datasets/replay.py`, and the camera path of `server/` must never import `datasets.synthetic`, `datasets.oracle_loader`, or `datasets.oracle_schema`, and must never read `targets/`. `tests/test_no_oracle_leak.py` must stay green. Do not weaken it.
2. **Frames:** ego and world are X forward, Y left, Z up. Cameras are OpenCV optical. Transforms are named `T_target_source`. Calibration comes from YAML only. Never hardcode poses in geometry modules.
3. **Labels:** never present `NEURAL_UNTRAINED` output as predicted. Never present `ORACLE_DEBUG` data as camera-only. The fixture is always `SYNTHETIC_FIXTURE`.
4. **Gates:** no GPU training, torch/CUDA install, large downloads, CARLA install, git push, or non-loopback server binding without explicit user approval (`docs/RUN_APPROVAL.md`).
5. **Evidence:** run `make smoke` before claiming anything. Record measured numbers in `docs/STATUS.md`. Never record a number you did not measure, and never mark NOT_RUN as PASS.
6. `perception/contracts.py` is the interface between perception and its consumers. Change it deliberately and update both sides.
