# Fixture determinism: why `make fixture` does not reproduce `examples/fixture` (P3-G2)

Status: investigation record, 2026-11-24. Scope: `scripts/generate_fixture.py`, `examples/fixture/` (read only),
`Makefile` target `fixture`. Label of the fixture: SYNTHETIC_FIXTURE (legacy). It is an illustration, not evidence.

**The packaged P3 dataset is not affected.** It is immutable and hash-pinned by `manifests/DATA_LOCK.sha256`
(13,378 files, sha256 pinned in the release config and the lock record). Nothing in the P3 release is regenerated, so
this note concerns only the example fixture.

## 1. The symptom

Regenerating the fixture with `make fixture` (`scripts/generate_fixture.py --out examples/fixture`) gave 453 of 624
files with different bytes from the committed `examples/fixture`. The count was reproduced here.

## 2. Experiments (all outputs in the scratchpad; `examples/fixture` was never written)

| # | experiment | result |
|---|---|---|
| E1 | Generate twice with the current code (`--out <scratch>/A`, `<scratch>/B`; default arguments: seed 1234, 20 frames, day, clear) | **624 of 624 files byte-identical** between the two runs (JSON, JPEG, PNG and NPZ, including the multi-threaded rendering). The generator is deterministic run to run on this machine. |
| E2 | Generate with the frozen P2.5 candidate (`runs/p26/frozen/p25_candidate/src`, same arguments, repo configs passed explicitly) | **624 of 624 byte-identical to E1.** The two code snapshots produce identical output for this fixture. |
| E3 | Compare the committed `examples/fixture` with E1, file by file | 453 differ, 171 identical. By type: JPEG 153 of 180, PNG 186 of 240, NPZ 93 of 140, JSON 21 of 63 (the 20 `actors.json` files and `manifest.json`). |
| E4 | Decoded content (not bytes): JPEG pixels, PNG arrays, NPZ arrays, JSON values | **The decoded content also differs.** So this is not encoder metadata. Details in section 3. |
| E5 | Which JSON differs | `timestamp.json`, `calibration.json`, `metadata.json` and `virtual_poses.json` are identical in value and bytes in all 20 frames. Only `actors.json` (oracle actor records) and the manifest's own hash table differ. Details in section 3. |
| E6 | `scripts/check_dataset.py examples/fixture` (read only) | PASS (0 errors, 0 warnings). The committed fixture is valid. |
| E7 | Library versions in this environment | numpy 2.2.6, opencv 5.1.0, Pillow 12.3.0, torch 2.14.1+cpu. The versions used for the committed fixture were not recorded, so they cannot be compared. The decoded differences (section 3) are too large and too localised to be an encoder change. |

## 3. What differs (measured on frames 0-19, six cameras)

* **Vehicle geometry and actor records, not the camera or the ego.** `timestamp.json` (ego pose, capture times) and
  `calibration.json` are identical, so the rig and the trajectory are the same. What changed is the oracle record of the
  actors.
* **`actors.json`:** the vehicle centre height is **1.100 m** in the committed fixture and **0.800 m** (= `extent_z / 2`)
  from the current generator. The ego record is offset by a constant **(-0.05, 0, -0.30) m** (with a small drift in y).
  This is the P26 change to the actor-origin convention: the origin moved to the box centre, and the box bottom
  is the road. `docs/DATASET_SCHEMA.md` section 7 says: "Before P26 the centre was at 1.1 m (bottom at 0.3 m, floating);
  legacy data in `examples/fixture` keeps that."
* **RGB:** on average 2.4 % of pixels per camera-frame differ by at least one level, with a maximum difference of 235
  levels. Of the pixels with a difference above 8 levels (245,796 in total), **99 % lie within 4 px of a vehicle mask**
  (class 6) in either version. The remaining 1 % are edge pixels of the same objects.
* **Semantic:** 196,609 pixels differ. Class counts over the differing pixels, per version: committed fixture
  vehicle 150,712, road 45,159, lane marking 186, sidewalk 323, curb 229; current generator building 145,536,
  vehicle 45,897, pole 4,614, unlabelled 370, sidewalk 43, road 9, terrain 140. The differences sit where the vehicle
  and the buildings or road behind it change.
* **Depth:** up to 94 m difference on pixels that are finite in both versions, and 1,061 pixels where one version has a
  NaN and the other does not. These are the occlusion changes of the moved vehicle geometry.

## 4. Root cause

**The committed `examples/fixture` is a LEGACY output of an earlier generator revision** (the pre-P26 vehicle model:
vehicle boxes with no wheels, the box floating 0.3 m above the road, the actor origin at 1.1 m). It is labelled as
legacy in `docs/STATUS.md` ("The fixture (`examples/fixture`) and the P2.5 scenes are **LEGACY / HISTORICAL** (old
generator)") and in `docs/P3_DATASET_MANIFEST.md` section 4 (`SYNTHETIC_FIXTURE_LEGACY`). The current generator (and the
P2.5 candidate snapshot, E2) produces the post-P26 geometry.

This is not non-determinism. The current generator is deterministic (E1). The bytes of the committed fixture cannot be
reproduced by any generator snapshot available in this repository:

* git history is a single squashed commit (`3bc1b79`), so the earlier revision is not in git;
* the frozen snapshots (`runs/p26/frozen/p25_candidate`, `runs/p3g0/frozen/p3_gen`) are post-P26 for the
  vehicle geometry, as E2 shows.

So the mismatch is a stale artifact, not a bug in `generate_fixture.py`.

## 5. Fix decision

* **No change to `scripts/generate_fixture.py`.** There is no non-determinism to remove, and no generator change can
  reproduce legacy bytes. Changing the generator would not change the result, so the change would be unsafe in the sense
  of the task brief.
* **Hazard found (not fixed here):** `make fixture` writes to `examples/fixture`. The writer replaces an existing scene
  directory when the `.openrealityview_generated` marker is present (`datasets/export.py` line 237), and the committed
  scene has that marker. Running `make fixture` therefore **overwrites the legacy fixture bytes** and its
  `manifest.json`. It does not fail.

### Proposed changes for the Lead (not made: `Makefile`, `examples/` and the docs are not in this package)

1. Makefile (owner: Lead). Keep the legacy bytes and make regeneration write elsewhere:

   ```diff
   -fixture:
   -	$(PY) scripts/generate_fixture.py --out examples/fixture
   +fixture:
   +	$(PY) scripts/generate_fixture.py --out runs/fixture_regen
   ```

2. Or, if the examples should track the current generator, regenerate `examples/fixture` once, deliberately, and record
   the new manifest hash in `docs/DATASET_SCHEMA.md`. No test depends on the fixture bytes (`tests/test_dataset.py`
   states this). This changes historical bytes, so it needs the Lead's approval.
3. Optional (generator, needs Lead approval because it changes CLI behaviour): refuse to write into
   `examples/fixture` unless an explicit flag is given. The check would be `Path(out).resolve() ==
   (REPO/"examples"/"fixture").resolve()` before the writer runs.

## 6. How to check this again

Byte comparison of two fixture directories (scratch paths only; never write into `examples/`):

```bash
.venv/bin/python scripts/generate_fixture.py --out "$SCRATCH/fixA"     # about 45 s, CPU
.venv/bin/python scripts/generate_fixture.py --out "$SCRATCH/fixB"
diff <(cd "$SCRATCH/fixA" && find . -type f | sort | xargs sha256sum) \
     <(cd "$SCRATCH/fixB" && find . -type f | sort | xargs sha256sum) && echo "run-to-run identical"
```

Expected: identical (E1). Comparing with `examples/fixture` gives the 453 differences in section 2 (E3).

## 7. Not verified

* The library versions of the committed fixture (not recorded anywhere in the repository).
* Whether an earlier generator revision (before P26) reproduces the committed bytes exactly. No such revision is
  available here. The evidence above shows the vehicle-model change, and that is enough to explain the difference,
  but exact byte reproduction of the legacy output was not attempted.
