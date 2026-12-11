# TODO

Open items for `jwst_survey.py` and the repository, collected during the code walkthrough.
Priority: **high** = can give a silently wrong result; **medium** = needed for wider use;
**low** = robustness, convenience or cosmetics.

## Correctness

- [ ] **(high)** `read_apt`: check that `Subarray` is `FULL` and raise an error otherwise. The
      code assumes full-frame readout throughout (SIAF `_FULL` apertures, `tframe_full_s`,
      2040 active pixels), so a subarray observation is currently handled incorrectly without
      a warning.
- [ ] **(low)** `_range_midpoint`: for disjoint V3PA intervals, the midpoint of the full span can
      fall in a forbidden gap. Use the centre of the widest interval (or of the interval
      containing the nominal roll) instead.
- [ ] **(low)** `read_apt`: if an observation has several `OrientRange` elements, the last one
      is used. Define a rule (e.g. the widest range).
- [ ] **(low)** `_same_orient_groups` / `exposures_from_apt`: SameOrientLink `Mode` is ignored
      and V3PA is copied within a link. For `Mode` = `Aperture` this equals a shared aperture
      PA only if the linked observations use the same reference aperture (APA = V3PA +
      V3IdlYAngle); otherwise the copied roll is slightly wrong, without a warning. Apply the
      V3IdlYAngle difference between the apertures.
- [ ] **(low)** `exposures_from_apt`: warn if members of a SameOrientLink have conflicting
      explicit orient constraints.
- [ ] **(low)** `exposures_from_apt`: the field-of-regard roll is taken from the latest V3PA
      band that started before `t`. Unschedulable segments carry no band and are dropped by
      `_visit_planner`, so if `t` lies in a gap between schedulable periods (possible with a
      user-supplied `start_mjd`), an expired band is used without a warning. Keep the
      unschedulable segments and raise an error if the segment containing `t` is not
      schedulable.

- [ ] **(low)** `exposures_from_mast`: the MAST keyword service does not return `PHOTMJSR` or
      `PIXAR_SR` (both NaN in all 180 JETS epoch-1 rows). Fill `pixar_sr` from the SIAF
      (`siaf_pixel_area_sr`), as the APT builder does, and state in the docstring that
      `photmjsr` (not only the sky level) is NaN in MAST tables.

- [ ] **(low)** `read_cal_header`: if `PHOTMJSR` is missing, the `VAR_POISSON` sky is NaN and
      `sky_method="auto"` falls back to the `SCI` median, which is about zero for a
      background-subtracted file, without a warning. Warn (or raise) in that case.
- [ ] **(low)** `read_cal_header`: the `VAR_POISSON` sky uses the channel-average gain from
      `config/nircam.yaml`; the pipeline uses per-detector gain maps (differences of a few per
      cent). Use the gain reference file, or a per-detector gain in the config.
- [ ] **(low)** `read_cal_header`: the sky estimate uses no `DQ` mask, and the central
      1024x1024 region does not avoid scattered-light features (e.g. wisps on A3, B3, B4).
      Consider the `DQ` mask, and check the sky of the affected detectors against the others.
- [ ] **(low)** `read_cal_header`: `sky_method="auto"` uses a fixed threshold
      (|SCI median| < 10% of the `VAR_POISSON` sky) to detect background-subtracted files;
      it is a heuristic, recorded per row in `sky_method`.

- [ ] **(low)** `exposures_from_cal`: `except Exception` skips a file on any error, including
      bugs in `read_cal_header`. If every file fails, the empty table makes
      `_finalize_data_rows` raise an unhelpful `KeyError: 's_region'`. Catch only the errors
      expected from bad files (`OSError`, `KeyError`) and raise a clear error if no file could
      be read.
- [ ] **(low)** `exposures_from_cal` / `read_cal_header`: no `EXP_TYPE` check. Keep only
      `NRC_IMAGE`, as the MAST builder does, so that e.g. target-acquisition files in the same
      directory are excluded.
- [ ] **(low)** `exposures_from_cal`: no duplicate removal. Two versions of one exposure (e.g.
      `_cal.fits` and `_cal_bkgsub_tweak.fits`, both matched by the default pattern
      `*_cal*.fits`) both become rows. Remove duplicates by (time, detector), as the MAST
      builder does, or warn.

- [ ] **(low)** `NIRCamObsTable._derive_noise_columns`: `sky_bg_e` is clipped at zero
      (`np.clip`) without a warning. A negative sky means a wrong sky estimate (e.g. the `"sci"`
      method on a background-subtracted image); those exposures would get no sky noise. Warn and
      name the affected rows.
- [ ] **(low)** `NIRCamObsTable._derive_noise_columns`: the gain is read with
      `get_value_per_row("gain")` (a column takes precedence), but the CDS read noise with
      `self.survey_values["read_noise_cds"]` (a per-row column is ignored). Use
      `get_value_per_row("read_noise_cds")` for consistency.

## Generality (other programs)

- [ ] **(medium)** Primary dithers and mosaics larger than 1 x 1 (`exposures_from_apt` raises
      `NotImplementedError`). Preferred approach: read APT's exported `.pointing` file, which
      gives every exposure's offset, including sub-pixel dithers (currently all placed at the
      nominal pointing).
- [ ] **(low)** NIRCam imaging taken as a coordinated parallel (e.g. to NIRSpec, as in JADES)
      is listed under the prime instrument and is skipped by `read_apt`.
- [ ] **(low)** `_visit_planner`: select blocks by proposal, observation and visit
      (`Visit Planner:<pid>:<obs>:<visit>`). At present the last matching block wins, so only
      the last visit of a multi-visit observation is used.
- [ ] **(low)** `read_apt`: optional `proposal_id` argument, used instead of the inferred
      fallback for draft proposals (which can pick up the ID of a program observations were
      copied from).

## Robustness

- [ ] **(low)** `_visit_planner`: parse the Visit Planner inner XML with ElementTree instead of
      regular expressions, which depend on attribute order.
- [ ] **(low)** `_ms_to_mjd`: use `Time(int(ms) / 1000, format="unix")` to avoid the many
      ERFA "dubious year" warnings for far-future planning dates.

- [ ] **(low)** One cached loader for the NIRCam SIAF (e.g. `_nircam_siaf()` with `lru_cache`),
      used by `nircam_detector_polygons`, `siaf_pixel_area_sr`, `_s_region_from_v1` and
      `exposures_from_apt`. At present the SIAF is reloaded on every call; `_s_region_from_v1`
      reloads it once per row (180 times per JETS epoch) when MAST lacks `S_REGION`.
      Subtlety: `set_attitude_matrix` modifies the aperture objects of the shared SIAF, so every
      function must set the attitude immediately before using an aperture (as all do now) and
      must not rely on an attitude set elsewhere.

- [ ] **(low)** `exposures_from_cal`: files are read sequentially (a few seconds each with the
      sky measurement). Read them in parallel (`concurrent.futures`) for many epochs.

- [ ] **(medium)** Define `NIRCamObsTable` at module level, importing LightCurveLynx's `ObsTable` at
      the top of `jwst_survey.py`, instead of inside the class factory `_obs_table_class()`. A
      class created inside a function cannot be pickled, so the surveys may not be usable with
      LightCurveLynx's parallel execution (`executor`, `num_jobs`), which is likely needed for
      large simulation sets (tens to hundreds of thousands of light curves, e.g. an ML
      classification training set). It also creates a new class on every call (so `isinstance`
      checks across calls fail). LightCurveLynx is already in `requirements.txt`; the only loss
      is using the exposure-table builders without it installed. Test parallel simulation after
      the change.

- [ ] **(low)** One helper for the ramp baseline, (NGROUPS - 1) * TGROUP, now written out in
      `_derive_noise_columns` (`exptime` = NINTS times it), `read_cal_header` (`t_ramp`, for the
      `VAR_POISSON` sky) and `scripts/analyze_epoch1.py`. A change of exposure-time convention
      would otherwise have to be made in all three. (The clock time `t_exp` in
      `exposures_from_apt` is a different quantity and stays separate.)

## Noise model

- [ ] Difference-imaging template noise.
- [ ] `err_scale` calibrated per filter against measured JETS depths (absorbs drizzle, aperture
      photometry, 1/f noise and other losses).
- [ ] Shot-noise factor 6(n^2+1)/(5n(n+1)) from Rauscher et al. (2007), about 1.07 for n = 7.
- [ ] Decide whether to simulate per dither or per stacked epoch (`stack_epochs`), to match how
      the JETS photometry is measured.

## Calibration inputs for planned observations

- [ ] Sky level for the field and planned date (the zodiacal background is seasonal). Scale the
      executed-data sky per filter by the ratio of JWST Backgrounds Tool (`jwst_backgrounds`)
      predictions, JBT(target, planned date) / JBT(reference field, reference date), each
      integrated over the filter throughput. This keeps the detector-to-detector structure and
      calibration of the measured sky. Needed for the joint EDFS simulation, which uses the
      GOODS-S sky of program 8060. `jwst_backgrounds` downloads its data from STScI and must run
      locally.
- [ ] Optional visit-start offset before the first exposure (APT's `smartAccountingSlew`,
      about 35 min for JETS observation 1).

- [ ] PHOTMJSR without cal files: read it from the CRDS photom reference files (needed for
      programs with neither cal files nor a reference lookup; MAST does not provide it).

## Validation

- [ ] **(medium)** New test: footprint rotation convention. For several detectors of a plan (e.g.
      JETS epoch 1, rotation about 30 deg), take the true corners from `nircam_detector_polygons`
      and check with `nircam_footprint(...).contains(..., rotation=row.rotation)` that points 90%
      of the way from the centre to each corner are inside and points 10% beyond each edge
      midpoint are outside; with the opposite sign of `rotation` both must fail. Verified by hand
      on 2026-11-24 (NRCA1, NRCB4, NRCA5); the existing tests place sources at detector centres
      and cannot detect a sign error.

- [ ] **(medium)** `compare_exposure_tables`: compares (filter, detector) group summaries (mean
      centre, median rotation, mean time) rather than individual exposures, so opposite errors
      in the two pointings or dithers can cancel, a missing exposure shifts a mean, and one badly
      placed exposure is averaged with its group. Add exposure-by-exposure matching by filter,
      detector, observation (`apt_obs` in plans, `observation` in executed tables) and dither
      (order in time within the observation), reporting per-exposure offsets. Useful before the
      PID 12577 epoch-3 test.
- [ ] PID 12577 epoch 3: build the table from `data/apt/12577_pre_epoch3.aptx` (saved before
      execution, planning window 2026-12-29 to 2027-01-05) and compare with the cal files once
      observed.
- [ ] Note in the section-6 test and the README that the 8060 APT file contains the executed
      visit times (three-second windows), so the timing agreement is not a forecast.

## Roman (`roman_survey.py`)

- [ ] Verify the pointing conventions of the Simulator Input export with a program whose
      orientation is set in APT: RA/DEC assumed at `WFI_CEN`, PA assumed to be the V3 position
      angle there (the alternative, the WFI focal-plane PA, differs by 60 deg). The HLTDS demo
      has PA = 0 (unset) for every exposure.
- [ ] Roll model: Roman's nominal V3 PA follows the Sun (about 1 deg/day), so a realistic roll
      changes from pass to pass. `pa_v3` accepts a callable; candidates are
      `rosalia.telescopes.Roman.get_bestPA` or a direct calculation from the Sun direction.
- [ ] Slews and settling between passes are not modeled (`gap_s=0`); within a pass, exposures
      follow each other by their APT `DURATION`.
- [ ] PSF noise-equivalent areas: the public table has detectors WFI01 and WFI18 only; WFI01
      values are used for every detector.
- [ ] Zodiacal level: fixed survey value (`zodi_level`, 1.5 x minimum by default); it depends on
      the field and the date.
- [ ] Report the three LightCurveLynx problems worked around in `roman_survey.py` (MultiAccum
      table missing from the pip package and `ma_table_path` raising `UnboundLocalError`;
      `RomanPoissonFluxNoiseModel` required columns; outdated Roman passband URL), and remove
      the workarounds once fixed.
- [ ] Compare the modeled depths with published HLTDS depths (Rose et al. 2025; ROTAC 2025).
- [ ] Joint EDFS simulation: the JWST rolls are the middle of the Visit Planner's allowed
      range on the simulated dates. Check them against `jwst_gtvt` (which needs network access to JPL
      Horizons and must run locally) and against the rolls that will be scheduled.
- [ ] `repeat_visits` keeps the template visits' roll; with a roll model, the footprints of each
      repeated visit should be recomputed.
- [ ] Add `roman_survey.py` and `tests/test_roman_survey.py` to the CI workflow (pyflakes and a
      test step).

## Documentation and housekeeping

- [ ] Optional: make the repository an installable package (`pyproject.toml`), so that
      `import jwst_survey` works from any directory.

- [ ] **(low)** Rename `stack_epochs` to `combine_dithers`: it combines the dithers of each
      (epoch, filter), not the epochs. Update `jwst_survey.py` (definition, `__all__`, docstring),
      `tests/test_jwst_survey.py` (section 4) and `notebooks/jets_8060_demo.ipynb` (Sections 7-9)
      in the same commit, so that the committed module and tests stay consistent.

- [ ] Decide how to include `notebooks/jets_8060_demo.ipynb` in the repository (not yet committed):
      it needs local cal files and caches, so it cannot run in CI or on another machine as is.
      Options: commit it without outputs as a template; commit it with outputs for viewing; or make
      the executed-data sections fall back to small cached tables in `tests/data/`.

## Done

- [x] STPSF noise-equivalent areas for `psf_footprint`, with Gaussian fallback (`4dd795d`).
- [x] `lru_cache` on `siaf_pixel_area_sr` (`4dd795d`).
- [x] STPSF noise-equivalent area table `config/nircam_psf_nea.yaml` (STPSF 2.3.1; F150W 14.8
      native pixels), and NEA test independent of the table (`b983c9f`).
- [x] Module docstring: "units in brackets" heading for the noise inputs.
- [x] Docstrings for `_strip`, `_child_text`, `_ms_to_mjd` and `_same_orient_groups`.
- [x] `survey_values` is an explicit parameter of `NIRCamObsTable` and `build_nircam_surveys`
      (default None), and can be given per channel like `err_scale`.
- [x] `read_cal_header`: `VAR_POISSON` sky now includes the factor `NINTS` (it was
      underestimated by `NINTS` for multi-integration exposures; JETS has `NINTS` = 1).
- [x] `_finalize_data_rows`: default epoch label no longer fails when `program`,
      `observation` or `visit` is missing.
