"""Write the repository legacy-directory registry (#2598).

``docs/architecture/data_assets/legacy_registry.json`` classifies every file
under ``vaft/data/legacy/`` and every historical byte version Git still holds
for that directory. The *classification* (role, lineage, consumers, access,
destination, owner questions) is curated here, by hand, because it is a
scientific judgement; the *identity* fields (size, SHA-256, Git blob, first
commit) are read from the repository so they are never typed.

    python workflow/data_asset_audit/legacy_registry.py           # rewrite the registry
    python workflow/data_asset_audit/legacy_registry.py --check   # exit 1 on drift

History is read from the local branches, tags and remote-tracking refs (not
stashes or other ``refs/*``), so run it in a full clone with every branch
fetched. ``packed_bytes`` is the local pack's ``objectsize:disk`` and differs
between clones, so ``--check`` is a local review aid, not a CI gate.
``test/domains/workflow/data_asset_audit/test_legacy_registry.py`` checks the committed registry against the
working tree; it does not need history.

The file is JSON so that ``footprint_guard.py`` (the #207 guard, standard
library only) reads this one registry: a path may be added or modified in
``vaft/data/legacy/`` only while its entry says ``retention: keep_in_git``,
with a role in ``limits.retained_roles``, within its ``max_bytes``, as text.
Every other entry is a dataset the guard refuses to see edited in place.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import json

ROOT = Path(__file__).resolve().parents[2]
#: The production FileDB on vestserver, which holds the independent copies (Q3).
FILEDB = "vestserver:/srv/vest.filedb"
LEGACY = "vaft/data/legacy"
OUTPUT = ROOT / "docs" / "architecture" / "data_assets" / "legacy_registry.json"

VOCABULARIES = {
    "role": {
        "raw_acquisition": "Experimental record as acquired (DAQ dump, digitizer record), complete or a field subset.",
        "processed_product": "Output of a processing/mapping step for one shot (fitted profiles, mapped IDS, frame exports).",
        "scientific_reference": "Processed product whose exact bytes another record pins by SHA-256 as an input (a reference set, study or shipped fixture manifest).",
        "runtime_resource": "Lightweight text table the library reads at run time (lookup, calibration, configuration).",
        "minimal_fixture": "Small, justified extract or synthetic file used only by tests; lives in test/data/, never here.",
        "unknown": "Role not yet established; nothing may move until it is.",
    },
    "retention": {
        "keep_in_git": "Stays in vaft/data/legacy/ (allowed roles only, text, under the size limit).",
        "migrate_release": "Leaves Git for a versioned Release asset after archive, publication and consumer gates.",
        "archive_or_retire": "No consumer; archive as a historical reference or retire by a decision recorded on #207.",
        "history_only": "Byte version no longer in any tree; kept in history until #207 archives or retires it.",
    },
    "access": {
        "runtime_offline": "Library code reads it by default on an installed package or checkout.",
        "runtime_explicit": "Library code reads it only when the caller names the file.",
        "test": "A test reads it.",
        "notebook": "A notebook or tutorial reads it.",
        "workflow": "A workflow script reads it.",
        "none": "No reader found, including dynamically built paths.",
    },
    "sha256_policy": {
        "pinned": "Bytes must not change in place; a change needs a new reference_id.",
        "recorded": "Regenerated text resource; the SHA-256 is recorded at registration and refreshed with the file.",
    },
}

LIMITS = {
    "retained_file_bytes": 5 * 1024 * 1024,
    "retained_roles": ["runtime_resource"],
}

RELEASE_TAG = "samples-v1"

# --------------------------------------------------------------------------- curated
# Consumers: path[:line] -- what it does; "(fails)"/"(skips)" says what happens when
# the file is absent.

PNG_CONSUMERS = [
    "vaft/data/resources.py:335 sample_camera_visible_frame_paths() globs {shot}_*_ms.png (public API; FileNotFoundError when none)",
    "test/domains/plot/test_equilibrium_camera_section.py:30 (fails)",
    "test/domains/plot/test_startup_plots.py:368 camera_sample fixture (fails)",
    "notebooks/fast_camera_video_analysis.ipynb cell 3",
    "notebooks/equilibrium_representation_reference.ipynb cell 27",
    "tutorial/02_startup_scenario_and_vacuum_fields.ipynb cell 16 (try/except FileNotFoundError)",
    "tutorial/03_equilibrium_and_kinetic_profiles.ipynb cell 72",
    "docs/machine_geometry.md:103",
]

THOMSON_LOOKUP = "vaft/machine_mapping/thomson_scattering.py:259 default discovery searches vaft/data/{thomson_scattering,legacy,''} for {shot}_NeTe.mat / NeTe_Shot{shot}*"

CURATED: dict[str, dict[str, Any]] = {
    "digitizer_17592_45531.csv": {
        "role": "raw_acquisition",
        "shot": 45531,
        "diagnostic": "soft_x_rays (DAQ 17592: vertical + horizontal arrays, 40 channels)",
        "format": "CSV, one row per channel, float64 repr text, CRLF (sample_v3.py writer), 40 x 48828 at 976.5625 kHz",
        "lineage": "VEST SXR digitizer record of shot 45531 as written by sample_v3.py; pinned by vaft/data/samples/45531/manifest.yaml source.sxr_sources. FileDB legacy/sxr holds the campaign archive (#1186).",
        "consumers": [
            "vaft/machine_mapping/soft_x_rays.py:191 _digitizer_file_candidates: resolve_data_root()/legacy/digitizer_{daq}_{shot}.h5 then .csv (FileNotFoundError when neither)",
            "vaft/data/samples/45531/manifest.yaml:22 sxr_sources sha256 pin",
            "test/domains/machine_mapping/test_digitizer_hdf5.py:134 byte-exact container round trip (skips)",
            "test/domains/plot/test_plot_machine_overview.py:33 (skips)",
            "notebooks/soft_x_ray_signal_analysis.ipynb cells 3, 23",
            "notebooks/fluctuation_diagnostics_analysis.ipynb cell 6",
        ],
        "access": ["runtime_offline", "test", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-45531-sxr-digitizer-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
        "notes": "The #1186 lossless container qualifies: vaft.database.digitizer_hdf5.pack_digitizer_csv on this file gives 12,399,959 bytes (ratio 0.303) and verify_container(expected_sha256=<this sha256>) regenerates the CSV byte for byte (checked 2026-12-05). The container embeds created_at/vaft_version, so its own SHA-256 is fixed at packing time and must be pinned separately from the source CSV SHA-256.",
    },
    "digitizer_22577_45531.csv": {
        "role": "raw_acquisition",
        "shot": 45531,
        "diagnostic": "soft_x_rays (DAQ 22577: bottom + lower-mid arrays, 64 channels)",
        "format": "CSV, one row per channel, float64 repr text, CRLF (sample_v3.py writer), 64 x 48828 at 976.5625 kHz",
        "lineage": "As digitizer_17592_45531.csv.",
        "consumers": "same_as:digitizer_17592_45531.csv",
        "access": ["runtime_offline", "test", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-45531-sxr-digitizer-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
        "notes": "Container: 17,235,418 bytes (ratio 0.280), byte-exact restoration verified 2026-12-05 as for DAQ 17592.",
    },
    "shot_45531.json.gz": {
        "role": "raw_acquisition",
        "shot": 45531,
        "diagnostic": "DAQ raw fields: equilibrium magnetics, 30 outboard fluctuation Mirnov coils (2 MHz / 500 kHz), Ip Rogowski, reference flux loop, diamagnetic flux, TF, filterscopes",
        "format": "gzip JSON {shot, fields{code: {type, data, t0, dt}}, pulse_datetime}, 117 fields",
        "lineage": "Partial raw archive: a byte-identical subset (117 of 191 fields) of FileDB raw/45531/vest_45531_daq_raw.json.gz (sha256 0fe273fc...) on every field it carries; lacks PF, barometry and EC fields (samples/45531/manifest.yaml raw_note). Self-describing t0/dt schema since 0ba223c0c.",
        "consumers": [
            "notebooks/fluctuation_diagnostics_analysis.ipynb cells 4, 6 (raw_source template fixture.parent/shot_{shot}.json.gz)",
            "notebooks/publication_figures.ipynb cell 24",
            "test/domains/machine_mapping/magnetics/test_toroidal_array_eras.py:158 (skips)",
            "vaft/data/samples/45531/manifest.yaml:16 raw_note (records its sha256)",
        ],
        "access": ["test", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-45531-daq-raw-partial-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
        "notes": "Not interchangeable with the complete FileDB dump or with a fresh SQL dump; publish these exact bytes under their own reference_id.",
    },
    "shot_44740.json.gz": {
        "role": "raw_acquisition",
        "shot": 44740,
        "diagnostic": "DAQ raw fields (192), including the 2 MHz outboard Mirnov channels",
        "format": "gzip JSON {shot, fields{code: {type, data, t0, dt}}, pulse_datetime}, 192 fields",
        "lineage": "Re-dumped from the VEST SQL database in 0ba223c0c (2026-08-29) to repair 52 channels whose fast timebase the older two-rate schema stretched eightfold; values verified bit-identical to the DB waveforms at dump time (vaft/data/README.md). No registered sample covers 44740.",
        "consumers": [
            "test/contracts/test_models_uncertainty.py:9 cwd-relative vaft/data/legacy/shot_{shot}.json.gz (fails; CORE gate)",
            "test/domains/machine_mapping/magnetics/test_mirnov_pipeline.py:37 cwd-relative template (fails)",
            "test/domains/machine_mapping/magnetics/test_impa_mapping.py:293 (skips)",
            "test/domains/machine_mapping/magnetics/test_toroidal_array_eras.py:158 (skips)",
            "notebooks/vest_raw_signal_sql_database.ipynb cells 2, 8, 11",
            "${VAFT_DATA_DIR}/legacy/shot_{shot}.json.gz template in workflow/automatic_pipeline_1_routine_data_processing/config.yaml:29 and samples/{39915,41524,41672}/source/pipeline-config.yaml:12 (raw.mode archive only; every config uses sql)",
        ],
        "access": ["test", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-44740-daq-raw-v2",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
        "notes": "A core-gate test reads it by a cwd-relative path, so #2331 must move that test to the resolver before #207 may remove it. v2 because the two-rate dump is v1 (history entry).",
    },
    "41514.h5": {
        "role": "processed_product",
        "shot": 41514,
        "diagnostic": "mapped ODS: dataset_description, em_coupling, equilibrium (13 slices, 'constraint equilibrium', EFIT code.parameters), magnetics, pf_active, pf_passive, tf, thomson_scattering (channels only), wall",
        "format": "HDF5 wrapper with one uint8 dataset 'h5image' (38,245,384 bytes) holding an OMAS HDF5 file (inner sha256 d68c3516...); data_entry user1/run 16",
        "lineage": "HSDS 'h5image' transport export of a VFIT-era (2024) VEST ODS; added 2024-09-27 (73a04b1a8, 'Initial commit for hsds save'), moved to legacy/ in 2619a4151. IDS comments name vfit_machine_description, vfit_pf_active_iter, vfit_tf, init_vest.",
        "consumers": [],
        "access": ["none"],
        "packaged": "repository_only",
        "publication": "not_distributed",
        "destination": "retire",
        "retention": "archive_or_retire",
        "status": "decided",
        "questions": ["Q1"],
        "sha256_policy": "pinned",
        "notes": "No reader in library, CLI, tests, notebooks or workflows, by literal, dynamic or glob path. vaft.database._local._native_image explicitly rejects 'h5image' files, so no local loader opens it today.",
    },
    "39915_bmp.txt": {
        "role": "processed_product",
        "shot": 39915,
        "diagnostic": "camera_visible (FAST camera GX-8, scene 14524, 2500 fps, 1024x1280)",
        "format": "text header of the MCF/BMP export (frame range 700-850, shutter, trigger)",
        "lineage": "Recording header that accompanies the 39915 frame export; added with the frames in f3f5ccc83 (2026-08-24).",
        "consumers": [
            "notebooks/fast_camera_video_analysis.ipynb cell 5 data_path('legacy/39915_bmp.txt') (no guard)",
        ],
        "access": ["notebook"],
        "packaged": "wheel_and_sdist (unintended: the legacy/*.txt package-data glob)",
        "publication": "public_release (Q2)",
        "destination": "release:vest-39915-camera-visible-frames-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
        "notes": "Metadata of the frame set; moves with it. Ships in the wheel only because pyproject/MANIFEST include legacy/*.txt; narrowing that glob to sql_table.txt is part of the move.",
    },
    "46051_NeTe.mat": {
        "role": "scientific_reference",
        "shot": 46051,
        "diagnostic": "thomson_scattering (fitted Ne/Te, 5 channels x 10 times)",
        "format": "MATLAB 5.0 MAT (PCWIN64, 2025-07-09)",
        "lineage": "Thomson fit product of the VEST TS analysis; input of the EFIT reference set and the consolidation case manifest (sha-pinned).",
        "consumers": [
            THOMSON_LOOKUP,
            "test/domains/machine_mapping/test_thomson_mat_resolve.py:20 (fails)",
            "test/data/consolidation/case_manifest.yaml:375 + test/domains/workflow/architecture_audit/test_consolidation_case_manifest.py:73 (exists + sha256)",
            "workflow/efit_reference_set/build_reference_set.py:114; test/data/efit_reference_set.json:309,338,344 + test/domains/workflow/efit_reference_set/test_efit_reference_set.py",
            "docs/_guide/Profiles.md:55",
        ],
        "access": ["runtime_offline", "test", "workflow"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-46051-thomson-ne-te-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2"],
        "sha256_policy": "pinned",
    },
    "NeTe_Shot39915_v9_rev.mat": {
        "role": "scientific_reference",
        "shot": 39915,
        "diagnostic": "thomson_scattering (poly1-5 Ne/Te with bounds, 10 times, chi2)",
        "format": "MATLAB 5.0 MAT (PCWIN64, 2023)",
        "lineage": "VEST Thomson analysis v9 (revised) for 39915; input of the EFIT reference set (39915 dual-arm) and the consolidation case manifest.",
        "consumers": [
            THOMSON_LOOKUP,
            "workflow/efit_diamagnetic_weight/thomson_pressure_check.py:85 (data_path('legacy') as Thomson root)",
            "workflow/efit_reference_set/build_reference_set.py:74; test/data/efit_reference_set.json:42,87,97",
            "test/data/consolidation/case_manifest.yaml:377 (exists + sha256)",
            "notebooks/verify_exist_shot_and_load.ipynb cell 10 (only if RUN_WORKFLOW)",
            "docs/_guide/Profiles.md:71",
        ],
        "access": ["runtime_offline", "test", "workflow", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-39915-thomson-v9rev-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2"],
        "sha256_policy": "pinned",
    },
    "CES_47514.mat": {
        "role": "scientific_reference",
        "shot": 47514,
        "diagnostic": "charge_exchange (CES: 10 LOS, Ti and velocity with errors)",
        "format": "MATLAB 5.0 MAT (PCWIN64, 2026-03-04)",
        "lineage": "CES fit product for 47514; pinned by the consolidation case manifest.",
        "consumers": [
            "vaft/machine_mapping/charge_exchange.py:307 only through an explicit/relative mat_file (default lookup is vaft/data/CES_{shot}.mat)",
            "notebooks/profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb cell 12",
            "test/data/consolidation/case_manifest.yaml:371 (exists + sha256)",
            "docs/_guide/Profiles.md:58,72 (the line-58 data_root example looks broken)",
        ],
        "access": ["runtime_explicit", "test", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-47514-ces-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2"],
        "sha256_policy": "pinned",
    },
    "IDS_47518.mat": {
        "role": "scientific_reference",
        "shot": 47518,
        "diagnostic": "charge_exchange (ion Doppler spectroscopy: 40 R positions x 4 times; Ti, velocity, emissivity)",
        "format": "MATLAB 5.0 MAT (PCWIN64, 2026-03-05)",
        "lineage": "IDS fit product for 47518; pinned by the consolidation case manifest.",
        "consumers": [
            "vaft/machine_mapping/charge_exchange.py:209 only through an explicit/relative mat_file",
            "notebooks/profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb cell 9",
            "test/data/consolidation/case_manifest.yaml:373 (exists + sha256)",
        ],
        "access": ["runtime_explicit", "test", "notebook"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-47518-ids-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2"],
        "sha256_policy": "pinned",
    },
    "47230_056789_LID_1_100.mat": {
        "role": "scientific_reference",
        "shot": 47230,
        "diagnostic": "interferometer, 94 GHz horizontal (5 chords), line-integrated density",
        "format": "MATLAB 5.0 MAT (posix, 2026-08-25), 100000 x 5, downsampled 1/100",
        "lineage": "Post-processed line-integrated density, downsampled 1/100; recorded as source_artifact (with sha256) in vaft/data/unified/vest_diagnostics/manifest.yaml.",
        "consumers": [
            "test/domains/machine_mapping/test_interferometer_mapping.py:299 require_repository_sample (fails)",
            "workflow/reference_validation/build_unified_diagnostics.py:217",
            "vaft/data/unified/vest_diagnostics/manifest.yaml:86 (source sha256, not re-hashed by a test)",
            "vaft/machine_mapping/interferometer.py:42 default lookup expects {shot}_056789_LID.mat, so this file is read only via an explicit mat_file",
        ],
        "access": ["runtime_explicit", "test", "workflow"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-47230-interferometer-lid-1-100-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
    },
    "47230_ALL_LID_1_100.mat": {
        "role": "scientific_reference",
        "shot": 47230,
        "diagnostic": "interferometer, 282 GHz vertical, line-integrated density",
        "format": "MATLAB 5.0 MAT (posix, 2026-08-25), 205000 x 1, downsampled 1/100",
        "lineage": "As 47230_056789_LID_1_100.mat.",
        "consumers": [
            "test/domains/machine_mapping/test_interferometer_mapping.py:307 require_repository_sample (fails)",
            "workflow/reference_validation/build_unified_diagnostics.py:218",
            "vaft/data/unified/vest_diagnostics/manifest.yaml:102 (source sha256)",
        ],
        "access": ["runtime_explicit", "test", "workflow"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-47230-interferometer-lid-1-100-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2", "Q3"],
        "sha256_policy": "pinned",
    },
    "langmuir_probes_42699.json.gz": {
        "role": "scientific_reference",
        "shot": 42699,
        "diagnostic": "langmuir_probes (mapped IDS, mid + upper triple probes)",
        "format": "gzip OMAS JSON {langmuir_probes: {embedded, ids_properties}}",
        "lineage": "Built by vaft.machine_mapping.langmuir_probes from shot 42699's SQL raw signals (#152, e14e7058c); source of the langmuir_probes part of the shipped unified diagnostics fixture.",
        "consumers": [
            "workflow/reference_validation/build_unified_diagnostics.py:169 (regenerates the unified fixture)",
            "vaft/data/unified/vest_diagnostics/manifest.yaml:118 (source sha256)",
        ],
        "access": ["workflow"],
        "packaged": "repository_only",
        "publication": "public_release (Q2)",
        "destination": "release:vest-42699-langmuir-probes-ids-v1",
        "retention": "migrate_release",
        "status": "proposed",
        "questions": ["Q2"],
        "sha256_policy": "pinned",
    },
    "sql_table.txt": {
        "role": "runtime_resource",
        "shot": None,
        "diagnostic": "VEST SQL archive field-name -> field-code lookup",
        "format": "single-line JSON object (text)",
        "lineage": "Snapshot of the VEST DAQ field table; c2b47e95 (2026-03) gained fields 259/260 in 460d5186a.",
        "consumers": [
            "vaft/database/raw.py:207 SQL_TABLE_PATH (vest_load_by_name)",
            "vaft/machine_mapping/raw_daq_sources.py:67 _daq_names",
            "test/domains/machine_mapping/magnetics/test_magnetics_registry.py:467",
            "notebooks/vest_raw_signal_sql_database.ipynb cell 6",
            "test/verify_dist.py REQUIRED_FILES",
        ],
        "access": ["runtime_offline", "test", "notebook"],
        "packaged": "wheel_and_sdist (required)",
        "publication": "machine_configuration",
        "destination": "git",
        "retention": "keep_in_git",
        "max_bytes": 50000,
        "status": "retained",
        "questions": [],
        "sha256_policy": "recorded",
    },
    "diagnostic-trigger-settings.yaml": {
        "role": "runtime_resource",
        "shot": None,
        "diagnostic": "effective diagnostic trigger settings by shot (DAQ clock, ms)",
        "format": "YAML (generated)",
        "lineage": "Generated by `python -m vaft.cli shotlog triggers` from the VEST ShotLog (#995); four earlier generations in history.",
        "consumers": [
            "vaft/machine_mapping/soft_x_rays.py:68 PACKAGED_TRIGGER_SETTINGS (missing -> warning, trigger-relative time)",
            "vaft/machine_mapping/hard_x_rays.py:54",
            "test/domains/machine_mapping/test_soft_x_rays_mapping.py, test/domains/machine_mapping/test_hard_x_rays_mapping.py",
            "test/verify_dist.py REQUIRED_FILES",
        ],
        "access": ["runtime_offline", "test"],
        "packaged": "wheel_and_sdist (required)",
        "publication": "machine_configuration",
        "destination": "git",
        "retention": "keep_in_git",
        "max_bytes": 1000000,
        "status": "retained",
        "questions": [],
        "sha256_policy": "recorded",
    },
    "langmuir_probe_positions.csv": {
        "role": "runtime_resource",
        "shot": None,
        "diagnostic": "langmuir_probes: measured mid/upper triple-probe radial positions by shot",
        "format": "CSV (shot, mid TP position[m], upper TP position[m])",
        "lineage": "VEST shot-log table (#152).",
        "consumers": [
            "vaft/machine_mapping/langmuir_probes.py:453 DEFAULT_POSITION_CSV (every langmuir_probes() call)",
            "test/domains/machine_mapping/test_langmuir_probes_issue152.py:645, test/architecture/packaging/test_packaging_issue45.py, test/verify_dist.py",
        ],
        "access": ["runtime_offline", "test"],
        "packaged": "wheel_and_sdist (package-data; allow-listed in verify_dist.py, asserted by test_packaging_issue45.py)",
        "publication": "machine_configuration",
        "destination": "git",
        "retention": "keep_in_git",
        "max_bytes": 100000,
        "status": "retained",
        "questions": [],
        "sha256_policy": "recorded",
    },
    "sxr_te_ratio_be_al.csv": {
        "role": "runtime_resource",
        "shot": None,
        "diagnostic": "soft_x_rays two-filter (Be/Al) ratio -> Te calibration",
        "format": "CSV (te [eV], ratio)",
        "lineage": "VEST SXR Viewer ratio.csv (2024-11-22), packaged in c0b9091b3.",
        "consumers": [
            "vaft/process/soft_x_rays.py:55 TE_RATIO_TABLE (load_te_ratio_calibration)",
            "test/domains/process/test_sxr_processing.py:249, test/architecture/packaging/test_packaging_issue45.py, test/verify_dist.py",
            "notebooks/soft_x_ray_signal_analysis.ipynb cells 15, 21; tutorial/04 cell 46",
        ],
        "access": ["runtime_offline", "test", "notebook"],
        "packaged": "wheel_and_sdist (package-data; allow-listed in verify_dist.py, asserted by test_packaging_issue45.py)",
        "publication": "calibration_table",
        "destination": "git",
        "retention": "keep_in_git",
        "max_bytes": 10000,
        "status": "retained",
        "questions": [],
        "sha256_policy": "recorded",
    },
}

PNG_TEMPLATE: dict[str, Any] = {
    "role": "processed_product",
    "shot": 39915,
    "diagnostic": "camera_visible (FAST camera GX-8, scene 14524)",
    "format": "PNG, 1024x1280, 8-bit grayscale",
    "lineage": "Time-labelled frame export of the 39915 FAST-camera recording, restricted once to the valid (non-dark) interval 305.2-331.2 ms (f3f5ccc83, 2026-08-24). The raw recording is the MCF on the camera archive.",
    "consumers": "same_as:39915_305.2_ms.png",
    "access": ["runtime_offline", "test", "notebook"],
    "packaged": "repository_only",
    "publication": "public_release (Q2)",
    "destination": "release:vest-39915-camera-visible-frames-v1",
    "retention": "migrate_release",
    "status": "proposed",
    "questions": ["Q2", "Q3"],
    "sha256_policy": "pinned",
}

HISTORY_NOTES: dict[str, dict[str, Any]] = {
    "shot_44740.json.gz": {
        "lineage": "Older two-rate schema ('fast'/'slow' only): every fast channel reconstructed at 250 kHz, which stretched the 2 MHz outboard-Mirnov timebase eightfold. Superseded by the 0ba223c0c re-dump.",
        "proposal": "retire, no archive (Q5 decided): defective fast timebase, superseded by a re-dump of the same SQL record",
        "questions": ["Q5"],
        "purge_candidate": True,
    },
    "shot_45531.json.gz": {
        "lineage": "Older two-rate schema, same 117 fields; superseded by the 0ba223c0c re-dump.",
        "proposal": "retire, no archive (Q5 decided): defective fast timebase, superseded by the re-dump",
        "questions": ["Q5"],
        "purge_candidate": True,
    },
    "sql_table.txt": {
        "lineage": "Before fields 259/260 were added.",
        "proposal": "keep in history (8 kB text; no purge benefit)",
        "questions": [],
        "purge_candidate": False,
    },
    "diagnostic-trigger-settings.yaml": {
        "lineage": "Earlier ShotLog-derived generations (#995 port and its review, the 2026-08 VFIT table).",
        "proposal": "keep in history (text, deltas well; regenerable from the ShotLog)",
        "questions": [],
        "purge_candidate": False,
    },
}

PROPOSED_REFERENCES: list[dict[str, Any]] = [
    {
        "reference_id": "vest-45531-sxr-digitizer-v1",
        "kind": "raw_acquisition",
        "shot": 45531,
        "assets": ["digitizer_17592_45531.h5", "digitizer_22577_45531.h5"],
        "form": "#1186 lossless digitizer container (vaft.database.digitizer_hdf5), one per DAQ; containers only, the CSVs are not published (Q6 decided)",
        "restoration": "verify_container(asset, expected_sha256=<original CSV sha256 below>) regenerates the CSV byte for byte; restore_csv() writes it",
        "pins": "lock: container size + SHA-256 (fixed at packing time); manifest: original CSV size + SHA-256 (unchanged from samples/45531 sxr_sources)",
        "replaces": ["digitizer_17592_45531.csv", "digitizer_22577_45531.csv"],
        # The containers are not in the tree: their bytes are the FileDB copies,
        # packed 2026-10-30; the release lock records exactly these.
        "containers": [
            {
                "asset": "digitizer_17592_45531.h5",
                "size": 12399959,
                "sha256": "2c12b1d0c3ee3778d9b0d55aa2124b62de7bf536a177e52b4a52f60fe9140c16",
                "source": f"{FILEDB}/legacy/soft_x_rays/45531/digitizer_17592_45531.h5",
                "restores": "digitizer_17592_45531.csv",
                "restores_size": 40954553,
                "restores_sha256": "294e0cbab17625f616ff8d6ad6bef7536e071f36ef3b9e85a0a7e1d828601ac1",
            },
            {
                "asset": "digitizer_22577_45531.h5",
                "size": 17235418,
                "sha256": "a4b83010390294b3eeac82b95a8d19fb3493451b8cade8f07f8fcd5961e7ac47",
                "source": f"{FILEDB}/legacy/soft_x_rays/45531/digitizer_22577_45531.h5",
                "restores": "digitizer_22577_45531.csv",
                "restores_size": 61657607,
                "restores_sha256": "71475948c4035946d535370c1b2d7db989166bc4f212123838bddb0f7221cdf7",
            },
        ],
    },
    {
        "reference_id": "vest-45531-daq-raw-partial-v1",
        "kind": "raw_acquisition",
        "shot": 45531,
        "assets": ["shot_45531.json.gz"],
        "form": "bytes as committed",
        "restoration": "identity (asset SHA-256 = current file SHA-256)",
        "pins": "lock: size + SHA-256; manifest: field subset of FileDB raw dump 0fe273fc...",
        "replaces": ["shot_45531.json.gz"],
    },
    {
        "reference_id": "vest-44740-daq-raw-v2",
        "kind": "raw_acquisition",
        "shot": 44740,
        "assets": ["shot_44740.json.gz"],
        "form": "bytes as committed",
        "restoration": "identity",
        "pins": "lock: size + SHA-256",
        "replaces": ["shot_44740.json.gz"],
    },
    {
        "reference_id": "vest-39915-camera-visible-frames-v1",
        "kind": "processed_product",
        "shot": 39915,
        "assets": ["66 x 39915_<t>_ms.png", "39915_bmp.txt"],
        "form": "bytes as committed, one asset per file (no archive format introduced)",
        "restoration": "identity",
        "pins": "lock: size + SHA-256 per file",
        "replaces": ["39915_*_ms.png", "39915_bmp.txt"],
    },
    {
        "reference_id": "vest-47230-interferometer-lid-1-100-v1",
        "kind": "scientific_reference",
        "shot": 47230,
        "assets": ["47230_056789_LID_1_100.mat", "47230_ALL_LID_1_100.mat"],
        "form": "bytes as committed",
        "restoration": "identity; source_artifact sha256 in unified/vest_diagnostics/manifest.yaml must still match",
        "pins": "lock: size + SHA-256",
        "replaces": ["47230_056789_LID_1_100.mat", "47230_ALL_LID_1_100.mat"],
    },
    {
        "reference_id": "vest-42699-langmuir-probes-ids-v1",
        "kind": "scientific_reference",
        "shot": 42699,
        "assets": ["langmuir_probes_42699.json.gz"],
        "form": "bytes as committed",
        "restoration": "identity; source sha256 in unified/vest_diagnostics/manifest.yaml",
        "pins": "lock: size + SHA-256",
        "replaces": ["langmuir_probes_42699.json.gz"],
    },
    {
        "reference_id": "vest-39915-thomson-v9rev-v1",
        "kind": "scientific_reference",
        "shot": 39915,
        "assets": ["NeTe_Shot39915_v9_rev.mat"],
        "form": "bytes as committed",
        "restoration": "identity; case_manifest and efit_reference_set pins unchanged",
        "pins": "lock: size + SHA-256",
        "replaces": ["NeTe_Shot39915_v9_rev.mat"],
    },
    {
        "reference_id": "vest-46051-thomson-ne-te-v1",
        "kind": "scientific_reference",
        "shot": 46051,
        "assets": ["46051_NeTe.mat"],
        "form": "bytes as committed",
        "restoration": "identity",
        "pins": "lock: size + SHA-256",
        "replaces": ["46051_NeTe.mat"],
    },
    {
        "reference_id": "vest-47514-ces-v1",
        "kind": "scientific_reference",
        "shot": 47514,
        "assets": ["CES_47514.mat"],
        "form": "bytes as committed",
        "restoration": "identity",
        "pins": "lock: size + SHA-256",
        "replaces": ["CES_47514.mat"],
    },
    {
        "reference_id": "vest-47518-ids-v1",
        "kind": "scientific_reference",
        "shot": 47518,
        "assets": ["IDS_47518.mat"],
        "form": "bytes as committed",
        "restoration": "identity",
        "pins": "lock: size + SHA-256",
        "replaces": ["IDS_47518.mat"],
    },
]

OWNER_QUESTIONS: list[dict[str, str]] = [
    {
        "id": "Q1",
        "subject": "41514.h5",
        "question": "Archive the 2024 VFIT-era HSDS image of 41514 (run 16) as a historical reference (archive:vest-41514-vfit-ods-run16-v1), or retire it with a recorded reason? It has no reader, no local loader opens h5image files, and it predates every registered 41514-era product. Is the same run held in HSDS or FileDB?",
        "recommendation": "archive (default of storage_policy section 4.2) unless the owner confirms an independent copy and no scientific use",
        "status": "decided",
        "decision": "retire without an archive; reason: no reader, no loader opens h5image files, and the VFIT-era run is superseded by the registered 41514-era products. #207 removes it and records this reason (2026-12-06, owner in the #2598 session)",
    },
    {
        "id": "Q2",
        "subject": "publication rights",
        "question": "Are the VEST raw DAQ records (44740, the 45531 subset), the 45531 SXR digitizer records, the 39915 camera frames and the fitted Thomson/CES/IDS/interferometer/Langmuir products cleared for public GitHub Release distribution, under the same authorization as samples-v1 (which already lists vest_39915_daq_raw.json.gz)? Anything restricted stays in authorized storage with an explicit access contract.",
        "recommendation": "decide per reference_id before any upload",
        "status": "decided",
        "decision": "all ten proposed references are cleared for public distribution on the samples-v1 Release (2026-12-06, owner via the #2304 supervisor; #2598 comment 7448501757)",
    },
    {
        "id": "Q3",
        "subject": "independent archive",
        "question": "Confirm an authoritative copy outside Git for each: FileDB legacy/sxr for 45531 (or its #1186 container), FileDB raw/44740 and raw/45531, the 39915 camera MCF (scene 14524), the 47230 interferometer source, and the originals of the MAT products. A Release asset is a distribution snapshot, not the sole copy.",
        "recommendation": "check on vestserver before #207 purges anything",
        "status": "decided",
        "decision": "resolved by copies on vestserver /srv/vest.filedb, each directory with a VAFT_REFERENCE_COPY.json; every leaving file names its copy in filedb_copy (2026-12-06, owner via the #2304 supervisor; #2598 comments 7448437591 and 7448501757)",
    },
    {
        "id": "Q4",
        "subject": "four small MAT profile products (19 kB)",
        "question": "Publish NeTe_Shot39915_v9_rev.mat, 46051_NeTe.mat, CES_47514.mat and IDS_47518.mat as per-shot Release references, or move them to test/data under the minimal-fixture exception? They are complete fit products (not extracts), pinned by the EFIT reference set and the consolidation case manifest, and thomson_scattering finds two of them by default.",
        "recommendation": "Release (complete products, not extracts); the size alone does not qualify them as fixtures",
        "status": "decided",
        "decision": "Release references (per-shot reference_ids above), not test/data fixtures (2026-12-06, owner via the #2304 supervisor; recorded on #2602 and #2598)",
    },
    {
        "id": "Q5",
        "subject": "superseded two-rate raw archives in history",
        "question": "Retire the pre-0ba223c0c shot_44740/shot_45531 blobs (13.4 + 8.2 MB, defective fast timebase, superseded by re-dumps of the same SQL records), or archive them?",
        "recommendation": "retire with this reason recorded on #207",
        "status": "decided",
        "decision": "retire both superseded blobs with the recorded reason; no archive (2026-12-06, owner via the #2304 supervisor; recorded on #2602 and #2598)",
    },
    {
        "id": "Q6",
        "subject": "45531 digitizer distribution form",
        "question": "Publish only the #1186 lossless containers (29.6 MB instead of 102.6 MB; byte-exact CSV restoration verified), or the original CSVs too?",
        "recommendation": "containers only; the manifest keeps the original CSV SHA-256 and the restoration check",
        "status": "decided",
        "decision": "containers only; the manifest keeps the original CSV SHA-256 and the restoration check (2026-12-06, owner via the #2304 supervisor; recorded on #2602 and #2598)",
    },
]


# --------------------------------------------------------------------------- plumbing
def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
    ).stdout


def blob_bytes(oid: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", oid], check=True, capture_output=True
    ).stdout


REFS = ("--branches", "--tags", "--remotes")


def first_commits(oids: set[str]) -> dict[str, str]:
    """Oldest commit (full hash and date) that introduces each blob, in one pass."""
    out = subprocess.run(
        ["git", "-C", str(ROOT), "log", *REFS, "--reverse", "--no-renames", "--raw",
         "--no-abbrev", "--format=C %H %ad", "--date=short"],
        check=True, capture_output=True, text=True,
    ).stdout
    found: dict[str, str] = {}
    commit = ""
    for line in out.splitlines():
        if line.startswith("C "):
            commit = line[2:]
        elif line.startswith(":"):
            new = line.split()[3]
            if new in oids and new not in found:
                found[new] = commit
    return found


def history_blobs() -> list[tuple[str, str, int, int]]:
    """(blob, path, size, packed size) of every version under the legacy directory."""
    listing = git("rev-list", "--objects", *REFS, "--", LEGACY)
    pairs = {}
    for line in listing.splitlines():
        oid, _, name = line.partition(" ")
        if name.startswith(f"{LEGACY}/"):
            pairs.setdefault(oid, name)
    checked = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize) %(objectsize:disk)"],
        input="\n".join(pairs), check=True, capture_output=True, text=True,
    ).stdout
    out = []
    for line in checked.splitlines():
        oid, kind, size, disk = line.split()
        if kind == "blob":
            out.append((oid, pairs[oid], int(size), int(disk)))
    return sorted(out, key=lambda item: (item[1], item[0]))


def curated(name: str) -> dict[str, Any]:
    if name in CURATED:
        entry = dict(CURATED[name])
    elif name.startswith("39915_") and name.endswith("_ms.png"):
        entry = dict(PNG_TEMPLATE)
        if name == "39915_305.2_ms.png":
            entry["consumers"] = PNG_CONSUMERS
    else:
        entry = {"role": "unknown", "retention": "archive_or_retire", "status": "owner_question"}
    return entry


def filedb_copy(name: str) -> dict[str, str] | None:
    """Where the independent copy of a leaving file is, and how it relates (Q3)."""
    copies = f"{FILEDB}/legacy/_reference_copies"
    same = "byte_identical"
    if name.startswith("39915_") and (name.endswith("_ms.png") or name == "39915_bmp.txt"):
        return {"path": f"{copies}/camera_visible/39915/{name}", "form": same}
    fixed = {
        "47230_056789_LID_1_100.mat": f"{FILEDB}/legacy/interferometer/47230/",
        "47230_ALL_LID_1_100.mat": f"{FILEDB}/legacy/interferometer/47230/",
        "NeTe_Shot39915_v9_rev.mat": f"{FILEDB}/legacy/thomson/39915/",
        "46051_NeTe.mat": f"{FILEDB}/legacy/thomson/46051/",
        "CES_47514.mat": f"{FILEDB}/legacy/ces/47514/",
        "IDS_47518.mat": f"{FILEDB}/legacy/ces/47518/",
        "langmuir_probes_42699.json.gz": f"{copies}/langmuir_probes/42699/",
    }
    if name in fixed:
        return {"path": fixed[name] + name, "form": same}
    if name.startswith("digitizer_") and name.endswith("_45531.csv"):
        return {
            "path": f"{FILEDB}/legacy/soft_x_rays/45531/{name[:-4]}.h5",
            "form": "lossless_container (verify_container restores this CSV byte for byte)",
        }
    if name == "shot_44740.json.gz":
        return {
            "path": f"{FILEDB}/raw/44740/vest_44740_daq_raw.json.gz",
            "form": "content_identical (same decompressed SHA-256; the gzip header differs)",
        }
    if name == "shot_45531.json.gz":
        return {
            "path": f"{FILEDB}/raw/45531/vest_45531_daq_raw.json.gz",
            "form": "superset (the complete dump; this file is a byte-identical field subset)",
        }
    return None


def build() -> dict[str, Any]:
    tracked = sorted(git("ls-files", "--", LEGACY).split())
    head = {}
    for line in git("ls-tree", "-r", "HEAD", "--", LEGACY).splitlines():
        meta, name = line.split("\t")
        head[name] = meta.split()[2]
    blobs = history_blobs()
    packed = {oid: disk for oid, _, _, disk in blobs}
    firsts = first_commits({oid for oid, *_ in blobs} | set(head.values()))

    files = []
    for rel in tracked:
        path = ROOT / rel
        data = path.read_bytes()
        name = Path(rel).name
        oid = head.get(rel, "")
        entry = {
            "path": rel,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob": oid,
            "packed_bytes": packed.get(oid),
            "first_commit": firsts.get(oid, ""),
        }
        entry.update(curated(name))
        if entry["retention"] == "migrate_release":
            copy = filedb_copy(name)
            if copy is None:
                raise SystemExit(f"{rel} leaves Git but names no FileDB copy (Q3)")
            entry["filedb_copy"] = copy
        files.append(entry)

    current = {e["git_blob"] for e in files}
    history = []
    for oid, rel, size, disk in blobs:
        if oid in current:
            continue
        note = HISTORY_NOTES.get(Path(rel).name, {})
        history.append({
            "path": rel,
            "git_blob": oid,
            "size": size,
            "packed_bytes": disk,
            "sha256": hashlib.sha256(blob_bytes(oid)).hexdigest(),
            "first_commit": firsts.get(oid, ""),
            "retention": "history_only",
            **note,
        })

    def total(entries, key="packed_bytes", pred=lambda e: True):
        return sum(e.get(key) or 0 for e in entries if pred(e))

    moving = lambda e: e["retention"] != "keep_in_git"  # noqa: E731
    summary = {
        "tree_files": len(files),
        "tree_bytes": total(files, "size"),
        "retained_files": sum(not moving(e) for e in files),
        "retained_bytes": total(files, "size", lambda e: not moving(e)),
        "leaving_files": sum(moving(e) for e in files),
        "leaving_bytes": total(files, "size", moving),
        "history_blobs": len(blobs),
        "history_packed_bytes": sum(d for *_, d in blobs),
        "purge_candidate_packed_bytes": total(files, pred=moving)
        + total(history, pred=lambda e: e.get("purge_candidate")),
        "by_role": {},
    }
    for entry in files:
        role = summary["by_role"].setdefault(entry["role"], {"files": 0, "bytes": 0})
        role["files"] += 1
        role["bytes"] += entry["size"]

    return {
        "_comment": [
            "Generated by `python workflow/data_asset_audit/legacy_registry.py`; do not edit by hand.",
            "The classification is curated in that script; size, SHA-256, Git blob and first commit are read from Git.",
            "Read by test/domains/workflow/data_asset_audit/test_legacy_registry.py and by the legacy rule of workflow/data_asset_audit/footprint_guard.py (#207).",
        ],
        "schema_version": 1,
        "issue": "https://github.com/VEST-Tokamak/vaft/issues/2598",
        "generator": "python workflow/data_asset_audit/legacy_registry.py",
        "policy": "docs/architecture/data_assets/storage_policy.md#10-repository-legacy-directory",
        "directory": LEGACY,
        "release_tag": RELEASE_TAG,
        "vocabularies": VOCABULARIES,
        "limits": LIMITS,
        "summary": summary,
        "owner_questions": OWNER_QUESTIONS,
        "proposed_references": PROPOSED_REFERENCES,
        "files": files,
        "history": history,
    }


def dump(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed registry is stale")
    args = parser.parse_args(argv)
    text = dump(build())
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT.relative_to(ROOT)} is stale; rerun without --check", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
