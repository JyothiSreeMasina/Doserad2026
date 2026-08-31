# DoseRAD2026 — Beam-Conditioned 3D U-Net Dose Prediction

Submission code for the [DoseRAD2026 Grand Challenge](https://doserad2026.grand-challenge.org/)
(real-time photon and proton dose calculation on CT and MRI), covering all four
challenge tasks with one shared architecture:

| Task | Beam | Imaging | Container | Config |
|------|------|---------|-----------|--------|
| Photon / CT | Photon (VMAT/IMRT) | CT | [`docker/`](docker/) | [`configs/task1_photon_ct.yaml`](configs/task1_photon_ct.yaml) |
| Photon / MR | Photon (VMAT/IMRT) | MRI | [`docker_task2_photon_mr/`](docker_task2_photon_mr/) | [`configs/task2_photon_mr.yaml`](configs/task2_photon_mr.yaml) |
| Proton / CT | Proton (PBS) | CT | [`docker_task3_proton_ct/`](docker_task3_proton_ct/) | [`configs/task3_proton_ct.yaml`](configs/task3_proton_ct.yaml) |
| Proton / MR | Proton (PBS) | MRI | [`docker_task4_proton_mr/`](docker_task4_proton_mr/) | [`configs/task4_proton_mr.yaml`](configs/task4_proton_mr.yaml) |

Each task predicts a 3D radiation dose distribution (Geant4 Monte Carlo ground
truth) directly from a patient CT or MRI volume plus one beam's delivery
parameters, in place of running a full Monte Carlo simulation.

Full write-ups (architecture, training, debugging findings, evaluation) are in
[`paper/`](paper/) as LNCS-format reports, one per task:
[photon/CT](paper/photon_dose_ct_lncs.pdf) ·
[photon/MR](paper/photon_dose_mr_lncs.pdf) ·
[proton/CT](paper/proton_dose_ct_lncs.pdf) ·
[proton/MR](paper/proton_dose_mr_lncs.pdf).
A plain-language summary of all four pieces of work is in
[`paper/project_work_draft.md`](paper/project_work_draft.md).

## Approach

All four tasks share one 3D U-Net (5-level encoder/decoder,
16–32–64–128–256 channels, two residual units per block, ~4.8M parameters,
built on [MONAI](https://monai.io/)'s `UNet`). The network takes a two-channel
input — the normalized imaging volume and a beam-conditioning mask — and
predicts a single-channel dose volume of the same size. What changes per task
is only:

- **Imaging preprocessing** — CT: Hounsfield-unit clipping and a
  fixed-threshold body mask. MRI: per-volume 99th-percentile normalization
  (no absolute intensity scale exists across MR scans) and an empirically
  chosen intensity-threshold body mask.
- **Beam encoder** — Photon: GPU ray tracing of the MLC aperture from gantry
  angle, isocenter, and leaf positions (`src/data/beam_encoder.py`,
  `PhotonBeamEncoder`). Proton: an analytic pencil-beam-scanning encoder built
  from the Bragg-Kleeman range relation, Bortfeld range straggling, and the
  Highland multiple-Coulomb-scattering formula, with an optional
  water-equivalent-path-length (WEPL) correction that samples CT/MR-derived
  stopping power along the beamlet axis (`ProtonBeamEncoder`, same file).

Training uses a composite loss — masked high-dose MAE aligned with the
challenge's own primary metric, plus body-masked and outside-body-masked L1
regularizers — optimized with AdamW and cosine annealing under mixed
precision (`src/training/`). Evaluation reproduces four of the challenge's
five official metrics locally (`src/evaluation/metrics.py`): Masked MAE, IDD
curve distance, Stratified Plan MAE, and 3D local Gamma Index; the DVH-based
clinical score needs RTSTRUCT data not available outside the platform itself.

## Repository layout

```
src/                    Shared library: data pipeline, beam encoders, model, losses, training loop, evaluation metrics
scripts/                train.py, inference.py, evaluate_cloud.py, download_data.py, explore_data.py
configs/                One YAML per task (+ fine-tune variants), declaring beam type, imaging modality, and hyperparameters
docker/                 Task 1 (photon/CT) Grand Challenge submission container
docker_task2_photon_mr/ Task 2 (photon/MR) submission container
docker_task3_proton_ct/ Task 3 (proton/CT) submission container
docker_task4_proton_mr/ Task 4 (proton/MR) submission container
paper/                  LNCS algorithm-description reports (one per task) and a plain-language project summary
checkpoints/            Per-task training checkpoints (git-ignored — see Weights below)
```

`src/training/trainer.py` and `src/evaluation/evaluate.py` pick the correct
preprocessing transform and beam encoder generically from each config's
declared `beam_type` and `modality`, so adding a task is a config change, not
new code — that is how the proton/MR task was assembled directly from the
proton/CT and photon/MR work with zero new source files.

## Reproducing a result

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training data (75 patients, CT + MRI + beam JSON + Geant4 beam-level dose,
released by the challenge organizers) is not included in this repository —
see `scripts/download_data.py` and the
[dataset on Zenodo](https://doi.org/10.5281/zenodo.19347848).

**Train:**
```bash
python scripts/train.py --config configs/task1_photon_ct.yaml
```

**Evaluate against local held-out patients:**
```bash
python scripts/evaluate_cloud.py --config configs/task1_photon_ct.yaml --checkpoint checkpoints/task1_photon_ct/best.pt
```

**Build and run the submission container** (per task, from the repo root):
```bash
docker build --platform=linux/amd64 -f docker/Dockerfile -t doserad2026_task1_photon_ct .
docker_task1_photon_ct/do_test_run.sh   # health check + one /invoke call against test fixtures
```
The other three tasks follow the same pattern from their own
`docker_task{2,3,4}_*/` directory (each has its own `do_build.sh`,
`do_save.sh`, `do_test_run.sh`). Every container implements the platform's
required `/health` + `/invoke` HTTP API and the documented 10-slot batched
image/metadata I/O contract.

## Weights

Trained checkpoints are not tracked in this repository (`checkpoints/` and
`docker*/model/` are git-ignored) — they are uploaded to the Grand Challenge
platform separately from the container image, per the platform's own
`model.tar.gz` upload mechanism. Per the challenge rules, the top teams'
code **and weights** will be made available here on request/award, consistent
with the challenge's open-source requirement.

## License

CC BY-NC 4.0, matching the DoseRAD2026 dataset license (research/education
use only, non-commercial, attribution required).
