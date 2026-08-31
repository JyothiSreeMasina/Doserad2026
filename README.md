# DoseRAD2026 — Photon Dose Prediction on CT

Submission code for the photon/CT task of the
[DoseRAD2026 Grand Challenge](https://doserad2026.grand-challenge.org/):
predicting a 3D radiation dose distribution (Geant4 Monte Carlo ground
truth) directly from a patient CT volume and one VMAT control point's beam
geometry, in place of running a full Monte Carlo simulation.

The full write-up — architecture, training, and a debugging episode where a
model that looked healthy on its training metric was quietly leaking dose
outside the patient's body — is the companion LNCS report, [*A
Beam-Conditioned 3D U-Net for Photon Dose Prediction on
CT*](https://github.com/JyothiSreeMasina/Doserad2026/blob/main/paper/photon_dose_ct_lncs.pdf),
in the [main project repository](https://github.com/JyothiSreeMasina/Doserad2026),
which also holds this team's other three DoseRAD2026 reports.

## Approach

A 3D U-Net (5-level encoder/decoder, 16–32–64–128–256 channels, two residual
units per block, ~4.8M parameters, built on [MONAI](https://monai.io/)'s
`UNet`) takes a two-channel input — a normalized CT volume and a ray-traced
beam-path mask — and predicts a single-channel dose volume. The beam mask
comes from GPU ray tracing of the MLC aperture from gantry angle, isocenter,
and leaf positions (`PhotonBeamEncoder` in `src/data/beam_encoder.py`),
concatenated onto the CT volume as a second input channel before the first
convolution. This architecture and beam encoder are shared, unmodified,
across this team's photon/MR submission; only the imaging preprocessing
differs there.

Training uses a masked high-dose MAE term aligned with the challenge's own
scoring metric, plus body-masked and outside-body-masked L1 regularizers
(`src/training/losses.py`) — the latter added after finding that dose
predicted outside the patient's body was going completely unpenalized by
the original loss, invisible to Masked MAE but damaging to two of the
challenge's other metrics (see the paper's Section 3 for the full
investigation). Optimized with AdamW and cosine annealing under mixed
precision (`src/training/trainer.py`).

## Layout

```
src/                Data pipeline, beam encoder, model, losses, training loop, evaluation metrics
configs/             Training config (+ fine-tune variants) — beam type, modality, hyperparameters
docker/              Grand Challenge /health + /invoke submission server (app.py, process.py)
Dockerfile           Container build (root-level, for Grand Challenge's repo-linked build)
```

## Reproducing

```bash
pip install -r requirements.txt
```

The `src/` package here is the same training/evaluation library used across
this team's four DoseRAD2026 submissions; the training entry point
(`scripts/train.py`) and evaluation harness (`scripts/evaluate_cloud.py`)
live in the [main project repository](https://github.com/JyothiSreeMasina/Doserad2026),
run against `configs/task1_photon_ct.yaml` from this repo.

Training data (75 patients, CT + beam JSON + Geant4 control-point-level
dose) is released by the challenge organizers on
[Zenodo](https://doi.org/10.5281/zenodo.19347848) and is not included here.

**Build and run the submission container:**
```bash
docker build --platform=linux/amd64 -f Dockerfile -t doserad2026_task1_photon_ct .
```
The container implements the platform's required `/health` + `/invoke` HTTP
API and the documented 10-slot batched image/metadata I/O contract.

## Weights

Trained checkpoints are not tracked in this repository. The one actually
submitted and scored is uploaded to the Grand Challenge platform separately
from the container image, per the platform's own `model.tar.gz` mechanism.

## License

CC BY-NC 4.0, matching the DoseRAD2026 dataset license.
