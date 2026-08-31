# DoseRAD2026 — project draft

## Overview

Four pieces of work, all built around the same idea: a beam-conditioned 3D U-Net that predicts radiotherapy dose directly from patient imaging and beam geometry, standing in for a full Monte Carlo simulation. The four pieces split along two axes — photon vs. proton beams, and CT vs. MRI imaging — and each one reused as much of the others as it could.

- Photon dose prediction on CT
- Photon dose prediction on MRI
- Proton dose prediction on CT
- Proton dose prediction on MRI

## Photon dose prediction on CT

This was the foundation. A 3D U-Net (five levels, 16–32–64–128–256 channels, two residual units per block, about 4.8M parameters) takes a CT volume and a beam-path mask as two input channels and predicts a dose volume. The beam mask comes from ray tracing a control point's gantry angle, isocenter, and MLC leaf positions onto the imaging grid — done once per patient on a shared coordinate grid rather than rebuilt every sample, which gave roughly a 78x speedup over the naive version and mattered a lot for staying inside the per-beam inference budget later.

Training uses a masked high-dose MAE aligned with the challenge's own scoring metric, plus a body-masked L1 regularizer, optimized with AdamW and cosine annealing under mixed precision.

The interesting part of this work was a debugging episode. The first full run scored fine on Masked MAE (9.5%) but badly on two other metrics — IDD curve distance was 126.5 against an expected range around 0.01–1, and Gamma pass rate was 1.3%. The loss function never looked at anything outside the patient's body, so the model had no reason to keep that region clean. Checked that against real ground truth before touching any code — dose outside the body should be about 1e-8, five or six orders of magnitude below typical in-body dose, so any leakage there was a genuine defect, not a property of the data. Added a third loss term penalizing exactly that region and fine-tuned from the best pre-fix checkpoint. IDD curve distance dropped to 0.56 (about 225x better), Gamma pass rate rose to 3.3%, Masked MAE barely moved — exactly what you'd expect from a fix targeting a blind spot in the training metric.

Packaged into a Docker container implementing the challenge's `/health` + `/invoke` API, tested end-to-end against real patient input, running at about 0.16s per control point — roughly 6x inside the 1-second budget.

## Photon dose prediction on MRI

Same architecture, same beam encoder, same loss, same optimizer — the only thing that changed was preprocessing. MRI has no fixed intensity calibration the way CT has Hounsfield units, so each volume gets normalized against its own 99th-percentile intensity rather than a global range (measured that percentile across real patients — it varies roughly 170–409, confirming a fixed range wouldn't have worked). Body masking uses an empirically chosen intensity threshold, checked against a CT-derived reference mask on patients where both modalities were available (about 0.87 mean IoU, versus 0.68 for an unsupervised Otsu threshold).

Because the out-of-body loss fix from the CT work lives in shared code, it applied here automatically with zero MR-specific changes needed.

Result: best checkpoint landed at the very first epoch, with validation loss degrading in every epoch after that while training loss kept improving — a clean overfitting signature, caught by comparing the two curves rather than trusting training loss alone. At that checkpoint: Masked MAE 10.3%, IDD curve distance 4.32, Stratified Plan MAE 9.2%, Gamma pass rate 3.1% — in the same range as the CT work, a bit behind it, plausibly because of the much shorter effective training rather than anything inherently harder about MRI.

Container tested end-to-end, one aggregate `/invoke` timing (1.94s) rather than a clean per-control-point number — flagged as an open gap rather than assumed fine by analogy to the CT work.

## Proton dose prediction on CT

Proton pencil-beam scanning delivers dose as many narrow, mono-energetic beamlets rather than one broad field, so there's no MLC-aperture analogue to ray-trace. Built an analytic beamlet encoder from first-principles physics instead: range from the Bragg-Kleeman relation, range straggling from Bortfeld's mono-energetic approximation, lateral spread from the Highland multiple-Coulomb-scattering formula. Same U-Net, same conditioning mechanism, applied at a finer, patient-specific grid (176×512×512 at 1×1×3mm) to match proton's dose grid.

That larger grid immediately broke an assumption that had been fine at photon's scale: caching one coordinate-grid tensor per patient ballooned to about 37GB across the training set and crashed training with an out-of-memory error partway through the first epoch. Fixed by recognizing the coordinate grid itself doesn't depend on which patient it's for — only the isocenter offset does, a tiny (3,) tensor — so refactored to one shared grid plus a cheap per-patient offset.

The real submission (an epoch-6 checkpoint, trained without any tissue-density correction to beam range — pure water-only assumption) went out and got scored. The metric breakdown was telling: IDD curve distance was disproportionately worse (roughly 320x the leading entry) than overall Beam MAE (about 9x) — pointing squarely at systematic Bragg-peak mispositioning, consistent with the water-only assumption.

Went back and found a real bug in a water-equivalent-path-length correction that had been implemented but never fully validated: for beamlets exiting near the patient surface, a bad fallback clamped to a fixed ~349mm jump unrelated to actual physics, off by up to 121mm on one beamlet checked directly. Fixed the fallback, confirmed with a diagnostic spot-check (6.5mm mean error post-fix, beating the water-only baseline's 7.6mm — the buggy version had actually been worse than no correction at all, at 8.2mm).

Fine-tuned from the submitted checkpoint with the fix applied. First attempt (before finding the fallback bug) made things worse. Second attempt, post-fix, improved a lot over that but plateaued around a validation loss of 0.088 across three epochs, never beating the submitted checkpoint's own 0.0802 — so it wasn't deployed.

While digging into why, found something more concerning: checked the actual timestamps, and the submitted checkpoint's training run had finished *before* the water-equivalent-path-length correction was even wired into the training loop. So the deployed model was trained entirely on the water-only assumption and is now being scored on inputs (WEPL-corrected beam masks) it never saw during training — a genuine, verified train/inference mismatch sitting inside an already-submitted, already-scored entry. Reported honestly as an unresolved limitation rather than corrected and silently resubmitted, since there wasn't a validated fix ready in time.

## Proton dose prediction on MRI

The compositional piece — proton beam physics from the CT proton work, combined with MRI preprocessing from the photon MR work. Nothing new needed writing: the training script already picks preprocessing and beam encoder generically from a config's declared beam type and imaging modality, a decision made back during the MR photon work that paid off directly here.

Trained for 10 epochs. Best checkpoint at epoch 2, validation loss drifting upward afterward — the same overfitting shape seen on the MR photon work.

While building this one's submission container, noticed the same train/inference mismatch the CT proton work had (discovered only after the fact there) — but this time caught it *before* submitting anything. Rather than guess which side of the mismatch was better, ran a controlled A/B comparison on held-out data: fed the checkpoint both the water-only input it was actually trained on, and the physically corrected input it would see at deployment. Not a clean result — the corrected input hurts Masked MAE (0.135 vs. 0.120) but *improves* IDD curve distance (1.373 vs. 1.563), the exact metric that hurt the CT proton work's real result the most. Read: the model's output partly tracks the shape of whatever conditions it, even on an input distribution it never trained on — moving the beam mask's peak to the physically correct depth shifts the predicted dose curve's peak the same direction. Deployed the corrected configuration on that basis.

Built the submission container by combining the CT proton work's beam-metadata parsing with the MR photon work's preprocessing and socket naming. Tested end-to-end: about 0.83s per beamlet, inside the 1-second budget with a thinner margin than the CT photon work's directly measured 0.16s per control point.

Linking a dedicated repository to a Grand Challenge algorithm entry took two failed build attempts first — the platform's repository-linked build expects a Dockerfile at the repository root, and doesn't know about the local convention of invoking one from a subdirectory with an explicit path. Diagnosed directly from the platform's own build log rather than guessed, fixed by adding an identical root-level copy. The image then built successfully and the submission went out and was scored.

## What's still open

- Retraining the proton work (CT and MR both) with the water-equivalent-path-length correction wired in from initialization, rather than patched in after the fact — the strongest remaining lever for both, and unexplored so far.
- A full, non-spot-check evaluation of the proton MR work's held-out set (currently only a coarse 2-patient, stride-20 check).
- Confirming per-control-point inference latency for the MR photon work against the real per-beam budget, rather than relying on one aggregate call timing.
- Independent confirmation of inference timing on the challenge's actual reference hardware (AWS g5) — everything measured so far is on local A100s.
- Understanding how much of the low Gamma Index pass rate across all four pieces of work is a real accuracy gap versus an artifact of approximating prescription dose locally (no real RTSTRUCT data available outside the challenge's own scoring).
