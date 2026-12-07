# Provenance and licensing status

## What is verifiable

All three checkpoints entered this repository in the original commit on 11 May 2026. Git history proves artifact publication, not who trained the models, how labels were assigned, or whether photographed subjects consented. The two active checkpoint SHA-256 digests are recorded in `models/manifest.json`.

The embedded metadata describes Ultralytics YOLOv8n object-detection training. `model_juling.pt` and `model_juling1.pt` expose `Juling` and `Normal` labels; `model_mata.pt` exposes `Eyes`. The UI translates these labels without modifying checkpoint bytes. The alternative `model_juling1.pt` remains in Git for historical inspection and is not selected by the application.

## Missing evidence

The original training notebook/scripts, data manifests, immutable dataset IDs, annotations, patient-level split definitions, demographic distribution, consent records, and dataset licenses are absent. Paths in checkpoint metadata are local Colab paths, not public dataset provenance. Embedded validation metrics are unverified training-run metadata, not a clinical benchmark.

## Licensing

The repository did not originally specify a source-code license. This overhaul does not assign a new license on the owner's behalf or assert rights over unverified datasets/checkpoints. A public repository is not automatically a permissive license.

The `ultralytics` dependency and the checkpoint metadata declare AGPL-3.0 terms. Review the upstream licensing requirements at https://www.ultralytics.com/license before redistribution, commercial use, or serving a derivative application. Dependency licenses do not establish rights to training images.

Before broader distribution, the owner should verify dataset provenance and consent, establish checkpoint reuse rights, and choose a compatible source license. No commercial-use or clinical-use permission is implied here.
