# Security and privacy

This is an educational, local-first prototype, not a medical device. Do not upload confidential or patient photographs to an untrusted hosted instance.

## Input boundary

- Accepts decoded static JPEG/PNG content, not filenames alone.
- Limits uploads to 5 MiB, decoded images to 12 megapixels, and rejects animation.
- Normalizes EXIF orientation and channel order before inference.
- Does not intentionally write submitted photos to disk or cache image-level predictions.
- Streamlit temporarily holds uploads in server memory. A hosted service therefore receives the image; this is not browser-only inference or an absolute memory-erasure guarantee.
- Camera access is optional and controlled by the browser permission prompt.

## Model trust boundary

PyTorch `.pt` files can execute Python during deserialization. The application loads only the two repository-controlled checkpoint paths listed in `models/manifest.json`, after a SHA-256 integrity check and with a label-contract check. There is no model-file upload feature, arbitrary checkpoint path option, remote model download, or user-selected model URL.

A checksum proves byte identity, not safety, data provenance, clinical validity, or training rights. Do not replace checkpoints unless you review the source, update the manifest, and repeat inference tests. The model adapter intentionally invokes Ultralytics' trusted-checkpoint loading path; it is not a general-purpose safe-pickle reader.

## Deployment boundary

The checked-in Streamlit configuration binds to `127.0.0.1` with CORS/XSRF protection and usage telemetry disabled. It has no application authentication or abuse prevention. Public hosting requires authentication, HTTPS, upload/request limits, CPU/concurrency budgets, privacy review, and a retention policy. This work does not authorize or configure a public medical-photo service.

## Reporting

Use GitHub's private vulnerability reporting when available, or contact `sangmalinghay@gmail.com`. Please do not include patient images or credentials in public issues.
