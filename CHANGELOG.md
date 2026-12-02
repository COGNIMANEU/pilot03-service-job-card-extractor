# Changelog

All notable changes to the job-card extractor. Issue and PR numbers refer to
`COGNIMANEU/pilot03-service-job-card-extractor` unless noted.

## [1.2.0] — 2026-12-02

First tagged release. It covers everything since the version was declared 1.1.0 (`ac0a41e`,
2026-09-29). The MAS server pins this code (MAS v2.2.1 and later). No API or result-format
changes: the JSON output and the `--version` contract are unchanged.

### Added
- **CPU-only torch lock for the installers** ([#17](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/issues/17), [#18](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/18)).
  `install.sh` / `install.ps1` probe for a usable NVIDIA GPU and install
  `requirements/cpu.lock` when there is none, instead of several GB of CUDA wheels.
  `MAS_TORCH_VARIANT=cpu|cuda` overrides the probe.

### Fixed
- **No SIGILL during OCR on x86 CPUs without AVX2**, such as the Pilot 03 machine's Xeon
  E5-1620 ([#19](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/issues/19), [#20](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/20)). EasyOCR's quantized recognizer needs
  AVX2, so it is disabled there; `JCE_OCR_QUANTIZE=0|1` overrides the detection.
- **Cleanup, decomposition and matching correctness** ([#16](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/16); MAS #234/#245).
- **Exit non-zero and never write results after a failure** ([#13](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/13)).

### Changed
- **PDF and barcode stack:** `pdf2image`/`pyzbar` replaced by `pypdfium2`/`zxing-cpp`, so
  poppler and zbar are no longer system dependencies ([#14](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/14), [#15](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/15);
  MAS #214).

## [1.1.0] — 2026-09-29 (not tagged)

- Python 3.13, hash-pinned lockfiles and CI on ruff and pytest ([#9](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/9),
  [#10](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/10)).
- Installer aligned with the MAS checkout's `venv/` ([#7](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/issues/7), [#8](https://github.com/COGNIMANEU/pilot03-service-job-card-extractor/pull/8)).
- Earlier work (2025-05 to 2026-06): job details, quantity and delivery-date extraction, OCR
  and barcode caching with parallel processing, logging and extraction metadata,
  cross-platform installers and documentation.
