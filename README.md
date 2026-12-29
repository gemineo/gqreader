# gQReader — Go QR Code Detection & Decoding Library

[![Go Reference](https://pkg.go.dev/badge/github.com/gemineo/gqreader.svg)](https://pkg.go.dev/github.com/gemineo/gqreader)
[![CI](https://github.com/gemineo/gqreader/actions/workflows/ci.yml/badge.svg)](https://github.com/gemineo/gqreader/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

> ⚠️ **Work in progress — API unstable**
>
> This project is in early development. The API, package structure, configuration types, and
> binary formats are all subject to **breaking changes at any time and without notice**.
> Do not use in production. Feedback and contributions are welcome, but expect churn.

A Go port of the Python [QReader](https://github.com/Eric-Canas/QReader/) library: high-accuracy QR code detection and decoding using YOLOv8, without Docker or Python runtime dependencies.

---

## Why gQReader?

Accuracy comes first: `DefaultConfig()` reads every QR code of Dataset-QR-2020 and more codes than
Python QReader on all five reference datasets, without false reads. `FastConfig()` trades a little
accuracy for speed.

### vs. Python QReader

| Metric | gQReader `DefaultConfig` | gQReader `FastConfig` | Python QReader 3.16 |
|--------|--------------------------|-----------------------|---------------------|
| QR codes read | **595/595 (100%)** | 587/595 (98.7%) | 582/595 (97.8%) |
| Images with every code read | **99/99** | 92/99 | 91/99 |
| False reads | 0 | 1 | 0 |
| Mean time per image | 299 ms | **44 ms** | 168 ms |
| Runtime | ONNX Runtime, CoreML | ONNX Runtime, CoreML | PyTorch, CPU |
| Dependencies | OpenCV, ONNX Runtime, libzbar | OpenCV, ONNX Runtime, libzbar | Python, PyTorch, ultralytics, pyzbar |

*Dataset-QR-2020 (99 images, 595 QR codes), Apple M3 Pro, 2026-11-07. See
[Benchmark Notes](#benchmark-notes).*

### vs. ZBar Alone (No YOLO Detection)

| Metric | gQReader `DefaultConfig` | ZBar alone |
|--------|--------------------------|------------|
| QR codes read | **595/595 (100%)** | 246/595 (41.3%) |
| Images with every code read | **99/99** | 82/99 |
| QR6 label sheets (6 images, 300 codes) | **300/300** | 14/300 |

ZBar reads most images that hold a single clean code, but misses most codes on dense sheets and
codes with damaged finder patterns. The YOLO detector localises each code first, so it can be
cropped, corrected and decoded on its own.

---

## Accuracy Summary

### Dataset-QR-2020 (99 images, 595 QR codes)

| Configuration | QR codes read | Images complete | False reads |
|--------------|---------------|-----------------|-------------|
| **gQReader `DefaultConfig`** (CoreML or CPU) | **595/595 (100%)** | **99/99** | 0 |
| gQReader `DefaultConfig` without structured decoding | 588/595 (98.8%) | 93/99 | 0 |
| gQReader `FastConfig` (ZBar only) | 587/595 (98.7%) | 92/99 | 1 |
| Python QReader 3.16 | 582/595 (97.8%) | 91/99 | 0 |
| gQReader `MinimalConfig` (no scaling, no perspective correction) | 365/595 (61.3%) | 38/99 | 0 |
| ZBar alone (no YOLO) | 246/595 (41.3%) | 82/99 | 1 |

### Other datasets

QR codes read, with false reads in parentheses:

| Dataset | gQReader `DefaultConfig` | Python QReader 3.16 | ZBar alone |
|---------|--------------------------|---------------------|------------|
| BoofCV QR v3 | **1177/1258** (0) | 941/1258 (0) | 683/1258 (4) |
| BarBeR, QR codes only | **1269/1370** (0) | 1228/1370 (0) | 875/1370 (1) |
| ZXing blackbox | **171/180** (0) | 157/180 (8) | 148/180 (9) |
| zxing-cpp samples | **65/70** (0) | 54/70 (10) | 41/70 (8) |

### What drives the accuracy

- **Tiled detection** for images larger than 1280 px finds the small symbols of the 2592×1920
  `QR4`/`QR6` sheets, which are too small once the whole image is reduced to 640 px.
- **Structured decoding** (Phase 3) reads the codes that ZBar and OpenCV cannot, such as `QR3q`
  (printed on a cup) and codes with damaged finder patterns.
- **Quadrilateral fitting** gives a usable perspective correction for every detection.
- **Overlap-aware deduplication** keeps distinct codes that share the same payload (`QR1e`,
  `QR2b`, `QR2u`).

The execution provider only affects speed: CPU and CoreML read the same number of codes.

---

## Performance Summary (Apple M3 Pro)

Time per image on Dataset-QR-2020, including image loading, measured on 2026-11-07:

| Configuration | Mean | Median | p95 | Mean vs. Python QReader |
|--------------|------|--------|-----|-------------------------|
| gQReader `FastConfig`, CoreML | **44 ms** | 19 ms | 166 ms | 3.8× faster |
| Python QReader 3.16, PyTorch CPU | 168 ms | 93 ms | 589 ms | baseline |
| gQReader `DefaultConfig` without structured decoding, CoreML | 283 ms | 156 ms | 1156 ms | 1.7× slower |
| gQReader `MinimalConfig`, CPU | 297 ms | 172 ms | 1114 ms | 1.8× slower |
| **gQReader `DefaultConfig`, CoreML** | 299 ms | 154 ms | 1025 ms | 1.8× slower |
| gQReader `DefaultConfig`, CPU | 494 ms | 264 ms | 1775 ms | 2.9× slower |

Large images dominate the mean, because tiled detection runs the model once per tile on top of the
full-image pass. Disable tiling with `qrdet.Config.WithTiling(0, 0)` when codes are never small
relative to the image.

### Benchmark Notes

- **Platform**: Apple M3 Pro only. Linux, Windows, NVIDIA and Intel hardware have not been measured.
- **Timing**: wall-clock time of one read per image, after one untimed warm-up read. Runtimes differ
  between tools (see the tables), so the times do not compare the libraries on equal hardware:
  Python QReader ran on CPU, without GPU acceleration.
- **Versions**: the Dataset-QR-2020 table was measured on 2026-11-07 at commit `f7088b5`;
  `DefaultConfig` still read 595/595 on 2026-12-29. gQReader's figures on the other datasets date
  from 2026-12-29, at commit `cca6c45`; those of the other tools from 2026-11-07. Only accuracy was
  measured on 2026-12-29: read times have not been measured again.
- **Variation**: a few borderline codes depend on the versions of OpenCV and ONNX Runtime, so counts
  can move by a code or two between installations.
- **Annotations**: scores use corrected annotations where the published ones do not match the
  payload of the code. The corrections apply to every tool alike.

---

## What Is QReader?

gQReader combines three stages:

1. **Detection** — A YOLOv8-seg neural network (QRdet) localises every QR code in the image with bounding box, segmentation polygon, and confidence score.
2. **Preprocessing** — The detected crop is subjected to a brute-force pipeline of scale factors and image transformations (grayscale, contrast, thresholding, sharpening, inversion) to maximise decode success on degraded or difficult images.
3. **Decoding** — The prepared crop is decoded by a backend (ZBar, then OpenCV), then by the built-in structured decoder when both fail.

---

## Quick Start

### Prerequisites

| Dependency | Purpose | Required? |
|-----------|---------|-----------|
| Go 1.25+ | Build | Yes |
| OpenCV | Image processing (GoCV) | Yes |
| ONNX Runtime | YOLOv8 inference | Yes |
| libzbar | Fast QR decoding | Optional (strongly recommended) |
| Python 3.8+ | One-time model export | Yes (one-time setup only) |
| Task | Build automation | Recommended |

### Installation

#### 1. Install System Libraries

**macOS (Homebrew):**

```bash
brew install opencv@4 onnxruntime zbar
```

> GoCV needs OpenCV 4, while Homebrew's `opencv` formula is OpenCV 5. `opencv@4` is keg-only: the
> `task` commands find it by themselves; for plain `go` commands, set `PKG_CONFIG_PATH` as shown in
> [Troubleshooting](#opencv-not-found-macos).

> `zbar` is required for `DefaultConfig()` and `FastConfig()`. If you cannot install it, use
> `MinimalConfig()` or replace the decoder factory with `qrdecode.NewOpenCVDecoder`. You will
> lose accuracy and the decoding step will be 3–5× slower.

**Linux (Debian/Ubuntu):**

```bash
sudo apt-get install libopencv-dev libzbar-dev
```

For ONNX Runtime on Linux, download the prebuilt package from the
[official releases](https://github.com/microsoft/onnxruntime/releases) and install to `/usr/local`
or set `CGO_LDFLAGS` to point to the library directory.

#### 2. Install Task (build automation)

```bash
# macOS
brew install go-task

# Linux / other
sh -c "$(curl --location https://taskfile.dev/install.sh)" -- -d -b /usr/local/bin
```

#### 3. Clone and Download Go Dependencies

```bash
git clone https://github.com/gemineo/gqreader.git
cd gqreader
task deps
```

#### 4. Export the ONNX Model (One-Time Setup)

The YOLOv8 model is distributed as a PyTorch `.pt` file and must be converted to ONNX format
once. This requires Python and the Ultralytics package (for model export only — Python is **not**
required at runtime after this step).

```bash
# Step 1: Create a Python virtual environment and install conversion tools
task setup-python
# Installs: ultralytics, onnx, requests, tqdm into .venv/

# Step 2: Download the QRdet weights and export to ONNX
task model
# Downloads: models/qrdet-s.pt (~24 MB) from GitHub releases
# Exports:   qrdet/models/qrdet-s.onnx (~47 MB)
```

This step:
- Requires an internet connection
- Runs only once; subsequent builds reuse the cached ONNX file
- Creates a Python virtual environment in `.venv/` that can be removed afterwards

If you already have a Python environment with `ultralytics` installed, you can export manually:

```bash
python scripts/export_model.py --output qrdet/models/qrdet-s.onnx
```

#### 5. Build

```bash
# Development build: loads model from file at startup (~4.5 MB binary)
task build

# Production build: model embedded in binary via go:embed (~52 MB, no external files)
task build-embedded
```

---

## Using gQReader

### As a Library

#### End-to-End Detection and Decoding

```go
package main

import (
    "fmt"
    "log"
    "github.com/gemineo/gqreader"
)

func main() {
    // DefaultConfig: ZBar, then OpenCV, then structured decoding — highest accuracy (recommended)
    // FastConfig: ZBar only, no fallback — maximum throughput
    qr, err := gqreader.New(gqreader.DefaultConfig())
    if err != nil {
        log.Fatal(err)
    }
    defer qr.Close()

    results, err := qr.DetectAndDecodeFile("photo.jpg")
    if err != nil {
        log.Fatal(err)
    }

    for _, r := range results {
        if r.Decoded {
            fmt.Printf("QR: %s (confidence: %.0f%%, strategy: %s)\n",
                r.Content, r.Detection.GetConfidence()*100, r.Strategy)
        } else {
            fmt.Printf("detected but not decoded (confidence: %.0f%%)\n",
                r.Detection.GetConfidence()*100)
        }
    }
}
```

#### Detection Only (Without Decoding)

```go
detector, err := qrdet.NewDetector(qrdet.DefaultConfig())
if err != nil {
    log.Fatal(err)
}
defer detector.Close()

detections, err := detector.DetectFile("photo.jpg")
for i, det := range detections {
    fmt.Printf("QR %d: conf=%.0f%% bbox=%v center=%v\n",
        i+1, det.GetConfidence()*100, det.BBox(), det.Center())
}
```

#### Hardware Acceleration (Apple Silicon, NVIDIA, Intel)

```go
import "github.com/gemineo/gqreader/qrdet"

// Apple Silicon — CoreML (GPU + Neural Engine), best on macOS
cfg := gqreader.DefaultConfig()
cfg.DetectionConfig = qrdet.DefaultConfig().WithProvider(qrdet.CoreMLProviderConfig())

// NVIDIA — CUDA
cfg.DetectionConfig = qrdet.DefaultConfig().WithProvider(qrdet.CUDAProviderConfig())

// Portable: read provider from the QREADER_PROVIDER environment variable
//   QREADER_PROVIDER=coreml ./bin/qrdetect -input photo.jpg
//   QREADER_PROVIDER=cuda   ./bin/qrdetect -input photo.jpg
cfg.DetectionConfig = qrdet.DefaultConfig().WithProvider(qrdet.ProviderFromEnv())
```

---

## CLI Reference

```
qrdetect -input <image> [options]
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `-input` | string | **required** | Path to input image |
| `-output` | string | `output.png` | Path for annotated output image |
| `-model` | string | (embedded) | Path to ONNX model (dev build only) |
| `-conf` | float | `0.5` | Confidence threshold (0.0–1.0) |
| `-nms` | float | `0.3` | NMS IoU threshold (0.0–1.0) |
| `-json` | bool | `false` | Output detections as JSON |
| `-v` | bool | `false` | Verbose/debug output |

```bash
# Annotated image output
./bin/qrdetect -input photo.jpg -output result.png

# JSON for scripting
./bin/qrdetect -input photo.jpg -json | jq '.[] | .confidence'

# CoreML acceleration
QREADER_PROVIDER=coreml ./bin/qrdetect -input photo.jpg -v
```

---

## Development Workflow

### Task Commands

```bash
task setup-python       # Create Python venv for model conversion (once)
task model              # Download and export ONNX model (once)
task deps               # Download Go module dependencies

task build              # Build CLI (dev mode, external model)
task build-embedded     # Build CLI with embedded model

task test               # Run unit tests
task test-coverage      # Run tests with HTML coverage report
task test-integration   # Accuracy test against full dataset (requires model)
task bench              # Unit-level benchmarks
task bench-integration  # Dataset throughput benchmarks

# Hardware provider benchmarks (Apple Silicon)
task bench-providers                    # All provider variants
QREADER_PROVIDER=coreml task bench-env # CoreML only

task fmt                # gofmt
task lint               # golangci-lint
task check              # format, go fix, vet, lint and unit tests (same gate as CI)
task clean              # Remove build artefacts
task clean-all          # Remove artefacts + models + Python venv
```

### Project Structure

```
gqreader/
├── qreader.go              # Main API: QReader, DetectAndDecode*
├── config.go               # Config, DefaultConfig, FastConfig, MinimalConfig
├── pipeline.go             # Brute-force decode pipeline (Phase 1 + 2)
├── structured.go           # Phase 3: structured decoding of undecoded detections
├── result.go               # QRResult type
├── crop.go                 # BBox and perspective crop helpers
│
├── qrstruct/               # Structured QR decoder (pure Go, no CGO)
│   ├── tables.go           # ISO 18004 version / EC block tables
│   ├── layout.go           # Function modules, format info, data ordering
│   ├── rs.go               # Reed-Solomon decoder with erasures
│   ├── grid.go             # Homography + cylinder grid model, sampler, Otsu
│   ├── fit.go              # Known-module objective, global search, descent
│   ├── decode.go           # Decode(): identify version/orientation, fit, decode
│   └── testdata/           # Encoder matrices (v1-40) and warped renders
│
├── qrdet/                  # YOLOv8 detection
│   ├── detector.go
│   ├── session.go          # ONNX Runtime wrapper
│   ├── preprocess.go       # Image → model tensor
│   ├── postprocess.go      # Tensor → detections (NMS)
│   ├── provider.go         # Hardware EP config (CoreML, CUDA, …)
│   ├── types.go
│   ├── quadrilateral.go
│   ├── image.go            # ImageSource (file / bytes / Mat)
│   ├── model.go            # Embedded model (embed_model build tag)
│   └── models/qrdet-s.onnx # Generated by `task model`
│
├── qrdecode/               # QR decoder backends
│   ├── decoder.go          # Decoder interface
│   ├── opencv.go           # OpenCV QRCodeDetector
│   └── zbar_decoder.go     # libzbar (3-5× faster)
│
├── imgprep/                # Preprocessing strategies
├── internal/               # geometry, mathutil
├── cmd/qrdetect/           # CLI
├── scripts/export_model.py # PyTorch → ONNX (Python, one-time)
├── models/qrdet-s.pt       # Downloaded weights
└── testdata/Dataset-QR-2020/
```

---

## Hardware Acceleration

| Platform | Provider | `QREADER_PROVIDER` | Notes |
|----------|----------|--------------------|-------|
| macOS (Apple Silicon) | `CoreMLProviderConfig()` | `coreml` | GPU + Neural Engine |
| Linux (NVIDIA GPU) | `CUDAProviderConfig()` | `cuda` | CUDA toolkit required |
| Linux (NVIDIA, max perf) | `TensorRTProviderConfig()` | `tensorrt` | TensorRT required |
| Linux/Windows (Intel) | `OpenVINOProviderConfig()` | `openvino` | OpenVINO runtime required |
| Windows (any GPU) | `DirectMLProviderConfig()` | `directml` | Windows only |
| All platforms | `CPUProviderConfig()` | `cpu` | Safe portable fallback |

ONNX Runtime falls back to CPU silently if the requested provider is unavailable.

**CoreML compute units** (macOS):

| Value | What runs where | ms/img (M3 Pro, March 2026, before tiled detection) |
|-------|----------------|-----------------|
| `"ALL"` (default) | CPU + GPU + Neural Engine | 184 ms (OpenCV), 37 ms (ZBar) |
| `"CPUAndGPU"` | CPU + GPU, no ANE | 183 ms |
| `"CPUOnly"` | CoreML graph, CPU execution | 210 ms |

On this M3 Pro, `"ALL"` and `"CPUAndGPU"` are equivalent — the ANE contribution is negligible
for this model size. Results may differ on other Apple Silicon generations.

---

## Differences from Python QReader

### Character Sets of Byte-Mode Payloads

A QR code without an ECI designator does not say which character set its
bytes use. ZBar's own guess reads ISO-8859-1 text that happens to form valid
Shift-JIS pairs as kanji (`á` 0xE1 then `l` 0x6C gives `獺`, image `QR2c`), and
half-width katakana as Chinese. OpenCV reads every payload as ISO-8859-1, so
Japanese text comes out as `ÃÞ»Þ²Ý` instead of `ﾃﾞｻﾞｲﾝ`.

gQReader runs ZBar in binary mode and decodes the raw bytes itself
(`internal/textenc`), guessing UTF-8, Shift_JIS or ISO-8859-1 the way ZXing
does. Text returned by OpenCV and WeChatQR is turned back into its bytes when
it holds only ISO-8859-1 characters, then decoded the same way. Every config,
`FastConfig()` included, returns the same text.

Python QReader works around the ZBar issue with a Big5 re-encoding trick that
recovers some Latin-1 values but is not a general solution.

### Phase 3: Structured Decoding

As of 2026-11-06 (DefaultConfig: ZBar → OpenCV → structured decoder), gQReader scores
**99/99** images vs Python QReader's 97/99. The last image, `QR3q` (a QR code printed on a
cup, ~4 px per module, cylindrical distortion), fails every off-the-shelf decoder: ZBar,
OpenCV (standard, curved and ArUco detectors), zxing-cpp, rqrr, rxing and WeChatQR.

Those decoders *locate* the symbol but sample it through a grid derived from a few anchor
points (finder and alignment pattern centres). At 4 px per module that grid is 1-3 px off,
which corrupts more codewords than Reed-Solomon can repair. Phase 3 (`qrstruct`) takes the
opposite route and never hands an image back to a black-box decoder:

1. The sampling grid is parametrised (a homography from the module lattice to the image,
   optionally composed with a tilted-axis cylinder model).
2. Its parameters are fitted by maximising agreement on the modules whose value is known
   before decoding: finder patterns, separators, timing, alignment, the dark module, the
   BCH-protected format information and, for versions 7+, the version information. That is
   roughly 40 % of a small symbol, so the symbol calibrates its own grid.
3. Version and orientation are unknown on entry and identified by running the fit for every
   candidate (versions 1-10 × 4 rotations) and keeping the best-scoring ones.
4. The module centres are sampled, binarised (Otsu), unmasked, de-interleaved and corrected
   with Reed-Solomon, erasing progressively more of the least reliable codewords when needed.

Phase 3 only runs on detections that Phase 1, Phase 2 and the decoder fallback chain all
failed to decode, so it cannot regress an image that already passes. It is pure Go (no CGO)
and costs 30-80 ms per undecoded detection on Apple M3 Pro. On its own, without any
preprocessing or ZBar, it decodes 17 of 17 dataset images it was tried on, including the
bottle and cup images. Disable it with `Config.WithStructured(false)`; `FastConfig()` does
not enable it.

---

## Build Modes

| Mode | Command | Binary size | Model source |
|------|---------|-------------|-------------|
| Development | `task build` | ~4.5 MB | `qrdet/models/qrdet-s.onnx` (external file) |
| Production | `task build-embedded` | ~52 MB | Embedded via `go:embed` |

---

## Troubleshooting

### "ONNX model not found"

```bash
task model
```

### OpenCV not found (macOS)

```bash
export PKG_CONFIG_PATH="$(brew --prefix opencv@4)/lib/pkgconfig"
go build ./...
```

If a program stops at start with `Library not loaded: .../libprotobuf...`, a Homebrew upgrade of
protobuf left `opencv@4` linked to the previous version. Rebuild it, then refresh GoCV in Go's
build cache:

```bash
brew reinstall --build-from-source opencv@4
go build -a gocv.io/x/gocv
```

### ONNX Runtime not found

```bash
brew reinstall onnxruntime
# or
export CGO_LDFLAGS="-L/opt/homebrew/opt/onnxruntime/lib"
```

### libzbar not found

```bash
# macOS
brew install zbar

# Linux
sudo apt-get install libzbar-dev
```

If you cannot install libzbar, use `MinimalConfig()` or build a custom config with the OpenCV
decoder factory: `gqreader.DefaultConfig().WithDecoderFactory(func() (qrdecode.Decoder, error) { return qrdecode.NewOpenCVDecoder() })`.
You will lose accuracy and decoding will be 3–5× slower.

### Python environment issues (model export)

```bash
rm -rf .venv
task setup-python
task model
```

---

## License and Attribution

- **Original QReader**: https://github.com/Eric-Canas/QReader/
- **QRdet (detection model)**: https://github.com/Eric-Canas/qrdet/
- **ONNX Runtime**: https://onnxruntime.ai/
- **GoCV (OpenCV bindings)**: https://gocv.io/

Released under GNU AGPL v3 to comply with the Ultralytics YOLOv8 licence (via the QRdet model
adaptation by Eric Cañas). This may change in the future depending on licence clarification.
