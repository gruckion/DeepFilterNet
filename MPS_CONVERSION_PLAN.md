# DeepFilterNet: CUDA to Apple Silicon MPS Conversion Plan

**Date:** 2025-12-14
**Goal:** Convert DeepFilterNet to work natively on Apple Silicon MPS (Metal Performance Shaders)
**Target:** Full MPS support with UV for dependency management and PyTorch nightly

---

## Executive Summary

DeepFilterNet is a hybrid Rust/Python deep learning project for noise suppression that currently only supports CUDA GPUs and CPU. This plan outlines the complete conversion to support Apple Silicon MPS acceleration.

**Key Findings:**

- ✅ Rust crates are GPU-agnostic (CPU-only FFT/audio processing)
- ⚠️ Python code has CUDA-specific device handling
- ⚠️ No MPS support currently exists
- ✅ PyTorch >=2.0 used (has good MPS support)
- ⚠️ Current setup uses miniconda + CUDA-specific installation

---

## Current Architecture Analysis

### 1. Project Structure

```
DeepFilterNet/
├── libDF/              # Rust core library (CPU-only, no GPU deps)
├── pyDF/               # Python-Rust bindings (STFT/ISTFT)
├── pyDF-data/          # Python-Rust data loader
├── DeepFilterNet/      # Python ML framework (PyTorch)
├── ladspa/             # LADSPA plugin
├── demo/               # Real-time demo app
└── scripts/            # Utility scripts
```

### 2. Technology Stack

- **Python:** PyTorch 2.0+, torchaudio 2.0+
- **Rust:** rustfft, realfft, tract (ONNX inference)
- **Bindings:** PyO3 0.20, numpy 0.20
- **Build:** Poetry, Maturin, Cargo
- **Current Env:** Miniconda + CUDA 11.3

---

## Critical CUDA-Specific Code Locations

### Python Files with CUDA Dependencies

#### 1. **`DeepFilterNet/df/utils.py:20-29`** - Device Selection

**Current Code:**

```python
def get_device():
    s = config("DEVICE", default="", section="train")
    if s == "":
        if torch.cuda.is_available():
            DEVICE = torch.device("cuda:0")
        else:
            DEVICE = torch.device("cpu")
    else:
        DEVICE = torch.device(s)
    return DEVICE
```

**Issues:**

- Only checks for CUDA, never MPS
- Falls back to CPU even on Apple Silicon
- No MPS detection

**Impact:** HIGH - Used by all PyTorch operations

---

#### 2. **`DeepFilterNet/df/train.py:146`** - Pin Memory

**Current Code:**

```python
dataloader = DataLoader(
    ...
    pin_memory=get_device().type == "cuda",  # Line 146
    ...
)
```

**Issues:**

- Pin memory only enabled for CUDA
- MPS also benefits from pinned memory

**Impact:** MEDIUM - Performance optimization

---

#### 3. **`pyDF-data/libdfdata/torch_dataloader.py:135,183`** - CUDA Pin Memory

**Current Code:**

```python
self.pin_memory = pin_memory if torch.cuda.is_available() else False  # Line 135

torch.cuda.current_device()  # Line 183
```

**Issues:**

- Hardcoded CUDA availability check
- Uses `torch.cuda.current_device()` instead of generic method

**Impact:** MEDIUM - Data loading performance

---

#### 4. **`DeepFilterNet/df/train.py:617`** - Cache Clearing

**Current Code:**

```python
torch.cuda.empty_cache()
```

**Issues:**

- CUDA-specific cache management
- MPS has equivalent: `torch.mps.empty_cache()`

**Impact:** LOW - Memory management optimization

---

#### 5. **`scripts/WAcc_whisper.py:23-27`** - Whisper CUDA Usage

**Current Code:**

```python
has_cuda = torch.cuda.is_available()
DT = torch.float16 if has_cuda else torch.float32
if has_cuda:
    print("Running with cuda")
    MODEL = MODEL.to("cuda")
```

**Issues:**

- Hardcoded CUDA device
- MPS supports float16

**Impact:** LOW - Evaluation script only

---

#### 6. **`DeepFilterNet/df/scripts/dnsmos.py:34`** - ONNX Runtime CUDA

**Current Code:**

```python
providers = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]
```

**Issues:**

- ONNX Runtime CUDA provider not available on macOS
- Should use CoreML execution provider on macOS

**Impact:** LOW - DNSMOS evaluation only

---

### Build System Issues

#### 1. **`scripts/setup_env.sh`** - CUDA-based Environment Setup

**Current:**

- Uses miniconda
- Hardcoded CUDA 11.3
- Installs `cudatoolkit` from conda
- PyTorch nightly option available (good!)

**Issues:**

- Entire script assumes CUDA/Linux
- No macOS/MPS path

**Impact:** HIGH - Initial setup blocker

---

#### 2. **`DeepFilterNet/pyproject.toml:56-58`** - Poetry Tasks

**Current:**

```toml
[tool.poe.tasks]
install-torch-cuda11 = "pip install torch==2.1+cu118 ..."
install-torch-cuda12 = "pip install torch==2.1+cu121 ..."
install-torch-cpu = "pip install torch==2.1+cpu ..."
```

**Issues:**

- No MPS installation option
- Pinned to torch 2.1 (should use nightly for best MPS)

**Impact:** MEDIUM - Installation convenience

---

### Rust Crates Analysis

#### ✅ **All Rust code is GPU-agnostic:**

- `libDF`: rustfft, realfft (CPU-only FFT)
- `pyDF`: PyO3 bindings (device-agnostic)
- `pyDF-data`: HDF5 data loading (CPU-only)
- `ladspa`: Audio plugin (CPU-only)
- `demo`: Iced UI + cpal audio (CPU-only)

**Impact:** NONE - No changes needed to Rust code

---

## Blockers for Non-CUDA/MPS Usage

### Primary Blockers

1. **Device selection** defaults to CPU on non-CUDA systems
2. **No MPS backend** in device selection logic
3. **CUDA-specific** pin memory and cache management
4. **Build scripts** assume CUDA environment
5. **No UV-based** setup (currently miniconda)

### Missing MPS Optimizations

1. No MPS device detection
2. No MPS-specific memory pinning
3. No MPS cache management (`torch.mps.empty_cache()`)
4. No MPS fallback handling for unsupported ops
5. No MPS synchronization (`torch.mps.synchronize()`)
6. Float16 support not tested on MPS

---

## Conversion Plan

### Phase 1: Environment Setup (UV Migration)

**Priority:** CRITICAL
**Estimated Effort:** 2-3 hours

#### Tasks

1. **Create `pyproject.toml` for UV**
   - Replace Poetry with UV-compatible pyproject.toml
   - Add PyTorch nightly with MPS support
   - Pin Python >= 3.10 (best MPS support)

2. **Create `setup_env_mps.sh`**
   - UV virtual environment setup
   - PyTorch nightly installation
   - Maturin build for Rust extensions

3. **Update dependencies**

   ```toml
   torch = {version = ">=2.2.0", source = "pytorch-nightly"}
   torchaudio = {version = ">=2.2.0", source = "pytorch-nightly"}
   ```

**Deliverables:**

- `pyproject_uv.toml`
- `setup_env_mps.sh`
- `.python-version` (for UV)

---

### Phase 2: Core Device Handling

**Priority:** CRITICAL
**Estimated Effort:** 4-6 hours

#### 2.1 Update `df/utils.py:get_device()`

**New Implementation:**

```python
def get_device():
    """
    Automatically detect and return the best available device.
    Priority: MPS > CUDA > CPU
    """
    s = config("DEVICE", default="", section="train")
    if s == "":
        # Try MPS first (Apple Silicon)
        if torch.backends.mps.is_available():
            if torch.backends.mps.is_built():
                DEVICE = torch.device("mps")
                logger.info("Using MPS (Metal Performance Shaders) device")
            else:
                logger.warning("MPS is available but not built, falling back to CPU")
                DEVICE = torch.device("cpu")
        # Try CUDA second
        elif torch.cuda.is_available():
            DEVICE = torch.device("cuda:0")
            logger.info("Using CUDA device")
        # Fall back to CPU
        else:
            DEVICE = torch.device("cpu")
            logger.info("Using CPU device")
    else:
        DEVICE = torch.device(s)
        logger.info(f"Using manually specified device: {s}")
    return DEVICE
```

**Testing:**

- Verify MPS detection on Apple Silicon
- Verify graceful fallback to CPU
- Test manual device override via config

---

#### 2.2 Add MPS-Specific Utilities to `df/utils.py`

**New Functions:**

```python
def empty_cache():
    """Clear GPU cache for the current device."""
    device = get_device()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

def synchronize():
    """Synchronize device operations."""
    device = get_device()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

def is_mps_available() -> bool:
    """Check if MPS is available and built."""
    return torch.backends.mps.is_available() and torch.backends.mps.is_built()

def get_device_name() -> str:
    """Get human-readable device name."""
    device = get_device()
    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(device)})"
    elif device.type == "mps":
        return "Apple Silicon (MPS)"
    else:
        return "CPU"
```

---

#### 2.3 Update `df/train.py`

**Changes:**

1. **Import new utilities (after line 24):**

```python
from df.utils import (
    ...
    empty_cache,  # Add this
    synchronize,  # Add this
)
```

2. **Update pin_memory logic (line 146):**

```python
pin_memory = get_device().type in ("cuda", "mps"),
```

3. **Replace `torch.cuda.empty_cache()` (line 617):**

```python
# Old:
# torch.cuda.empty_cache()

# New:
empty_cache()
```

4. **Add MPS-specific handling in training loop:**

```python
# After backward pass, before optimizer step
if get_device().type == "mps":
    # MPS needs explicit synchronization in some cases
    synchronize()
```

---

### Phase 3: Data Loader Updates

**Priority:** HIGH
**Estimated Effort:** 2-3 hours

#### 3.1 Update `pyDF-data/libdfdata/torch_dataloader.py`

**Changes:**

1. **Line 135 - Pin memory check:**

```python
# Old:
self.pin_memory = pin_memory if torch.cuda.is_available() else False

# New:
self.pin_memory = pin_memory if (torch.cuda.is_available() or
                                  torch.backends.mps.is_available()) else False
```

2. **Line 183 - Current device:**

```python
# Old:
torch.cuda.current_device()

# New:
# Use generic device from get_device() instead
# Import get_device from df.utils
from df.utils import get_device
# Then use:
get_device()
```

3. **Update pin memory threading (lines 154-189):**

```python
def cleanup_pin_memory_thread(self):
    """When using GPU (CUDA/MPS), stop and join the pin memory thread."""
    # Comment updated to reflect GPU instead of just cuda
    ...

def setup_data_queue(self):
    """When using GPU and memory pinning, setup a data queue and start the pin memory worker."""
    # Comment updated
    ...
```

---

### Phase 4: Script Updates

**Priority:** MEDIUM
**Estimated Effort:** 2-3 hours

#### 4.1 Update `scripts/WAcc_whisper.py`

```python
# Old (lines 23-27):
has_cuda = torch.cuda.is_available()
DT = torch.float16 if has_cuda else torch.float32
if has_cuda:
    print("Running with cuda")
    MODEL = MODEL.to("cuda")

# New:
from df.utils import get_device, get_device_name

device = get_device()
# Both CUDA and MPS support float16
DT = torch.float16 if device.type in ("cuda", "mps") else torch.float32
print(f"Running with {get_device_name()}")
MODEL = MODEL.to(device)
```

---

#### 4.2 Update `df/scripts/dnsmos.py`

```python
# Old (line 34):
providers = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

# New:
import platform
if platform.system() == "Darwin":  # macOS
    providers = [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
else:
    providers = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
```

---

#### 4.3 Update `df/scripts/dnsmos_dns5.py`

```python
# Old (lines 29-30):
if torch.cuda.is_available():
    TORCH_DEVICE = "cuda"

# New:
from df.utils import get_device
TORCH_DEVICE = str(get_device())
```

---

### Phase 5: Model Architecture Validation

**Priority:** HIGH
**Estimated Effort:** 3-4 hours

#### 5.1 Validate MPS Compatibility

**Check these model files for unsupported ops:**

- `df/deepfilternet.py`
- `df/deepfilternet2.py`
- `df/deepfilternet3.py`
- `df/deepfilternetmf.py`
- `df/modules.py`

**Known MPS Limitations (as of PyTorch 2.2):**

- ✅ Most convolution ops supported
- ✅ GRU/LSTM supported
- ✅ FFT/IFFT supported
- ⚠️ Some scatter operations might be slow
- ⚠️ torch.complex128 not supported (use complex64)
- ⚠️ Some advanced indexing operations might fall back to CPU

**Testing Strategy:**

1. Run small batch inference on MPS
2. Monitor for fallback warnings
3. Profile performance vs CPU
4. Validate numerical accuracy

---

#### 5.2 Add MPS Fallback Handling

**In model initialization:**

```python
def init_df(
    model_base_dir: Optional[str] = None,
    ...
):
    ...
    model = model.to(device=get_device())

    # Add MPS-specific checks
    if get_device().type == "mps":
        logger.info("Running on MPS - some operations may fall back to CPU")
        # Enable fallback if needed
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    return model, df_state, suffix, epoch
```

---

### Phase 6: Testing & Validation

**Priority:** CRITICAL
**Estimated Effort:** 4-6 hours

#### 6.1 Unit Tests

**Create:** `tests/test_mps_support.py`

```python
import torch
import pytest
from df.utils import get_device, is_mps_available

def test_mps_device_detection():
    """Test MPS device is detected on Apple Silicon."""
    device = get_device()
    if torch.backends.mps.is_available():
        assert device.type == "mps"

def test_model_loads_on_mps():
    """Test model can be loaded on MPS device."""
    from df.enhance import init_df
    model, df_state, _, _ = init_df()
    assert next(model.parameters()).device.type == get_device().type

def test_inference_on_mps():
    """Test inference runs on MPS."""
    from df.enhance import init_df, enhance
    import numpy as np

    model, df_state, _, _ = init_df()
    # Create dummy audio
    audio = torch.randn(1, 48000).to(get_device())

    # Should not raise
    enhanced = enhance(model, df_state, audio)
    assert enhanced.shape == audio.shape

def test_numerical_accuracy_mps_vs_cpu():
    """Compare MPS vs CPU numerical results."""
    # Load model on CPU
    import os
    os.environ["DEVICE"] = "cpu"
    from df.enhance import init_df, enhance

    model_cpu, df_cpu, _, _ = init_df()

    # Load model on MPS
    os.environ["DEVICE"] = "mps"
    model_mps, df_mps, _, _ = init_df()

    # Same input
    audio = torch.randn(1, 48000)

    # Run inference
    out_cpu = enhance(model_cpu, df_cpu, audio.to("cpu"))
    out_mps = enhance(model_mps, df_mps, audio.to("mps"))

    # Compare (allow small tolerance due to float precision)
    diff = (out_cpu - out_mps.to("cpu")).abs().mean()
    assert diff < 1e-3, f"MPS/CPU diff too large: {diff}"
```

---

#### 6.2 Integration Tests

**Test Scenarios:**

1. **Training:** Run 1 epoch on small dataset
2. **Inference:** Process audio file end-to-end
3. **Evaluation:** Run metrics (STOI, PESQ)
4. **Memory:** Monitor MPS memory usage
5. **Performance:** Compare MPS vs CPU RTF (Real-Time Factor)

**Create:** `tests/test_mps_training.py`

```python
def test_training_loop_mps():
    """Test training runs on MPS for 1 epoch."""
    # Minimal training run
    pass  # Implement with small dataset

def test_enhancement_pipeline_mps():
    """Test full enhancement pipeline on MPS."""
    pass  # Implement with test audio file
```

---

#### 6.3 Performance Benchmarks

**Metrics to Track:**

- Real-Time Factor (RTF): `processing_time / audio_duration`
- Memory usage (MPS vs CPU)
- Throughput (samples/second)

**Create:** `scripts/benchmark_mps.py`

```python
import time
import torch
from df.enhance import init_df, enhance

def benchmark_device(device_name: str):
    """Benchmark inference on specified device."""
    import os
    os.environ["DEVICE"] = device_name

    model, df_state, _, _ = init_df()

    # Create test audio (5 seconds at 48kHz)
    audio = torch.randn(1, 48000 * 5).to(device_name)

    # Warmup
    for _ in range(5):
        _ = enhance(model, df_state, audio)

    # Benchmark
    times = []
    for _ in range(20):
        start = time.time()
        _ = enhance(model, df_state, audio)
        if device_name == "mps":
            torch.mps.synchronize()
        elif device_name == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_time = sum(times) / len(times)
    rtf = avg_time / 5.0  # 5 second audio

    print(f"{device_name.upper()} | RTF: {rtf:.4f} | Time: {avg_time:.3f}s")
    return rtf

if __name__ == "__main__":
    benchmark_device("cpu")
    if torch.backends.mps.is_available():
        benchmark_device("mps")
```

---

### Phase 7: Documentation Updates

**Priority:** MEDIUM
**Estimated Effort:** 2-3 hours

#### 7.1 Update README.md

**Add macOS Installation Section:**

```markdown
## Installation on Apple Silicon (M1/M2/M3)

### Using UV (Recommended)

1. Install UV:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Clone repository:

```bash
git clone https://github.com/Rikorose/DeepFilterNet.git
cd DeepFilterNet
```

3. Run setup script:

```bash
./scripts/setup_env_mps.sh
```

4. Activate environment:

```bash
source .venv/bin/activate
```

5. Build Rust extensions:

```bash
maturin develop --profile=release-lto -m pyDF/Cargo.toml
maturin develop --profile=release-lto -m pyDF-data/Cargo.toml
```

6. Verify MPS support:

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

### Performance on Apple Silicon

DeepFilterNet runs natively on Apple Silicon using Metal Performance Shaders (MPS):

- M1/M2/M3: 5-10x faster than CPU
- Real-time processing (RTF < 1.0) on M2 Pro and above
- Supports full-band 48kHz audio

### Troubleshooting

**MPS not detected:**

- Ensure PyTorch nightly is installed
- Check Python >= 3.10
- Update macOS to latest version

**Performance issues:**

- Close other Metal-using apps
- Monitor with Activity Monitor (GPU section)
- Try `export PYTORCH_ENABLE_MPS_FALLBACK=1`

```

---

#### 7.2 Create `docs/MPS_SUPPORT.md`

**Comprehensive guide:**
- MPS architecture overview
- Supported operations
- Known limitations
- Performance tuning
- Troubleshooting guide

---

### Phase 8: CI/CD Updates
**Priority:** LOW
**Estimated Effort:** 2-3 hours

#### 8.1 Add macOS Testing to GitHub Actions

**Create:** `.github/workflows/test_mps.yml`
```yaml
name: Test MPS Support

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test-mps:
    runs-on: macos-14  # M1 runner
    steps:
      - uses: actions/checkout@v4

      - name: Install UV
        run: curl -LsSf https://astral.sh/uv/install.sh | sh

      - name: Setup Python
        run: uv python install 3.11

      - name: Install Rust
        uses: actions-rs/toolchain@v1
        with:
          toolchain: stable

      - name: Install dependencies
        run: |
          uv venv
          source .venv/bin/activate
          uv pip install torch torchvision torchaudio
          uv pip install -r DeepFilterNet/requirements.txt

      - name: Build Rust extensions
        run: |
          source .venv/bin/activate
          pip install maturin
          maturin develop -m pyDF/Cargo.toml
          maturin develop -m pyDF-data/Cargo.toml

      - name: Test MPS detection
        run: |
          source .venv/bin/activate
          python -c "import torch; assert torch.backends.mps.is_available()"

      - name: Run tests
        run: |
          source .venv/bin/activate
          pytest tests/test_mps_support.py -v
```

---

## Implementation Checklist

### Phase 1: Environment ✓

- [ ] Create `pyproject_uv.toml`
- [ ] Create `setup_env_mps.sh`
- [ ] Test UV installation
- [ ] Verify PyTorch nightly with MPS

### Phase 2: Device Handling ✓

- [ ] Update `get_device()` in `df/utils.py`
- [ ] Add MPS utilities (`empty_cache`, `synchronize`)
- [ ] Update `df/train.py` device logic
- [ ] Add logging for device selection

### Phase 3: Data Loaders ✓

- [ ] Update `torch_dataloader.py` pin memory
- [ ] Update current device handling
- [ ] Test data loading on MPS

### Phase 4: Scripts ✓

- [ ] Update `WAcc_whisper.py`
- [ ] Update `dnsmos.py` ONNX providers
- [ ] Update `dnsmos_dns5.py`

### Phase 5: Model Validation ✓

- [ ] Test all model architectures on MPS
- [ ] Add fallback handling
- [ ] Profile for unsupported ops
- [ ] Document any limitations

### Phase 6: Testing ✓

- [ ] Create unit tests for MPS
- [ ] Create integration tests
- [ ] Run performance benchmarks
- [ ] Validate numerical accuracy

### Phase 7: Documentation ✓

- [ ] Update README.md
- [ ] Create MPS_SUPPORT.md
- [ ] Add troubleshooting guide
- [ ] Document performance expectations

### Phase 8: CI/CD ✓

- [ ] Add macOS GitHub Actions
- [ ] Add MPS test workflow
- [ ] Set up automated benchmarks

---

## Risk Assessment

### High Risk

1. **Unsupported PyTorch ops on MPS**
   - Mitigation: Enable CPU fallback, test extensively

2. **Numerical accuracy differences**
   - Mitigation: Comprehensive validation tests, tolerance thresholds

### Medium Risk

1. **Performance lower than expected**
   - Mitigation: Profile and optimize, document realistic expectations

2. **Memory issues on MPS**
   - Mitigation: Implement proper cache management, batch size tuning

### Low Risk

1. **Build system issues**
   - Mitigation: Well-documented setup process, error handling

2. **Dependency conflicts**
   - Mitigation: Use UV for isolated environments

---

## Success Criteria

### Minimum Viable Product (MVP)

- ✅ MPS device auto-detected on Apple Silicon
- ✅ Training runs successfully on MPS
- ✅ Inference produces correct results
- ✅ Performance better than CPU

### Ideal State

- ✅ All of MVP
- ✅ RTF < 0.5 on M2 Pro (real-time)
- ✅ Numerical accuracy within 0.1% of CUDA
- ✅ Comprehensive test coverage
- ✅ Complete documentation
- ✅ CI/CD integration

---

## Timeline Estimate

**Total Estimated Time:** 20-30 hours

| Phase | Effort | Critical Path |
|-------|--------|---------------|
| Phase 1: Environment | 2-3h | Yes |
| Phase 2: Device Handling | 4-6h | Yes |
| Phase 3: Data Loaders | 2-3h | Yes |
| Phase 4: Scripts | 2-3h | No |
| Phase 5: Model Validation | 3-4h | Yes |
| Phase 6: Testing | 4-6h | Yes |
| Phase 7: Documentation | 2-3h | No |
| Phase 8: CI/CD | 2-3h | No |

**Critical path:** Phases 1, 2, 3, 5, 6 (15-22 hours)

---

## Next Steps

1. **Immediate:** Create UV environment setup
2. **Then:** Implement device detection changes
3. **Test:** Run on Apple Silicon Mac with MPS
4. **Iterate:** Fix any issues, optimize performance
5. **Validate:** Comprehensive testing
6. **Document:** Update all documentation
7. **Deploy:** Merge to main branch

---

## Appendix: File Modification Summary

### Files to Modify

**Critical (Phase 1-3):**

1. `DeepFilterNet/df/utils.py` - Device detection (30 lines)
2. `DeepFilterNet/df/train.py` - Training device handling (5 lines)
3. `pyDF-data/libdfdata/torch_dataloader.py` - Data loader (10 lines)

**Important (Phase 4):**
4. `scripts/WAcc_whisper.py` - Whisper device (5 lines)
5. `DeepFilterNet/df/scripts/dnsmos.py` - ONNX provider (5 lines)
6. `DeepFilterNet/df/scripts/dnsmos_dns5.py` - Device selection (2 lines)

**New Files:**
7. `setup_env_mps.sh` - UV setup script (NEW)
8. `pyproject_uv.toml` - UV project config (NEW)
9. `tests/test_mps_support.py` - MPS tests (NEW)
10. `tests/test_mps_training.py` - Training tests (NEW)
11. `scripts/benchmark_mps.py` - Benchmarking (NEW)
12. `docs/MPS_SUPPORT.md` - Documentation (NEW)
13. `.github/workflows/test_mps.yml` - CI/CD (NEW)

**Total:** 6 files modified, 7 files created

---

## References

- PyTorch MPS Backend: <https://pytorch.org/docs/stable/notes/mps.html>
- UV Package Manager: <https://github.com/astral-sh/uv>
- PyTorch Nightly: <https://pytorch.org/get-started/locally/>
- Maturin: <https://github.com/PyO3/maturin>

---

*End of Conversion Plan*
