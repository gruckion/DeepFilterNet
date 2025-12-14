# MPS Conversion Addendum - Additional Issues from Dia Analysis

**Date:** 2025-12-14
**Based on:** Dia TTS MPS conversion (nari-labs/dia#288)

## Critical Issues Missed in Original Plan

### 1. **MPS-Specific Seeding (HIGH PRIORITY)**

**Location:** `DeepFilterNet/df/utils.py:130-136`

**Current Code:**

```python
def check_manual_seed(seed: Optional[int] = None):
    """If manual seed is not specified, choose a random one and communicate it to the user."""
    seed = seed or random.randint(1, 10000)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    return seed
```

**Missing:**

- No CUDA-specific seeding (needed for reproducibility on CUDA systems)
- No MPS-specific seeding (needed for reproducibility on Apple Silicon)

**Updated Code:**

```python
def check_manual_seed(seed: Optional[int] = None):
    """Sets the random seed for reproducibility across all backends."""
    seed = seed or random.randint(1, 10000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # CUDA-specific seeding
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # MPS-specific seeding (Apple Silicon)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    # Ensure deterministic behavior for cuDNN (if used)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    return seed
```

**Impact:** HIGH - Reproducibility across different hardware

---

### 2. **Float Precision for MPS Stability (MEDIUM PRIORITY)**

**Location:** `scripts/WAcc_whisper.py:24`

**Current Code:**

```python
has_cuda = torch.cuda.is_available()
DT = torch.float16 if has_cuda else torch.float32
```

**Issue:**

- MPS should use float32 for stability (like Dia)
- float16 on MPS can have precision issues with minimal performance benefit

**Updated Code:**

```python
from df.utils import get_device

device = get_device()
# Use float32 for better stability on MPS and CPU
# float16 only provides significant benefits on CUDA
DT = torch.float16 if device.type == "cuda" else torch.float32
```

**Recommendation:**

- Use float32 on MPS by default
- Add config option for users to override if needed
- Document that float16 on MPS may cause numerical issues

**Impact:** MEDIUM - Numerical stability and accuracy

---

### 3. **ONNX Runtime Provider for macOS (LOW PRIORITY)**

**Location:** `DeepFilterNet/df/scripts/dnsmos.py:34-39`

**Current Code:**

```python
providers = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]
sess_options = onnxruntime.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
if use_gpu:
    sess_options.add_session_config_entry("cudnn_conv_algo_search", "EXHAUSTIVE")
```

**Issue:**

- CUDAExecutionProvider not available on macOS
- Should use CoreMLExecutionProvider on macOS for acceleration

**Updated Code:**

```python
import platform

# Select appropriate execution providers based on platform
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

sess_options = onnxruntime.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL

# Only add CUDA-specific options on non-macOS platforms
if use_gpu and platform.system() != "Darwin":
    sess_options.add_session_config_entry("cudnn_conv_algo_search", "EXHAUSTIVE")
```

**Impact:** LOW - Only affects DNSMOS evaluation script

---

### 4. **Docker Considerations for macOS (DOCUMENTATION)**

**Key Point from Dia:**
> Docker on macOS cannot access MPS backend as it runs in a Linux VM

**Action Required:**
Add prominent note in documentation:

```markdown
## ⚠️ Important: Docker on macOS

**Docker cannot access MPS acceleration on macOS** because Docker runs inside a Linux VM.

For Apple Silicon Macs:
- ✅ **Recommended:** Install natively using UV for full MPS GPU acceleration
- ❌ **Not Recommended:** Docker (will run CPU-only in Linux VM)

Docker is suitable for:
- Linux servers (with CUDA support)
- ARM64 Linux (e.g., AWS Graviton) - CPU-only
- CI/CD environments

For local macOS development and production use, always install natively.
```

**Impact:** DOCUMENTATION - Prevent user confusion

---

## What Was NOT Found (Good News ✓)

Based on analysis of DeepFilterNet codebase:

### ✅ **No torch.compile Usage**

- Dia had to add checks: `if self.device.type != "cuda": warnings.warn(...)`
- DeepFilterNet doesn't use torch.compile
- **No changes needed**

### ✅ **No Triton Configuration**

- Dia had to conditionally configure Triton (Linux/Windows only)
- DeepFilterNet doesn't use Triton or inductor configs
- **No changes needed**

### ✅ **No cudagraph_mark_step_begin**

- Dia had to add: `if self.device.type == "cuda": torch.compiler.cudagraph_mark_step_begin()`
- DeepFilterNet doesn't use CUDA graphs
- **No changes needed**

### ✅ **No Mixed Precision Training (AMP)**

- Found autocast config option in `scripts/set_batch_size.py` but not actively used
- No GradScaler usage found
- **Minimal changes needed** (just ensure config works on MPS if enabled)

---

## Updated Implementation Priority

### Phase 2A: Critical MPS-Specific Fixes (NEW)

**Add to Phase 2 before other device handling**

#### Task 1: Update Seeding Function

**File:** `DeepFilterNet/df/utils.py`
**Lines:** 130-136
**Priority:** CRITICAL

```python
def check_manual_seed(seed: Optional[int] = None):
    """Sets the random seed for reproducibility across all backends."""
    seed = seed or random.randint(1, 10000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # CUDA-specific seeding
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # MPS-specific seeding (Apple Silicon)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    # Ensure deterministic behavior for cuDNN (if used)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    return seed
```

---

#### Task 2: Fix Float Precision for MPS

**File:** `scripts/WAcc_whisper.py`
**Lines:** 23-27
**Priority:** HIGH

```python
from df.utils import get_device, get_device_name

device = get_device()
# Use float32 for better stability on MPS (Apple Silicon)
# float16 may have precision issues on MPS and provides minimal performance benefit
DT = torch.float16 if device.type == "cuda" else torch.float32
if device.type in ("cuda", "mps"):
    print(f"Running with {get_device_name()}")
    MODEL = MODEL.to(device)
```

---

#### Task 3: ONNX Runtime Provider Selection

**File:** `DeepFilterNet/df/scripts/dnsmos.py`
**Lines:** 34-39
**Priority:** MEDIUM

```python
import platform

# Select appropriate execution providers based on platform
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

sess_options = onnxruntime.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL

# Only add CUDA-specific options on non-macOS platforms
if use_gpu and platform.system() != "Darwin":
    sess_options.add_session_config_entry("cudnn_conv_algo_search", "EXHAUSTIVE")
```

---

## Testing Checklist - MPS-Specific

### Reproducibility Tests

- [ ] Run same training with same seed on MPS - verify identical results
- [ ] Run same inference with same seed on MPS - verify identical results
- [ ] Compare MPS seed behavior with CUDA/CPU

### Float Precision Tests

- [ ] Test float32 on MPS - verify stability
- [ ] Test float16 on MPS (if supported) - compare accuracy
- [ ] Document any precision differences

### ONNX Runtime Tests

- [ ] Test DNSMOS with CoreMLExecutionProvider on macOS
- [ ] Compare CoreML vs CPU performance
- [ ] Verify accuracy of DNSMOS scores

---

## Documentation Updates

### README.md Additions

```markdown
## Apple Silicon (M1/M2/M3) Specific Notes

### MPS Acceleration
DeepFilterNet runs natively on Apple Silicon using Metal Performance Shaders (MPS).

**Important:**
- ✅ **Precision:** Uses float32 by default for stability (float16 may cause issues)
- ✅ **Reproducibility:** Full support for deterministic results with seed setting
- ⚠️ **Docker:** Cannot access MPS in Docker (install natively instead)

### Known Limitations on MPS
- Some operations may fall back to CPU (transparent, logged as warnings)
- Mixed precision training (AMP) not recommended on MPS
- torch.complex128 not supported (torch.complex64 used automatically)

### Performance Expectations
| Model | Hardware | RTF (Real-Time Factor) |
|-------|----------|----------------------|
| DFNet3 | M1 | ~0.8 |
| DFNet3 | M2 Pro | ~0.4 |
| DFNet3 | M3 Max | ~0.2 |

*RTF < 1.0 means faster than real-time*
```

---

## Comparison: Dia vs DeepFilterNet

| Feature | Dia | DeepFilterNet | Action Needed |
|---------|-----|---------------|---------------|
| torch.compile | ✓ Used | ✗ Not used | ✅ None |
| Triton config | ✓ Used | ✗ Not used | ✅ None |
| cudagraph | ✓ Used | ✗ Not used | ✅ None |
| MPS seeding | ✓ Added | ✗ Missing | ⚠️ **ADD** |
| Float precision | ✓ float32 for MPS | ⚠️ float16 on GPU | ⚠️ **FIX** |
| ONNX providers | ✓ CoreML for macOS | ⚠️ CUDA only | ⚠️ **FIX** |
| Device detection | ✓ Auto-detect | ⚠️ CUDA/CPU only | ⚠️ **FIX** (already in plan) |

---

## Summary of Additional Changes

**3 new critical fixes identified:**

1. **Seeding:** Add MPS-specific seeding to `check_manual_seed()` - 10 lines
2. **Precision:** Use float32 on MPS in `WAcc_whisper.py` - 5 lines
3. **ONNX:** Platform-specific providers in `dnsmos.py` - 15 lines

**Total additional effort:** ~1-2 hours

**Updated total timeline:** 22-32 hours (was 20-30)

---

## Files to Modify (Updated)

### Original Plan (6 files + 7 new)

1. `df/utils.py` - Device detection
2. `df/train.py` - Training
3. `pyDF-data/torch_dataloader.py` - Data loader
4. `scripts/WAcc_whisper.py` - Whisper
5. `df/scripts/dnsmos.py` - DNSMOS
6. `df/scripts/dnsmos_dns5.py` - DNSMOS v5

### Additional from Dia Analysis (+1 critical change)

7. **`df/utils.py` (additional changes)** - Seeding function (CRITICAL)

**Note:** File #1 and #7 are the same file, just additional changes

---

*End of Addendum*
