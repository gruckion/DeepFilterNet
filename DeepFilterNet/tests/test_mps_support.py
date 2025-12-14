"""Tests for MPS (Apple Silicon) support in DeepFilterNet."""

import pytest
import torch


def test_mps_availability():
    """Test that MPS is detected on Apple Silicon."""
    # This test will pass on Apple Silicon, skip on other platforms
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    assert torch.backends.mps.is_built(), "MPS is available but not built"


def test_mps_device_detection():
    """Test that get_device() returns MPS on Apple Silicon."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    from df.utils import is_mps_available

    assert is_mps_available(), "is_mps_available() should return True"

    # get_device() requires config to be loaded, so we test via init_df
    from df.enhance import init_df
    from df.utils import get_device

    # Initialize to load config
    init_df()
    device = get_device()
    assert device.type == "mps", f"Expected MPS device, got {device.type}"


def test_mps_tensor_creation():
    """Test that tensors can be created on MPS."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    x = torch.randn(10, 10, device="mps")
    assert x.device.type == "mps"

    # Test basic operations
    y = x @ x.T
    assert y.device.type == "mps"


def test_model_loads_on_mps():
    """Test that DeepFilterNet model can be loaded on MPS."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    from df.enhance import init_df
    from df.utils import get_device

    model, df_state, _, _ = init_df()
    device = get_device()

    assert device.type == "mps", f"Expected MPS device, got {device.type}"
    assert next(model.parameters()).device.type == "mps", "Model not on MPS device"


def test_inference_on_mps():
    """Test that inference runs on MPS without errors."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    from df.enhance import init_df, enhance
    from df.utils import get_device

    model, df_state, _, _ = init_df()
    device = get_device()

    # Create dummy audio (1 second at 48kHz)
    audio = torch.randn(1, 48000)

    # Run enhancement
    enhanced = enhance(model, df_state, audio)

    # Check output
    assert enhanced.shape == audio.shape, f"Shape mismatch: {enhanced.shape} vs {audio.shape}"
    assert not torch.isnan(enhanced).any(), "Output contains NaN values"
    assert not torch.isinf(enhanced).any(), "Output contains Inf values"


def test_mps_cache_utilities():
    """Test MPS cache management utilities."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    from df.utils import empty_cache, synchronize

    # These should not raise errors
    empty_cache()
    synchronize()


def test_mps_seeding():
    """Test that MPS seeding works for reproducibility."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    from df.utils import check_manual_seed

    # Set seed and generate random tensor
    check_manual_seed(42)
    x1 = torch.randn(10, device="mps")

    # Reset seed and generate again
    check_manual_seed(42)
    x2 = torch.randn(10, device="mps")

    # Should be identical
    assert torch.allclose(x1, x2), "MPS seeding not producing reproducible results"


def test_get_device_name():
    """Test get_device_name utility."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS not available on this platform")

    from df.utils import get_device_name

    name = get_device_name()
    assert "Apple Silicon" in name or "MPS" in name, f"Unexpected device name: {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
