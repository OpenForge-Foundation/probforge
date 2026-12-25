import pytest

from probforge import config


class FakeNVMLError(Exception):
    pass


class _Mem:
    def __init__(self, free):
        self.free = free


def _install(monkeypatch, fake):
    monkeypatch.setattr(config, "pynvml", fake)
    monkeypatch.setattr(config, "_NVML_STATE", None)


def test_no_driver_returns_silently(monkeypatch):
    class FakeNVML:
        NVMLError = FakeNVMLError

        @staticmethod
        def nvmlInit():
            raise FakeNVMLError("library not found")

    _install(monkeypatch, FakeNVML)
    config.validate_gpu_capacity(1_000_000, 8)  # must not raise


def test_pynvml_not_installed_returns_silently(monkeypatch):
    _install(monkeypatch, None)
    config.validate_gpu_capacity(1_000_000, 8)  # must not raise


def test_raises_when_insufficient_memory(monkeypatch):
    class FakeNVML:
        NVMLError = FakeNVMLError

        @staticmethod
        def nvmlInit():
            return None

        @staticmethod
        def nvmlDeviceGetHandleByIndex(index):
            return object()

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            return _Mem(free=1_000)

    _install(monkeypatch, FakeNVML)
    with pytest.raises(MemoryError, match="GPU Memory Overflow"):
        config.validate_gpu_capacity(1_000_000, 8)


def test_passes_when_memory_sufficient(monkeypatch):
    class FakeNVML:
        NVMLError = FakeNVMLError

        @staticmethod
        def nvmlInit():
            return None

        @staticmethod
        def nvmlDeviceGetHandleByIndex(index):
            return object()

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            return _Mem(free=10 ** 12)

    _install(monkeypatch, FakeNVML)
    config.validate_gpu_capacity(1_000, 8)  # must not raise


def test_init_happens_only_once(monkeypatch):
    calls = {"n": 0}

    class FakeNVML:
        NVMLError = FakeNVMLError

        @staticmethod
        def nvmlInit():
            calls["n"] += 1

        @staticmethod
        def nvmlDeviceGetHandleByIndex(index):
            return object()

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            return _Mem(free=10 ** 12)

    _install(monkeypatch, FakeNVML)
    for _ in range(5):
        config.validate_gpu_capacity(1_000, 8)
    assert calls["n"] == 1

@pytest.mark.parametrize("text", [
    "[]", "null", "{", "\xff", '{"normal": 5}', '{"normal": {"pdf": "7"}}', '{"normal": {"pdf": -1}}',
    '{"unknown": {}}',
])
def test_damaged_config_file_falls_back_to_defaults(monkeypatch, tmp_path, text):
    """The file is read on import, so nothing in it may raise or replace a threshold with junk."""
    path = tmp_path / "config.json"
    path.write_bytes(text.encode("latin-1"))
    monkeypatch.setattr(config, "CONFIG_FILE", path)
    monkeypatch.setattr(config, "CUDA_THRESHOLDS", config.CUDA_THRESHOLDS)
    config._load_config()
    assert config.CUDA_THRESHOLDS == config._DEFAULT_CUDA_THRESHOLDS


def test_valid_config_file_is_applied(monkeypatch, tmp_path):
    """A stored threshold replaces the default for that function only."""
    path = tmp_path / "config.json"
    path.write_text('{"normal": {"pdf": 7}}')
    monkeypatch.setattr(config, "CONFIG_FILE", path)
    monkeypatch.setattr(config, "CUDA_THRESHOLDS", config.CUDA_THRESHOLDS)
    config._load_config()
    assert config.get_cuda_threshold("normal_pdf") == 7
    assert config.get_cuda_threshold("normal_cdf") == config._DEFAULT_CUDA_THRESHOLDS["normal"]["cdf"]


@pytest.mark.parametrize("value", [0, -5, 1.5, float("nan"), "5", True])
def test_threshold_must_be_a_positive_integer(monkeypatch, tmp_path, value):
    """NaN compares false with everything, so it passed the old check and disabled the GPU path."""
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    with pytest.raises(ValueError, match="positive integer"):
        config.set_cuda_threshold("normal_pdf", value)


def test_unknown_function_raises_value_error():
    """The documented error is ValueError; a KeyError used to escape."""
    with pytest.raises(ValueError, match="nope_pdf"):
        config.get_cuda_threshold("nope_pdf")
