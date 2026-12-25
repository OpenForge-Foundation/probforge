import atexit
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np

try:
    import pynvml
except ImportError:
    pynvml = None

# ----------------------------------------------------------------------------------------------------------------------
# Constants and Defaults
# ----------------------------------------------------------------------------------------------------------------------

DEFAULT_CUDA_THRESHOLD = 100_000

_DEFAULT_CUDA_THRESHOLDS = {
    "normal": {
        "pdf": DEFAULT_CUDA_THRESHOLD,
        "logpdf": DEFAULT_CUDA_THRESHOLD,
        "cdf": DEFAULT_CUDA_THRESHOLD,
        "mgf": DEFAULT_CUDA_THRESHOLD,
        "cgf": DEFAULT_CUDA_THRESHOLD,
    },
    "bernoulli": {
        "pmf": DEFAULT_CUDA_THRESHOLD,
        "cdf": DEFAULT_CUDA_THRESHOLD,
        "mgf": DEFAULT_CUDA_THRESHOLD,
        "cgf": DEFAULT_CUDA_THRESHOLD,
    },
    "exponential": {
        "pdf": DEFAULT_CUDA_THRESHOLD,
        "cdf": DEFAULT_CUDA_THRESHOLD,
        "mgf": DEFAULT_CUDA_THRESHOLD,
        "cgf": DEFAULT_CUDA_THRESHOLD,
    },
    "poisson": {
        "pmf": DEFAULT_CUDA_THRESHOLD,
        "cdf": DEFAULT_CUDA_THRESHOLD,
        "mgf": DEFAULT_CUDA_THRESHOLD,
        "cgf": DEFAULT_CUDA_THRESHOLD,
    },
    "uniform": {
        "pdf": DEFAULT_CUDA_THRESHOLD,
        "cdf": DEFAULT_CUDA_THRESHOLD,
        "mgf": DEFAULT_CUDA_THRESHOLD,
        "cgf": DEFAULT_CUDA_THRESHOLD,
    },
}

_DIST_CLASS_MAP = None

_FUNCTION_REGISTRY = None

_TESTING_PARAMETERS = {
    "normal": lambda: (0, 1),
    "bernoulli": lambda: (0.5,),
    "exponential": lambda: (10,),
    "poisson": lambda: (10,),
    "uniform": lambda: (1, 2),
}

_DEFAULT_SPACE_ARRAY = [
    500_000,
    1_000_000,
    1_500_000,
    2_000_000,
    2_500_000,
    3_000_000,
    3_500_000,
    4_000_000,
    4_500_000,
    5_000_000,
    5_500_000,
    6_000_000,
    6_500_000,
    7_000_000,
    7_500_000,
    8_000_000,
    8_500_000,
    9_000_000,
    9_500_000,
    10_000_000,
]

_ALLOWED_FUNCTIONS = {
    "normal": {"pdf", "logpdf", "cdf", "mgf", "cgf"},
    "bernoulli": {"pmf", "cdf", "mgf", "cgf"},
    "exponential": {"pdf", "cdf", "mgf", "cgf"},
    "poisson": {"pmf", "cdf", "mgf", "cgf"},
    "uniform": {"pdf", "cdf", "mgf", "cgf"},
}

# ----------------------------------------------------------------------------------------------------------------------
# Runtime
# ----------------------------------------------------------------------------------------------------------------------

CUDA_THRESHOLDS = copy.deepcopy(_DEFAULT_CUDA_THRESHOLDS)

# ----------------------------------------------------------------------------------------------------------------------
# Configuration Path
# ----------------------------------------------------------------------------------------------------------------------

try:
    if platform.system() == "Windows":
        CONFIG_FILE = Path.home() / "AppData" / "Local" / "probforge" / "config.json"
    else:
        CONFIG_FILE = Path.home() / ".config" / "probforge" / "config.json"
except RuntimeError:
    # No home directory, as in a container running under an arbitrary user id.
    CONFIG_FILE = Path("probforge-config.json").absolute()


def _is_threshold(value: object) -> bool:
    """Whether `value` can be a CUDA threshold: a positive integer, and not a bool."""

    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _load_config():
    """
    Load the CUDA threshold configuration from disk.

    Starts from the defaults and applies each threshold in `CONFIG_FILE` that names a
    known function and is a positive integer. Anything else in the file is ignored: this
    runs on import, so a damaged file must not stop the package from loading.

    Side Effects:
        - Modifies the global variable `CUDA_THRESHOLDS`.
    """

    global CUDA_THRESHOLDS
    CUDA_THRESHOLDS = copy.deepcopy(_DEFAULT_CUDA_THRESHOLDS)

    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return  # absent, unreadable, or corrupt --> use defaults

    if not isinstance(data, dict):
        return
    for class_name, functions in CUDA_THRESHOLDS.items():
        stored = data.get(class_name)
        if not isinstance(stored, dict):
            continue
        for function_name in functions:
            if _is_threshold(stored.get(function_name)):
                functions[function_name] = stored[function_name]


def _save_config():
    """
    Persist the current CUDA thresholds to disk.

    Writes the global `CUDA_THRESHOLDS` dictionary to the configuration file at
    `CONFIG_FILE` in JSON format. Existing files are overwritten.

    Side Effects:
        - Writes to the configuration file.
    """

    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(CUDA_THRESHOLDS, indent=4), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------------
# Internal Lookup Helpers
# ----------------------------------------------------------------------------------------------------------------------


def _safe_get(obj, name):
    """
    Safely retrieve an attribute from an object.

    Parameters
    ----------
    obj : object
        The object from which to retrieve the attribute.
    name : str
        The name of the attribute to retrieve.

    Returns
    -------
    Any
        The value of the attribute if it exists; otherwise, None.
    """

    return getattr(obj, name, None)


def _get_dist_class_map():
    """Lazy-load the distribution class map to avoid circular imports."""
    global _DIST_CLASS_MAP

    if _DIST_CLASS_MAP is None:
        from probforge import distributions as dists

        _DIST_CLASS_MAP = {
            "normal": dists.Normal,
            "poisson": dists.Poisson,
            "bernoulli": dists.Bernoulli,
            "exponential": dists.Exponential,
            "uniform": dists.Uniform,
        }

    return _DIST_CLASS_MAP


def _get_function_pair(function_name):
    global _FUNCTION_REGISTRY

    # Built on first use rather than at import time.
    if _FUNCTION_REGISTRY is None:
        _FUNCTION_REGISTRY = {
            "normal_pdf": ("_pdf_cpu", "_pdf_cuda"),
            "normal_logpdf": ("_logpdf_cpu", "_logpdf_cuda"),
            "normal_cdf": ("_cdf_cpu", "_cdf_cuda"),
            "normal_mgf": ("_mgf_cpu", "_mgf_cuda"),
            "normal_cgf": ("_cgf_cpu", "_cgf_cuda"),
            "poisson_pmf": ("_pmf_cpu", "_pmf_cuda"),
            "poisson_cdf": ("_cdf_cpu", "_cdf_cuda"),
            "poisson_mgf": ("_mgf_cpu", "_mgf_cuda"),
            "poisson_cgf": ("_cgf_cpu", "_cgf_cuda"),
            "bernoulli_pmf": ("_pmf_cpu", "_pmf_cuda"),
            "bernoulli_cdf": ("_cdf_cpu", "_cdf_cuda"),
            "bernoulli_mgf": ("_mgf_cpu", "_mgf_cuda"),
            "bernoulli_cgf": ("_cgf_cpu", "_cgf_cuda"),
            "exponential_pdf": ("_pdf_cpu", "_pdf_cuda"),
            "exponential_cdf": ("_cdf_cpu", "_cdf_cuda"),
            "exponential_mgf": ("_mgf_cpu", "_mgf_cuda"),
            "exponential_cgf": ("_cgf_cpu", "_cgf_cuda"),
            "uniform_pdf": ("_pdf_cpu", "_pdf_cuda"),
            "uniform_cdf": ("_cdf_cpu", "_cdf_cuda"),
            "uniform_mgf": ("_mgf_cpu", "_mgf_cuda"),
            "uniform_cgf": ("_cgf_cpu", "_cgf_cuda"),
            "sigmoid": ("sigmoid_cpu", "sigmoid_cuda"),
            "logit": ("logit_cpu", "logit_cuda"),
        }

    if function_name not in _FUNCTION_REGISTRY:
        raise KeyError(f"Function {function_name} not found in registry.")

    return _FUNCTION_REGISTRY[function_name]


# ----------------------------------------------------------------------------------------------------------------------
# Benchmark Core
# ----------------------------------------------------------------------------------------------------------------------


def _benchmark(function_name: str, display: int = 0, *args) -> int:
    """
    Determine the optimal CUDA threshold for a given distribution function.

    This function benchmarks the CPU and CUDA implementations of a ProbForge function
    to find the smallest input size at which the CUDA implementation becomes faster
    than the CPU. It iteratively adjusts the threshold based on performance until
    convergence or a boundary is reached.

    Parameters
    ----------
    function_name : str
        The function name in the format "<class>_<function>" corresponding to an entry
        in `_FUNCTION_MAP`.
    display : int, optional
        Level of console output: 0 = silent, 1 = summary, 2 = detailed debug (default 0).
    *args : tuple
        Arguments to pass to the distribution function during benchmarking.

    Returns
    -------
    int
        The CUDA threshold (array size) at which the CUDA implementation is faster
        than the CPU implementation.

    Raises
    ------
    RuntimeError
        If the CUDA implementation is not available for the given function or
        if the benchmark does not converge within the test iterations.
    """

    # One array at the largest size; each probe takes a prefix of it.
    master_array = _generate_int_array(_DEFAULT_SPACE_ARRAY[-1])
    if display > 1:
        print(f"Created array of size {master_array.shape}")

    def get_array(size):
        return master_array[:size]

    # Get the CPU and CUDA function references
    cpu_name, cuda_name = _get_function_pair(function_name)
    class_name, _ = function_name.split("_", 1)
    dist_cls = _get_dist_class_map()[class_name]
    instance = dist_cls(*args)
    cpu_func = getattr(instance, cpu_name)
    cuda_func = getattr(instance, cuda_name)

    # How many times to do each test
    validation_reps = 50

    # Display the benchmarking settings if display level is above 1
    if display > 1:
        print(f"""
        \t\t\t--- Benchmarking Settings ---
        \t\tValidation Repetitions: {validation_reps}
        \t\tFunctions to Benchmark:
        \t\t\t- CPU  : {cpu_name}
        \t\t\t- CUDA : {cuda_name}
        """)

    if cuda_name is None:
        raise RuntimeError(f"CUDA not available for {function_name}")

    # The starting low and high
    lo, hi = 0, len(_DEFAULT_SPACE_ARRAY) - 1

    # Warm up CUDA
    test_arguments = (get_array(100000), *args)
    _func_loop(cuda_func, 1, *test_arguments)

    while lo < hi:
        mid = (lo + hi) // 2
        validate_gpu_capacity(_DEFAULT_SPACE_ARRAY[mid], 8)

        test_args = (get_array(_DEFAULT_SPACE_ARRAY[mid]), *args)
        cuda_time = _func_loop(cuda_func, validation_reps, *test_args)
        cpu_time = _func_loop(cpu_func, validation_reps, *test_args)

        if cuda_time > cpu_time:
            lo = mid + 1
        else:
            hi = mid

    if display > 0:
        print(f"\tOptimal threshold found: {_DEFAULT_SPACE_ARRAY[lo]}")

    return _DEFAULT_SPACE_ARRAY[lo]


def _generate_int_array(number: int, low: int = 0, high: int = 10):
    """
    Generate a random integer array for benchmarking.

    Creates a 1-dimensional NumPy array of random integers, which is used as input
    for distribution function benchmarks.

    Parameters
    ----------
    number : int
        The number of integers to generate.
    low : int, optional
        The minimum integer value (inclusive, default 0).
    high : int, optional
        The maximum integer value (exclusive, default 10).

    Returns
    -------
    numpy.ndarray
        A 1-D array of random integers of length `number`.
    """

    return np.random.randint(low=low, high=high, size=number)


def _func_loop(function, repetitions, *args) -> float:
    """
    Measure the average execution time of a function over multiple iterations.

    Calls the provided function repeatedly with the given arguments and returns
    the average execution time in nanoseconds.

    Parameters
    ----------
    function : callable
        The function to execute.
    repetitions : int
        The number of times to call the function.
    *args : tuple
        Arguments to pass to the function during each call.

    Returns
    -------
    float
        The average execution time per call in nanoseconds.
    """

    total = 0
    for _ in range(repetitions):
        start_time = time.perf_counter_ns()

        function(*args)

        total += time.perf_counter_ns() - start_time
    return total / repetitions


# ----------------------------------------------------------------------------------------------------------------------
# String Utilities
# ----------------------------------------------------------------------------------------------------------------------
def merge_name_and_class(class_name: str, probforge_subfunction: str) -> str:
    """
    Combine a distribution class name and subfunction name into a single string.

    This utility is used to create keys for `_FUNCTION_MAP` or to
    reference a specific function in the format "<class>_<function>".

    Parameters
    ----------
    class_name : str
        The name of the distribution class (e.g., "normal").
    probforge_subfunction : str
        The name of the function (e.g., "pdf", "cdf").

    Returns
    -------
    str
        A string in the format "<class>_<function>".
    """

    return class_name + "_" + probforge_subfunction


def split_name_and_class(func: str) -> tuple[str, str]:
    """
    Split a combined function name into its class and subfunction components.

    Parameters
    ----------
    func : str
        The combined function name in the format "<class>_<function>".

    Returns
    -------
    tuple[str, str]
        A tuple `(class_name, probforge_subfunction)`.

    Raises
    ------
    ValueError
        If `func` does not contain an underscore or cannot be split into two parts.
    """

    if "_" not in func:
        raise ValueError(
            f"Function name '{func}' must be in the format <class>_<function>"
        )
    class_name, probforge_subfunction = func.split("_", 1)
    return class_name, probforge_subfunction


# ----------------------------------------------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------------------------------------------
def auto_tune(
    classes: list[str] | None = None,
    functions: list[str] | None = None,
    display: int = 0,
):
    """
    Automatically benchmark and tune CUDA thresholds for ProbForge functions.

    This function benchmarks the CPU and CUDA implementations of specified distribution
    functions or classes to determine the array size threshold where CUDA becomes
    faster than CPU. The results are saved to the configuration file.

    Parameters
    ----------
    classes : list[str] | None, optional
        List of distribution class names to benchmark (e.g., ["normal", "bernoulli"]).
        If None, classes are not benchmarked.
    functions : list[str] | None, optional
        List of specific functions to benchmark in the format "<class>_<function>".
        If None, individual functions are not benchmarked.
    display : int, optional
        Console output verbosity:
            0 - silent
            1 - summary
            2 - detailed debug (default 0)

    Raises
    ------
    ValueError
        If neither `classes` nor `functions` is provided, or if provided names are invalid.
    """

    if classes is None and functions is None:
        raise ValueError("Must provide at least one of `classes` or `functions`")

    if display > 0:
        print("--- Starting benchmarking ---")
    if classes is not None:
        for class_name in classes:
            if class_name not in CUDA_THRESHOLDS:
                raise ValueError(f"\tClass {class_name} not found in CUDA_THRESHOLDS")
            if display > 0:
                print(f"\tBenchmarking class {class_name}")
            for function_name in CUDA_THRESHOLDS[class_name]:
                test_arguments = _TESTING_PARAMETERS[class_name]()
                if display > 0:
                    print(f"\t- Function: {function_name}{test_arguments}")
                CUDA_THRESHOLDS[class_name][function_name] = _benchmark(
                    merge_name_and_class(class_name, function_name),
                    display,
                    *test_arguments,
                )

    if functions is not None:
        for func in functions:
            class_name, function_name = split_name_and_class(func)
            if class_name not in CUDA_THRESHOLDS:
                raise ValueError(f"\tClass {class_name} not found in CUDA_THRESHOLDS")
            if function_name not in CUDA_THRESHOLDS[class_name]:
                raise ValueError(
                    f"\tFunction {function_name} not found in class {class_name}"
                )
            if classes is not None and class_name in classes:
                if display > 0:
                    print(
                        f"\tFunction {func} has already been processed in class {class_name}"
                    )
                continue  # Continue to the next function since the class benchmarks have already been run

            test_arguments = _TESTING_PARAMETERS[class_name]()
            if display > 0:
                print(f"\tBenchmarking function {func}")
            CUDA_THRESHOLDS[class_name][function_name] = _benchmark(
                merge_name_and_class(class_name, function_name), display, *test_arguments
            )

    if display > 0:
        print("Saving benchmark data...")
    _save_config()

    if display > 0:
        print("--- Benchmarking finished ---")


def get_cuda_threshold(func_name: str) -> int:
    """
    Retrieve the currently stored CUDA threshold for a ProbForge function.

    Parameters
    ----------
    func_name : str
        The function name in the format "<class>_<function>".

    Returns
    -------
    int
        The CUDA threshold value for the specified function.

    Raises
    ------
    ValueError
        If `func_name` is empty or invalid.
    """

    if not func_name:
        raise ValueError("Must pass the function name as <class>_<function>")

    class_name, function_name = split_name_and_class(func_name)
    try:
        return CUDA_THRESHOLDS[class_name][function_name]
    except KeyError:
        raise ValueError(f"Function {func_name} was not found") from None


def set_cuda_threshold(func_name: str, value: int) -> None:
    """
    Manually set the CUDA threshold for a ProbForge function.

    Updates the global `CUDA_THRESHOLDS` dictionary and optionally persists
    the new value via `_save_config()` if called afterwards.

    Parameters
    ----------
    func_name : str
        The function name in the format "<class>_<function>".
    value : int
        The new CUDA threshold value. Must be a positive integer.

    Raises
    ------
    ValueError
        If `func_name` is invalid, the class or function is not found,
        or if `value` is not a positive integer.
    """

    if not func_name:
        raise ValueError("Must pass the function name as <class>_<function>")

    class_name, function_name = split_name_and_class(func_name)

    if class_name not in CUDA_THRESHOLDS:
        raise ValueError(f"Class {class_name} was not found")
    if function_name not in CUDA_THRESHOLDS[class_name]:
        raise ValueError(f"Function {function_name} was not found in class {class_name}")
    if not _is_threshold(value):
        raise ValueError("CUDA Threshold value must be a positive integer")

    CUDA_THRESHOLDS[class_name][function_name] = value


_NVML_STATE = None  # None = not yet attempted, True = initialized, False = unavailable


def _nvml_ready() -> bool:
    """
    Initialize NVML once per process.

    Returns
    -------
    bool
        True if NVML is initialized and usable, False if it is unavailable.
    """

    global _NVML_STATE

    if _NVML_STATE is None:
        if pynvml is None:
            _NVML_STATE = False
        else:
            try:
                pynvml.nvmlInit()
                _NVML_STATE = True
                atexit.register(_nvml_teardown)
            except pynvml.NVMLError:
                _NVML_STATE = False

    return _NVML_STATE


def _nvml_teardown() -> None:
    """Shut down NVML at interpreter exit. Never raises."""

    global _NVML_STATE

    if _NVML_STATE:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass
        _NVML_STATE = False


def validate_gpu_capacity(
    array_size: int, dtype_item_size: int, device_index: int = 0
) -> None:
    """
    Verify the GPU has enough free memory for the requested operation.

    Parameters
    ----------
    array_size : int
        Number of elements in the input array.
    dtype_item_size : int
        Size in bytes of a single element.
    device_index : int, optional
        Index of the GPU to query (default 0).

    Raises
    ------
    MemoryError
        If the operation would require more memory than is currently free.

    Notes
    -----
    Silently returns if NVML is unavailable; the check is advisory, not a hard gate.
    """

    if not _nvml_ready():
        return

    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    except pynvml.NVMLError:
        return

    required = (
        array_size * dtype_item_size * 2
    )  # Factor of 2 for input and output arrays

    if required > info.free:
        raise MemoryError(
            f"GPU Memory Overflow: Required {required / 1e6:.2f}MB, "
            f"but only {info.free / 1e6:.2f}MB is free."
        )


# ----------------------------------------------------------------------------------------------------------------------
# Module Initialization
# ----------------------------------------------------------------------------------------------------------------------
_load_config()
