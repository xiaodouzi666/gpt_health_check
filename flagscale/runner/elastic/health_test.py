"""
GPU Health Check (Stable / No TORCH_DISTRIBUTED_DEBUG=DETAIL Required)

Key fixes vs your original version:
1) DO NOT pass device_id=... to dist.init_process_group() (can trigger NCCL init/split bugs).
2) DO NOT use NCCL barrier at all for synchronization. Use GLOO monitored_barrier as the control-plane barrier.
3) Pipeline P2P uses the PP NCCL group explicitly, and uses batch_isend_irecv to avoid ordering pitfalls.

Run examples:
  torchrun --nproc_per_node=8 gpu_health_check.py --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2

Optional envs (debug only):
  TORCH_SHOW_CPP_STACKTRACES=1
  TORCH_NCCL_DESYNC_DEBUG=1
  NCCL_DEBUG=INFO
"""

import argparse
import os
import time
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist


# -------------------------
# Globals
# -------------------------
_GLOBAL_ARGS = None

_DATA_PARALLEL_GROUP_NCCL = None
_DATA_PARALLEL_GROUP_GLOO = None
_DATA_GLOBAL_RANKS = None

_MODEL_PARALLEL_GROUP_NCCL = None

_TENSOR_MODEL_PARALLEL_GROUP_NCCL = None
_TENSOR_MODEL_PARALLEL_GROUP_GLOO = None
_TENSOR_GLOBAL_RANKS = None

_PIPELINE_MODEL_PARALLEL_GROUP_NCCL = None
_PIPELINE_MODEL_PARALLEL_GROUP_GLOO = None
_PIPELINE_GLOBAL_RANKS = None

_EMBEDDING_GROUP_NCCL = None
_EMBEDDING_GROUP_GLOO = None

_GLOO_WORLD_GROUP = None


# Test tracking
_TEST_RESULTS = {
    "tensor_parallel": {"status": "pending", "error": None},
    "data_parallel": {"status": "pending", "error": None},
    "pipeline_parallel": {"status": "pending", "error": None},
    "gpu_hardware": {"status": "pending", "error": None},
    "computation": {"status": "pending", "error": None},
    "ecc_error": {"status": "pending", "error": None},
}


class TimeoutError(Exception):
    pass


@contextmanager
def timeout_protection(_seconds: int, _test_name: str):
    """
    No SIGALRM timeout here: it can interfere with multi-process distributed/NCCL.
    We rely on dist timeouts + monitored barriers.
    """
    yield


def _ensure_var_is_initialized(var, name: str):
    assert var is not None, f"{name} is not initialized."


def set_args(args):
    global _GLOBAL_ARGS
    _GLOBAL_ARGS = args


def get_args():
    _ensure_var_is_initialized(_GLOBAL_ARGS, "args")
    return _GLOBAL_ARGS


def log_test_result(test_name: str, status: str, error: str | None = None):
    _TEST_RESULTS[test_name]["status"] = status
    _TEST_RESULTS[test_name]["error"] = error

    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        if status == "passed":
            print(f"✓ {test_name}: PASSED")
        elif status == "failed":
            print(f"✗ {test_name}: FAILED - {error}")
        elif status == "skipped":
            print(f"⚠ {test_name}: SKIPPED - {error}")


def safe_test_execution(test_func, test_name: str, timeout_seconds: int = 120) -> bool:
    try:
        with timeout_protection(timeout_seconds, test_name):
            test_func()
        log_test_result(test_name, "passed")
        return True
    except TimeoutError as e:
        log_test_result(test_name, "failed", str(e))
        return False
    except Exception as e:
        log_test_result(test_name, "failed", f"Exception: {str(e)}")
        return False


# -------------------------
# Control-plane barrier (GLOO)
# -------------------------
def control_barrier(group=None, timeout_s: int = 300, name: str = "barrier"):
    """
    Use GLOO monitored_barrier as the universal sync primitive.
    This avoids NCCL barrier (which is a 1-element allreduce and can segfault in some setups).
    """
    if not dist.is_initialized():
        return
    g = group if group is not None else _GLOO_WORLD_GROUP
    if g is None:
        # Fallback: try world monitored barrier (only works if world backend is gloo)
        dist.monitored_barrier(timeout=timedelta(seconds=timeout_s))
        return

    dist.monitored_barrier(group=g, timeout=timedelta(seconds=timeout_s))


# -------------------------
# Distributed init
# -------------------------
def initialize_distributed(rank: int, world_size: int):
    args = get_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)

    if dist.is_initialized():
        if args.rank == 0:
            print("torch.distributed already initialized, skipping init_process_group() ...", flush=True)
        args.rank = dist.get_rank()
        args.world_size = dist.get_world_size()
    else:
        if args.rank == 0:
            print("> initializing torch.distributed ...", flush=True)

        # IMPORTANT: Do NOT pass device_id=... here.
        dist.init_process_group(
            backend=args.distributed_backend,
            world_size=world_size,
            rank=rank,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
            init_method="env://",
        )

    # Create a GLOO world group for control-plane sync (even if main backend is NCCL).
    global _GLOO_WORLD_GROUP
    try:
        _GLOO_WORLD_GROUP = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    except Exception:
        # If this fails, monitored_barrier may not be available (rare), but we try anyway.
        _GLOO_WORLD_GROUP = None

    if torch.cuda.is_available():
        initialize_model_parallel(
            tensor_model_parallel_size=args.tensor_model_parallel_size,
            pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        )

        if args.rank == 0:
            print(f"> initialized tensor model parallel size: {args.tensor_model_parallel_size}")
            print(f"> initialized pipeline model parallel size: {args.pipeline_model_parallel_size}")


def _maybe_new_group(ranks: list[int], backend: str):
    """
    Create a process group only if size > 1.
    For singleton "groups", return None (avoid edge-case bugs and pointless comms).
    """
    if len(ranks) <= 1:
        return None
    return dist.new_group(ranks=ranks, backend=backend)


def initialize_model_parallel(tensor_model_parallel_size: int = 1, pipeline_model_parallel_size: int = 1):
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    print(f"[Rank {rank}] initialize_model_parallel: START", flush=True)

    model_size = tensor_model_parallel_size * pipeline_model_parallel_size
    if world_size % model_size != 0:
        raise RuntimeError(f"world_size ({world_size}) is not divisible by tensor*pipe ({model_size})")

    data_parallel_size = world_size // model_size

    num_tensor_model_parallel_groups = world_size // tensor_model_parallel_size
    num_pipeline_model_parallel_groups = world_size // pipeline_model_parallel_size

    # -------------------------
    # Data-parallel groups
    # -------------------------
    global _DATA_PARALLEL_GROUP_NCCL, _DATA_PARALLEL_GROUP_GLOO, _DATA_GLOBAL_RANKS
    assert _DATA_PARALLEL_GROUP_NCCL is None, "data parallel group already initialized"

    all_data_parallel_group_ranks: list[list[int]] = []
    for i in range(pipeline_model_parallel_size):
        start_rank = i * num_pipeline_model_parallel_groups
        end_rank = (i + 1) * num_pipeline_model_parallel_groups
        for j in range(tensor_model_parallel_size):
            r = list(range(start_rank + j, end_rank, tensor_model_parallel_size))
            all_data_parallel_group_ranks.append(r)

            g_nccl = _maybe_new_group(r, backend="nccl") if dist.get_backend() == "nccl" else _maybe_new_group(r, backend=dist.get_backend())
            g_gloo = _maybe_new_group(r, backend="gloo")

            if rank in r:
                _DATA_PARALLEL_GROUP_NCCL = g_nccl
                _DATA_PARALLEL_GROUP_GLOO = g_gloo
                _DATA_GLOBAL_RANKS = r

    print(f"[Rank {rank}] initialize_model_parallel: DP groups created", flush=True)

    # -------------------------
    # Model-parallel groups (for completeness)
    # -------------------------
    global _MODEL_PARALLEL_GROUP_NCCL
    assert _MODEL_PARALLEL_GROUP_NCCL is None, "model parallel group already initialized"
    for i in range(data_parallel_size):
        r = [grp[i] for grp in all_data_parallel_group_ranks]  # pick i-th element from each DP group list
        r = list(r)
        g_nccl = _maybe_new_group(r, backend="nccl") if dist.get_backend() == "nccl" else _maybe_new_group(r, backend=dist.get_backend())
        if rank in r:
            _MODEL_PARALLEL_GROUP_NCCL = g_nccl

    print(f"[Rank {rank}] initialize_model_parallel: MP groups created", flush=True)

    # -------------------------
    # Tensor model-parallel groups
    # -------------------------
    global _TENSOR_MODEL_PARALLEL_GROUP_NCCL, _TENSOR_MODEL_PARALLEL_GROUP_GLOO, _TENSOR_GLOBAL_RANKS
    assert _TENSOR_MODEL_PARALLEL_GROUP_NCCL is None, "tensor model parallel group already initialized"
    for i in range(num_tensor_model_parallel_groups):
        r = list(range(i * tensor_model_parallel_size, (i + 1) * tensor_model_parallel_size))
        g_nccl = _maybe_new_group(r, backend="nccl") if dist.get_backend() == "nccl" else _maybe_new_group(r, backend=dist.get_backend())
        g_gloo = _maybe_new_group(r, backend="gloo")
        if rank in r:
            _TENSOR_MODEL_PARALLEL_GROUP_NCCL = g_nccl
            _TENSOR_MODEL_PARALLEL_GROUP_GLOO = g_gloo
            _TENSOR_GLOBAL_RANKS = r

    print(f"[Rank {rank}] initialize_model_parallel: TP groups created", flush=True)

    # -------------------------
    # Pipeline model-parallel groups + embedding groups
    # PP groups are non-contiguous like [0,8], [1,9], ...
    # -------------------------
    global _PIPELINE_MODEL_PARALLEL_GROUP_NCCL, _PIPELINE_MODEL_PARALLEL_GROUP_GLOO, _PIPELINE_GLOBAL_RANKS
    global _EMBEDDING_GROUP_NCCL, _EMBEDDING_GROUP_GLOO
    assert _PIPELINE_MODEL_PARALLEL_GROUP_NCCL is None, "pipeline model parallel group already initialized"
    assert _EMBEDDING_GROUP_NCCL is None, "embedding group already initialized"

    for i in range(num_pipeline_model_parallel_groups):
        r = list(range(i, world_size, num_pipeline_model_parallel_groups))  # non-contiguous
        g_nccl = _maybe_new_group(r, backend="nccl") if dist.get_backend() == "nccl" else _maybe_new_group(r, backend=dist.get_backend())
        g_gloo = _maybe_new_group(r, backend="gloo")

        if rank in r:
            _PIPELINE_MODEL_PARALLEL_GROUP_NCCL = g_nccl
            _PIPELINE_MODEL_PARALLEL_GROUP_GLOO = g_gloo
            _PIPELINE_GLOBAL_RANKS = r

        # embedding group: first + last in pipeline
        emb = [r[0], r[-1]] if len(r) > 1 else r
        emb = list(emb)
        eg_nccl = _maybe_new_group(emb, backend="nccl") if dist.get_backend() == "nccl" else _maybe_new_group(emb, backend=dist.get_backend())
        eg_gloo = _maybe_new_group(emb, backend="gloo")
        if rank in emb:
            _EMBEDDING_GROUP_NCCL = eg_nccl
            _EMBEDDING_GROUP_GLOO = eg_gloo

    print(f"[Rank {rank}] initialize_model_parallel: PP and embedding groups created", flush=True)
    print(f"[Rank {rank}] initialize_model_parallel: COMPLETE", flush=True)


# -------------------------
# Group getters
# -------------------------
def get_tensor_model_parallel_group_nccl():
    return _TENSOR_MODEL_PARALLEL_GROUP_NCCL


def get_tensor_model_parallel_group_gloo():
    return _TENSOR_MODEL_PARALLEL_GROUP_GLOO


def get_data_parallel_group_nccl():
    return _DATA_PARALLEL_GROUP_NCCL


def get_data_parallel_group_gloo():
    return _DATA_PARALLEL_GROUP_GLOO


def get_pipeline_model_parallel_group_nccl():
    return _PIPELINE_MODEL_PARALLEL_GROUP_NCCL


def get_pipeline_model_parallel_group_gloo():
    return _PIPELINE_MODEL_PARALLEL_GROUP_GLOO


# -------------------------
# Communication Tests
# -------------------------
def test_tensor_parallel_group():
    args = get_args()
    rank = dist.get_rank()
    tp_size = args.tensor_model_parallel_size
    tp_ranks = _TENSOR_GLOBAL_RANKS or [rank]

    if rank == 0:
        print(f"Testing tensor parallel communication (TP size: {tp_size})")

    print(f"[Rank {rank}] TP group ranks: {tp_ranks}", flush=True)

    if tp_size <= 1 or len(tp_ranks) <= 1 or get_tensor_model_parallel_group_nccl() is None:
        # Nothing to communicate; treat as pass.
        print(f"[Rank {rank}] TP size is 1; skipping NCCL all_reduce.", flush=True)
        control_barrier(group=get_tensor_model_parallel_group_gloo(), timeout_s=120, name="tp_barrier")
        return

    device = torch.device(f"cuda:{args.local_rank}")
    tensor = torch.tensor([rank], device=device, dtype=torch.float32)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, group=get_tensor_model_parallel_group_nccl())

    # Verify on every rank (cheap and avoids group-rank queries)
    expected = float(sum(tp_ranks))
    if not torch.allclose(tensor, torch.tensor([expected], device=device), atol=0, rtol=0):
        raise AssertionError(f"[Rank {rank}] TP all_reduce wrong: got {tensor.item()}, expected {expected}")

    torch.cuda.synchronize()
    control_barrier(group=get_tensor_model_parallel_group_gloo(), timeout_s=120, name="tp_barrier")

    if rank == 0:
        print("Tensor parallel communication test completed successfully")


def test_data_parallel_group():
    args = get_args()
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Compute DP group size
    dp_group_size = world_size // (args.tensor_model_parallel_size * args.pipeline_model_parallel_size)
    dp_ranks = _DATA_GLOBAL_RANKS or [rank]

    if rank == 0:
        print(f"Testing data parallel communication (DP group size: {dp_group_size})")

    print(f"[Rank {rank}] DP group ranks: {dp_ranks}", flush=True)

    if dp_group_size <= 1 or len(dp_ranks) <= 1 or get_data_parallel_group_nccl() is None:
        print(f"[Rank {rank}] DP size is 1; skipping NCCL all_reduce.", flush=True)
        control_barrier(group=get_data_parallel_group_gloo(), timeout_s=120, name="dp_barrier")
        return

    device = torch.device(f"cuda:{args.local_rank}")
    tensor = torch.tensor([rank], device=device, dtype=torch.float32)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, group=get_data_parallel_group_nccl())

    expected = float(sum(dp_ranks))
    if not torch.allclose(tensor, torch.tensor([expected], device=device), atol=0, rtol=0):
        raise AssertionError(f"[Rank {rank}] DP all_reduce wrong: got {tensor.item()}, expected {expected}")

    torch.cuda.synchronize()
    control_barrier(group=get_data_parallel_group_gloo(), timeout_s=120, name="dp_barrier")

    if rank == 0:
        print("Data parallel communication test completed successfully")


def test_pipeline_parallel_group():
    args = get_args()
    rank = dist.get_rank()

    pp_size = args.pipeline_model_parallel_size
    pp_ranks = _PIPELINE_GLOBAL_RANKS or [rank]
    pp_group_nccl = get_pipeline_model_parallel_group_nccl()
    pp_group_gloo = get_pipeline_model_parallel_group_gloo()

    if rank == 0:
        print(f"Testing pipeline parallel communication (PP size: {pp_size})")

    print(f"[Rank {rank}] PP group ranks: {pp_ranks}", flush=True)

    if pp_size <= 1 or len(pp_ranks) <= 1 or pp_group_nccl is None:
        print(f"[Rank {rank}] PP size is 1; skipping P2P.", flush=True)
        control_barrier(group=pp_group_gloo, timeout_s=120, name="pp_barrier")
        return

    # Determine local pp_rank without calling dist.get_rank(group=...) (avoid edge cases)
    # pp_ranks is ordered; locate ourselves:
    try:
        pp_rank = pp_ranks.index(rank)
    except ValueError:
        raise RuntimeError(f"[Rank {rank}] not found in its own PP ranks list?! {pp_ranks}")

    prev_rank = pp_ranks[pp_rank - 1] if pp_rank > 0 else None
    next_rank = pp_ranks[pp_rank + 1] if pp_rank < len(pp_ranks) - 1 else None

    device = torch.device(f"cuda:{args.local_rank}")

    # -------- Forward: recv from prev, send to next --------
    print(f"[Rank {rank}] PP forward: prev={prev_rank}, next={next_rank}", flush=True)

    recv_tensor = None
    ops = []
    if prev_rank is not None:
        recv_tensor = torch.zeros(2, device=device, dtype=torch.float32)
        ops.append(dist.P2POp(dist.irecv, recv_tensor, prev_rank, group=pp_group_nccl))
    if next_rank is not None:
        send_tensor = torch.tensor([rank, pp_rank], device=device, dtype=torch.float32)
        ops.append(dist.P2POp(dist.isend, send_tensor, next_rank, group=pp_group_nccl))

    if ops:
        reqs = dist.batch_isend_irecv(ops)
        for r in reqs:
            r.wait()

    if prev_rank is not None:
        expected = torch.tensor([prev_rank, pp_rank - 1], device=device, dtype=torch.float32)
        if not torch.allclose(recv_tensor, expected):
            raise AssertionError(f"[Rank {rank}] PP forward wrong: got {recv_tensor}, expected {expected}")

    torch.cuda.synchronize()
    control_barrier(group=pp_group_gloo, timeout_s=180, name="pp_forward_barrier")

    # -------- Backward: recv from next, send to prev --------
    print(f"[Rank {rank}] PP backward: prev={prev_rank}, next={next_rank}", flush=True)

    recv_tensor = None
    ops = []
    if next_rank is not None:
        recv_tensor = torch.zeros(2, device=device, dtype=torch.float32)
        ops.append(dist.P2POp(dist.irecv, recv_tensor, next_rank, group=pp_group_nccl))
    if prev_rank is not None:
        send_tensor = torch.tensor([rank, pp_rank], device=device, dtype=torch.float32)
        ops.append(dist.P2POp(dist.isend, send_tensor, prev_rank, group=pp_group_nccl))

    if ops:
        reqs = dist.batch_isend_irecv(ops)
        for r in reqs:
            r.wait()

    if next_rank is not None:
        expected = torch.tensor([next_rank, pp_rank + 1], device=device, dtype=torch.float32)
        if not torch.allclose(recv_tensor, expected):
            raise AssertionError(f"[Rank {rank}] PP backward wrong: got {recv_tensor}, expected {expected}")

    torch.cuda.synchronize()
    control_barrier(group=pp_group_gloo, timeout_s=180, name="pp_backward_barrier")

    print(f"[Rank {rank}] Pipeline parallel test completed", flush=True)
    if rank == 0:
        print("Pipeline parallel communication test completed successfully")


# -------------------------
# Test Orchestration
# -------------------------
def test_communication():
    args = get_args()
    rank = dist.get_rank()

    print(f"[Rank {rank}] Entered test_communication()", flush=True)

    if rank == 0:
        print("\n" + "=" * 60)
        print("PHASE 1: PARALLEL COMMUNICATION TESTING")
        print("=" * 60)

    # Always use gloo world control barrier
    control_barrier(timeout_s=120, name="pre_test_world_barrier")

    # TP
    ok = safe_test_execution(test_tensor_parallel_group, "tensor_parallel", timeout_seconds=180)
    if not ok and rank == 0:
        print("⚠ Warning: TP test failed, continuing...")

    control_barrier(timeout_s=120, name="between_tp_dp")

    # DP
    ok = safe_test_execution(test_data_parallel_group, "data_parallel", timeout_seconds=180)
    if not ok and rank == 0:
        print("⚠ Warning: DP test failed, continuing...")

    control_barrier(timeout_s=120, name="between_dp_pp")

    # PP
    ok = safe_test_execution(test_pipeline_parallel_group, "pipeline_parallel", timeout_seconds=240)
    if not ok and rank == 0:
        print("⚠ Warning: PP test failed, continuing...")

    control_barrier(timeout_s=120, name="post_comm_world_barrier")

    if rank == 0:
        print("\nParallel communication testing phase completed")
        print("=" * 60)


# -------------------------
# GPU hardware + computation (mostly unchanged)
# -------------------------
def test_gpu_hardware_single():
    try:
        import pynvml

        pynvml.nvmlInit()

        print("Testing GPU hardware")

        device_count = pynvml.nvmlDeviceGetCount()
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            gpu_name = pynvml.nvmlDeviceGetName(handle)
            print(f"=== Checking GPU {i}: {gpu_name} ===")

            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            print(f"Current GPU temperature: {temp}°C")
            if temp > 85:
                print("Warning: GPU temperature too high!")

            power_usage = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            power_limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            print(f"Power usage: {power_usage:.2f}W / {power_limit:.2f}W")

            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            memory_utilization = (float(mem_info.used) / float(mem_info.total)) * 100.0
            print(f"Total memory: {float(mem_info.total) / (1024**2):.2f} MB")
            print(f"Used memory: {float(mem_info.used) / (1024**2):.2f} MB")
            print(f"GPU {i} memory utilization rate: {memory_utilization:.2f}%")

        pynvml.nvmlShutdown()
    except ImportError:
        print("pynvml is not installed.")
        raise


def test_gpu_hardware():
    args = get_args()
    rank = dist.get_rank()

    if rank == 0:
        print("\n" + "=" * 60)
        print("PHASE 2: GPU HARDWARE TESTING")
        print("=" * 60)

    # Only check once per node (local_rank 0)
    if args.local_rank == 0:
        safe_test_execution(test_gpu_hardware_single, "gpu_hardware", timeout_seconds=60)

    control_barrier(timeout_s=180, name="post_hw_barrier")

    if rank == 0:
        print("GPU hardware testing phase completed")
        print("=" * 60)


def report_test_calculation_result(test_name: str, result: torch.Tensor) -> bool:
    if torch.any(torch.isnan(result)):
        print(f"{test_name} failed: NaN detected")
        return False
    if torch.any(torch.isinf(result)):
        print(f"{test_name} failed: Inf detected")
        return False
    return True


def test_calculation_float() -> bool:
    device = torch.device(f"cuda:{get_args().local_rank}")
    a = torch.randn(4096, 4096, device=device, dtype=torch.float32)
    r = torch.matmul(a, a)
    return report_test_calculation_result("test_calculation_float", r)


def test_calculation_double() -> bool:
    device = torch.device(f"cuda:{get_args().local_rank}")
    a = torch.randn(4096, 4096, device=device, dtype=torch.float64)
    r = torch.matmul(a, a)
    return report_test_calculation_result("test_calculation_double", r)


def test_calculation_half() -> bool:
    device = torch.device(f"cuda:{get_args().local_rank}")
    a = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    r = torch.matmul(a, a)
    return report_test_calculation_result("test_calculation_half", r)


def test_calculation_endurance() -> bool:
    device = torch.device(f"cuda:{get_args().local_rank}")
    start = time.time()
    it = 0
    while time.time() - start < 60:
        it += 1
        a = torch.randn(4096, 4096, device=device)
        b = torch.randn(4096, 4096, device=device)
        r1 = torch.matmul(a, b)

        c = torch.randn(4096, 4096, device=device)
        r2 = torch.inverse(c)

        if torch.any(torch.isnan(r1)) or torch.any(torch.isnan(r2)):
            print(f"Endurance failed: NaN in iteration {it}")
            return False
    return True


def test_ecc_error_detection() -> bool:
    device = torch.device(f"cuda:{get_args().local_rank}")
    try:
        for i in range(5):
            a = torch.randn(2048, 2048, dtype=torch.float32, device=device)
            b = torch.randn(2048, 2048, dtype=torch.float32, device=device)
            r = torch.matmul(a, b)

            if torch.any(torch.isnan(r)):
                print(f"ECC detection: NaN detected in iteration {i}")
                return False
            if torch.any(torch.isinf(r)):
                print(f"ECC detection: Inf detected in iteration {i}")
                return False
            torch.cuda.empty_cache()
        print("ECC detection: No abnormal values detected")
        return True
    except torch.cuda.OutOfMemoryError as e:
        print(f"ECC detection: OOM - {e}")
        return False
    except RuntimeError as e:
        print(f"ECC detection: RuntimeError - {e}")
        return False
    except Exception as e:
        print(f"ECC detection: Unexpected error - {e}")
        return False


def check_test_result(test_name: str, result_tensor: torch.Tensor):
    expected = torch.ones_like(result_tensor).to(result_tensor.device)
    if torch.allclose(result_tensor, expected, atol=1e-6):
        print(f"{test_name} passed")
    else:
        print(f"{test_name} failed")


def test_calculation():
    args = get_args()
    rank = dist.get_rank()

    if rank == 0:
        print("\n" + "=" * 60)
        print("PHASE 3: GPU COMPUTATION TESTING")
        print("=" * 60)

    tests = [
        ("Float calculation", test_calculation_float),
        ("Double calculation", test_calculation_double),
        ("Half calculation", test_calculation_half),
        ("Endurance test (60s)", test_calculation_endurance),
        ("ECC Error Detection", test_ecc_error_detection),
    ]

    all_passed = True
    failed = []

    for name, fn in tests:
        if rank == 0:
            print(f"\nTesting {name}...")

        try:
            ok = fn()
        except Exception as e:
            ok = False
            if rank == 0:
                print(f"✗ {name} exception: {e}")

        if name == "ECC Error Detection":
            log_test_result("ecc_error", "passed" if ok else "failed", None if ok else "ECC detection failed")

        if not ok:
            all_passed = False
            failed.append(name)

        # Gather results across ranks using NCCL all_reduce (data-plane), then sync with gloo barrier
        try:
            device = torch.device(f"cuda:{args.local_rank}")
            result_tensor = torch.zeros(args.world_size, device=device, dtype=torch.float32)
            result_tensor[args.rank] = 1.0 if ok else 0.0
            dist.all_reduce(result_tensor, op=dist.ReduceOp.SUM)  # world group
            if args.rank == 0:
                check_test_result(name, result_tensor)
        except Exception as e:
            if rank == 0:
                print(f"⚠ Warning: Failed to gather {name} results: {e}")

        control_barrier(timeout_s=300, name=f"calc_barrier_{name}")

    if all_passed:
        log_test_result("computation", "passed")
    else:
        log_test_result("computation", "failed", f"Failed tests: {', '.join(failed)}")

    if rank == 0:
        print("\nGPU computation testing phase completed")
        print("=" * 60)


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def print_test_summary():
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank != 0:
        return

    print("\n" + "=" * 60)
    print("GPU HEALTH CHECK SUMMARY")
    print("=" * 60)

    total = len(_TEST_RESULTS)
    passed = sum(1 for r in _TEST_RESULTS.values() if r["status"] == "passed")
    failed = sum(1 for r in _TEST_RESULTS.values() if r["status"] == "failed")
    skipped = sum(1 for r in _TEST_RESULTS.values() if r["status"] == "skipped")

    for name, r in _TEST_RESULTS.items():
        icon = "✓" if r["status"] == "passed" else "✗" if r["status"] == "failed" else "⚠"
        print(f"{icon} {name.replace('_', ' ').title()}: {r['status'].upper()}")
        if r["error"]:
            print(f"   └─ {r['error']}")

    print(f"\nResults: {passed} passed, {failed} failed, {skipped} skipped out of {total} total")

    if failed == 0:
        print("🎉 All GPU health checks PASSED!")
    elif passed > 0:
        print("⚠ Some tests failed, but basic functionality verified")
    else:
        print("❌ Critical: All tests FAILED - environment may have serious issues")

    print("=" * 60)


def auto_detect_parallel_config(requested_tp_size: int, requested_pp_size: int):
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if world_size == 1:
        return 1, 1, False

    total_mp = requested_tp_size * requested_pp_size
    if total_mp > world_size:
        # prioritize TP then fit PP
        tp = min(requested_tp_size, world_size)
        pp = max(1, min(requested_pp_size, world_size // tp))
        return tp, pp, True

    return requested_tp_size, requested_pp_size, True


def parse_args():
    p = argparse.ArgumentParser(description="GPU Health Check arguments")
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--pipeline-model-parallel-size", type=int, default=1)
    p.add_argument("--distributed-backend", default="nccl", choices=["nccl", "gloo"])
    p.add_argument("--distributed-timeout-minutes", type=int, default=10)

    args = p.parse_args()
    args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("WORLD_SIZE", "1"))
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))
    return args


def main():
    args = parse_args()

    original_tp = args.tensor_model_parallel_size
    original_pp = args.pipeline_model_parallel_size
    auto_tp, auto_pp, need_dist = auto_detect_parallel_config(original_tp, original_pp)
    args.tensor_model_parallel_size = auto_tp
    args.pipeline_model_parallel_size = auto_pp

    set_args(args)

    rank = args.rank
    world_size = args.world_size

    if rank == 0:
        print("=" * 60)
        print("COMPREHENSIVE GPU HEALTH CHECK (Stable)")
        print("=" * 60)
        print(f"Configuration:")
        print(f"  • World Size: {world_size}")
        print(f"  • Tensor Parallel Size: {args.tensor_model_parallel_size}" + (f" (requested {original_tp})" if auto_tp != original_tp else ""))
        print(f"  • Pipeline Parallel Size: {args.pipeline_model_parallel_size}" + (f" (requested {original_pp})" if auto_pp != original_pp else ""))
        print(f"  • Backend: {args.distributed_backend}")
        print(f"  • Timeout: {args.distributed_timeout_minutes} minutes")
        print(f"  • Need Distributed: {need_dist}")
        print("=" * 60)

    if world_size == 1:
        if rank == 0:
            print("Single process mode detected")
            print("Running basic GPU hardware and computation tests...")

        safe_test_execution(test_gpu_hardware_single, "gpu_hardware", timeout_seconds=60)

        # Minimal computation suite (single process)
        ok_float = safe_test_execution(test_calculation_float, "computation", timeout_seconds=120)
        ok_ecc = safe_test_execution(test_ecc_error_detection, "ecc_error", timeout_seconds=120)
        if ok_float and ok_ecc:
            log_test_result("computation", "passed")
        else:
            log_test_result("computation", "failed", "Single-process computation failed")

        if rank == 0:
            print_test_summary()
        return

    try:
        initialize_distributed(rank, world_size)
        if rank == 0:
            print("✓ Distributed initialization successful")
            print("Starting comprehensive test suite...")

        test_communication()
        test_gpu_hardware()
        test_calculation()

        if rank == 0:
            print("\n" + "=" * 60)
            print("ALL TEST PHASES COMPLETED")
            print("=" * 60)

    except Exception as e:
        if rank == 0:
            print(f"❌ Critical error during testing: {e}")
            print("Attempting cleanup...")

    finally:
        try:
            cleanup()
        except Exception as e:
            if rank == 0:
                print(f"⚠ Warning: Cleanup failed: {e}")

        if rank == 0:
            print_test_summary()

        failed_count = sum(1 for r in _TEST_RESULTS.values() if r["status"] == "failed")
        if failed_count > 0:
            import sys
            sys.exit(1)


if __name__ == "__main__":
    main()
