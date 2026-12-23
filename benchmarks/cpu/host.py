"""Collect CPU topology, process wall time and a sampled Linux RSS sum."""

import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path


def core_groups():
    """Allowed logical CPUs grouped by physical core, ordered by node and socket."""
    if not sys.platform.startswith("linux"):
        return []
    allowed = os.sched_getaffinity(0)
    info = subprocess.check_output(["lscpu", "-p=cpu,node,socket,core"], text=True)
    cores = {}
    for line in info.splitlines():
        if not line or line.startswith("#"):
            continue
        values = line.split(",")
        cpu = int(values[0])
        if cpu in allowed:
            key = tuple(int(x) if x.isdigit() else -1 for x in values[1:])
            if key[-1] < 0:
                raise ValueError("Missing core IDs. Omit --pin or supply --cores.")
            cores.setdefault(key, []).append(cpu)
    return [sorted(group) for _, group in sorted(cores.items())]


def choose_cores(groups, workers, threads, smt=False, spread=False):
    """Prefer physical cores, then use available siblings in the chosen order."""
    needed = workers * threads
    if needed <= len(groups):
        return [group[0] for group in groups[:needed]]
    if not smt:
        raise ValueError(
            f"{needed} physical cores requested, {len(groups)} available. "
            "Lower the thread count or allow --smt."
        )
    # Split a full set of siblings across workers. When one worker finishes
    # the other still has a thread on every core. Use actual allowed CPU IDs.
    if spread and threads == len(groups) and all(len(g) >= workers for g in groups):
        return [g[i] for i in range(workers) for g in groups]
    # Keep groups together for asymmetric cpusets and the default policy.
    if len(groups) % workers == 0:
        span = len(groups) // workers
        chosen = []
        for i in range(workers):
            local = groups[i * span : (i + 1) * span]
            cpus = [
                g[k]
                for k in range(max(map(len, local), default=0))
                for g in local
                if k < len(g)
            ]
            chosen.extend(cpus[:threads])
        if len(chosen) == needed:
            return chosen
    all_cpus = [cpu for g in groups for cpu in g]
    if len(all_cpus) < needed:
        raise ValueError(f"{needed} logical CPUs requested, {len(all_cpus)} allowed")
    return all_cpus[:needed]


def read_field(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cgroup_path():
    root = Path("/sys/fs/cgroup")
    relative = next(
        (
            r[3:]
            for r in (read_field("/proc/self/cgroup") or "").splitlines()
            if r.startswith("0::")
        ),
        "/",
    )
    path = (root / relative.lstrip("/")).resolve()
    return path if path.is_relative_to(root) else root


def steal_ticks():
    """Aggregate guest ticks. Guest and guest_nice are already in user/nice."""
    fields = (read_field("/proc/stat") or "").split("\n", 1)[0].split()
    if (
        len(fields) < 9
        or fields[0] != "cpu"
        or not all(v.isdecimal() for v in fields[1:9])
    ):
        return None
    return sum(map(int, fields[1:9])), int(fields[8])


def host_counters():
    """Optional Linux context. The cgroup and guest can include unrelated jobs."""
    if not sys.platform.startswith("linux"):
        return {}
    path = cgroup_path()
    stat = (read_field(path / "cpu.stat") or "").splitlines()
    throttle = next(
        (s.split()[-1] for s in stat if s.startswith("throttled_usec ")), ""
    )
    peak = read_field(path / "memory.peak") or ""
    return {
        "cpu": steal_ticks(),
        "throttle": int(throttle) if throttle.isdecimal() else None,
        "peak": int(peak) if peak.isdecimal() else None,
    }


def counter_delta(before, after):
    metrics = {}
    if before.get("cpu") and after.get("cpu"):
        ticks = after["cpu"][0] - before["cpu"][0]
        stolen = after["cpu"][1] - before["cpu"][1]
        if ticks > 0 and 0 <= stolen <= ticks:
            metrics["guest_steal_pct"] = round(100 * stolen / ticks, 3)
    if before.get("throttle") is not None and after.get("throttle") is not None:
        delta = after["throttle"] - before["throttle"]
        if delta >= 0:
            metrics["cgroup_throttled_s"] = round(delta / 1e6, 4)
    if after.get("peak"):
        metrics["cgroup_lifetime_peak_mib"] = round(after["peak"] / 2**20, 1)
    return metrics


def describe():
    info = {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "translated_test": os.environ.get("MOSS_TRANSLATED_TEST") == "1",
    }
    if not sys.platform.startswith("linux"):
        return info
    info.update(allowed_cpus=sorted(os.sched_getaffinity(0)))
    cpu = (read_field("/proc/cpuinfo") or "").split("\n\n", 1)[0]
    entries = dict(line.split(":", 1) for line in cpu.splitlines() if ":" in line)
    entries = {k.strip(): v.strip() for k, v in entries.items()}
    flags = entries.get("flags", "").split()
    wanted = {
        "avx2",
        "avx512f",
        "avx512_vnni",
        "avx512_bf16",
        "avx_vnni",
        "amx_bf16",
        "amx_tile",
        "amx_int8",
        "fma",
        "f16c",
        "hypervisor",
    }
    info["processor"] = entries.get("model name")
    info["isa"] = sorted(wanted.intersection(flags))
    info["memtotal"] = (read_field("/proc/meminfo") or "").split("\n", 1)[0]
    # cgroup v2 in a typical container or systemd-managed host. An ancestor
    # may impose a tighter quota. Include its limit if accessible.
    root = Path("/sys/fs/cgroup")
    current = cgroup_path()
    limits = []
    while current.is_relative_to(root):
        cpu_max = read_field(current / "cpu.max")
        mem_max = read_field(current / "memory.max")
        if cpu_max or mem_max:
            limits.append({"cpu.max": cpu_max, "memory.max": mem_max})
        current = current.parent
    info["cgroup_v2_limits"] = limits
    return info


def rss_sum(pid):
    """Sum current process-tree RSS. Shared pages can be counted multiple times."""
    todo, seen = [pid], set()
    pages = 0
    while todo:
        item = todo.pop()
        if item in seen:
            continue
        seen.add(item)
        path = Path("/proc") / str(item)
        statm = read_field(path / "statm")
        if statm:
            pages += int(statm.split()[1])
        try:
            for f in (path / "task").glob("*/children"):
                todo.extend(map(int, (read_field(f) or "").split()))
        except OSError:
            pass
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def measured(cmd):
    """Include Python imports, child startup, audio, post-processing and JSON write."""
    before = host_counters()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    peak = None
    linux = sys.platform.startswith("linux")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        while True:
            try:
                output, _ = proc.communicate(timeout=0.25 if linux else None)
                break
            except subprocess.TimeoutExpired:
                peak = max(peak or 0, rss_sum(proc.pid))
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output)
    elapsed = time.perf_counter() - start
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = end.ru_utime + end.ru_stime - usage.ru_utime - usage.ru_stime
    metrics = counter_delta(before, host_counters())
    metrics.update(
        child_cpu_s=round(cpu_s, 4),
        avg_child_cpus=round(cpu_s / elapsed, 3),
        major_faults=end.ru_majflt - usage.ru_majflt,
        sampled_tree_rss_mib=round(peak, 1) if peak else None,
    )
    return output, round(elapsed, 4), metrics
