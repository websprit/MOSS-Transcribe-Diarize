"""Check a Linux guest before copying models or installing dependencies.

This asks for XTILEDATA for this process and exits without executing AMX.
It is not a substitute for moss-check-amx --full inside the actual runtime.
"""

import ctypes
import json
import re
import subprocess

from host import core_groups, describe, read_field
from launch import AMX
from review import machine


def arch_prctl(op, argument):
    # Linux x86-64 LP64 only. See arch/x86/entry/syscalls/syscall_64.tbl
    # and https://docs.kernel.org/arch/x86/xstate.html
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    arg = (
        ctypes.c_ulong(argument)
        if isinstance(argument, int)
        else ctypes.byref(argument)
    )
    if syscall(ctypes.c_long(158), ctypes.c_long(op), arg) != 0:
        raise OSError(ctypes.get_errno(), "arch_prctl failed")


def xstate(call=arch_prctl):
    mask = (1 << 17) | (1 << 18)
    supported = ctypes.c_uint64()
    call(0x1021, supported)
    if supported.value & mask != mask:
        return False
    call(0x1023, 18)
    permitted = ctypes.c_uint64()
    call(0x1022, permitted)
    return permitted.value & mask == mask


def preflight(host, cpuinfo):
    facts = machine(host)
    sets = [
        set(s.split())
        for s in re.findall(r"^flags[ \t]*:([^\n]*)", cpuinfo, re.MULTILINE)
    ]
    missing = AMX - (set.intersection(*sets) if sets else set())
    eligible = (
        host["platform"].startswith("Linux")
        and host["architecture"].lower() in ("x86_64", "amd64")
        and ctypes.sizeof(ctypes.c_void_p) == 8
        and not host["translated_test"]
        and not missing
    )
    permission = error = None
    if eligible:
        try:
            permission = xstate()
        except OSError as exc:
            permission, error = False, exc.errno
    return {
        **facts,
        "processor": host.get("processor"),
        "eight_vcpu_visible": facts["guest_cpus"] == facts["allowed_cpus"] == 8
        and (facts["quota_cpus"] is None or facts["quota_cpus"] >= 8),
        "missing_flags": sorted(missing),
        "xstate_permission": permission,
        "xstate_errno": error,
        "candidate": permission is True,
        "native_self_test_required": True,
    }


def main():
    result = preflight(describe(), read_field("/proc/cpuinfo") or "")
    try:
        groups = core_groups()
    except (OSError, ValueError, subprocess.CalledProcessError):
        groups = []
    result["visible_core_groups"] = groups or None
    print(json.dumps(result, indent=2))
    return 0 if result["candidate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
