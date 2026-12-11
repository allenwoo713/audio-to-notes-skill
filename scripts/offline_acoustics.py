"""Launch a Linux acoustic worker without network sockets (including loopback)."""

import ctypes
import ctypes.util
import errno
import os
import sys


def block_sockets():
    if not sys.platform.startswith("linux") or not ctypes.util.find_library("seccomp"):
        raise RuntimeError("Requires Linux and libseccomp")
    lib = ctypes.CDLL(ctypes.util.find_library("seccomp"))
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    allow = 0x7FFF0000
    reject = 0x00050000 | errno.EPERM
    ctx = lib.seccomp_init(allow)
    if not ctx:
        raise RuntimeError("Unable to initialize the offline worker")
    try:
        for name in (
            "socket",
            "socketcall",
            "connect",
            "sendto",
            "sendmsg",
            "sendmmsg",
            "io_uring_setup",
        ):
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add(ctx, reject, nr, 0):
                raise RuntimeError(f"Cannot block {name}")
        if lib.seccomp_load(ctx):
            raise RuntimeError("Unable to enforce the offline worker policy")
    finally:
        lib.seccomp_release(ctx)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: offline_acoustics.py PROGRAM [ARG ...]")
    block_sockets()
    os.environ.update(
        HF_HUB_OFFLINE="1", PYANNOTE_METRICS_ENABLED="0", HF_HUB_DISABLE_TELEMETRY="1"
    )
    os.execvp(sys.argv[1], sys.argv[1:])
