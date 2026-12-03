# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Executable mappings and register-preserving AArch64 branch islands."""

from __future__ import annotations

import ctypes
import functools
import os
import struct
from pathlib import Path

_PAGE = os.sysconf("SC_PAGE_SIZE") if os.name == "posix" else 4096
_BRANCH_RANGE = 1 << 27
_MAP_PRIVATE_ANONYMOUS = 0x22
_MAP_FIXED_NOREPLACE = 0x100000
_FAILED = ctypes.c_void_p(-1).value


@functools.cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    )
    libc.mmap.restype = ctypes.c_void_p
    libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    libc.mprotect.restype = ctypes.c_int
    libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    libc.munmap.restype = ctypes.c_int
    return libc


def mappings() -> list[tuple[int, int, str]]:
    """Return current virtual address ranges and their access permissions."""
    result = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        interval, flags, *_ = line.split(maxsplit=2)
        start, end = (int(bound, 16) for bound in interval.split("-"))
        result.append((start, end, flags))
    return result


def protect(address: int, size: int, permissions: int) -> None:
    """Change page protections for a live process mapping."""
    if _libc().mprotect(address, size, permissions):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


@functools.cache
def _cache_flush() -> ctypes._CFuncPtr:
    flush = getattr(ctypes.CDLL("libgcc_s.so.1"), "__clear_cache")
    flush.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    flush.restype = None
    return flush


def flush_code(start: int, size: int) -> None:
    """Publish modified instruction bytes to the AArch64 instruction cache."""
    _cache_flush()(start, start + size)


def _candidates(size: int, lo: int, hi: int, preferred: int, align: int) -> list[int]:
    addresses = []
    previous_end = _PAGE
    for start, end, _ in [*mappings(), (hi + size, hi + size, "")]:
        lower = (max(previous_end, lo) + align - 1) & -align
        upper = min(start - size, hi) & -align
        if lower <= upper:
            addresses.append(min(upper, max(lower, preferred & -align)))
        previous_end = max(previous_end, end)
        if previous_end > hi:
            break
    return sorted(addresses, key=lambda address: abs(address - preferred))


class ExecutableMemory:
    """Own writable space during construction, then publish it as RX."""

    def __init__(self, size: int, lo: int, hi: int, preferred: int, align: int = _PAGE) -> None:
        self.address = 0
        self.size = (size + _PAGE - 1) & -_PAGE
        for address in _candidates(self.size, lo, hi, preferred, max(_PAGE, align)):
            mapped = _libc().mmap(
                address, self.size, 3, _MAP_PRIVATE_ANONYMOUS | _MAP_FIXED_NOREPLACE, -1, 0
            )
            if mapped == address:
                self.address = address
                return
            if mapped not in (None, _FAILED):
                _libc().munmap(mapped, self.size)
        raise RuntimeError(f"No free executable mapping in [{lo:#x}, {hi:#x}]")

    def seal(self) -> None:
        """Publish the populated mapping."""
        protect(self.address, self.size, 5)
        flush_code(self.address, self.size)

    def close(self) -> None:
        """Release this mapping after its users have finished."""
        if self.address:
            _libc().munmap(self.address, self.size)
            self.address = 0

    def __del__(self) -> None:
        self.close()


def branch_word(source: int, destination: int) -> int:
    """Encode a register-preserving AArch64 B between two addresses."""
    distance = destination - source
    if distance % 4 or not -_BRANCH_RANGE <= distance < _BRANCH_RANGE:
        raise ValueError("AArch64 B destination is not reachable")
    return 0x14000000 | ((distance // 4) & 0x03FFFFFF)


class BranchIslands:
    """Map small direct-branch islands when the original destination is far."""

    def __init__(self) -> None:
        self._pages: list[tuple[ExecutableMemory, int]] = []
        self._heads: dict[int, list[int]] = {}

    def _next(self, source: int, destination: int) -> int:
        lo, hi = source - _BRANCH_RANGE, source + _BRANCH_RANGE - 4
        if source < destination:
            lo = source + _PAGE
        else:
            hi = source - _PAGE
        choices = [
            (abs(page.address + used - destination), index)
            for index, (page, used) in enumerate(self._pages)
            if used + 4 <= page.size and lo <= page.address + used <= hi
        ]
        if choices:
            _, index = min(choices)
            page, used = self._pages[index]
            self._pages[index] = (page, used + 4)
            return page.address + used
        page = ExecutableMemory(_PAGE, lo, hi, destination)
        self._pages.append((page, 4))
        return page.address

    def target(self, source: int, destination: int) -> int:
        """Find or emit a chain from source to destination using only B."""
        if -_BRANCH_RANGE <= destination - source < _BRANCH_RANGE:
            return destination
        heads = self._heads.setdefault(destination, [])
        for address in heads:
            if -_BRANCH_RANGE <= address - source < _BRANCH_RANGE:
                return address
        hops = []
        current = source
        while not -_BRANCH_RANGE <= destination - current < _BRANCH_RANGE:
            if len(hops) == 32:
                raise RuntimeError("Unable to reach native code through nearby branch islands")
            current = self._next(current, destination)
            hops.append(current)
        for start, end in zip(hops, (*hops[1:], destination)):
            encoded = struct.pack("<I", branch_word(start, end))
            ctypes.memmove(start, encoded, len(encoded))
        heads.extend(hops)
        return hops[0]

    def seal(self) -> None:
        """Publish the completed island pages."""
        for page, _ in self._pages:
            page.seal()

    def close(self) -> None:
        """Release the islands after all branches to them have been removed."""
        for page, _ in self._pages:
            page.close()
