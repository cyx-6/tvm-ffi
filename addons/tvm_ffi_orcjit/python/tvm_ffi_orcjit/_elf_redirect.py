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

"""Scoped redirection through an ELF caller's resolved PLT and GOT slots."""

from __future__ import annotations

import ctypes
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elftools.elf.elffile import ELFFile


_lock = threading.RLock()
_PAGE = os.sysconf("SC_PAGE_SIZE") if os.name == "posix" else 4096


def find_slots(elf: ELFFile, bias: int, symbol: str) -> list[int]:
    """Get writable PT_LOAD addresses that the dynamic loader resolves for a function."""
    if elf["e_type"] != "ET_DYN" or elf["e_machine"] != "EM_AARCH64":
        raise ValueError("Caller must be an AArch64 ELF shared library")
    writable = tuple(
        (segment["p_vaddr"], segment["p_vaddr"] + segment["p_memsz"])
        for segment in elf.iter_segments()
        if segment["p_type"] == "PT_LOAD" and segment["p_flags"] & 2
    )
    slots = set()
    for name in (".rela.plt", ".rela.dyn"):
        section = elf.get_section_by_name(name)
        if section is None:
            continue
        symbols = elf.get_section(section["sh_link"])
        for relocation in section.iter_relocations():
            # R_AARCH64_JUMP_SLOT, R_AARCH64_GLOB_DAT.
            if relocation["r_info_type"] not in (1026, 1025):
                continue
            if symbols.get_symbol(relocation["r_info_sym"]).name != symbol:
                continue
            address = relocation["r_offset"]
            if address % 8 or not any(lo <= address <= hi - 8 for lo, hi in writable):
                raise ValueError(
                    f"Dynamic relocation for {symbol!r} is outside a writable ELF segment"
                )
            slots.add(bias + address)
    if not slots:
        raise ValueError(f"No dynamic caller slot for {symbol!r}")
    return sorted(slots)


def _page_permissions(address: int) -> int:
    for line in Path("/proc/self/maps").read_text().splitlines():
        interval, flags, *_ = line.split(maxsplit=2)
        lo, hi = (int(bound, 16) for bound in interval.split("-"))
        if lo <= address <= hi - 8 and flags[0] == "r" and flags[2] != "x":
            return 3 if flags[1] == "w" else 1
    raise ValueError("A caller slot must be in a readable non-executable mapping")


@contextmanager
def _writable(page: int, protection: int) -> Iterator[None]:
    protect = ctypes.CDLL(None, use_errno=True).mprotect
    protect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    protect.restype = ctypes.c_int
    add_write = protection == 1
    if add_write and protect(page, _PAGE, 3):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    try:
        yield
    finally:
        if add_write and protect(page, _PAGE, protection):
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))


@contextmanager
def redirect_slots(slots: list[int], native: int, copied: int) -> Iterator[int]:
    """Patch the caller's already-bound slots for the duration of a safe scope."""
    patched = []
    with _lock:
        entries = [
            (address, ctypes.c_void_p.from_address(address), _page_permissions(address))
            for address in slots
        ]
        if any(cell.value != native for _, cell, _ in entries):
            raise ValueError("Caller slot does not resolve to the selected original function")
        try:
            for address, cell, protection in entries:
                with _writable(address & -_PAGE, protection):
                    cell.value = copied
                    patched.append((address, cell, protection))
            yield len(patched)
        finally:
            for address, cell, protection in reversed(patched):
                with _writable(address & -_PAGE, protection):
                    cell.value = native
