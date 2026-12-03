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

"""Read and register unwind rows for the Linux AArch64 ELF importer."""

from __future__ import annotations

import ctypes
import struct
import weakref
from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from elftools.elf.elffile import ELFFile

_Segments = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _Frame:
    cie: bytes
    instructions: bytes
    size: int
    lsda: int | None


def _uleb(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError("Invalid or unsupported LEB128 in ELF unwind data")


def _memory(pointer: int, limit: int, segments: _Segments) -> bytes:
    for start, end in segments:
        if start <= pointer < end:
            return ctypes.string_at(pointer, min(limit, end - pointer))
    raise ValueError("ELF unwind reference is outside the readable DSO")


def _pointer(
    data: bytes, offset: int, encoding: int, base: int, segments: _Segments
) -> tuple[int, int]:
    if encoding == 0:
        value = struct.unpack_from("<Q", data, offset)[0]
        return value, offset + 8
    form = encoding & 0x7F
    if form not in (0x1B, 0x1C):  # PC-relative signed data4/data8.
        raise ValueError(f"Unsupported ELF unwind pointer encoding {encoding:#x}")
    fmt = "<i" if form == 0x1B else "<q"
    size = struct.calcsize(fmt)
    delta = struct.unpack_from(fmt, data, offset)[0]
    if not delta:
        return 0, offset + size
    pointer = base + offset + delta
    if encoding & 0x80:
        pointer = struct.unpack("<Q", _memory(pointer, 8, segments))[0]
    return pointer, offset + size


def _call_site_value(data: bytes, cursor: int, encoding: int) -> tuple[int, int]:
    if encoding == 1:
        return _uleb(data, cursor)
    formats = {2: "<H", 3: "<I", 4: "<Q", 0x0A: "<h", 0x0B: "<i", 0x0C: "<q"}
    if encoding not in formats:
        raise ValueError(f"Unsupported LSDA call-site encoding {encoding:#x}")
    fmt = formats[encoding]
    return struct.unpack_from(fmt, data, cursor)[0], cursor + struct.calcsize(fmt)


def _verify_lsda(pointer: int, size: int, segments: _Segments, executable: _Segments) -> None:
    data = _memory(pointer, 65536, segments)
    landing_base = None
    offset = 1
    if data[0] != 0xFF:
        landing_base, offset = _pointer(data, offset, data[0], pointer, segments)
    type_encoding = data[offset]
    offset += 1
    if type_encoding != 0xFF:
        _, offset = _uleb(data, offset)  # Type table stays at its original address.
    encoding = data[offset]
    length, cursor = _uleb(data, offset + 1)
    end = cursor + length
    while cursor < end:
        start, cursor = _call_site_value(data, cursor, encoding)
        length, cursor = _call_site_value(data, cursor, encoding)
        landing, cursor = _call_site_value(data, cursor, encoding)
        _, cursor = _uleb(data, cursor)
        if not 0 <= start <= start + length <= size:
            raise ValueError("LSDA refers to an exception range outside the copied function")
        if landing_base is None and not 0 <= landing < size:
            raise ValueError("Implicit LSDA landing pad is outside the copied function")
        if (
            landing_base is not None
            and landing
            and not any(lo <= landing_base + landing < hi for lo, hi in executable)
        ):
            raise ValueError("Explicit LSDA landing pad is outside original executable mappings")
    if cursor != end:
        raise ValueError("Malformed LSDA call-site table")


def _cie(data: bytes, offset: int, base: int, segments: _Segments) -> tuple[bytes, int | None]:
    length, identifier = struct.unpack_from("<II", data, offset)
    start = offset + 8
    if identifier or data[start] != 1 or length >= 0xFFFFFFF0:
        raise ValueError("Expected a DWARF32 version-1 ELF CIE")
    finish = offset + 4 + length
    nul = data.index(0, start + 1, finish)
    augmentation = data[start + 1 : nul]
    if augmentation not in (b"zR", b"zPR", b"zPLR"):
        raise ValueError(f"Unsupported ELF CIE augmentation {augmentation!r}")
    _, cursor = _uleb(data, nul + 1)  # Preserve exact code alignment encoding.
    _, cursor = _uleb(data, cursor)  # Likewise for the signed data alignment.
    prefix = data[start : cursor + 1]  # Version 1 encodes the RA register as one byte.
    aug_len, cursor = _uleb(data, cursor + 1)
    aug_end = cursor + aug_len
    lsda_encoding = None
    payload = b"\0"  # Re-encode R as an absolute address.
    if augmentation in (b"zPR", b"zPLR"):
        personality, cursor = _pointer(data, cursor + 1, data[cursor], base, segments)
        payload = struct.pack("<BQ", 0, personality)
        if augmentation == b"zPLR":
            lsda_encoding = data[cursor]
            cursor += 1
            payload += b"\0"  # Absolute L.
        payload += b"\0"  # Absolute R.
    if cursor + 1 != aug_end or data[cursor] != 0x1B:
        raise ValueError("Expected PC-relative sdata4 ELF FDE initial locations")
    translated = prefix + bytes([len(payload)]) + payload + data[aug_end:finish]
    return translated, lsda_encoding


def _read_frame(
    data: bytes,
    offset: int,
    native_base: int,
    segments: _Segments,
    size: int,
    address: int,
    executable: _Segments = (),
) -> _Frame:
    length, delta = struct.unpack_from("<II", data, offset)
    end = offset + 4 + length
    if not delta or length >= 0xFFFFFFF0 or end > len(data):
        raise ValueError("Invalid DWARF32 ELF FDE")
    cie, lsda_encoding = _cie(data, offset + 4 - delta, native_base, segments)
    first, cursor = _pointer(data, offset + 8, 0x1B, native_base, segments)
    extent = struct.unpack_from("<I", data, cursor)[0]
    if first != address or extent != size:
        raise ValueError("Function and its ELF FDE must have matching extents")
    aug_len, cursor = _uleb(data, cursor + 4)
    lsda = None
    if lsda_encoding is not None:
        lsda, _ = _pointer(data, cursor, lsda_encoding, native_base, segments)
        if lsda:
            _verify_lsda(lsda, size, segments, executable)
    return _Frame(cie, data[cursor + aug_len : end], extent, lsda)


def read_frames(
    elf: ELFFile, bias: int, selections: set[tuple[int, int]]
) -> dict[tuple[int, int], _Frame]:
    """Find each selected FDE through the linked ELF's sorted unwind index."""
    header = elf.get_section_by_name(".eh_frame_hdr")
    frame = elf.get_section_by_name(".eh_frame")
    if header is None or frame is None:
        raise ValueError("Unwind import requires .eh_frame and .eh_frame_hdr")
    index = header.data()
    if index[:4] != bytes([1, 0x1B, 3, 0x3B]):
        raise ValueError("Unsupported ELF .eh_frame_hdr index encoding")
    count = struct.unpack_from("<I", index, 8)[0]
    entries = memoryview(index)[12 : 12 + 8 * count]
    if len(entries) != 8 * count:
        raise ValueError("Truncated ELF .eh_frame_hdr index")
    entries = entries.cast("i")
    eh = frame.data()
    header_base = header["sh_addr"]
    frame_base = frame["sh_addr"]
    native_base = bias + frame_base
    readable = tuple(
        (bias + seg["p_vaddr"], bias + seg["p_vaddr"] + seg["p_memsz"])
        for seg in elf.iter_segments()
        if seg["p_type"] == "PT_LOAD" and seg["p_flags"] & 4
    )
    executable = tuple(
        (bias + seg["p_vaddr"], bias + seg["p_vaddr"] + seg["p_memsz"])
        for seg in elf.iter_segments()
        if seg["p_type"] == "PT_LOAD" and seg["p_flags"] & 1
    )
    frames = {}
    for address, size in selections:
        key = address - header_base
        row = bisect_left(range(count), key, key=lambda i: entries[2 * i])
        if row == count or entries[2 * row] != key:
            raise ValueError(f"No ELF unwind entry for function {address:#x}")
        offset = entries[2 * row + 1] + header_base - frame_base
        if not 0 <= offset < len(eh):
            raise ValueError("ELF FDE offset is outside .eh_frame")
        frames[address, size] = _read_frame(
            eh, offset, native_base, readable, size, bias + address, executable
        )
    return frames


def _record(body: bytes) -> bytes:
    padding = b"\0" * (-len(body) % 4)
    return struct.pack("<I", len(body) + len(padding)) + body + padding


def _encode(frames: tuple[tuple[int, _Frame], ...]) -> bytes:
    table = bytearray()
    for address, frame in frames:
        cie_offset = len(table)
        table.extend(_record(b"\0" * 4 + frame.cie))
        fde_prefix = struct.pack("<IQQ", len(table) + 4 - cie_offset, address, frame.size)
        augmentation = b"\0" if frame.lsda is None else struct.pack("<BQ", 8, frame.lsda)
        table.extend(_record(fde_prefix + augmentation + frame.instructions))
    table.extend(b"\0" * 4)
    return bytes(table)


class RegisteredFrames:
    """Keep a libgcc unwind table alive until explicitly closed."""

    def __init__(self, payload: bytes) -> None:
        self._buffer = ctypes.create_string_buffer(payload)
        libgcc = ctypes.CDLL("libgcc_s.so.1")
        attach = getattr(libgcc, "__register_frame")
        detach = getattr(libgcc, "__deregister_frame")
        attach.argtypes = (ctypes.c_void_p,)
        attach.restype = None
        detach.argtypes = (ctypes.c_void_p,)
        detach.restype = ctypes.c_void_p
        attach(self._buffer)
        self.close = weakref.finalize(self, detach, self._buffer)


def register_frames(frames: tuple[tuple[int, _Frame], ...]) -> RegisteredFrames | None:
    """Register translated frames with the Linux process unwinder."""
    return RegisteredFrames(_encode(frames)) if frames else None
