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

"""Experimental Linux AArch64 importer for selected functions from linked ELF DSOs."""

from __future__ import annotations

import bisect
import ctypes
import os
import platform
import shlex
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from tvm_ffi.libinfo import find_dlpack_include_path, find_include_path

from ._elf_memory import BranchIslands, ExecutableMemory, branch_word
from ._elf_redirect import entry_offset, find_slots, redirect_code, redirect_slots
from ._elf_unwind import RegisteredFrames, _Frame, read_frames, register_frames
from .session import ExecutionSession

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from elftools.elf.sections import SymbolTableSection
    from tvm_ffi import Module

try:
    from elftools.elf.elffile import ELFFile
except ImportError:
    ELFFile = None


_REGION = 2 * 1024 * 1024


@dataclass(frozen=True)
class SharedFunction:
    """A named ELF function or a profile extent pinned to a GNU build ID.

    An extent uses the linked ELF virtual address, in bytes, before applying
    load bias. It requires a matching FDE to establish its exact bounds.
    """

    library: str | Path
    symbol: str
    build_id: str | None = None
    vaddr: int | None = None
    size: int | None = None


class PackedFunctions:
    """Own the executable copies and the handles for their original DSOs."""

    def __init__(
        self,
        module: Module | ExecutableMemory,
        libraries: tuple[ctypes.CDLL, ...],
        addresses: tuple[int, ...],
        originals: tuple[int, ...],
        symbols: tuple[str, ...],
        frames: RegisteredFrames | None,
        code: tuple[bytes, ...],
        islands: BranchIslands | None,
    ) -> None:
        self._module = module
        self._libraries = libraries
        self._originals = originals
        self._symbols = symbols
        self._frames = frames
        self._code = code
        self._islands = islands
        self.addresses = addresses

    def __del__(self) -> None:
        if self._frames is not None:
            self._frames.close()

    @property
    def region_base(self) -> int:
        """Return the start of the aligned 2 MiB region containing all copies."""
        return self.addresses[0] & -_REGION

    @contextmanager
    def redirect_plt(self, caller: str | Path, index: int) -> Iterator[int]:
        """Route a caller's dynamic slots to one copy until the scope exits.

        Enter and exit while the slots are quiescent. Wait for calls through the
        copy to finish before exiting. ELF calls bound directly in text keep
        their original destination.
        """
        path = Path(caller).resolve(strict=True)
        dso = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        with path.open("rb") as stream:
            slots = find_slots(ELFFile(stream), _load_bias(dso, path), self._symbols[index])
        with redirect_slots(slots, self._originals[index], self.addresses[index]) as patched:
            yield patched

    @contextmanager
    def redirect_entries(self, indices: Sequence[int]) -> Iterator[int]:
        """Redirect original entries with one AArch64 B each.

        Activate and restore at a quiescent point while no thread is executing
        the affected text pages. Finish all calls before leaving the scope.
        Only trusted ABI entry points or verified profile entries should be selected.
        """
        islands = BranchIslands()
        try:
            patches = []
            for index in indices:
                offset = entry_offset(self._code[index])
                origin = self._originals[index] + offset
                target = islands.target(origin, self.addresses[index] + offset)
                patches.append(
                    (origin, self._code[index][offset : offset + 4], branch_word(origin, target))
                )
            islands.seal()
            with redirect_code(patches) as patched:
                yield patched
        finally:
            islands.close()


class _LinkMap(ctypes.Structure):
    # Public initial fields of glibc's struct link_map.
    _fields_ = (("bias", ctypes.c_size_t), ("name", ctypes.c_char_p))


@dataclass
class _Body:
    symbol: str
    address: int
    code: bytes
    offset: int = 0
    literal_offset: int = 0
    short_islands: int = 0
    executable: tuple[tuple[int, int], ...] = ()
    frame: _Frame | None = None


def _load_bias(dso: ctypes.CDLL, path: Path) -> int:
    dlinfo = ctypes.CDLL(None).dlinfo
    dlinfo.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)
    dlinfo.restype = ctypes.c_int
    link_map = ctypes.POINTER(_LinkMap)()
    rtld_di_linkmap = 2
    if dlinfo(dso._handle, rtld_di_linkmap, ctypes.byref(link_map)) or not link_map:
        raise ValueError(f"dlinfo could not identify {path}")
    mapping = link_map.contents
    if not Path(os.fsdecode(mapping.name)).samefile(path):
        raise ValueError(f"Loaded DSO does not match {path}")
    return mapping.bias


def _index_symbols(
    symbols: SymbolTableSection, names: set[str]
) -> tuple[dict[str, set[tuple[int, int, int]]], dict[int, list[tuple[int, str]]]]:
    functions: dict[str, set[tuple[int, int, int]]] = {}
    mapping_symbols: dict[int, list[tuple[int, str]]] = {}
    for symbol in symbols.iter_symbols():
        section = symbol["st_shndx"]
        if not isinstance(section, int) or section == 0:
            continue
        address = symbol["st_value"]
        mapping = symbol.name.split(".", 1)[0]
        if mapping in {"$d", "$x"}:
            mapping_symbols.setdefault(section, []).append((address, mapping))
        if symbol.name in names and symbol["st_info"]["type"] == "STT_FUNC":
            functions.setdefault(symbol.name, set()).add((section, address, symbol["st_size"]))
    for mappings in mapping_symbols.values():
        mappings.sort()
    return functions, mapping_symbols


def _extent(
    elf: ELFFile, spec: SharedFunction, matches: set[tuple[int, int, int]], unwind: bool
) -> tuple[int, int, int]:
    if spec.vaddr is None and spec.size is None:
        if len(matches) != 1:
            raise ValueError(f"Expected one defined STT_FUNC named {spec.symbol!r}")
        return next(iter(matches))
    if spec.vaddr is None or spec.size is None or spec.size <= 0 or not spec.build_id or not unwind:
        raise ValueError(
            "Profile extents require a virtual address, size, GNU build ID, and unwind=True"
        )
    for index, section in enumerate(elf.iter_sections()):
        base = section["sh_addr"]
        if (
            section["sh_flags"] & 4
            and base <= spec.vaddr < spec.vaddr + spec.size <= base + section["sh_size"]
        ):
            return index, spec.vaddr, spec.size
    raise ValueError(f"Profile extent for {spec.symbol} is outside executable ELF sections")


def _has_embedded_data(mappings: list[tuple[int, str]], address: int, size: int) -> bool:
    index = bisect.bisect_right(mappings, address, key=lambda entry: entry[0])
    if index and mappings[index - 1][1] == "$d":
        return True
    end = bisect.bisect_left(mappings, address + size, key=lambda entry: entry[0])
    return any(mapping == "$d" for _, mapping in mappings[index:end])


def _extract(
    path: Path,
    specs: list[tuple[int, SharedFunction]],
    unwind: bool = False,
    native_edges: bool = False,
) -> tuple[ctypes.CDLL, dict[int, _Body]]:
    if ELFFile is None:
        raise ImportError(
            "Install pyelftools or the OrcJIT elf-import extra to import ELF functions"
        )
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        if (
            elf.elfclass != 64
            or not elf.little_endian
            or elf["e_type"] != "ET_DYN"
            or elf["e_machine"] != "EM_AARCH64"
        ):
            raise ValueError(f"Expected a little-endian AArch64 ELF shared library: {path}")
        symbols = elf.get_section_by_name(".symtab")
        if symbols is None and any(spec.vaddr is None for _, spec in specs):
            raise ValueError(
                f"Named import requires .symtab in {path}. Supply verified profile extents."
            )
        build_id = next(
            (
                note["n_desc"]
                for segment in elf.iter_segments()
                if segment["p_type"] == "PT_NOTE"
                for note in segment.iter_notes()
                if note["n_type"] == "NT_GNU_BUILD_ID"
            ),
            None,
        )
        functions, mappings = (
            _index_symbols(symbols, {spec.symbol for _, spec in specs}) if symbols else ({}, {})
        )
        segments = [
            segment
            for segment in elf.iter_segments()
            if segment["p_type"] == "PT_LOAD" and segment["p_flags"] & 5 == 5
        ]
        contents = {}
        for index, spec in specs:
            if spec.build_id is not None and spec.build_id.lower() != build_id:
                raise ValueError(f"GNU build ID mismatch for {path}")
            section, address, size = _extent(elf, spec, functions.get(spec.symbol, set()), unwind)
            if not size or address % 4 or size % 4:
                raise ValueError(f"Invalid AArch64 extent for {spec.symbol}")
            if _has_embedded_data(mappings.get(section, []), address, size):
                raise ValueError(f"Embedded data in {spec.symbol} is unsupported")
            segment = next(
                (
                    segment
                    for segment in segments
                    if segment["p_vaddr"] <= address
                    and address + size <= segment["p_vaddr"] + segment["p_filesz"]
                ),
                None,
            )
            if segment is None:
                raise ValueError(f"{spec.symbol} is outside readable, executable file segments")
            stream.seek(segment["p_offset"] + address - segment["p_vaddr"])
            code = stream.read(size)
            last = struct.unpack_from("<I", code, size - 4)[0]
            if not native_edges and not _terminal(last, False):
                raise ValueError(f"Cannot prove that {spec.symbol} ends without fallthrough")
            contents[index] = (spec.symbol, address, code)

        dso = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        bias = _load_bias(dso, path)
        executable = tuple(
            (bias + seg["p_vaddr"], bias + seg["p_vaddr"] + seg["p_filesz"]) for seg in segments
        )
        frames = (
            read_frames(elf, bias, {(address, len(code)) for _, address, code in contents.values()})
            if unwind
            else {}
        )
        bodies = {}
        for index, (symbol, address, code) in contents.items():
            loaded = bias + address
            if ctypes.string_at(loaded, len(code)) != code:
                raise ValueError(f"Loaded bytes differ from the file for {symbol}")
            bodies[index] = _Body(
                symbol, loaded, code, executable=executable, frame=frames.get((address, len(code)))
            )
    return dso, bodies


def _signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def _relative(word: int, delta: int, bits: int, shift: int) -> int:
    if delta % 4 or not -(1 << (bits + 1)) <= delta < (1 << (bits + 1)):
        raise ValueError(f"AArch64 {bits}-bit relative reference is out of range")
    mask = (1 << bits) - 1
    return (word & ~(mask << shift)) | (((delta // 4) & mask) << shift)


def _address_instruction(word: int) -> bool:
    return word & 0x1F000000 == 0x10000000  # ADR or ADRP


def _branch_encoding(word: int) -> tuple[int, int] | None:
    if word & 0x7C000000 == 0x14000000:  # B or BL
        return 26, 0
    if word & 0xFF000000 == 0x54000000 or word & 0x7E000000 == 0x34000000:
        return 19, 5  # B.cond, BC.cond, CBZ or CBNZ
    if word & 0x7E000000 == 0x36000000:  # TBZ or TBNZ
        return 14, 5
    return None


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


def _terminal(word: int, native_edges: bool) -> bool:
    if word == 0xD65F03C0 or word & 0xFC000000 == 0x14000000:
        return True
    return native_edges and (
        word & 0xFFFFFC1F in (0xD61F0000, 0xD65F0000) or word & 0xFFE0001F == 0xD4200000
    )


def _reserve_offsets(bodies: list[_Body], native_calls: bool, native_edges: bool = False) -> int:
    end = 0
    for body in bodies:
        body.offset = _align(end, 16)
        last = struct.unpack_from("<I", body.code, len(body.code) - 4)[0]
        implicit = native_edges and not _terminal(last, True)
        body.literal_offset = _align(body.offset + len(body.code) + 4 * implicit, 8)
        literals = sum(
            _address_instruction(word) for (word,) in struct.iter_unpack("<I", body.code)
        )
        end = body.literal_offset + 8 * literals
        if native_calls:
            end += 16 * sum(
                word & 0xFC000000 == 0x94000000 for (word,) in struct.iter_unpack("<I", body.code)
            )
        body.short_islands = end
        if native_edges:
            end += 4 * sum(
                enc is not None and enc[0] < 26
                for enc in (
                    _branch_encoding(word) for (word,) in struct.iter_unpack("<I", body.code)
                )
            )
    if end > _REGION:
        raise ValueError(
            f"Function bytes and fixups require {end} bytes, exceeding one 2 MiB region"
        )
    return end


def _branch_destination(
    body: _Body,
    native: list[_Body],
    starts: list[int],
    target: int,
    word: int,
    pc: int,
    native_edges: bool = False,
) -> int | None:
    index = bisect.bisect_right(starts, target) - 1
    if index < 0 or target >= starts[index] + len(native[index].code):
        return None
    target_body = native[index]
    if not native_edges and target != target_body.address and word & 0xFC000000 == 0x94000000:
        raise ValueError(f"{body.symbol}+{pc - body.address:#x} calls a copied extent's interior")
    return target_body.offset + target - target_body.address


def _write_call_veneer(image: bytearray, offset: int, target: int) -> None:
    # BL has already set LR. Use only the ABI intra-procedure scratch register IP0.
    struct.pack_into("<IIQ", image, offset, 0x58000050, 0xD61F0200, target)


def _unsupported_indirect(word: int, native_calls: bool, native_edges: bool = False) -> bool:
    if word & 0xFE000000 != 0xD6000000 or word == 0xD65F03C0:
        return False
    # BLR already has a process address through the original data or GOT.
    if native_edges and word & 0xFFFFFC1F in (0xD61F0000, 0xD65F0000):
        return False
    return not (native_calls and word & 0xFFFFFC1F == 0xD63F0000)


def _jump(
    offset: int,
    destination: int | None,
    native: int,
    fixups: list[tuple[int, int]],
) -> int:
    if destination is None:
        fixups.append((offset, native))
        return 0x14000000
    return _relative(0x14000000, destination - offset, 26, 0)


def _encode_branch(
    body: _Body,
    image: bytearray,
    word: int,
    encoding: tuple[int, int],
    new_pc: int,
    destination: int | None,
    target: int,
    island_offsets: tuple[int, int],
    native_calls: bool,
    edge_fixups: list[tuple[int, int]] | None,
) -> tuple[int, int, int]:
    bits, shift = encoding
    veneers, short_island = island_offsets
    if destination is None:
        executable = any(lo <= target < hi for lo, hi in body.executable)
        if native_calls and executable and word & 0xFC000000 == 0x94000000:
            destination = veneers
            _write_call_veneer(image, destination, target)
            veneers += 16
        elif edge_fixups is None or not executable:
            raise ValueError(f"{body.symbol}+{new_pc - body.offset:#x} branches outside the pack")
    if destination is not None and -(1 << (bits + 1)) <= destination - new_pc < 1 << (bits + 1):
        return _relative(word, destination - new_pc, bits, shift), veneers, short_island
    if edge_fixups is None:
        raise ValueError(f"AArch64 {bits}-bit relative reference is out of range")
    if bits == 26:
        return _jump(new_pc, destination, target, edge_fixups), veneers, short_island
    fixed = _relative(word, short_island - new_pc, bits, shift)
    island = _jump(short_island, destination, target, edge_fixups)
    struct.pack_into("<I", image, short_island, island)
    return fixed, veneers, short_island + 4


def _pack(
    bodies: list[_Body],
    native_calls: bool = False,
    *,
    edge_fixups: list[tuple[int, int]] | None = None,
) -> bytes:
    native_edges = edge_fixups is not None
    native_calls = native_calls or native_edges
    fixups = edge_fixups if edge_fixups is not None else []
    image = bytearray(_reserve_offsets(bodies, native_calls, native_edges))
    native = sorted(bodies, key=lambda body: body.address)
    starts = [body.address for body in native]
    if any(
        left.address + len(left.code) > right.address for left, right in zip(native, native[1:])
    ):
        raise ValueError("Selected function ranges overlap")
    for body in bodies:
        literals = body.literal_offset
        short_island = body.short_islands
        veneers = literals + 8 * sum(
            _address_instruction(word) for (word,) in struct.iter_unpack("<I", body.code)
        )
        for index, (word,) in enumerate(struct.iter_unpack("<I", body.code)):
            pc = body.address + index * 4
            new_pc = body.offset + index * 4
            fixed = word
            if _address_instruction(word):
                immediate = _signed(((word >> 5) & 0x7FFFF) << 2 | ((word >> 29) & 3), 21)
                if word >> 31:
                    address = (pc & -4096) + (immediate << 12)  # ADRP uses 4 KiB pages.
                else:
                    address = pc + immediate
                # Load the live native address. The original GOT/data and address identity
                # remain in the existing DSO, even when it is outside the JIT slab's reach.
                fixed = _relative(0x58000000 | (word & 31), literals - new_pc, 19, 5)
                struct.pack_into("<Q", image, literals, address)
                literals += 8
            elif encoding := _branch_encoding(word):
                bits, shift = encoding
                target = pc + 4 * _signed((word >> shift) & ((1 << bits) - 1), bits)
                destination = _branch_destination(
                    body, native, starts, target, word, pc, native_edges
                )
                fixed, veneers, short_island = _encode_branch(
                    body,
                    image,
                    word,
                    encoding,
                    new_pc,
                    destination,
                    target,
                    (veneers, short_island),
                    native_calls,
                    edge_fixups,
                )
            elif word & 0x3B000000 == 0x18000000:
                raise ValueError(f"Original literal load in {body.symbol} is unsupported")
            elif _unsupported_indirect(word, native_calls, native_edges):
                raise ValueError(
                    f"Indirect branch or nonstandard return in {body.symbol} is unsupported"
                )
            struct.pack_into("<I", image, new_pc, fixed)
        if native_edges and not _terminal(word, True):
            target = body.address + len(body.code)
            destination = _branch_destination(body, native, starts, target, 0, pc, True)
            if destination is None and not any(lo <= target < hi for lo, hi in body.executable):
                raise ValueError(f"{body.symbol} falls through outside its executable segment")
            offset = body.offset + len(body.code)
            struct.pack_into("<I", image, offset, _jump(offset, destination, target, fixups))
    return bytes(image)


def _load_native_image(
    bodies: list[_Body],
    image: bytes,
    fixups: list[tuple[int, int]],
) -> tuple[ExecutableMemory, BranchIslands, tuple[int, ...]]:
    source = sorted(body.address for body in bodies)[len(bodies) // 2]
    reach = 1 << 27
    region = ExecutableMemory(_REGION, source - reach, source + reach, source, _REGION)
    islands = BranchIslands()
    try:
        code = bytearray(image)
        for offset, target in fixups:
            pc = region.address + offset
            struct.pack_into("<I", code, offset, branch_word(pc, islands.target(pc, target)))
        ctypes.memmove(region.address, bytes(code), len(code))
        islands.seal()
        region.seal()
    except BaseException:
        islands.close()
        region.close()
        raise
    return region, islands, tuple(region.address + body.offset for body in bodies)


def _build(image: bytes, bodies: list[_Body], compiler: list[str], work: Path) -> tuple[Path, Path]:
    (work / "pack.bin").write_bytes(image)
    assembly = ['.section .text.tvm_ffi_elf_pack,"ax",@progbits', ".balign 16"]
    declarations = ["#include <tvm/ffi/function.h>"]
    names = []
    for index, body in enumerate(bodies):
        name = f"tvm_ffi_elf_copy_{index}"
        names.append(name)
        end = bodies[index + 1].offset if index + 1 < len(bodies) else len(image)
        assembly.extend(
            (
                f".global {name}",
                f".type {name}, %function",
                f"{name}:",
                f'.incbin "pack.bin", {body.offset}, {end - body.offset}',
                f".size {name}, {len(body.code)}",
            )
        )
        declarations.append(f'extern "C" void {name}();')
    assembly.append('.section .note.GNU-stack,"",@progbits')
    declarations.extend(
        (
            "int64_t CopyAddress(int32_t index) {",
            "  static void (*const addresses[])() = {" + ", ".join(names) + "};",
            f"  if (index < 0 || index >= {len(names)}) return 0;",
            "  return reinterpret_cast<int64_t>(addresses[index]);",
            "}",
            "TVM_FFI_DLL_EXPORT_TYPED_FUNC(copy_address, CopyAddress);",
        )
    )
    (work / "pack.S").write_text("\n".join(assembly) + "\n")
    (work / "addresses.cc").write_text("\n".join(declarations) + "\n")
    subprocess.run([*compiler, "-c", "pack.S", "-o", "pack.o"], cwd=work, check=True)
    subprocess.run(
        [
            *compiler,
            "-std=c++17",
            "-fPIC",
            "-O2",
            "-I",
            find_include_path(),
            "-I",
            find_dlpack_include_path(),
            "-mno-outline-atomics",
            "-c",
            "addresses.cc",
            "-o",
            "addresses.o",
        ],
        cwd=work,
        check=True,
    )
    return work / "pack.o", work / "addresses.o"


def load_shared_functions(
    functions: Sequence[SharedFunction],
    *,
    cxx: str | None = None,
    native_calls: bool = False,
    unwind: bool = False,
    native_edges: bool = False,
) -> PackedFunctions:
    """Load a vetted set of AArch64 functions from linked DSOs.

    Set native_calls=True for direct BL instructions targeting the original DSO
    and ordinary indirect calls to native code. Set unwind=True for supported
    ELF FDEs. With native_edges=True, use an aligned executable mapping and
    direct branch islands for original continuation addresses. Use the correct
    native ABI and retain the returned object while any caller can use the copy.
    """
    if sys.platform != "linux" or platform.machine() != "aarch64":
        raise NotImplementedError("Linked ELF import currently requires Linux AArch64")
    if not functions:
        raise ValueError("Select at least one function")
    compiler = cxx if cxx is not None else os.environ.get("CXX", "c++")
    command = shlex.split(compiler)
    if not command:
        raise ValueError("CXX must name a compiler command")
    libraries = []
    selected: dict[Path, list[tuple[int, SharedFunction]]] = {}
    by_index = {}
    for index, spec in enumerate(functions):
        selected.setdefault(Path(spec.library).resolve(strict=True), []).append((index, spec))
    for path, specs in selected.items():
        dso, bodies = _extract(path, specs, unwind, native_edges)
        libraries.append(dso)
        by_index.update(bodies)
    ordered = [by_index[index] for index in range(len(functions))]
    edge_fixups: list[tuple[int, int]] | None = [] if native_edges else None
    image = _pack(ordered, native_calls, edge_fixups=edge_fixups)
    islands = None
    module: Module | ExecutableMemory
    if edge_fixups is not None:
        module, islands, addresses = _load_native_image(ordered, image, edge_fixups)
    else:
        session = ExecutionSession(slab_size=8 * 1024 * 1024)
        with tempfile.TemporaryDirectory(prefix="tvm-ffi-elf-pack-") as directory:
            objects = _build(image, ordered, command, Path(directory))
            module = session.load_module(objects, name="elf_function_pack", cxx=compiler)
            addresses = tuple(module.copy_address(index) for index in range(len(ordered)))
    base = addresses[0]
    if base // _REGION != (base + len(image) - 1) // _REGION or any(
        addr != base + body.offset for addr, body in zip(addresses, ordered)
    ):
        raise RuntimeError("ORCJIT did not place the function pack in one aligned 2 MiB region")
    frame_registration = register_frames(
        tuple(
            (addr, body.frame) for addr, body in zip(addresses, ordered) if body.frame is not None
        )
    )
    return PackedFunctions(
        module,
        tuple(libraries),
        addresses,
        tuple(body.address for body in ordered),
        tuple(body.symbol for body in ordered),
        frame_registration,
        tuple(body.code for body in ordered),
        islands,
    )
