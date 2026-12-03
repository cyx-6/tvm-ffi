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

"""Check extraction, relocation, and co-location of linked AArch64 code."""

from __future__ import annotations

import ctypes
import os
import platform
import shlex
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from tvm_ffi_orcjit._elf_memory import BranchIslands, ExecutableMemory, branch_word
from tvm_ffi_orcjit._elf_redirect import entry_offset
from tvm_ffi_orcjit._elf_unwind import _pointer, _verify_lsda
from tvm_ffi_orcjit.elf_import import SharedFunction, _Body, _pack, load_shared_functions

_RET = 0xD65F03C0


def test_pack_relinks_branch_and_preserves_native_address() -> None:
    """Move a direct branch while retaining its callee's native page reference."""
    route = _Body("route", 0x1000, struct.pack("<I", 0x14000040))  # B 0x1100
    leaf = _Body("leaf", 0x1100, struct.pack("<II", 0xB0000001, _RET))  # ADRP x1, 0x2000
    result = _pack([leaf, route])
    assert struct.unpack_from("<Q", result, leaf.literal_offset) == (0x2000,)
    assert struct.unpack_from("<I", result, route.offset) == (0x17FFFFFC,)  # B -16


def test_pack_rejects_unselected_and_indirect_branches() -> None:
    """Reject control flow the draft cannot relocate."""
    with pytest.raises(ValueError, match="branches outside the pack"):
        _pack([_Body("route", 0x1000, struct.pack("<I", 0x14000040))])
    with pytest.raises(ValueError, match="Indirect branch"):
        _pack([_Body("computed", 0x1000, struct.pack("<II", 0xD61F0000, _RET))])


def test_pack_retargets_native_call_through_veneer() -> None:
    """Keep the native target and update the copied BL's local displacement."""
    caller = _Body(
        "caller", 0x1000, struct.pack("<II", 0x94000040, _RET), executable=((0x1000, 0x2000),)
    )
    with pytest.raises(ValueError, match="branches outside the pack"):
        _pack([caller])
    result = _pack([caller], native_calls=True)
    assert struct.unpack("<IIIIQ", result) == (0x94000002, _RET, 0x58000050, 0xD61F0200, 0x1100)


def test_pack_relinks_split_extent_and_preserves_indirect_call() -> None:
    """Keep a split fragment offset and leave an explicit native BLR intact."""
    head = _Body("head", 0x1000, struct.pack("<I", 0x14000041))  # B 0x1104
    tail = _Body("cold", 0x1100, struct.pack("<II", 0xD63F0000, _RET))  # BLR x0
    image = _pack([head, tail], native_calls=True)
    assert struct.unpack_from("<I", image) == (0x14000005,)
    assert struct.unpack_from("<II", image, tail.offset) == (0xD63F0000, _RET)


def test_pack_records_native_conditional_and_fallthrough() -> None:
    """Use a local island for CBZ and preserve the adjacent native continuation."""
    head = _Body(
        "head", 0x1000, struct.pack("<II", 0xB4000800, 0x91000400), executable=((0x1000, 0x1200),)
    )
    edges = []
    image = _pack([head], edge_fixups=edges)
    assert struct.unpack_from("<I", image, 0) == (0xB4000080,)
    assert edges == [(16, 0x1100), (8, 0x1008)]


def test_decode_bolt_unwind_pointer() -> None:
    """Decode signed 64-bit PC-relative unwind pointers without truncation."""
    data = bytes(4) + struct.pack("<q", -(1 << 33))
    assert _pointer(data, 4, 0x1C, 1 << 34, ()) == ((1 << 33) + 4, 12)


def test_explicit_landing_pad_keeps_native_target() -> None:
    """Validate a landing pad in original text beyond the copied function's end."""
    lsda = b"\x00" + struct.pack("<Q", 0x5000) + bytes([0xFF, 3, 13])
    lsda += struct.pack("<IIIB", 0, 4, 24, 0)
    table = ctypes.create_string_buffer(lsda)
    start = ctypes.addressof(table)
    _verify_lsda(start, 8, ((start, start + len(lsda)),), ((0x5000, 0x5100),))


def test_patch_offset_preserves_landing_prefix() -> None:
    """Leave both BTI and pointer-authentication instructions at the original entry."""
    prefix = struct.pack("<II", 0xD503245F, 0xD503233F)
    assert entry_offset(prefix + struct.pack("<I", _RET)) == 8
    with pytest.raises(ValueError, match="No instruction follows"):
        entry_offset(prefix)


def _link_dso(path: Path, source: str) -> None:
    asm = path.with_suffix(".S")
    asm.write_text(source)
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run([*compiler, "-shared", "-Wl,--build-id", str(asm), "-o", str(path)], check=True)


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "aarch64", reason="Requires Linux AArch64"
)
def test_import_two_linked_dsos_keeps_live_state(tmp_path: Path) -> None:
    """Execute copies from two DSOs inside one region with shared native state."""
    pytest.importorskip("elftools")
    first = tmp_path / "libfirst.so"
    second = tmp_path / "libsecond.so"
    _link_dso(
        first,
        """
        .text
        .global use_value
        .type use_value, %function
        use_value:
          b leaf
        .size use_value, .-use_value
        .type leaf, %function
        leaf:
          adrp x1, value
          ldr x1, [x1, :lo12:value]
          add x0, x0, x1
          ret
        .size leaf, .-leaf
        .global set_value
        .type set_value, %function
        set_value:
          adrp x1, value
          str x0, [x1, :lo12:value]
          ret
        .size set_value, .-set_value
        .data
        .balign 8
        value: .xword 4
        .section .note.GNU-stack,"",@progbits
    """,
    )
    _link_dso(
        second,
        """
        .text
        .global triple
        .type triple, %function
        triple:
          add x0, x0, x0, lsl #1
          ret
        .size triple, .-triple
        .section .note.GNU-stack,"",@progbits
    """,
    )

    native = ctypes.CDLL(str(first))
    native.use_value.argtypes = (ctypes.c_int64,)
    native.use_value.restype = ctypes.c_int64
    native.set_value.argtypes = (ctypes.c_int64,)
    native.set_value.restype = None
    selection = [
        SharedFunction(first, "use_value"),
        SharedFunction(second, "triple"),
        SharedFunction(first, "leaf"),
    ]
    pack = load_shared_functions(selection)
    native_address = ctypes.cast(native.use_value, ctypes.c_void_p).value
    assert pack.addresses[0] != native_address
    assert all(address & -(2 * 1024 * 1024) == pack.region_base for address in pack.addresses)
    assert len(set(pack.addresses)) == 3
    signature = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64)
    use_value, triple, leaf = (signature(address) for address in pack.addresses)
    assert use_value(5) == native.use_value(5) == leaf(5) == 9
    assert triple(5) == 15
    native.set_value(20)
    assert use_value(5) == native.use_value(5) == leaf(5) == 25

    with pytest.raises(ValueError, match="GNU build ID mismatch"):
        load_shared_functions([SharedFunction(first, "leaf", build_id="00")])
    with pytest.raises(ValueError, match="branches outside the pack"):
        load_shared_functions([SharedFunction(first, "use_value")])


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "aarch64", reason="Requires Linux AArch64"
)
def test_native_calls_unwind_and_redirect_plt(tmp_path: Path) -> None:
    """Catch through a moved frame and restore the original bound caller slots."""
    elftools = pytest.importorskip("elftools.elf.elffile")
    asm = tmp_path / "bridge.S"
    asm.write_text("""
        .text
        .global bridge
        .type bridge, %function
        bridge:
          .cfi_startproc
          stp x29, x30, [sp, #-16]!
          .cfi_def_cfa_offset 16
          .cfi_offset 29, -16
          .cfi_offset 30, -8
          bl native_throw
          ldp x29, x30, [sp], #16
          .cfi_restore 29
          .cfi_restore 30
          .cfi_def_cfa_offset 0
          ret
          .cfi_endproc
        .size bridge, .-bridge
        .section .note.GNU-stack,"",@progbits
    """)
    dso_path = tmp_path / "libthrow.so"
    source = tmp_path / "throw.cc"
    source.write_text(
        """
        extern "C" __attribute__((visibility("hidden"))) void native_throw() { throw 73; }
        extern "C" int local_catch() {
          try { native_throw(); } catch (int value) { return value + 2; }
          return -1;
        }
        """
    )
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [
            *compiler,
            "-shared",
            "-fPIC",
            "-Wl,--build-id",
            str(asm),
            str(source),
            "-o",
            str(dso_path),
        ],
        check=True,
    )

    caller_path = tmp_path / "libcaller.so"
    caller_source = tmp_path / "caller.cc"
    caller_source.write_text("""
        #include <stdint.h>
        extern "C" void bridge();
        extern "C" uintptr_t bound_bridge() { return reinterpret_cast<uintptr_t>(&bridge); }
        extern "C" int invoke() {
          try { bridge(); } catch (int value) { return value; }
          return -1;
        }
    """)
    subprocess.run(
        [
            *compiler,
            "-shared",
            "-fPIC",
            "-Wl,-z,relro,-z,now",
            str(caller_source),
            str(dso_path),
            "-o",
            str(caller_path),
        ],
        check=True,
    )

    caller = ctypes.CDLL(str(caller_path))
    caller.bound_bridge.restype = ctypes.c_uint64
    native = caller.bound_bridge()
    assert caller.invoke() == 73
    with dso_path.open("rb") as stream:
        elf = elftools.ELFFile(stream)
        symtab = elf.get_section_by_name(".symtab")
        build_id = next(elf.get_section_by_name(".note.gnu.build-id").iter_notes())["n_desc"]
        selection = []
        for name in ("bridge", "local_catch"):
            symbol = symtab.get_symbol_by_name(name)[0]
            selection.append(
                SharedFunction(dso_path, name, build_id, symbol["st_value"], symbol["st_size"])
            )
    stripped = tmp_path / "libthrow-stripped.so"
    subprocess.run(["strip", "--strip-all", "-o", str(stripped), str(dso_path)], check=True)
    with stripped.open("rb") as stream:
        assert elftools.ELFFile(stream).get_section_by_name(".symtab") is None
    cold = selection[1]
    load_stripped = SharedFunction(stripped, cold.symbol, cold.build_id, cold.vaddr, cold.size)
    pack = load_shared_functions([selection[0], load_stripped], native_calls=True, unwind=True)
    assert ctypes.CFUNCTYPE(ctypes.c_int)(pack.addresses[1])() == 75
    assert native != pack.addresses[0]
    with pack.redirect_plt(caller_path, 0) as slots:
        assert slots > 0
        assert caller.bound_bridge() == pack.addresses[0]
        assert caller.invoke() == 73
    assert caller.bound_bridge() == native
    assert caller.invoke() == 73


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "aarch64", reason="Requires Linux AArch64"
)
def test_profile_edges_and_direct_entry_redirection(tmp_path: Path) -> None:
    """Run native continuations and prove an intra-DSO caller runs the copy."""
    pytest.importorskip("elftools")
    library = tmp_path / "libedges.so"
    _link_dso(
        library,
        """
        .text
        .global fragment
        .type fragment, %function
        fragment:
          .cfi_startproc
          .cfi_personality 0x1b, personality
          cbz x0, .Lzero
          add x0, x0, #1
          .cfi_endproc
        .size fragment, .-fragment
          add x0, x0, #5
          ret
        .Lzero:
          mov x0, #31
          ret
        personality:
          mov w0, #8
          ret
        .type probe, %function
        probe:
          .cfi_startproc
          .inst 0xd503233f
          .cfi_negate_ra_state
          stp x29, x30, [sp, #-16]!
          .cfi_def_cfa_offset 16
          .cfi_offset 29, -16
          .cfi_offset 30, -8
          bl capture_lr
          ldp x29, x30, [sp], #16
          .cfi_def_cfa_offset 0
          .cfi_restore 29
          .cfi_restore 30
          .inst 0xd50323bf
          .cfi_negate_ra_state
          ret
          .cfi_endproc
        .size probe, .-probe
        capture_lr:
          mov x0, x30
          ret
        .global call_direct
        .type call_direct, %function
        call_direct:
          b probe
        .size call_direct, .-call_direct
        .section .note.GNU-stack,"",@progbits
    """,
    )
    native = ctypes.CDLL(str(library))
    native.call_direct.restype = ctypes.c_uint64
    original_pc = native.call_direct()
    pack = load_shared_functions(
        [SharedFunction(library, "fragment"), SharedFunction(library, "probe")],
        native_edges=True,
        unwind=True,
    )
    fragment = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)(pack.addresses[0])
    assert fragment(0) == 31
    assert fragment(3) == 9
    with pack.redirect_entries([1]) as count:
        assert count == 1
        assert ctypes.c_uint32.from_address(original_pc - 12).value == 0xD503233F
        assert native.call_direct() == pack.addresses[1] + 12
    assert native.call_direct() == original_pc


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "aarch64", reason="Requires Linux AArch64"
)
def test_far_branches_preserve_registers() -> None:
    """Execute a branch chain across a distance larger than the AArch64 B range."""
    origin = ExecutableMemory(4096, 1 << 30, 3 << 29, 1 << 30)
    target = ExecutableMemory(4096, 2 << 30, 5 << 29, 2 << 30)
    islands = BranchIslands()
    try:
        head = islands.target(origin.address, target.address)
        ctypes.memmove(origin.address, struct.pack("<I", branch_word(origin.address, head)), 4)
        ctypes.memmove(target.address, struct.pack("<II", 0x91001C00, _RET), 8)  # add x0, x0, #7
        target.seal()
        islands.seal()
        origin.seal()
        entry = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_uint64)(origin.address)
        assert entry(55) == 62
    finally:
        islands.close()
        origin.close()
        target.close()
