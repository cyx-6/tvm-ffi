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
