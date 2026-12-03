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
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Compare a static selection with linker GC and execute both native libraries."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from elftools.elf.elffile import ELFFile

HERE = Path(__file__).resolve().parent
ANALYZER = HERE.parents[1] / "python/tvm_ffi_orcjit/elf_reachability.py"
EXPECTED = {"entry", "route", "add", "scale", "leaf"}
UNIVERSE = EXPECTED | {"unused_entry", "unused_library", "invoke_callback"}


class _IntegerAny(ctypes.Structure):
    """The integer variant of TVMFFIAny from include/tvm/ffi/c_api.h."""

    _fields_ = (
        ("type_index", ctypes.c_int32),
        ("zero_padding", ctypes.c_uint32),
        ("v_int64", ctypes.c_int64),
    )


def function_names(path: Path) -> set[str]:
    """Read defined functions, excluding linker-generated helpers by the caller."""
    with path.open("rb") as stream:
        table = ELFFile(stream).get_section_by_name(".symtab")
        return {
            symbol.name
            for symbol in table.iter_symbols()
            if symbol["st_info"]["type"] == "STT_FUNC" and symbol["st_shndx"] != "SHN_UNDEF"
        }


def _check_tvm_example(work: Path, compiler: list[str], run: Callable[[list[str]], None]) -> dict:
    repo = HERE.parents[3]
    source = HERE.parent / "quick-start/add_c.c"
    obj, library_path = work / "add_c.o", work / "ffi-pruned.so"
    root = "__tvm_ffi_fibonacci"
    run(
        [
            *compiler,
            "-O1",
            "-fPIC",
            "-fno-inline",
            "-ffunction-sections",
            "-fdata-sections",
            "-I",
            str(repo / "include"),
            "-I",
            str(repo / "3rdparty/dlpack/include"),
            "-c",
            str(source),
            "-o",
            str(obj),
        ]
    )
    report_path = work / "ffi-selection.json"
    run([sys.executable, str(ANALYZER), str(obj), "--root", root, "--output", str(report_path)])
    report = json.loads(report_path.read_text())
    predicted = {function["symbol"] for function in report["functions"]}
    assert predicted == {root, "fib"}, predicted
    assert report["summary"]["universe"]["function_symbols"] == 4
    assert not report["external_references"], report["external_references"]
    # The existing example exports three ABI entry points. Limit the link's
    # exports to the requested root; otherwise all exports remain GC roots.
    version_script = work / "ffi.exports"
    version_script.write_text("{ global: __tvm_ffi_fibonacci; local: *; };\n")
    run(
        [
            *compiler,
            "-shared",
            "-Wl,--gc-sections",
            f"-Wl,--version-script={version_script}",
            str(obj),
            "-o",
            str(library_path),
        ]
    )
    fixture_symbols = {root, "fib", "__tvm_ffi_add", "__tvm_ffi_multiply"}
    assert function_names(library_path) & fixture_symbols == predicted
    library = ctypes.CDLL(str(library_path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
    function = getattr(library, root)
    pointer = ctypes.POINTER(_IntegerAny)
    function.argtypes = [ctypes.c_void_p, pointer, ctypes.c_int32, pointer]
    function.restype = ctypes.c_int
    assert ctypes.sizeof(_IntegerAny) == 16
    current, following = 0, 1
    for n in range(20):
        arg, result = _IntegerAny(1, 0, n), _IntegerAny()
        assert function(None, ctypes.byref(arg), 1, ctypes.byref(result)) == 0
        assert (result.type_index, result.zero_padding, result.v_int64) == (1, 0, current)
        current, following = following, current + following
    return {
        "source": "addons/tvm_ffi_orcjit/examples/quick-start/add_c.c",
        "root": root,
        "summary": report["summary"],
        "selected_functions": sorted(predicted),
        "matches_linker_gc": True,
        "abi_calls_checked": 20,
    }


def main() -> None:
    """Compile, analyze, independently prune with the linker, and check execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error(
            "Native execution requires Linux; cross-architecture unit tests also run on macOS"
        )
    work = args.output_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    compiler = shlex.split(os.environ.get("CC", "clang"))
    objects = [work / "entry.o", work / "library.o"]
    commands = []

    def run(command: list[str]) -> None:
        commands.append(command)
        subprocess.run(command, check=True)

    for obj in objects:
        run(
            [
                *compiler,
                "-O1",
                "-fPIC",
                "-fno-inline",
                "-fvisibility=hidden",
                "-ffunction-sections",
                "-fdata-sections",
                "-c",
                str(HERE / obj.with_suffix(".c").name),
                "-o",
                str(obj),
            ]
        )
    run(
        [
            sys.executable,
            str(ANALYZER),
            *map(str, objects),
            "--root",
            "entry",
            "--output",
            str(work / "selection.json"),
        ]
    )
    report = json.loads((work / "selection.json").read_text())
    predicted = {function["symbol"] for function in report["functions"]}
    assert predicted == EXPECTED, predicted
    assert not report["external_references"], report["external_references"]
    assert report["indirect_sites"], "The fixture must exercise real indirect dispatch"
    assert not report["undecoded_ranges"], report["undecoded_ranges"]
    libraries = []
    for name, flags in (("full", []), ("pruned", ["-Wl,--gc-sections"])):
        path = work / f"{name}.so"
        # Independent oracle: only entry is exported. The linker computes its own
        # closure; it is not given the analyzer's selection.
        run([*compiler, "-shared", *flags, *map(str, objects), "-o", str(path)])
        present = function_names(path) & UNIVERSE
        assert present == (UNIVERSE if name == "full" else predicted), present
        library = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        library.entry.argtypes = [ctypes.c_int, ctypes.c_int]
        library.entry.restype = ctypes.c_int
        libraries.append(library)
    checks = 0
    for x in range(-100, 101):
        for op in range(4):
            expected = (x * 2 if op & 1 else x + 10) + 4
            for library in libraries:
                assert library.entry(x, op) == expected, (x, op, expected)
            checks += 1
    result = {
        "architecture": platform.machine(),
        "compiler": subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0],
        "summary": report["summary"],
        "selected_functions": sorted(predicted),
        "excluded_functions": sorted(UNIVERSE - predicted),
        "matches_linker_gc": True,
        "input_pairs_checked_per_library": checks,
        "indirect_sites_reported": len(report["indirect_sites"]),
        "external_references": len(report["external_references"]),
        "runtime_complete": report["runtime_complete"],
        "existing_tvm_ffi_example": _check_tvm_example(work, compiler, run),
        "commands": commands,
    }
    (work / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
