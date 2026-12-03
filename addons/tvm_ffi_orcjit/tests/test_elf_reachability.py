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

"""Cross-compile ELF fixtures; no TVM runtime or native extension is needed."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "python/tvm_ffi_orcjit/elf_reachability.py"
# Load the standalone analyzer without importing the native ORC package initializer.
SPEC = importlib.util.spec_from_file_location("standalone_elf_reachability", SCRIPT)
ANALYZER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ANALYZER
SPEC.loader.exec_module(ANALYZER)
_Compiler = Callable[..., Path]


@pytest.fixture(params=["x86_64-linux-gnu", "aarch64-linux-gnu"])
def compile_object(request: pytest.FixtureRequest, tmp_path: Path) -> _Compiler:
    """Compile header-free C to either ELF architecture, including on macOS."""
    compiler = shutil.which("clang")
    assert compiler, "clang is required; do not silently skip the cross-architecture checks"

    def compile_source(name: str, source: str, *, split: bool = True) -> Path:
        path = tmp_path / f"{name}.o"
        flags = ["-ffunction-sections", "-fdata-sections"] if split else []
        subprocess.run(
            [
                compiler,
                f"--target={request.param}",
                "-O1",
                "-fPIC",
                "-fno-inline",
                *flags,
                "-x",
                "c",
                "-c",
                "-",
                "-o",
                str(path),
            ],
            input=source,
            text=True,
            check=True,
            capture_output=True,
        )
        return path

    return compile_source


def selected(report: dict) -> set[str]:
    """Return selected function symbol names."""
    return {function["symbol"] for function in report["functions"]}


def test_transitive_cross_object_and_function_pointer_table(compile_object: _Compiler) -> None:
    """Keep both table targets and their callees, without retaining dead functions."""
    entry = compile_object(
        "entry",
        "extern int route(int, int); extern int bias;"
        "int entry(int x, int op) { return route(x, op) + bias; }"
        "int unused_entry(int x) { return x - 10; }",
    )
    library = compile_object(
        "library",
        "int bias = 4;"
        "int leaf(int x) { return x + 3; }"
        "int add(int x) { return leaf(x) + 7; }"
        "int scale(int x) { return x * 2; }"
        "int (*volatile table[])(int) = {add, scale};"
        "int route(int x, int op) { return table[op & 1](x); }"
        "int unused_library(int x) { return x * 99; }",
    )
    report = ANALYZER.analyze_objects([entry, library], ["entry"])
    assert selected(report) == {"entry", "route", "leaf", "add", "scale"}
    assert report["summary"]["selected"]["function_symbols"] == 5
    assert report["summary"]["universe"]["function_symbols"] == 7
    assert (
        report["summary"]["selected"]["function_bytes"]
        < report["summary"]["universe"]["function_bytes"]
    )
    assert not report["external_references"]
    assert report["indirect_sites"]  # The POC does not claim to solve the table's pointer flow.
    assert not report["undecoded_ranges"]
    assert report["runtime_complete"] is False
    # Explain the non-call edge that kept a function: data -> code relocation.
    add_section = next(s for s in report["sections"] if s["section"] == ".text.add")
    parent = next(s for s in report["sections"] if s["id"] == add_section["reached_by"]["from"])
    assert "table" in parent["section"]


def test_data_symbol_can_be_an_explicit_root(compile_object: _Compiler) -> None:
    """A caller can explicitly root a registration table or vtable."""
    obj = compile_object(
        "table",
        "int target(int x) { return x; } int (*table)(int) = target; int dead(void){return 0;}",
    )
    assert selected(ANALYZER.analyze_objects([obj], ["table"])) == {"target"}


def test_coarse_section_conservatively_keeps_siblings(compile_object: _Compiler) -> None:
    """Do not invent function precision when several functions share .text."""
    obj = compile_object(
        "coarse", "int root(void){return 1;} int sibling(void){return 2;}", split=False
    )
    assert selected(ANALYZER.analyze_objects([obj], ["root"])) == {"root", "sibling"}


def test_external_boundaries_only_from_reached_sections(compile_object: _Compiler) -> None:
    """Report a missing callee, but ignore undefined references in dead code."""
    obj = compile_object(
        "external",
        "extern int missing(int); extern int irrelevant(int);"
        "int root(int x){return missing(x);} int dead(int x){return irrelevant(x);}",
    )
    report = ANALYZER.analyze_objects([obj], ["root"])
    assert {edge["symbol"] for edge in report["external_references"]} == {"missing"}


def test_unknown_callback_is_reported_and_extra_root_can_supply_it(
    compile_object: _Compiler,
) -> None:
    """A callback argument has no relocation to a candidate implementation."""
    obj = compile_object(
        "callback",
        "int root(int x, int (*callback)(int)){return callback(x);}"
        "int implementation(int x){return x+5;}",
    )
    report = ANALYZER.analyze_objects([obj], ["root"])
    assert selected(report) == {"root"}
    assert report["indirect_sites"]
    assert selected(ANALYZER.analyze_objects([obj], ["root", "implementation"])) == {
        "root",
        "implementation",
    }


def test_initializers_are_automatic_roots(compile_object: _Compiler) -> None:
    """Retain startup registration even if the explicit entry does not call it."""
    obj = compile_object(
        "constructor",
        "extern void register_kernel(void);"
        "__attribute__((constructor)) static void init(void){register_kernel();}"
        "int root(void){return 0;} int dead(void){return 1;}",
    )
    report = ANALYZER.analyze_objects([obj], ["root"])
    assert selected(report) == {"root", "init"}
    assert {edge["symbol"] for edge in report["external_references"]} == {"register_kernel"}


def test_section_group_keeps_members_without_relocations(compile_object: _Compiler) -> None:
    """Retain a COMDAT companion through the group, not a fabricated call edge."""
    obj = compile_object(
        "group",
        r"""__asm__(
        ".section .text.root,\"axG\",%progbits,example_group,comdat\n"
        ".globl root\n.type root,%function\nroot:\n.byte 0\n.size root,.-root\n"
        ".section .text.companion,\"axG\",%progbits,example_group,comdat\n"
        ".globl companion\n.type companion,%function\ncompanion:\n.byte 0\n"
        ".size companion,.-companion\n.text\n");""",
    )
    report = ANALYZER.analyze_objects([obj], ["root"])
    assert selected(report) == {"root", "companion"}
    assert report["undecoded_ranges"]  # One zero byte is not a complete instruction.


def test_aliases_do_not_double_count_function_bytes(compile_object: _Compiler) -> None:
    """Count symbol aliases separately, but count their overlapping bytes once."""
    obj = compile_object(
        "aliases",
        'int root(void){return 1;} extern int alias(void) __attribute__((alias("root")));',
    )
    report = ANALYZER.analyze_objects([obj], ["root"])
    assert selected(report) == {"root", "alias"}
    root = next(function for function in report["functions"] if function["symbol"] == "root")
    assert report["summary"]["selected"]["function_bytes"] == root["size"]


def test_missing_root_and_repeated_input_fail(compile_object: _Compiler) -> None:
    """Reject typos and accidental duplicate universe members."""
    obj = compile_object("one", "int root(void){return 1;}")
    with pytest.raises(ValueError, match="not defined"):
        ANALYZER.analyze_objects([obj], ["typo"])
    with pytest.raises(ValueError, match="unique"):
        ANALYZER.analyze_objects([obj, obj], ["root"])


def test_cli_emits_report_and_returns_error_for_missing_root(
    compile_object: _Compiler, tmp_path: Path
) -> None:
    """Exercise the documented standalone path, including its error status."""
    obj = compile_object("cli", "int root(void){return 1;}")
    report = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), str(obj), "--root", "root", "--output", str(report)],
        check=True,
    )
    assert selected(json.loads(report.read_text())) == {"root"}
    failed = subprocess.run(
        [sys.executable, str(SCRIPT), str(obj), "--root", "typo"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode == 2
    assert "not defined" in failed.stderr
