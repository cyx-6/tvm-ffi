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

"""Experimental rooted relocation closure over an explicit universe of ELF objects.

This file also runs as a standalone CLI without loading the ORC extension.
It selects candidate functions; it neither copies code nor proves that all
runtime call targets have been found. See the static-reachability example.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from capstone import CS_ARCH_ARM64, CS_ARCH_X86, CS_GRP_CALL, CS_GRP_JUMP, CS_MODE_64, CS_OP_IMM, Cs
from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import SymbolTableSection

if TYPE_CHECKING:
    from collections.abc import Sequence

_ALLOC = 2
_EXEC = 4
_RETAIN = 0x200000
_INITIALIZERS = {"SHT_INIT_ARRAY", "SHT_FINI_ARRAY", "SHT_PREINIT_ARRAY"}
_MACHINES = {"EM_AARCH64": CS_ARCH_ARM64, "EM_X86_64": CS_ARCH_X86}
_Node = tuple[int, int]


@dataclass(frozen=True)
class _Symbol:
    obj: int
    name: str
    section: int | str
    binding: str
    kind: str
    offset: int
    size: int


@dataclass
class _Section:
    node: _Node
    name: str
    size: int
    flags: int
    data: bytes
    automatic_root: bool
    functions: list[_Symbol] = field(default_factory=list)


@dataclass
class _Object:
    path: str
    machine: str
    sections: dict[_Node, _Section]
    symbols: list[_Symbol]
    references: list[tuple[_Node, _Symbol, int, int]]
    groups: list[list[_Node]]


def _read_references(elf: ELFFile, index: int, sections: dict, tables: dict) -> tuple[list, list]:
    references, groups = [], []
    for section in elf.iter_sections():
        if isinstance(section, RelocationSection):
            node = (index, section["sh_info"])
            if node not in sections:
                continue
            for relocation in section.iter_relocations():
                if relocation["r_info_type"]:  # R_*_NONE has no dependency.
                    references.append(
                        (
                            node,
                            tables[section["sh_link"]][relocation["r_info_sym"]],
                            relocation["r_offset"],
                            relocation["r_info_type"],
                        )
                    )
        elif section["sh_type"] == "SHT_GROUP":
            words = struct.unpack(f"<{section.data_size // 4}I", section.data())
            groups.append([(index, i) for i in words[1:] if (index, i) in sections])
    return references, groups


def _read_object(path: Path, index: int) -> _Object:
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        if elf["e_type"] != "ET_REL":
            raise ValueError(
                f"{path}: expected a relocatable ELF .o; linked .so analysis is unsupported"
            )
        if elf["e_machine"] not in _MACHINES or elf.elfclass != 64 or not elf.little_endian:
            raise ValueError(f"{path}: only little-endian ELF64 AArch64 and x86-64 are supported")
        sections = {}
        tables = {}
        symbols = []
        for i, section in enumerate(elf.iter_sections()):
            if section["sh_flags"] & _ALLOC:
                node = (index, i)
                sections[node] = _Section(
                    node,
                    section.name,
                    section["sh_size"],
                    section["sh_flags"],
                    b"" if section["sh_type"] == "SHT_NOBITS" else section.data(),
                    section["sh_type"] in _INITIALIZERS or bool(section["sh_flags"] & _RETAIN),
                )
            if isinstance(section, SymbolTableSection):
                tables[i] = [
                    _Symbol(
                        index,
                        symbol.name,
                        symbol["st_shndx"],
                        symbol["st_info"]["bind"],
                        symbol["st_info"]["type"],
                        symbol["st_value"],
                        symbol["st_size"],
                    )
                    for symbol in section.iter_symbols()
                ]
                symbols.extend(tables[i])
        if not tables:
            raise ValueError(f"{path}: a symbol table is required")
        for symbol in symbols:
            node = (index, symbol.section)
            if symbol.kind == "STT_FUNC" and node in sections:
                if symbol.offset + symbol.size > sections[node].size:
                    raise ValueError(f"{path}: function {symbol.name} exceeds its section")
                sections[node].functions.append(symbol)
        references, groups = _read_references(elf, index, sections, tables)
        return _Object(str(path), elf["e_machine"], sections, symbols, references, groups)


def _union_size(intervals: Sequence[tuple[int, int]]) -> int:
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def _indirect_sites(section: _Section, machine: str) -> tuple[list[dict], list[dict]]:
    decoder = Cs(_MACHINES[machine], CS_MODE_64 if machine == "EM_X86_64" else 0)
    decoder.detail = True
    sites, gaps = [], []
    # Scan each named extent once; aliases should not duplicate sites or byte counts.
    extents = sorted({(s.offset, s.size) for s in section.functions})
    for offset, size in extents:
        decoded = 0
        for insn in decoder.disasm(section.data[offset : offset + size], offset):
            decoded += insn.size
            if (insn.group(CS_GRP_CALL) or insn.group(CS_GRP_JUMP)) and not any(
                operand.type == CS_OP_IMM for operand in insn.operands
            ):
                sites.append(
                    {
                        "section_offset": insn.address,
                        "instruction": f"{insn.mnemonic} {insn.op_str}",
                    }
                )
        if not size or decoded != size:
            gaps.append({"section_offset": offset, "size": size, "decoded_bytes": decoded})
    if section.size and not extents:
        gaps.append({"section_offset": 0, "size": section.size, "decoded_bytes": 0})
    return sites, gaps


def _reference_graph(objects: list[_Object], sections: dict) -> tuple[dict, dict, dict]:
    definitions = defaultdict(list)
    names = defaultdict(list)
    for obj in objects:
        for symbol in obj.symbols:
            if (symbol.obj, symbol.section) in sections and symbol.name:
                names[symbol.name].append(symbol)
                if symbol.binding != "STB_LOCAL":
                    definitions[symbol.name].append(symbol)

    edges = defaultdict(list)
    boundaries = defaultdict(list)
    for obj in objects:
        for source, symbol, offset, relocation_type in obj.references:
            reason = {"symbol": symbol.name, "offset": offset, "relocation_type": relocation_type}
            targets = (
                definitions.get(symbol.name, []) if symbol.binding != "STB_LOCAL" else [symbol]
            )
            targets = [s for s in targets if (s.obj, s.section) in sections]
            if targets:
                edges[source].extend(((s.obj, s.section), reason) for s in targets)
            elif symbol.section != "SHN_ABS":
                boundaries[source].append(
                    {**reason, "binding": symbol.binding, "symbol_section": symbol.section}
                )
        for group in obj.groups:
            # A star keeps a group together without quadratic edges for large groups.
            if group:
                representative = group[0]
                for member in group[1:]:
                    edges[representative].append((member, {"group": "ELF section group"}))
                    edges[member].append((representative, {"group": "ELF section group"}))
    return names, edges, boundaries


def _rooted_closure(sections: dict, names: dict, edges: dict, roots: Sequence[str]) -> dict:
    reached = {}
    pending = deque()
    for name in roots:
        if name not in names:
            raise ValueError(f"Root {name!r} is not defined in the supplied objects")
        for symbol in names[name]:
            pending.append(((symbol.obj, symbol.section), {"root": name}))
    for node, section in sections.items():
        if section.automatic_root:
            pending.append((node, {"root": "initializer array or SHF_GNU_RETAIN"}))
    while pending:
        node, reason = pending.popleft()
        if node in reached:
            continue
        reached[node] = reason
        pending.extend((target, {"from": list(node), **edge}) for target, edge in edges[node])
    return reached


def analyze_objects(paths: Sequence[str | Path], roots: Sequence[str]) -> dict:
    """Return a section-level relocation closure, candidate functions, and boundaries.

    Roots are ELF symbol names, including data symbols. All matching definitions
    are roots (local names can match in several objects). Global references keep
    every supplied definition, deliberately overapproximating interposition and
    weak/COMDAT resolution. Initializer arrays and SHF_GNU_RETAIN are also roots.
    """
    if not paths or not roots:
        raise ValueError("At least one object and one explicit root are required")
    resolved = [Path(path).resolve(strict=True) for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Input object paths must be unique")
    objects = [_read_object(path, i) for i, path in enumerate(resolved)]
    if len({obj.machine for obj in objects}) != 1:
        raise ValueError("Input objects must have the same architecture")
    sections = {node: section for obj in objects for node, section in obj.sections.items()}
    names, edges, boundaries = _reference_graph(objects, sections)
    reached = _rooted_closure(sections, names, edges, roots)

    def label(node: _Node) -> dict:
        return {"object": objects[node[0]].path, "section": sections[node].name, "id": list(node)}

    functions, selected_sections, external, indirect, undecoded = [], [], [], [], []
    for node in sorted(reached):
        section = sections[node]
        location = label(node)
        selected_sections.append({**location, "size": section.size, "reached_by": reached[node]})
        functions.extend(
            {**location, "symbol": s.name, "offset": s.offset, "size": s.size}
            for s in sorted(section.functions, key=lambda s: (s.offset, s.name))
        )
        external.extend({**location, **boundary} for boundary in boundaries[node])
        if section.flags & _EXEC:
            sites, gaps = _indirect_sites(section, objects[node[0]].machine)
            indirect.extend({**location, **site} for site in sites)
            undecoded.extend({**location, **gap} for gap in gaps)

    def metrics(nodes: Sequence[_Node]) -> dict:
        return {
            "function_symbols": sum(len(sections[n].functions) for n in nodes),
            "function_bytes": sum(
                _union_size([(s.offset, s.offset + s.size) for s in sections[n].functions])
                for n in nodes
            ),
            "code_section_bytes": sum(sections[n].size for n in nodes if sections[n].flags & _EXEC),
        }

    return {
        "schema_version": 1,
        "analysis": "ELF ET_REL section relocation closure",
        "runtime_complete": False,
        "machine": objects[0].machine,
        "objects": [obj.path for obj in objects],
        "roots": list(roots),
        "summary": {"universe": metrics(list(sections)), "selected": metrics(list(reached))},
        "functions": functions,
        "sections": selected_sections,
        "external_references": external,
        "indirect_sites": indirect,
        "undecoded_ranges": undecoded,
        "limitations": [
            "Closure follows relocations at whole-section granularity, not pointer-value analysis.",
            "Indirect sites are reported even when a referenced table contains possible targets.",
            "Callbacks, dlsym, runtime registration, inline assembly and external code need supplied roots.",
            "No linked DSO, archive extraction, LTO, exception/unwind liveness or code relocation support.",
            "Byte totals are input function extents, not linked layout, packed size or runtime hotness.",
        ],
    }


def main() -> None:
    """Write a JSON selection report; fail on missing roots or unsupported inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="+", type=Path)
    parser.add_argument(
        "--root", action="append", required=True, help="ELF function or data symbol"
    )
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        report = analyze_objects(args.objects, args.root)
    except (OSError, ValueError, ELFError) as error:
        parser.error(str(error))
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
