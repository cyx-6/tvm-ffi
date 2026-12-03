<!--- Licensed to the Apache Software Foundation (ASF) under one -->
<!--- or more contributor license agreements.  See the NOTICE file -->
<!--- distributed with this work for additional information -->
<!--- regarding copyright ownership.  The ASF licenses this file -->
<!--- to you under the Apache License, Version 2.0 (the -->
<!--- "License"); you may not use this file except in compliance -->
<!--- with the License.  You may obtain a copy of the License at -->

<!---   http://www.apache.org/licenses/LICENSE-2.0 -->

<!--- Unless required by applicable law or agreed to in writing, -->
<!--- software distributed under the License is distributed on an -->
<!--- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY -->
<!--- KIND, either express or implied.  See the License for the -->
<!--- specific language governing permissions and limitations -->
<!--- under the License. -->

# Static function selection from explicit roots

This proof of concept computes **level 2**: functions potentially reachable
from specified entry points, within an explicit collection of ELF `.o` files.
It needs no execution profile. It supports little-endian ELF64 AArch64 and
x86-64 objects and can analyze either architecture from either host.

The three sets have different meanings:

| Set | Meaning in this example |
| --- | --- |
| Level 1: observed execution | One invocation uses either `add` or `scale` |
| Level 2: static candidates | `entry`, `route`, `add`, `scale`, `leaf` |
| Level 3: supplied universe | All eight function symbols in the two objects |

There is no profiler in this example; level 1 describes the source's behavior.
The report does not establish that a measured hot set is contained in its
selection. Real programs can enter through callbacks and dynamic registration
that need additional roots and information.

## Run the native experiment

On Linux ARM64 or x86-64 with `clang` and a system linker, run from the repository root:

```bash
uv run --no-project --with pyelftools --with 'capstone>=5,<6' \
  python addons/tvm_ffi_orcjit/examples/static-reachability/run.py \
  --output-dir /tmp/static-reachability
```

The script compiles `entry.c` and `library.c` with:

```bash
clang -O1 -fPIC -fno-inline -fvisibility=hidden \
  -ffunction-sections -fdata-sections -c entry.c -o entry.o
clang -O1 -fPIC -fno-inline -fvisibility=hidden \
  -ffunction-sections -fdata-sections -c library.c -o library.o
```

It then analyzes the objects with `entry` as the explicit root:

```bash
uv run --no-project --with pyelftools --with 'capstone>=5,<6' \
  python addons/tvm_ffi_orcjit/python/tvm_ffi_orcjit/elf_reachability.py \
  /tmp/static-reachability/entry.o /tmp/static-reachability/library.o \
  --root entry --output /tmp/static-reachability/selection.json
```

The graph includes **code and data**. The important path is:

```text
entry -> route -> table -> add -> leaf
                       -> scale
entry -> bias
```

`table` has relocations to both functions. Consequently, both are candidates,
even if a particular input only uses `add`. The analyzer also reports the
indirect branch in `route`: following table references is an overapproximation
of available targets, not a proof of which pointer reaches that branch.

An independent check links the objects twice:

```bash
clang -shared entry.o library.o -o full.so
clang -shared -Wl,--gc-sections entry.o library.o -o pruned.so
```

Only `entry` has default visibility; the other fixture symbols are hidden.
The linker is **not given the analyzer's selection**. The script verifies that
the linker independently retains exactly the five predicted fixture functions,
while the full library contains all eight. It executes both libraries with
804 input pairs each and checks both against the expected arithmetic results.
This validates the selection on a controlled fixture; it does not measure a
performance improvement or exercise ORC's function copying.

The script also compiles the repository's existing `quick-start/add_c.c`, using
`__tvm_ffi_fibonacci` as the root. The predicted set is the ABI entry and its
recursive helper `fib`, out of four functions. A linker version script limits
exports to that root, and garbage collection independently removes `add` and
`multiply`. The script checks 20 calls through the real integer TVM-FFI C ABI.
The DLPack submodule must be checked out for this part:
`git submodule update --init 3rdparty/dlpack`.

`result.json` records architecture, toolchain, counts, byte totals, and exact
commands for both experiments. `selection.json` includes selected symbols and sections, one reason
for retaining each section, external references, indirect branch sites, and
ranges the disassembler could not fully decode. The GitHub workflow
`ORCJIT static reachability POC` performs the native experiment on
`ubuntu-24.04` and `ubuntu-24.04-arm` and uploads both JSON reports.

## Analyze your objects

Pass every `.o` in the intended universe and one or more `--root` arguments.
A root can also be a data symbol, such as a dispatch table. ELF names are used
verbatim, so C++ roots must use their mangled names. If a local symbol name
occurs in several objects, all matching definitions are retained.

The algorithm starts with root sections and initializer/terminator arrays,
then traverses relocation edges until no new sections are reached. An ELF
section group is retained as a unit. Global references keep all matching
supplied definitions, including weak definitions, rather than guessing which
definition the eventual linker will choose. The result can therefore exceed
the final linker's selection.

The traversal operates on **whole sections**. Compile with
`-ffunction-sections -fdata-sections` for useful precision. Without those flags,
reaching one function in `.text` also retains its unrelated siblings. A
reference to one element of a table retains the entire table and its targets.
Relocation addends do not narrow this section-level selection.

Function bytes are the union of symbol extents within each input section, so
aliases do not double count bytes. Function-symbol counts include aliases and
alternate definitions. Code-section bytes also include padding and unnamed
code. These numbers are distinct from file sizes, final layout, or runtime
instruction working sets.

## Boundaries and next steps

This is a **candidate selector**, not a complete static analyzer or linker.
Every report explicitly sets `runtime_complete` to `false`.

- Undefined symbols remain explicit external boundaries. Supply additional
  objects to continue through those definitions. Common symbols are also
  reported as boundaries; the POC does not allocate common storage.
- A callback argument can have no relocation to its implementation. Indirect
  calls/jumps and incomplete disassembly are reported, rather than interpreted
  as an empty target set. Supply known callback implementations as extra roots.
- `dlsym`, plugin loading, mutable tables, inline assembly, symbol interposition
  outside the supplied universe, and runtime dispatcher registrations need
  application knowledge. Initializer arrays are rooted automatically, which
  can retain many registered implementations.
- Archives must first be expanded into `.o` files. Archive member extraction,
  LTO/bitcode, TLS/runtime semantics, and exception/unwind metadata liveness
  are not modeled. This report is not sufficient to build a standalone binary.
- Already-linked `.so` files are rejected. Many original relocations and
  section boundaries have been erased by that stage. An extension would need
  retained relocation metadata or architecture-specific reference recovery,
  symbol/unwind bounds, and explicit handling of dynamic boundaries.

To use a selection with the existing AArch64 ELF importer, a later step must
map candidates to verified symbols/extents in the **exact linked DSO build**
and check each body's relocatability. Object offsets are not linked virtual
addresses. This POC does not emit a `SharedFunction` plan, copy data, duplicate
runtime state, or claim that the selected code fits in one region.

The unit suite also runs on macOS: Clang cross-compiles header-free fixtures,
without requiring an ELF linker or the TVM/ORC native extension:

```bash
uv run --no-project --with pyelftools --with 'capstone>=5,<6' --with pytest \
  pytest -c /dev/null -v addons/tvm_ffi_orcjit/tests/test_elf_reachability.py
```
