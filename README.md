# Ball-ArgMin

Measurement programs for *Ball-ArgMin: A Variable Neighbourhood Descent Rule for
Corridor Landscapes with Repeated Escape*.

Ball-ArgMin is a variable neighbourhood descent rule for graphs whose landscape is a
corridor: deceptive minima arranged in a chain, where the search must climb for several
steps to leave each minimum before it can descend again. It reads a geodesic ball
rather than a shell, grows its width multiplicatively, minimises a composite potential
that penalises recent revisits and dead ends, and widens on the gap structure of that
potential instead of waiting for a stall.

Author: Nikhil Acharya, Department of Mathematics and Computing, National Institute of
Technology Hamirpur.

## Layout

```
paper/            the manuscript (LaTeX source and PDF)
deterministic/    17 programs behind the deterministic tables, with run_all.sh
noisy/            7 programs behind the noisy-evaluator tables, with run_all.sh
```

Each directory ships a reference output per program (`ref_*.txt`) and a script that
builds every program, runs it, and diffs its output against that reference.

## Running

Both suites need only a C++20 compiler. No libraries, no data files; every graph is
generated in process.

```sh
cd deterministic && sh run_all.sh     # reports a pass count out of 17
cd ../noisy       && sh run_all.sh    # prints each table; the sweep is the slow one
```

The distribution-network results in the paper are the one part not covered here,
because those three networks and their load flow come from
[pandapower](https://pandapower.readthedocs.io/).

## Reproducibility

The deterministic programs reproduce cell for cell against the shipped references on
GCC 13.3.0 / x86-64 and Apple Clang 17.0.0 / arm64. Generators avoid
`std::shuffle`, whose permutation is not specified to agree between `libstdc++` and
`libc++`, and draw instead through an explicit Fisher–Yates pass over the generator's
raw output.

The programs under `noisy/` draw pseudo-random variates through
`std::normal_distribution`, whose variate sequence is *not* specified across standard
libraries. Their cells therefore reproduce within sampling error — about two points at
six hundred seeds — rather than byte for byte. Compare them against `ref_*.txt` with
that in mind.

## Note on how this was produced

A large language model (Anthropic Claude) assisted with the cost identities, with
implementing these programs and the instance generators, and with drafting and
revising the manuscript. No reported quantity is a model output: every number in the
paper comes from compiling and running the programs here. The author conceived the
research question, directed all stages of the work, verified the results
independently, and is responsible for the content, including any remaining error.

## Licence

The programs in `deterministic/` and `noisy/` are MIT licensed; see
[LICENSE](LICENSE).

The manuscript in `paper/` is **not** covered by that licence. It is
&copy; 2026 Nikhil Acharya, all rights reserved. The copy here is the version
submitted for publication, provided for reading and review only.
