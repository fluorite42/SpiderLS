# Vendored comparison compilers

The sources below come from the supplied experiment archives. The revision identifiers are the archive checkouts' HEADs. The archives can also contain local experiment changes.

| Directory | Artifact and checkout | Preserved license |
| --- | --- | --- |
| [Liblsqecc](Liblsqecc/) | `liblsqecc.zip`, `fddaecf0d929b0afa0ae72a1adc1df865fab4e18` | [GPL-3.0](Liblsqecc/LICENSE) and the licenses next to the bundled headers |
| [DASCOT](DASCOT/) | `wisq.zip`, `97c12a5e22cf16e37288c60a0a5735c58c6fe8ca` | [Apache-2.0](DASCOT/LICENSE) |
| [TopoLS](TopoLS/) | `TopoLS.zip`, `0d6e9748613cd33b7b9c904178926e8abf6d7171` | [Apache-2.0](TopoLS/LICENSE) |

Liblsqecc runs the archive's sparse profile through the native QASM gate stream and local wave slicer. The CLI prints the emitted dense-slice count, factory-free spacetime volume, and slicing time. The normalization follows the archive's `run_liblsqecc_batch.py`.

DASCOT uses WISQ's phased placement and simulated-annealing routing on the archive's square sparse layout, with a 60-second budget and seed 0. The comparison uses WISQ's canonical logical pipe estimate for depth and volume. The route stays in memory while those two metrics are calculated.

TopoLS runs ZX layer partitioning and MCTS embedding. Its adapter expresses X, Y, and Z as equivalent H and S gates in memory, up to global phase, for the embedding's supported gate basis. The metrics are bounding-box volume, depth, and embedding time, plus T-port density for the T-gate workloads. The search uses two seeds, a two-second budget, and up to 1,000 iterations per search. The larger Deutsch–Jozsa circuits use their circuit width as the block limit, and QFT uses the experiment runner's special first-block setting.

SpiderLS reads the repository's `benchmark/` directory. Each baseline reads its own `benchmark/` directory and writes figure metrics to `results/baselines/<compiler>/<benchmark>/metrics.json`.

The baseline QASM files come from `TopoLS.zip` and `wisq.zip` and are covered by the [TopoLS Apache-2.0 license](TopoLS/LICENSE). DASCOT's batch reports record the input hashes. Liblsqecc's sparse batch reports record the same input paths.
