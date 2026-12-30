
// Adapted from Liblsqecc's slicer CLI (GPL-3.0) for benchmark metrics.
#include <lsqecc/gates/decompose_rotation_stream.hpp>
#include <lsqecc/gates/parse_gates.hpp>
#include <lsqecc/layout/dynamic_layouts/edpc_layout.hpp>
#include <lsqecc/ls_instructions/catalytic_s_gate_injection_stream.hpp>
#include <lsqecc/patches/dense_patch_computation.hpp>
#include <lstk/lstk.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char* argv[])
{
    using namespace lsqecc;
    if (argc != 2)
    {
        std::cerr << "Usage: lsqecc_slicer <benchmark.qasm>\n";
        return 1;
    }

    try
    {
        std::ifstream input{std::filesystem::path(argv[1])};
        if (!input)
            throw std::runtime_error("Could not open the QASM file.");

        auto gate_stream = std::make_unique<DecomposeRotationStream>(
            std::make_unique<GateStreamFromFile>(input), 10);
        const size_t qubits = gate_stream->get_qreg().size;
        if (!qubits)
            throw std::runtime_error("The QASM circuit has no qubits.");

        IdGenerator ids;
        ids.set_start(qubits);
        auto instructions = std::make_unique<CatalyticSGateInjectionStream>(
            std::make_unique<LSInstructionStreamFromGateStream>(
                *gate_stream, CNOTCorrectionMode::NEVER, ids, true),
            ids, true, true);

        // The artifact's sparse profile uses local wave slicing on a one-lane EDPC layout.
        auto layout = make_edpc_layout(
            qubits, 1, false, false, true, {.staggered = false, .distillation_time = 1});
        if (layout->ancilla_location().empty())
            gates::ControlledGate::default_ancilla_placement =
                gates::CNOTAncillaPlacement::ANCILLA_NEXT_TO_TARGET;
        auto router = std::make_unique<CustomDPRouter>();
        router->set_graph_search_provider(GraphSearchProvider::Djikstra);

        const auto start = lstk::now();
        auto slices = run_through_dense_slices(
            std::move(instructions), *layout, std::move(router),
            [](const LSInstruction&) {},
            {.pipeline_mode = PipelineMode::Wave, .local_instructions = true});
        size_t steps = 0;
        while (slices->next())
            ++steps;
        const double elapsed = lstk::seconds_since(start);

        // Use the archive's factory-free comparison footprint for the emitted slices.
        const size_t columns = static_cast<size_t>(std::ceil(std::sqrt(qubits)));
        const size_t rows = (qubits + columns - 1) / columns;
        const size_t volume = (2 * rows + 1) * (2 * columns + 3) * steps;
        std::cout << steps << ' ' << volume << ' ' << elapsed << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

