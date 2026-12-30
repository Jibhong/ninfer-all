// The routed experts of an artifact with an OrbitQuant calibration (kernels::stq_experts,
// CpuExperts), over random STQ tiles of one or several widths at both releases' expert sizes:
// against the FP64 oracle of tests/ops/stq_oracle.h through the experts' activation, in one call
// and in the two stages of a narrow one, on a device with a part of the experts, and the CPU's rows
// against the GPU's bit for bit.
#include "core/cpu_spin_pool.h"
#include "cuda_availability.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/stq_oracle.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k  = kernels;
namespace ts = ninfer::test::stq;
using k::B;

constexpr int kExperts = 512, kDistinct = 3, kRoutes = 10;

void expect(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

double rounded(double x) { return float(B(float(x))); }

// The activation (16 tanh(max(x, 0) / 16))^2 with the release's roundings to BF16.
double activated(double sum) {
    const double x = rounded(sum);
    const double a = x > 0 ? rounded(16 * std::tanh(x / 16)) : 0;
    return rounded(a * a);
}

// Expert `e`'s random matrix of one width and shape, which every run reads again: its decoding for
// the oracle takes most of the test.
const ts::Matrix& matrix(int e, int rate, int rows, int cols) {
    static std::map<std::array<int, 4>, ts::Matrix> made;
    const std::array key{e, rate, rows, cols};
    if (const auto found = made.find(key); found != made.end()) { return found->second; }
    std::mt19937 rng(std::uint32_t(rows * 31 + cols * 7 + rate * 3 + e));
    std::vector<std::int32_t> all(static_cast<std::size_t>(rows));
    std::iota(all.begin(), all.end(), 0);
    return made.emplace(key, ts::make_matrix(rng, rows, cols, rate, all)).first->second;
}

// One projection of `kDistinct` random experts, each of its own width.
struct Bank {
    std::vector<ts::Matrix> experts;
    std::vector<DeviceBuffer> device;

    Bank(const std::vector<int>& rates, int rows, int cols) {
        for (int e = 0; e < kDistinct; ++e) {
            experts.push_back(matrix(e, rates[std::size_t(e) % rates.size()], rows, cols));
            device.push_back(test::to_device(experts.back().payload));
        }
    }

    const std::byte* tiles(int e) const {
        return static_cast<const std::byte*>(device[std::size_t(e % kDistinct)].p);
    }

    const std::byte* norms(int e) const {
        return tiles(e) + experts[std::size_t(e % kDistinct)].geometry.scale_offset;
    }

    QType format(int e) const { return stq_format(experts[std::size_t(e % kDistinct)].rate); }
};

// The sums of an expert's rows for one input, `bound` those of the magnitudes they add.
void product(const Bank& bank, int expert, const ts::Basis& basis, const std::vector<double>& x,
             std::vector<double>& y, std::vector<double>& bound) {
    const ts::Matrix& m = bank.experts[std::size_t(expert % kDistinct)];
    const auto input    = ts::quantize(basis, x);
    y                   = ts::oracle(m, {input}).format;
    bound.assign(y.size(), 0);
    const double unit = ts::trellis(m.rate).unit / std::sqrt(double(m.k));
    for (std::size_t r = 0; r < y.size(); ++r) {
        for (std::size_t c = 0; c < x.size(); ++c) {
            bound[r] += std::abs(m.values[r * x.size() + c] * input.codes[c]);
        }
        bound[r] *= input.scale * unit * m.norm(std::int32_t(r));
    }
}

void scatter_case() {
    constexpr int pairs = 3, full_rows = 64, first = 16, band_rows = 32;
    std::vector<B> compact(std::size_t(pairs) * band_rows), initial(std::size_t(pairs) * full_rows,
                                                                  B(-9.0F)), expected = initial;
    for (int p = 0; p < pairs; ++p) {
        for (int r = 0; r < band_rows; ++r) {
            compact[std::size_t(p) * band_rows + r] = B(float(100 * p + r));
        }
    }
    const std::vector<int> ids{0, -1, 2};
    DeviceBuffer rows(std::size_t(pairs) * band_rows * sizeof(B)),
                 output(std::size_t(pairs) * full_rows * sizeof(B)), id_buffer(pairs * sizeof(int));
    rows.copy_from_host(compact.data(), rows.bytes);
    output.copy_from_host(initial.data(), output.bytes);
    id_buffer.copy_from_host(ids.data(), id_buffer.bytes);
    const auto scatter = [&](int at, int count) {
        k::scatter_stq_rows(static_cast<const B*>(rows.p), static_cast<B*>(output.p),
                            static_cast<const int*>(id_buffer.p), pairs, full_rows, at, count, nullptr);
        for (int p = 0; p < pairs; ++p) {
            if (ids[p] < 0) { continue; }
            for (int r = 0; r < count; ++r) {
                expected[std::size_t(p) * full_rows + at + r] =
                    compact[std::size_t(p) * band_rows + r];
            }
        }
    };
    scatter(first, band_rows);
    scatter(48, 16);
    std::vector<B> actual(std::size_t(pairs) * full_rows);
    output.copy_to_host(actual.data(), output.bytes);
    expect(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(B)) == 0,
           "STQ row scatter preserves full-row strides and leaves -1 pairs untouched");
}

template <class G>
void combine_case() {
    constexpr int n = 3, routes = 4, latent = G::latent, pairs = n * routes;
    std::vector<B> products(std::size_t(pairs) * latent), norms(latent);
    std::vector<float> weights(pairs);
    for (std::size_t i = 0; i < products.size(); ++i) {
        products[i] = B(float(int(i % 29) - 14) * 0.25F);
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = float(int(i % 7) - 3) * 0.125F;
    }
    for (std::size_t i = 0; i < norms.size(); ++i) { norms[i] = B(float(int(i % 11) + 1) * 0.05F); }

    DeviceBuffer product_buffer = test::to_device(products),
                 weight_buffer = test::to_device(weights), norm_buffer = test::to_device(norms),
                 expected_buffer(std::size_t(n) * latent * sizeof(B)),
                 actual_buffer(std::size_t(n) * latent * sizeof(B)),
                 values_buffer(std::size_t(n) * latent * sizeof(float));
    Layer layer{};
    layer.latent_norm = norm_buffer.p;
    k::combine<G>(layer, product_buffer.p, weight_buffer.p, expected_buffer.p, n, routes, nullptr);
    std::vector<B> expected(std::size_t(n) * latent), actual(expected.size());
    expected_buffer.copy_to_host(expected.data(), expected_buffer.bytes);

    const std::array<std::pair<int, int>, 2> bands{std::pair{0, latent / 2},
                                                   std::pair{latent / 2, latent - latent / 2}};
    std::array<DeviceBuffer, 2> compact, partial;
    for (bool compact_output : {false, true}) {
        values_buffer.fill(0);
        for (std::size_t i = 0; i < bands.size(); ++i) {
            const auto [first, count] = bands[i];
            std::vector<B> host(std::size_t(pairs) * count);
            for (int p = 0; p < pairs; ++p) {
                for (int r = 0; r < count; ++r) {
                    host[std::size_t(p) * count + r] =
                        products[std::size_t(p) * latent + first + r];
                }
            }
            compact[i] = test::to_device(host);
            partial[i] = DeviceBuffer(std::size_t(n) * count * sizeof(float));
            if (compact_output) {
                k::reduce_band<G>(compact[i].p, weight_buffer.p, partial[i].p, n, routes, count, 0,
                                  count, nullptr);
                k::scatter_float_rows(partial[i].p, values_buffer.p, n, latent, first, count,
                                      nullptr);
            } else {
                k::reduce_band<G>(compact[i].p, weight_buffer.p, values_buffer.p, n, routes, latent,
                                  first, count, nullptr);
            }
        }
        k::finish_combine<G>(layer, values_buffer.p, actual_buffer.p, n, nullptr);
        actual_buffer.copy_to_host(actual.data(), actual_buffer.bytes);
        expect(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(B)) == 0,
               std::string(G::name) + (compact_output ? " compact" : " direct") +
                   " distributed combine differs from combine()");
    }
}

template <class G>
void run(const std::vector<int>& rates, int n, std::uint32_t seed) {
    constexpr int latent = G::latent, width = G::width;
    std::mt19937 rng(seed);
    const Bank up(rates, width, latent), down(rates, latent, width);
    // The bases that OrbitQuant gives these widths: the largest power of two that divides one, and
    // two rounds of blocks below 512.
    const auto basis_of = [&](int cols) {
        const int block = cols & -cols;
        return ts::make_basis(rng, cols, block, block < 512 ? 2 : 1, 0);
    };
    const ts::Basis up_basis = basis_of(latent), down_basis = basis_of(width);
    const ts::DeviceBasis up_tables(up_basis), down_tables(down_basis);

    // The experts [from, to) as a device holds them.
    struct Held {
        DeviceBuffer table;
        k::StqExperts bank;
        int count;
    };

    const auto held = [&](int from, int to) {
        const auto count = std::size_t(to - from);
        std::vector<const void*> addresses(4 * count, nullptr);
        std::vector<QType> up_formats, down_formats;
        for (std::size_t e = 0; e < count; ++e) {
            const int expert         = from + int(e);
            addresses[e]             = up.norms(expert);
            addresses[count + e]     = down.norms(expert);
            addresses[2 * count + e] = up.tiles(expert);
            addresses[3 * count + e] = down.tiles(expert);
            up_formats.push_back(up.format(expert));
            down_formats.push_back(down.format(expert));
        }
        return Held{test::to_device(addresses),
                    {ops::StqExpertWidths(up_formats), ops::StqExpertWidths(down_formats),
                     up_tables.input, down_tables.input},
                    int(count)};
    };
    const Held whole = held(0, kExperts);

    const int pairs = n * kRoutes;
    std::vector<B> x(std::size_t(n) * latent);
    std::normal_distribution<float> normal(0, 2);
    for (B& v : x) { v = B(normal(rng)); }
    std::vector<int> ids, all(kExperts);
    std::iota(all.begin(), all.end(), 0);
    for (int t = 0; t < n; ++t) {
        std::shuffle(all.begin(), all.begin() + (n > 100 ? kExperts : 24), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + kRoutes);
    }
    DeviceBuffer inputs(x.size() * sizeof(B)), middles(std::size_t(pairs) * width * sizeof(B)),
        outputs(std::size_t(pairs) * latent * sizeof(B)),
        workspace(k::stq_workspace_bytes<G>(up_tables.input, down_tables.input, n, kRoutes)),
        routes(ids.size() * sizeof(int));
    inputs.copy_from_host(x.data(), inputs.bytes);
    std::vector<B> rows(std::size_t(pairs) * latent), staged(rows.size());
    const auto call = [&](const std::vector<int>& which, const Held& experts) {
        routes.copy_from_host(which.data(), routes.bytes);
        k::stq_experts<G>(experts.bank, static_cast<const void* const*>(experts.table.p),
                          experts.count, static_cast<const int*>(routes.p),
                          static_cast<const B*>(inputs.p), static_cast<B*>(middles.p),
                          static_cast<B*>(outputs.p), workspace.p, n, kRoutes, nullptr);
    };
    call(ids, whole);
    outputs.copy_to_host(rows.data(), outputs.bytes);
    std::string name = std::string(G::name) + " at";
    for (int rate : rates) { name += " " + std::to_string(rate); }
    name += "/16 bits, " + std::to_string(n) + " tokens: ";

    if (n == 24 || n == 300) {
        // The whole call above is the independent reference for both assembled planes.
        std::vector<B> whole_middle(std::size_t(pairs) * width);
        middles.copy_to_host(whole_middle.data(), middles.bytes);
        const auto row_case = [&](bool split) {
            // The same two-band products as the row-split executor, without its device exchange.
            DeviceBuffer row_ids(routes.bytes), cached_routes(routes.bytes),
                missing_routes(routes.bytes);
            row_ids.copy_from_host(ids.data(), row_ids.bytes);
            std::vector<int> cached = ids, missing = ids;
            if (split) {
                for (std::size_t p = 0; p < ids.size(); ++p) { (p % 2 ? cached : missing)[p] = -1; }
                cached_routes.copy_from_host(cached.data(), cached_routes.bytes);
                missing_routes.copy_from_host(missing.data(), missing_routes.bytes);
            }
            const auto round256 = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
            const std::size_t routing_bytes =
                round256(ops::gguf::moe_routing_bytes(kExperts, pairs));
            DeviceBuffer row_workspace(
                routing_bytes +
                std::max(ops::stq_expert_input_bytes(n, latent, whole.bank.up_basis),
                         ops::stq_expert_input_bytes(pairs, width, whole.bank.down_basis)));
            DeviceBuffer up_part(std::size_t(pairs) * (width / 2) * sizeof(B)),
                down_part(std::size_t(pairs) * (latent / 2) * sizeof(B));
            const auto band = [&](int up_first, int up_rows, int down_first, int down_rows) {
                std::vector<const void*> addresses(4 * kExperts, nullptr);
                std::vector<QType> up_formats, down_formats;
                for (int e = 0; e < kExperts; ++e) {
                    const auto up_format = up.format(e), down_format = down.format(e);
                    const auto up_bytes         = stq_row_bytes(up_format, latent);
                    const auto down_bytes       = stq_row_bytes(down_format, width);
                    addresses[e]                = up.norms(e) + up_first * 2;
                    addresses[kExperts + e]     = down.norms(e) + down_first * 2;
                    addresses[2 * kExperts + e] = up.tiles(e) + up_first * up_bytes;
                    addresses[3 * kExperts + e] = down.tiles(e) + down_first * down_bytes;
                    up_formats.push_back(up_format);
                    down_formats.push_back(down_format);
                }
                return Held{test::to_device(addresses),
                            {ops::StqExpertWidths(up_formats), ops::StqExpertWidths(down_formats),
                             up_tables.input, down_tables.input},
                            kExperts};
            };
            const auto sort = [&](const int* which) {
                return ops::gguf::moe_sort_routes(which, pairs, kExperts, row_workspace.p, nullptr);
            };
            // The asynchronous products read each band's pointer and width tables until the final
            // host copy, so keep every temporary bank alive for the whole row case.
            std::vector<Held> band_storage;
            band_storage.reserve(4);
            const int up_middle = width / 2, down_middle = latent / 2;
            for (const auto [first, count] :
                 {std::pair{0, up_middle}, std::pair{up_middle, width - up_middle}}) {
                auto& experts     = band_storage.emplace_back(band(first, count, 0, latent));
                auto* input_space = static_cast<std::byte*>(row_workspace.p) + routing_bytes;
                const auto rotated =
                    ops::stq_expert_input(static_cast<const B*>(inputs.p), n, latent,
                                          experts.bank.up_basis, input_space, nullptr);
                const auto* table = static_cast<const void* const*>(experts.table.p);
                const ops::StqExpertBank up{table + 2 * kExperts, table, &experts.bank.up};
                const auto run_up = [&](const int* which) {
                    const auto routing = sort(which);
                    ops::stq_expert_rows(up, count, latent, experts.bank.up_basis, routing,
                                         std::min(pairs, kExperts), pairs, rotated, kRoutes,
                                         up_part.p, ops::StqRowsOut::ClampedRelu2, nullptr);
                };
                if (split) {
                    run_up(static_cast<const int*>(cached_routes.p));
                    run_up(static_cast<const int*>(missing_routes.p));
                } else {
                    run_up(static_cast<const int*>(row_ids.p));
                }
                k::scatter_stq_rows(static_cast<const B*>(up_part.p), static_cast<B*>(middles.p),
                                    static_cast<const int*>(row_ids.p), pairs, width, first, count,
                                    nullptr);
            }
            auto* middle_space = static_cast<std::byte*>(row_workspace.p) + routing_bytes;
            const auto middle =
                ops::stq_expert_input(static_cast<const B*>(middles.p), pairs, width,
                                      whole.bank.down_basis, middle_space, nullptr);
            for (const auto [first, count] :
                 {std::pair{0, down_middle}, std::pair{down_middle, latent - down_middle}}) {
                auto& experts      = band_storage.emplace_back(band(0, width, first, count));
                const auto routing = sort(static_cast<const int*>(row_ids.p));
                const auto* table  = static_cast<const void* const*>(experts.table.p);
                const ops::StqExpertBank down{table + 3 * kExperts, table + kExperts,
                                              &experts.bank.down};
                ops::stq_expert_rows(down, count, width, experts.bank.down_basis, routing,
                                     std::min(pairs, kExperts), pairs, middle, 1, down_part.p,
                                     ops::StqRowsOut::Bf16, nullptr);
                k::scatter_stq_rows(static_cast<const B*>(down_part.p), static_cast<B*>(outputs.p),
                                    static_cast<const int*>(row_ids.p), pairs, latent, first, count,
                                    nullptr);
            }
            std::vector<B> row_middle(whole_middle.size()), row_products(rows.size());
            middles.copy_to_host(row_middle.data(), middles.bytes);
            outputs.copy_to_host(row_products.data(), outputs.bytes);
            expect(std::memcmp(row_middle.data(), whole_middle.data(),
                               whole_middle.size() * sizeof(B)) == 0 &&
                       std::memcmp(row_products.data(), rows.data(), rows.size() * sizeof(B)) == 0,
                   name + "row-split bands differ from the whole-expert products");
        });
        row_case(false);
        row_case(true);
    }

    // Some pairs, the last among them.
    std::vector<int> checked(std::size_t(std::min(pairs, 6)));
    for (int& p : checked) { p = int(rng() % std::uint32_t(pairs)); }
    checked.back() = pairs - 1;
    std::vector<double> sum, bound;
    for (int p : checked) {
        const int expert = ids[std::size_t(p)];
        std::vector<double> input(latent), middle(width);
        for (int c = 0; c < latent; ++c) {
            input[std::size_t(c)] = float(x[std::size_t(p / kRoutes) * latent + std::size_t(c)]);
        }
        product(up, expert, up_basis, input, sum, bound);
        for (int r = 0; r < width; ++r) { middle[std::size_t(r)] = activated(sum[std::size_t(r)]); }
        expect(*std::ranges::max_element(middle) > 0, name + "no middle passed the activation");
        product(down, expert, down_basis, middle, sum, bound);
        for (int r = 0; r < latent; ++r) {
            const double got = float(rows[std::size_t(p) * latent + std::size_t(r)]);
            // An up sum next to a boundary of BF16 rounds to either neighbor, a relative 2^-7 of
            // its middle at most, and few of a row's do; an input value next to one of INT8 moves
            // its code by one.
            if (!(std::abs(got - sum[std::size_t(r)]) <= 4e-3 * bound[std::size_t(r)] + 1e-6)) {
                throw std::runtime_error(name + "pair " + std::to_string(p) + " row " +
                                         std::to_string(r) + " is " + std::to_string(got) +
                                         ", expected " + std::to_string(sum[std::size_t(r)]));
            }
        }
    }

    // Two devices that hold a part of the experts each, numbered from their own first one, compute
    // the bits of one that holds them all.
    constexpr int kFirst = 12;
    for (const auto& [from, to] : {std::pair{0, kFirst}, std::pair{kFirst, kExperts}}) {
        std::vector<int> own(ids);
        for (int& id : own) { id = id >= from && id < to ? id - from : -1; }
        outputs.fill(0x7F);
        call(own, held(from, to));
        outputs.copy_to_host(staged.data(), outputs.bytes);
        const std::vector<B> untouched(latent, std::bit_cast<B>(std::uint16_t(0x7F7F)));
        for (int p = 0; p < pairs; ++p) {
            const B* want =
                own[std::size_t(p)] < 0 ? untouched.data() : &rows[std::size_t(p) * latent];
            expect(std::memcmp(&staged[std::size_t(p) * latent], want, latent * sizeof(B)) == 0,
                   name + "a device with a part of the experts differs from one with all");
        }
    }
    if (pairs >= k::grouped_pairs) { return; }

    // Two stages, as around the transfer of missing experts, over rows of another call.
    std::vector<int> first(ids), second(ids);
    for (int p = 0; p < pairs; ++p) {
        (ids[std::size_t(p)] % 2 ? first : second)[std::size_t(p)] = -1;
    }
    outputs.fill(0x7F);
    middles.fill(0x7F);
    call(first, whole);
    call(second, whole);
    outputs.copy_to_host(staged.data(), outputs.bytes);
    expect(std::memcmp(staged.data(), rows.data(), outputs.bytes) == 0,
           name + "two stages differ from one call");

    std::vector<int> used(ids);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    std::vector<std::vector<const std::byte*>> blobs;
    for (int e : used) {
        const auto host = [&](const Bank& bank, bool norms) {
            const ts::Matrix& m = bank.experts[std::size_t(e % kDistinct)];
            return reinterpret_cast<const std::byte*>(m.payload.data()) +
                   (norms ? m.geometry.scale_offset : 0);
        };
        blobs.push_back({host(up, false), host(down, false), host(up, true), host(down, true)});
    }
    expect(ops::stq_cpu_supported(up.format(0), latent, up_tables.input) &&
               ops::stq_cpu_supported(down.format(0), width, down_tables.input),
           name + "the CPU does not read these rows");
    CpuExperts::StqBank bank{std::make_shared<ops::StqCpuBasis>(up_tables.input, latent),
                             std::make_shared<ops::StqCpuBasis>(down_tables.input, width),
                             {},
                             {}};
    for (int e = 0; e < kExperts; ++e) {
        bank.up.push_back(
            {up.format(e), ops::stq_expert_factor(up.format(e), latent, up_tables.input)});
        bank.down.push_back(
            {down.format(e), ops::stq_expert_factor(down.format(e), width, down_tables.input)});
    }
    using Backend = ops::GgufCpuBackend;
    for (auto backend :
         {Backend::Scalar, Backend::Avx, Backend::Avx2, Backend::AvxVnni, Backend::Avx512Vnni}) {
        if (!ops::gguf_cpu_backend_available(backend)) { continue; }
        for (unsigned threads : {1U, 5U, 16U}) {
            CpuSpinPool pool(threads, false);
            CpuExperts cpu(latent, width, kRoutes, false, {}, {bank}, backend);
            expect(cpu.supports(0) && !cpu.supports(1), name + "whether the CPU computes a layer");
            std::fill(staged.begin(), staged.end(), B(0.F));
            const auto done =
                cpu.compute({0, used, blobs, ids, reinterpret_cast<const std::byte*>(x.data()),
                             reinterpret_cast<std::byte*>(staged.data()), &pool});
            expect(done.bytes == staged.size() * sizeof(B), name + "CPU expert product bytes");
            expect(std::memcmp(staged.data(), rows.data(), done.bytes) == 0,
                   name + "CPU rows differ from the GPU's, " + ops::gguf_cpu_backend_name(backend));
        }
    }
}

} // namespace

int main() {
    int devices    = 0;
    const auto err = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        scatter_case();
        combine_case<Nano>();
        combine_case<Flash>();
        const std::vector<int> one{40}, several{32, 44, 64};
        for (int n : {1, 3, 24}) {
            run<Nano>(one, n, std::uint32_t(n));
            run<Nano>(several, n, std::uint32_t(100 + n));
        }
        run<Nano>(several, 300, 7);
        run<Nano>(one, 1100, 8);
        run<Flash>(several, 3, 9);
        run<Flash>(one, 300, 10);
        std::cout << "Mistral 5 experts in STQ rows passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
