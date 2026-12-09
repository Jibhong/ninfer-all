// A growable region's backing goes back whole. GrowableRegion::unmap returns the granules wholly
// inside its range, so the granule a partially backed extent last touched would stay mapped; a
// dynamic KV cache that gives its context back to the device (Qwen4's Executor::free_backing)
// returns it with unmap_all instead, and the expert cache takes the whole run of granules.
#include "core/device.h"
#include "core/growable_region.h"
#include "core/vmm.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

using namespace ninfer;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void released(GrowableRegion& region, const std::string& what) {
    region.unmap_all();
    require(region.mapped_bytes() == 0, what + ": no granule stays mapped");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    DeviceContext device;
    const std::size_t granule = vmm::granularity(device.rank(0).device);
    if (granule == 0) {
        std::cout << "SKIP: no virtual memory management\n";
        return 77;
    }
    try {
        GrowableRegion region(4 * granule + 100, {.device = device.rank(0).device});
        // A partial extent backs the two granules it touches; unmap(0, its bytes) would leave the
        // second (not wholly inside), unmap_all returns both.
        require(region.map(0, granule + 100), "the first partial extent maps");
        require(region.mapped_bytes() == 2 * granule, "a partial extent backs whole granules");
        released(region, "a partially backed region");
        // Backing again after a full release, then a run that ends on a granule boundary.
        require(region.map(0, 3 * granule), "the region maps again");
        require(region.mapped_bytes() == 3 * granule, "three granules");
        require(region.map(0, 4 * granule), "the extent grows");
        require(region.mapped_bytes() == 4 * granule, "four granules");
        region.unmap(0, 2 * granule);
        require(region.mapped_bytes() == 2 * granule,
                "unmap returns the granules wholly inside its range");
        released(region, "the rest of the region");
        std::cout << "PASS growable region backing\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
