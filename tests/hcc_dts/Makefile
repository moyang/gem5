# Build RV64GC static binaries for all 13 Cilk-5 & Ligra benchmarks
# across 4 runtime variants: serial (3), mesi/chi (0), hcc (1), hcc_dts (2)

RISCV_CXX ?= /opt/homebrew/bin/zig c++ -target riscv64-linux-musl -mcpu=generic_rv64+m+a+f+d+c
CXXFLAGS := -O2 -std=c++17 -static -pthread -Wall -Wextra -Wno-unused-function
BUILD_DIR := bin

BINS := \
	$(BUILD_DIR)/cilk5_serial \
	$(BUILD_DIR)/cilk5_mesi \
	$(BUILD_DIR)/cilk5_hcc \
	$(BUILD_DIR)/cilk5_dts \
	$(BUILD_DIR)/ligra_serial \
	$(BUILD_DIR)/ligra_mesi \
	$(BUILD_DIR)/ligra_hcc \
	$(BUILD_DIR)/ligra_dts

.PHONY: all clean

all: $(BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cilk5_serial: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=3 $< -o $@

$(BUILD_DIR)/cilk5_mesi: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=0 $< -o $@

$(BUILD_DIR)/cilk5_hcc: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=1 $< -o $@

$(BUILD_DIR)/cilk5_dts: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 $< -o $@

$(BUILD_DIR)/ligra_serial: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=3 $< -o $@

$(BUILD_DIR)/ligra_mesi: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=0 $< -o $@

$(BUILD_DIR)/ligra_hcc: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=1 $< -o $@

$(BUILD_DIR)/ligra_dts: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 $< -o $@

clean:
	rm -rf $(BUILD_DIR)
