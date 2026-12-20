ROCM      ?= /opt/rocm
CLANG     ?= $(ROCM)/llvm/bin/clang
LLD       ?= $(ROCM)/llvm/bin/ld.lld
OBJDUMP   ?= $(ROCM)/llvm/bin/llvm-objdump
READELF   ?= readelf
CC        ?= gcc
PYTHON    ?= python3
MCPU      ?= gfx90a:sramecc+:xnack-

BUILD     := build
CFLAGS    := -O3 -Wall -Wextra -std=c11
HSA_FLAGS := -I$(ROCM)/include -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lhsa-runtime64 -lpthread -lm

D1 := demo1_registers
D2 := demo2_sidechannel
D3 := demo3_siren_formula
TL := tools

.PHONY: all demo1 demo2 demo3 tools regen verify clean help

all: demo1 demo2 demo3 tools
	@echo ""
	@echo "[BADFLEX] Built all 4 gfx90a .hsaco kernels + HSA host binaries into ./$(BUILD)/"
	@echo "          Next: ./badflex.sh pack data/bad_apple.mp4"

$(BUILD):
	@mkdir -p $(BUILD)

# ---------------------------------------------------------------------------
# Demo 1: Pure Silicon Registers (0 B VRAM, 0 B LDS, 0 B Scratch)
# ---------------------------------------------------------------------------
demo1: $(BUILD)/badapple_gfx90a.hsaco $(BUILD)/badflex_hsa $(BUILD)/unpack_regs

$(BUILD)/badapple_gfx90a.o: $(D1)/badapple_gfx90a.s | $(BUILD)
	$(CLANG) -x assembler --target=amdgcn-amd-amdhsa -mcpu=$(MCPU) -c $< -o $@

$(BUILD)/badapple_gfx90a.hsaco: $(BUILD)/badapple_gfx90a.o
	$(LLD) -shared $< -o $@

$(BUILD)/badflex_hsa: $(D1)/badflex_hsa.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@ $(HSA_FLAGS)

$(BUILD)/unpack_regs: $(D1)/unpack_regs.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

# ---------------------------------------------------------------------------
# Demo 2: 832-CU Silicon Contention Side-Channel (0 B Shared Memory)
# ---------------------------------------------------------------------------
demo2: $(BUILD)/cu_tx_gfx90a.hsaco $(BUILD)/cu_rx_gfx90a.hsaco $(BUILD)/cu_sidechannel_hsa

$(BUILD)/cu_tx_gfx90a.o: $(D2)/cu_tx_gfx90a.s | $(BUILD)
	$(CLANG) -x assembler --target=amdgcn-amd-amdhsa -mcpu=$(MCPU) -c $< -o $@

$(BUILD)/cu_tx_gfx90a.hsaco: $(BUILD)/cu_tx_gfx90a.o
	$(LLD) -shared $< -o $@

$(BUILD)/cu_rx_gfx90a.o: $(D2)/cu_rx_gfx90a.s | $(BUILD)
	$(CLANG) -x assembler --target=amdgcn-amd-amdhsa -mcpu=$(MCPU) -c $< -o $@

$(BUILD)/cu_rx_gfx90a.hsaco: $(BUILD)/cu_rx_gfx90a.o
	$(LLD) -shared $< -o $@

$(BUILD)/cu_sidechannel_hsa: $(D2)/cu_sidechannel_hsa.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@ $(HSA_FLAGS)

# ---------------------------------------------------------------------------
# Demo 3: Continuous Analytical Formula f(x,y,t) (SIREN MFMA + v_sin_f32)
# ---------------------------------------------------------------------------
demo3: $(BUILD)/siren_mfma_gfx90a.hsaco $(BUILD)/siren_hsa

$(BUILD)/siren_mfma_gfx90a.o: $(D3)/siren_mfma_gfx90a.s | $(BUILD)
	$(CLANG) -x assembler --target=amdgcn-amd-amdhsa -mcpu=$(MCPU) -c $< -o $@

$(BUILD)/siren_mfma_gfx90a.hsaco: $(BUILD)/siren_mfma_gfx90a.o
	$(LLD) -shared $< -o $@

$(BUILD)/siren_hsa: $(D3)/siren_hsa.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@ $(HSA_FLAGS)

# ---------------------------------------------------------------------------
# Verification & Proof Tools
# ---------------------------------------------------------------------------
tools: $(BUILD)/verify_dump

$(BUILD)/verify_dump: $(TL)/verify_dump.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

# Regenerate .s assembly sources from Python generators (optional)
regen:
	$(PYTHON) $(D1)/gen_asm.py $(D1)/badapple_gfx90a.s
	$(PYTHON) $(D3)/gen_siren_asm.py $(D3)/siren_mfma_gfx90a.s

# Audit HSA kernel descriptors (verifies 0 B scratch, 0 B LDS on Demo 1 & 3, 36+24 KiB on Demo 2)
verify: demo1 demo2 demo3
	@for k in badapple_gfx90a cu_tx_gfx90a cu_rx_gfx90a siren_mfma_gfx90a; do \
	  echo "=== $$k.hsaco (AMDGPU Kernel Descriptor Audit) ==="; \
	  $(READELF) -n $(BUILD)/$$k.hsaco | grep -E "name:|group_segment|private_segment|vgpr_count|agpr_count|sgpr_count" || true; \
	done

clean:
	rm -rf $(BUILD)

help:
	@echo "BADFLEX Build Targets (ROCM=$(ROCM), MCPU=$(MCPU)):"
	@echo "  make all      Build all 3 demos + tools into ./build/"
	@echo "  make demo1    Build Demo 1 (Pure Registers: 0 B VRAM/LDS/Scratch)"
	@echo "  make demo2    Build Demo 2 (832-CU Contention Side-Channel)"
	@echo "  make demo3    Build Demo 3 (Analytical SIREN f(x,y,t) MFMA)"
	@echo "  make regen    Regenerate .s assembly from Python generators"
	@echo "  make verify   Inspect HSA kernel descriptors via readelf"
	@echo "  make clean    Remove ./build/"
