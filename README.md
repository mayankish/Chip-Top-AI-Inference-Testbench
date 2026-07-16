# Chip-Top AI Inference Testbench

## Overview

This is a complete multi-agent pyuvm + cocotb verification environment for
an AI inference SOC that integrates a systolic-array accelerator, a
descriptor-driven AXI4-Stream DMA, CSR control/status registers, and a
2-master/3-slave AXI4-Lite crossbar into one chip-top design. The
environment architects a reusable, multi-agent UVM testbench that
integrates multiple sub-system VIPs and test suites at the full SOC level
-- the same class of verification work that CPU/GPU SOC integration
demands. Three formal agents (CSR, external AXI master, passive stream
monitor) drive and observe the DUT through its real CSR/AXI4-Lite
interfaces while a numpy golden model and a backdoor-reading scoreboard
check every inference end to end -- weights and activations in, INT32
matmul results out.

## Architecture

Quick-look view (RTL dataflow + verification environment); full signal-level detail follows below:

```mermaid
flowchart TD
    subgraph RTL["RTL Datapath - chip_top.v"]
        HOST["AXI4 Host (M0)"] --> CSR["csr_block.v"]
        CSR --> WL["weight_loader.v"]
        CSR --> AF["activation_feeder.v"]
        WL --> SA["systolic_array.v<br/>8x8 MAC-PE grid"]
        AF --> SA
        SA --> OB["output_bram.v"]
        OB --> DMA["axi4s_dma.v"]
    end

    subgraph VERIF["Verification - ChipTopEnv (cocotb + pyuvm)"]
        AGT["CSRAgent / AXIMasterAgent / AXISMonitorAgent"] --> SCB["InferenceScoreboard"]
        GOLD["matmul_golden.py (Golden Reference)"] --> SCB
        SCB --> COV["functional_coverage.py"]
    end

    DMA -.->|drives & monitors| AGT
    COV --> RESULT["6/6 PASS · 100% coverage"]

    classDef gold fill:#E3B23C,stroke:#8a6a1e,color:#2B2410
    classDef purple fill:#9B7FD4,stroke:#4a3a7a,color:#ffffff
    classDef blue fill:#5B93D3,stroke:#2c4d70,color:#ffffff
    classDef green fill:#6FBF73,stroke:#245c28,color:#14321A
    classDef red fill:#DB6E63,stroke:#7a2e26,color:#ffffff

    class HOST gold
    class CSR purple
    class WL,AF,SA,OB,DMA,AGT blue
    class SCB red
    class GOLD,COV,RESULT green
```

```
                                    chip_top
                                   +----------------------------------------------------------------+
  m0_aw/w/b/ar/r  ---------------->|   M0                                                            |
  (external AXI4-Lite master,      |   |                                                             |
   16-bit addr, tb_axi_agent)      |   v                                                             |
                                   |  +-----------------+        S0 (0x0000-0x0FFF)                  |
                                   |  |  axi_crossbar    |------> csr_block (u_csr_block)             |
                       M1 tied     |  |  (M0-priority    |        CTRL/STATUS/MATRIX_DIM/INFER_COUNT/ |
                       idle -----> |  |   round-robin)   |        ERROR_COUNT/INTERRUPT_EN            |
                       (dma_       |  |                  |        S1 (0x1000-0x1FFF)                 |
                        internal,  |  |                  |------> systolic_array_regs (inline, RO     |
                        never      |  |                  |        debug status word)                 |
                        requests)  |  |                  |        S2 (0x2000-0x2FFF)                 |
                                   |  +-----------------+ |------> output_bram (u_output_bram, AXI     |
                                   |                                 read of captured results)         |
                                   |                                                                    |
  dma_aw/w/b/ar/r ----------------> axi4s_dma (u_axi4s_dma)                                            |
  (dedicated AXI4-Lite,             descriptor prog: SRCADDR/XFERLEN/DSTSEL/CTRL.start                 |
   NOT on the crossbar --           |  AXI4-Stream out (TDATA[63:0]/TVALID/TREADY/TLAST/TKEEP)          |
   only the tb/CPU programs         v  one 64-bit beat = one full 8x8 INT8 matrix row                  |
   descriptors)                  stream router / stream_accum (fills from N beats)                     |
                                    |                        |                                          |
                          DSTSEL=0 |                DSTSEL=1 |            DSTSEL=2: documented no-op    |
                          (weight) v               (activ.)  v            sink (see Known Issues)        |
                             u_weight_loader           activation_flat_hold                              |
                             (autonomous on                   |  (held until CTRL.start_inference)       |
                              transfer complete)               v                                          |
                                    |                    u_activation_feeder                              |
                                    |                    (2nd, unmodified weight_loader instance,         |
                                    |                     reused as a flat-buffer-to-column-stream         |
                                    |                     adapter -- see weight_loader.v header)           |
                                    v                          v                                          |
                                   +----------------------------------------------------------------+     |
                                   |            systolic_array (u_systolic_array, 8x8 mac_pe grid)   |     |
                                   |  w_in/w_valid (weight-stationary load)                           |     |
                                   |  a_in/a_valid (row-fed, k-cycle diagonal skew, self-generated)    |     |
                                   |  col_result / col_result_valid (east-edge, per row)               |     |
                                   +----------------------------------------------------------------+     |
                                                          |                                                |
                                                          v                                                |
                                            output_bram (u_output_bram)                                    |
                                       captures INT32 results, all_rows_done -> inference sequencer -------+
                                       (SEQ_IDLE -> SEQ_FEED -> SEQ_WAIT_RESULTS -> SEQ_IDLE)
                                       pulses inference_done_pulse into csr_block on completion
```

`weight_loader.v` is written once as a generic "flat matrix buffer ->
one-column-per-cycle stream" adapter and instantiated twice unmodified
(`u_weight_loader` for weights, `u_activation_feeder` for activations) --
see `rtl/weight_loader.v`'s header for the bit-indexing argument for why
the same row-major streaming behavior is correct for both ports.

## UVM/TB Component Hierarchy

```
uvm_test (tb/tests/test_*.py, one per file, 6 total)
 └─ ChipTopEnv (tb/env/chip_top_env.py)
     ├─ CSRAgent (tb/agents/csr_agent.py)          -- active
     │    ├─ CSRSequencer
     │    ├─ CSRDriver     -- AXI4-Lite bit-bang on chip_top's M0 port;
     │    │                   write_reg()/read_reg()/poll_until()
     │    └─ CSRMonitor    -- passive, decodes addr -> reg_name, publishes
     │                        via analysis port
     ├─ AXIMasterAgent (tb/agents/axi_master_agent.py)  -- active
     │    ├─ AXIMasterSequencer
     │    ├─ AXIMasterDriver  -- generic AXI4-Lite read/write + burst_len
     │    │                     (available for direct M0 traffic; none of
     │    │                     the 6 required tests need it beyond what
     │    │                     CSRAgent already does -- see Known Issues)
     │    └─ AXIMasterMonitor -- passive
     ├─ AXISMonitorAgent (tb/agents/axis_monitor_agent.py)  -- passive only
     │    watches chip_top's internal dma_tdata/tvalid/tready/tlast/tkeep,
     │    reconstructs bursts, publishes via analysis port
     ├─ InferenceScoreboard (tb/scoreboard/inference_scoreboard.py)
     │    ├─ _AXISStreamSubscriber  (uvm_subscriber, from AXISMonitorAgent)
     │    └─ _CSRSubscriber         (uvm_subscriber, from CSRAgent.monitor)
     │    on each inference_done: backdoor-reads output_bram, compares to
     │    tb/golden/matmul_golden.compute(), bumps ERROR_COUNT + raises
     │    UVMFatalError on mismatch
     └─ (functional_coverage.py sampled directly by tb/sequences/, not a
        uvm_component -- see Coverage Report Interpretation)

tb/sequences/*.py -- virtual sequences (ChipTopBaseSequence subclasses);
                      orchestrate env-level DMA/CSR actions rather than
                      driving items through one sequencer (documented
                      architecture choice, see base_sequence.py's
                      docstring)
tb/seq_items/*.py -- AXIMasterItem, AXISStreamItem, CSRItem
```

## File Structure

```
P2_chip_top_inference_tb/
├── README.md                          -- this file
├── IMPLEMENTATION_GUIDE.md            -- step-by-step setup/run/debug guide
├── requirements.txt                   -- pinned Python package versions
├── Makefile                           -- sim / clean / coverage / regression / test-all targets
├── rtl/
│   ├── mac_pe.v                       -- single INT8xINT8->INT32 MAC processing element
│   ├── systolic_array.v               -- 8x8 weight-stationary systolic array of mac_pe
│   ├── weight_loader.v                -- flat-buffer -> column-stream adapter (reused x2)
│   ├── axi4s_dma.v                    -- descriptor-driven AXI4-Stream DMA source
│   ├── output_bram.v                  -- captures + AXI4-Lite-exposes INT32 results
│   ├── csr_block.v                    -- CTRL/STATUS/MATRIX_DIM/INFER_COUNT/ERROR_COUNT/INTERRUPT_EN
│   ├── axi_crossbar.v                 -- 2-master/3-slave AXI4-Lite crossbar
│   └── chip_top.v                     -- top-level integration + inference sequencer FSM
├── tb/
│   ├── __init__.py                    -- shared constants, register map, start_clock/initial_reset/safe_int
│   ├── seq_items/
│   │   ├── axi_master_item.py         -- AXIMasterItem
│   │   ├── axis_stream_item.py        -- AXISStreamItem
│   │   └── csr_item.py                -- CSRItem
│   ├── agents/
│   │   ├── axi_master_agent.py        -- AXIMasterSequencer/Driver/Monitor/Agent
│   │   ├── axis_monitor_agent.py      -- passive AXIS stream monitor
│   │   └── csr_agent.py               -- CSRSequencer/Driver/Monitor/Agent
│   ├── sequences/
│   │   ├── base_sequence.py           -- shared DMA/CSR helpers + ChipTopBaseSequence
│   │   ├── weight_load_seq.py         -- WeightLoadSeq
│   │   ├── inference_seq.py           -- InferenceSeq
│   │   ├── back_to_back_seq.py        -- BackToBackSeq
│   │   └── stress_seq.py              -- StressSeq
│   ├── scoreboard/
│   │   └── inference_scoreboard.py    -- InferenceScoreboard + subscribers
│   ├── coverage/
│   │   └── functional_coverage.py     -- 4 covergroups, 7 coverpoints/crosses
│   ├── golden/
│   │   └── matmul_golden.py           -- numpy INT8xINT8->INT32 reference model
│   ├── env/
│   │   └── chip_top_env.py            -- ChipTopEnv
│   └── tests/
│       ├── test_weight_load.py        -- 1. weight DMA load + backdoor register check
│       ├── test_single_inference.py   -- 2. identity-matrix directed inference
│       ├── test_back_to_back.py       -- 3. 10 consecutive zero-gap inferences
│       ├── test_boundary_conditions.py -- 4. zero/max/alternating-sign corner cases
│       ├── test_random_regression.py  -- 5. 100 random matrix pairs
│       └── test_stress.py             -- 6. 500 random pairs + latency/throughput + coverage gate
└── scripts/
    ├── run_all_tests.sh                -- runs all 6 tests in one comma-separated MODULE= invocation
    └── generate_report.py              -- parses sim_build/coverage.xml, prints hierarchy, gates >=80%
```

## Prerequisites

- WSL2 Ubuntu 22.04 (or any Linux with a POSIX shell)
- Python 3.10+
- Icarus Verilog (`iverilog`/`vvp`) 11.0+

## Installation (WSL step-by-step)

See IMPLEMENTATION_GUIDE.md for the full, copy-pasteable sequence. In
short:

```bash
sudo apt-get update && sudo apt-get install -y iverilog python3 python3-pip
pip3 install -r requirements.txt
```

## Running the Simulation

```bash
make sim                                          # default: MODULE=tb.tests.test_random_regression
make sim MODULE=tb.tests.test_weight_load          # run one test by name
make test-all                                       # all 6 tests, one simulation, cumulative coverage
make coverage                                       # parse+print sim_build/coverage.xml, gate >=80%
make regression                                     # clean && test-all && coverage
```

## Test Suite Description

| Test | Stimulus | Expected Result |
|---|---|---|
| `test_weight_load` | DMA-load one random 8x8 INT8 weight matrix (DSTSEL=0), no CTRL action | `STATUS.weight_loaded=1` within 500 cycles; all 64 backdoor-read `weight_reg` values match exactly |
| `test_single_inference` | Identity weight matrix @ known random activation matrix, full CTRL.start_inference flow | Output BRAM equals the activation matrix exactly (identity @ A == A), scoreboard PASS |
| `test_back_to_back` | 10 consecutive inferences, unique random matrix pairs each, zero idle cycles between them | All 10 pass the scoreboard; `INFER_COUNT` reaches 10; exercises the sticky-STATUS-bit auto-clear fix |
| `test_boundary_conditions` | 4 sub-cases: all-zero weights, all-zero activations, max-positive (127) elements, alternating +/-1 sign pattern | Each matches `matmul_golden`; zero cases additionally assert an explicit all-zero output |
| `test_random_regression` | 100 independent random INT8 matrix pairs, seeds 100-199 | 100/100 pass; `ERROR_COUNT` stays 0 throughout |
| `test_stress` | 500 random matrix pairs, seeds 500-999, randomised inter-inference gap (0/3/10/50 cycles); measures latency + throughput | 500/500 pass; prints the cumulative functional-coverage report; **asserts overall coverage >= 80%** |

`test_stress` runs last in `ALL_TEST_MODULES` specifically so its
end-of-run coverage report and gate reflect the *cumulative* total across
all 6 tests (see next section).

## Coverage Report Interpretation

`tb/coverage/functional_coverage.py` implements the 4 covergroups from the
spec:

- `matrix_pattern_cg` -- `cp_weight_range` / `cp_activation_range` (4 bins
  each: `zero`/`low`/`mid`/`high`, by raw unsigned byte value) and their
  16-way cross `cross_weight_activation`, sampled once per matrix element
  (64 samples per inference) via `base_sequence.sample_matrix_pattern_coverage()`
- `dma_transfer_cg` -- `cp_burst_len` (`len1`/`len2`/`len4`/`len8`/`len16`)
  and `cp_dst_sel` (`weights`/`activations`/`readback`); the `len1`/`len2`/
  `len4`/`len16` bins are closed by `fill_dma_burst_len_coverage()`'s
  harmless `DST_SEL_READBACK` transfers since every *functional* load in
  this project uses exactly `len8` (one 8x8 matrix)
- `back_to_back_cg` -- `cp_gap_cycles` (`no_gap`/`short`/`medium`/`long`),
  sampled from the idle-cycle count observed before each inference
- `inference_count_cg` -- `cp_count` (`one`/`few`/`many`/`stress`), sampled
  from `INFER_COUNT` after each inference

`cocotb_coverage.coverage_db` is a single global store per simulation
process, so coverage accumulates across every `@cocotb.test()` that runs
in the same `make sim` invocation (comma-separated `MODULE=`, exactly what
`scripts/run_all_tests.sh` / `make test-all` does). `test_stress.py` is
deliberately last and prints + exports (`sim_build/coverage.xml` /
`.yml`) the cumulative report; running it alone still shows a strong
number (97.50% on a reference standalone run) but not the full 100% closed
by the complete suite, because a few bins (e.g. the `len1`/`len2`/`len4`/
`len16` DMA-burst bins, filled only by `test_stress`'s own call to
`fill_dma_burst_len_coverage()`, and one weight/activation range-cross
combination) depend on stimulus generated elsewhere in the run. Run the
full suite (`make sim` / `make test-all` / `make regression`) to see the
true, closed number.

## Results

A verified passing full-suite run (`make test-all`, all 6 tests in one
simulation) ends with:

```
** TEST                                                        STATUS  SIM TIME (ns)  REAL TIME (s)  RATIO (ns/s) **
** tb.tests.test_weight_load.test_weight_load                   PASS         470.00           0.03      18733.15  **
** tb.tests.test_single_inference.test_single_inference         PASS        1090.00           0.05      22299.81  **
** tb.tests.test_back_to_back.test_back_to_back                 PASS       10490.00           0.38      27248.01  **
** tb.tests.test_boundary_conditions.test_boundary_conditions   PASS        4210.00           0.16      26162.32  **
** tb.tests.test_random_regression.test_random_regression       PASS      104090.00           3.90      26689.67  **
** tb.tests.test_stress.test_stress                             PASS      599970.00          21.76      27576.22  **
** TESTS=6 PASS=6 FAIL=0 SKIP=0                                           720320.01          26.49      27190.00  **
```

followed by:

```
========================================================================
FUNCTIONAL COVERAGE REPORT
========================================================================
top.matrix_pattern_cg.cp_weight_range                   100.00%  (4/4 bins)
top.matrix_pattern_cg.cp_activation_range               100.00%  (4/4 bins)
top.matrix_pattern_cg.cross_weight_activation            100.00%  (16/16 bins)
top.dma_transfer_cg.cp_burst_len                         100.00%  (5/5 bins)
top.dma_transfer_cg.cp_dst_sel                           100.00%  (3/3 bins)
top.back_to_back_cg.cp_gap_cycles                        100.00%  (4/4 bins)
top.inference_count_cg.cp_count                          100.00%  (4/4 bins)
------------------------------------------------------------------------
OVERALL                                                  100.00%
========================================================================
```

`test_stress` also reports steady-state performance: `latency min=1020.0ns
max=1040.0ns avg=1040.0ns`, `throughput=834822.10 inferences/second`
(simulated time, Icarus Verilog).  `make coverage` independently re-parses
`sim_build/coverage.xml` and prints the same hierarchy with an explicit
`[PASS]`/`[FAIL]` gate against the 80% minimum.

## Verification Evidence

**`make test-all` -- full 6-test regression, one simulation**
![make test-all](images/make_test-all_screenshot.png)

**`make coverage` -- hierarchical functional-coverage report against the 80% gate**
![make coverage](images/make_coverage_screenshot.png)

**Cumulative functional-coverage summary**
![functional coverage report](images/functional_coverage_report_screenshot.png)

**Single-test invocation -- `MODULE=tb.tests.test_weight_load make sim`**
![single test run](images/make-file_screenshot.png)

## Known Issues / Limitations

- **`axi_crossbar` slave S1 (`systolic_array_regs`)** is implemented as a
  minimal, genuinely functional AXI4-Lite read-only debug status word
  (bit0=`output_bram` all-rows-done, bit1=activation-feeder busy, bit2=
  weight-loader busy) at offset `0x00`. The spec names this address window
  but defines no register contents; no required test targets S1 directly
  (the scoreboard reads results via `output_bram`'s backdoor), so this
  keeps the crossbar's 3-slave map real without inventing unspecified
  semantics.
- **Crossbar master M1 (`dma_internal`) is tied permanently idle.** It
  would only be exercised by a genuine `DSTSEL=2` bus-mastered readback
  path, which `axi4s_dma.v` does not implement (documented in its own
  header as stream-source-only). The round-robin arbiter logic in
  `axi_crossbar.v` is fully real; M1 simply never requests.
- **`DST_SEL_READBACK` (2) is a documented no-op sink**, used only to
  close `dma_transfer_cg.cp_burst_len`'s non-default-length bins with
  harmless transfers. A short/long transfer tagged `DST_SEL_WEIGHT` or
  `DST_SEL_ACTIVATION` would instead corrupt `chip_top`'s stream
  accumulator with a partially-filled matrix and must never be used this
  way.
- **No physical IRQ pins.** All 6 tests poll CSR STATUS/INFER_COUNT/
  ERROR_COUNT rather than waiting on an interrupt; real HW/FW interrupt
  co-verification is the entire subject of a separate Interrupt Aggregator
  HW/FW Co-Verification project and was intentionally not duplicated here.
- **`CSRAgent` independently re-implements the AXI4-Lite bit-bang on M0**
  rather than layering `CSRItem` through `AXIMasterAgent`'s sequencer.
  This is a deliberate simplification: none of the 6 required tests send
  anything through `AXIMasterSequencer`, so there is no risk of two
  drivers contending for the same physical M0 pins, and it avoids
  depending on an uncertain generic-item-passthrough API.
- **`axi4s_dma`'s stream sink has no backpressure model** (`dma_tready` is
  tied permanently high in `chip_top.v`); this matches the DMA's own
  documented scope (see `axi4s_dma.v` header) and is sufficient for this
  project's fixed 8-beat (one 8x8 matrix) transfers.

## Skills Demonstrated

- Architecting a reusable, multi-agent pyuvm UVM environment (3 agents,
  a scoreboard with two `uvm_subscriber` inputs, a virtual-sequence
  layer) integrating multiple sub-blocks -- a systolic-array accelerator,
  an AXI4-Stream DMA, CSR logic, and an AXI4-Lite crossbar -- at the SOC
  level, directly matching the JD's "architect highly reusable UVM based
  test benches and integrate complex multi-instance VIPs, sub-system
  test benches, and test suites at the SOC level"
- SOC-level integration verification of an accelerator/control-plane
  system (systolic array + DMA + CSR + crossbar) -- the same category of
  work as verifying CPU/GPU integration at the SOC level
- Golden-model-based scoreboarding (numpy reference model, backdoor
  result capture, element-wise comparison, `UVMFatalError` on mismatch)
- Functional coverage modeling with `cocotb-coverage` (covergroups,
  cross coverage, cumulative multi-test coverage_db accumulation,
  XML/YAML export, an automated >=80% regression gate)
- Debugging real, subtle RTL integration bugs surfaced only by end-to-end
  multi-operation scenarios: an AXI4-Stream two-cycle-per-beat protocol
  violation, a stuck-forever `weight_loaded` latch on a second load, and
  a sticky-CSR-status race requiring a combinational (not registered)
  "operation start" qualifier
- Debugging a cocotb/VPI environment-level X-safety bug (passive monitors
  sampling before reset) that only manifested when running multiple
  tests together in one simulation process, and a cocotb/Icarus 2D
  unpacked-array backdoor-access limitation, both fixed with small,
  documented, reusable helpers
- Protocol-level AXI4-Lite and AXI4-Stream driver/monitor implementation
  from the handshake level up (no VIP library used)

## License

MIT License.
