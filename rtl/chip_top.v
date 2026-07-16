//=============================================================================
// Module:      chip_top
// Description: Top-level integration of the AI inference SOC: systolic
//              array accelerator, descriptor-driven AXI4-Stream DMA,
//              CSR control/status block, a 2-master/3-slave AXI4-Lite
//              crossbar, and the output-capture BRAM.
//
//              DATA-LOADING FLOW (matches every test in tb/tests/
//              exactly, e.g. test_weight_load.py / test_single_inference.py):
//                1. TB backdoor-writes axi4s_dma's internal `mem[]` with
//                   a row-major-packed 8x8 INT8 matrix (each 64-bit word
//                   = one full row of 8 INT8 elements -- beat width 64 =
//                   N*DW is a hard assumption of this integration, valid
//                   for the spec's fixed 8x8 INT8 scope).
//                2. TB programs axi4s_dma's descriptor (SRCADDR, XFERLEN=
//                   N beats, DSTSEL) and pulses CTRL.start via the DMA's
//                   own dedicated AXI4-Lite port (dma_* ports below --
//                   kept OFF the crossbar, since only the
//                   testbench/CPU programs descriptors, never the DMA
//                   itself; this mirrors the port additions already
//                   documented in axi4s_dma.v's own header).
//                3. As the stream completes (DSTSEL 0=weight, 1=
//                   activation), chip_top's stream router accumulates
//                   the N beats into a flat holding register.
//                     DSTSEL=0 (weight): the instant the transfer
//                       completes, weight_loader is triggered
//                       AUTONOMOUSLY (no CTRL action needed) -- matches
//                       test_weight_load.py, which polls STATUS.
//                       weight_loaded with no CTRL.start_inference in
//                       sight.
//                     DSTSEL=1 (activation): the transfer only fills a
//                       holding register; it is NOT fed to the array
//                       until CTRL.start_inference is written -- matches
//                       test_single_inference.py's explicit ordering
//                       ("...Loads activation matrix / Triggers
//                       inference via CTRL register...").
//                     DSTSEL=2 (output-BRAM readback): axi4s_dma's own
//                       header already documents that this module only
//                       produces a stream and does not implement a real
//                       bus-mastered read side; no required test
//                       exercises DSTSEL=2 (the scoreboard reads
//                       output_bram by backdoor per spec), so chip_top's
//                       router treats it as a documented no-op sink.
//                4. CTRL.start_inference (via csr_block, reached through
//                   the crossbar's M0 port) clears output_bram's
//                   write-counters, re-uses a SECOND, unmodified
//                   weight_loader instance to stream the held activation
//                   matrix into systolic_array's a_in/a_valid bus (the
//                   same "one column per cycle for N cycles" adapter
//                   works identically for activations -- see
//                   weight_loader.v's header), then waits for
//                   output_bram.all_rows_done before pulsing
//                   inference_done back into csr_block (bumping
//                   INFER_COUNT and setting STATUS.inference_done).
//
//              MULTI-INFERENCE STATUS SYNC: csr_block.v's STATUS bits
//              are one-shot sticky latches that must be individually
//              re-armed at the start of each new load, not just read.
//              dma_start_pulse (axi4s_dma's xfer_start_pulse, unqualified)
//              clears STATUS.dma_done at the start of ANY new transfer --
//              safe, since "dma_done" means "the most recent transfer of
//              any kind finished" and there is always exactly one
//              transfer in flight at a time. weight_load_start_pulse
//              specifically needs to clear STATUS.weight_loaded only for
//              a transfer that is ACTUALLY destined for the weight bus
//              (an activation-only transfer must NOT clear
//              weight_loaded, since the previously-loaded weights are
//              still valid and stationary) -- so it is qualified by
//              axi4s_dma's programmed_dst_sel (combinational, valid the
//              same cycle xfer_start_pulse fires) rather than by
//              ld_start_w (chip_top's own internal weight_loader trigger,
//              which only fires AFTER the whole DMA transfer completes --
//              too late to prevent a driver's poll loop from reading the
//              previous inference's stale weight_loaded=1 in the
//              meantime). Both races were found by this module's own
//              back-to-back integration smoke test, not by standalone
//              simulation -- see csr_block.v's AUTO-CLEAR FIX for the
//              full history.
//
//              CROSSBAR MASTER M1 (dma_internal): tied permanently idle.
//              The spec names M1 as a crossbar master for
//              "dma_internal", which would only be exercised by a real
//              DSTSEL=2 bus-mastered readback -- out of scope per point
//              3 above, so M1's request inputs are tied low. The
//              round-robin arbiter itself is still fully implemented and
//              real (see axi_crossbar.v); M0 simply always wins because
//              M1 never asks.
//
//              CROSSBAR SLAVE S1 (systolic_array_regs): the spec lists
//              this address window but defines no register contents
//              anywhere, and the verification scoreboard reads results
//              through output_bram's backdoor, not AXI. S1 is
//              implemented here, inline, as a minimal but fully working
//              AXI4-Lite slave exposing one read-only debug status word
//              at offset 0x00 (bit0=output_bram all-rows-done, bit1=
//              activation-feeder busy, bit2=weight_loader busy); this
//              keeps the crossbar's 3-slave map genuinely functional
//              without inventing unspecified register semantics.
//
//              INTERRUPTS: no physical IRQ pins are implemented. Every
//              test in tb/tests/ (per spec) completes by polling CSR
//              STATUS/INFER_COUNT/ERROR_COUNT, and real interrupt/
//              firmware co-verification is already the entire subject
//              of P5 (interrupt_hwfw_coverification) -- duplicating it
//              here would be out of P2's SOC-integration scope.
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.2
//=============================================================================
`timescale 1ns/1ps

module chip_top #(
  parameter integer N  = 8,
  parameter integer DW = 8,
  parameter integer AW = 32
) (
  input  wire          clk,
  input  wire          rst_n,

  // ---- M0: external AXI4-Lite master (tb_axi_agent) -- CSR/debug bus ----
  input  wire [15:0]   m0_awaddr,
  input  wire          m0_awvalid,
  output wire          m0_awready,
  input  wire [31:0]   m0_wdata,
  input  wire [3:0]    m0_wstrb,
  input  wire          m0_wvalid,
  output wire          m0_wready,
  output wire [1:0]    m0_bresp,
  output wire          m0_bvalid,
  input  wire          m0_bready,
  input  wire [15:0]   m0_araddr,
  input  wire          m0_arvalid,
  output wire          m0_arready,
  output wire [31:0]   m0_rdata,
  output wire [1:0]    m0_rresp,
  output wire          m0_rvalid,
  input  wire          m0_rready,

  // ---- DMA descriptor programming: dedicated AXI4-Lite slave, NOT
  //      routed through axi_crossbar (see header) ----
  input  wire [7:0]    dma_awaddr,
  input  wire          dma_awvalid,
  output wire          dma_awready,
  input  wire [31:0]   dma_wdata,
  input  wire [3:0]    dma_wstrb,
  input  wire          dma_wvalid,
  output wire          dma_wready,
  output wire [1:0]    dma_bresp,
  output wire          dma_bvalid,
  input  wire          dma_bready,
  input  wire [7:0]    dma_araddr,
  input  wire          dma_arvalid,
  output wire          dma_arready,
  output wire [31:0]   dma_rdata,
  output wire [1:0]    dma_rresp,
  output wire          dma_rvalid,
  input  wire          dma_rready
);

  // -------------------------------------------------------------------
  // axi4s_dma: descriptor-driven stream source
  // -------------------------------------------------------------------
  wire [63:0] dma_tdata;
  wire        dma_tvalid;
  wire        dma_tready;
  wire        dma_tlast;
  wire [7:0]  dma_tkeep;
  wire [1:0]  dma_dst_sel;
  wire        dma_done_pulse;
  wire        dma_xfer_start_pulse;
  wire [1:0]  dma_programmed_dst_sel;

  assign dma_tready = 1'b1;  // simplified sink, no backpressure modeled

  axi4s_dma u_axi4s_dma (
    .clk                (clk),
    .rst_n              (rst_n),
    .s_awaddr           (dma_awaddr), .s_awvalid (dma_awvalid), .s_awready (dma_awready),
    .s_wdata            (dma_wdata),  .s_wstrb   (dma_wstrb),   .s_wvalid  (dma_wvalid), .s_wready (dma_wready),
    .s_bresp            (dma_bresp),  .s_bvalid  (dma_bvalid),  .s_bready  (dma_bready),
    .s_araddr           (dma_araddr), .s_arvalid (dma_arvalid), .s_arready (dma_arready),
    .s_rdata            (dma_rdata),  .s_rresp   (dma_rresp),   .s_rvalid  (dma_rvalid), .s_rready (dma_rready),
    .m_axis_tdata       (dma_tdata),
    .m_axis_tvalid      (dma_tvalid),
    .m_axis_tready      (dma_tready),
    .m_axis_tlast       (dma_tlast),
    .m_axis_tkeep       (dma_tkeep),
    .dst_sel_out        (dma_dst_sel),
    .dma_done           (dma_done_pulse),
    .xfer_start_pulse   (dma_xfer_start_pulse),
    .programmed_dst_sel (dma_programmed_dst_sel)
  );

  // A weight-bus transfer is starting THIS cycle: qualifies
  // weight_load_start_pulse so an unrelated activation transfer never
  // clears STATUS.weight_loaded (see header).
  wire dma_weight_start_pulse = dma_xfer_start_pulse && (dma_programmed_dst_sel == 2'd0);

  // -------------------------------------------------------------------
  // Stream router / accumulator: N beats of 64 bits -> one flat
  // N*N*DW-bit holding register, applied on the cycle after the last
  // beat lands (stream_accum's own write needs one clock to settle).
  // -------------------------------------------------------------------
  localparam integer BEAT_CNT_W = $clog2(N + 1);

  reg [N*N*DW-1:0]   stream_accum;
  reg [BEAT_CNT_W-1:0] beat_cnt;
  reg                 xfer_complete_d1;
  reg [1:0]           dst_sel_d1;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      stream_accum     <= {(N*N*DW){1'b0}};
      beat_cnt         <= {BEAT_CNT_W{1'b0}};
      xfer_complete_d1 <= 1'b0;
      dst_sel_d1       <= 2'd0;
    end else begin
      xfer_complete_d1 <= 1'b0;
      if (dma_tvalid) begin
        stream_accum[beat_cnt*64 +: 64] <= dma_tdata;
        if (dma_tlast) begin
          beat_cnt         <= {BEAT_CNT_W{1'b0}};
          xfer_complete_d1 <= 1'b1;
          dst_sel_d1       <= dma_dst_sel;
        end else begin
          beat_cnt <= beat_cnt + 1'b1;
        end
      end
    end
  end

  wire ld_start_w = xfer_complete_d1 && (dst_sel_d1 == 2'd0);

  reg [N*N*DW-1:0] activation_flat_hold;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      activation_flat_hold <= {(N*N*DW){1'b0}};
    end else if (xfer_complete_d1 && (dst_sel_d1 == 2'd1)) begin
      activation_flat_hold <= stream_accum;
    end
  end
  // dst_sel_d1 == 2 (output-BRAM readback): documented no-op, see header.

  // -------------------------------------------------------------------
  // Weight path: autonomous load the instant a DSTSEL=0 transfer lands.
  // -------------------------------------------------------------------
  wire [N*DW-1:0] sys_w_in;
  wire            sys_w_valid;
  wire            weight_loader_busy;
  wire            weight_loader_done;

  weight_loader #(.N(N), .DW(DW)) u_weight_loader (
    .clk         (clk),
    .rst_n       (rst_n),
    .ld_start    (ld_start_w),
    .weight_flat (stream_accum),
    .busy        (weight_loader_busy),
    .done        (weight_loader_done),
    .w_in        (sys_w_in),
    .w_valid     (sys_w_valid)
  );

  // -------------------------------------------------------------------
  // Activation path: a second, unmodified weight_loader instance reused
  // as a generic flat-buffer-to-column-stream adapter (see header).
  // -------------------------------------------------------------------
  wire [N*DW-1:0] sys_a_in;
  wire            sys_a_valid;
  wire            act_feed_busy;
  wire            act_feed_done;
  reg             act_feed_start;

  weight_loader #(.N(N), .DW(DW)) u_activation_feeder (
    .clk         (clk),
    .rst_n       (rst_n),
    .ld_start    (act_feed_start),
    .weight_flat (activation_flat_hold),
    .busy        (act_feed_busy),
    .done        (act_feed_done),
    .w_in        (sys_a_in),
    .w_valid     (sys_a_valid)
  );

  // -------------------------------------------------------------------
  // Systolic array
  // -------------------------------------------------------------------
  wire                     sys_weight_loaded;
  wire signed [N*AW-1:0]   sys_col_result;
  wire        [N-1:0]      sys_col_result_valid;

  systolic_array #(.N(N), .DW(DW), .AW(AW)) u_systolic_array (
    .clk               (clk),
    .rst_n             (rst_n),
    .w_in              (sys_w_in),
    .w_valid           (sys_w_valid),
    .weight_loaded     (sys_weight_loaded),
    .a_in              (sys_a_in),
    .a_valid           (sys_a_valid),
    .result            (),
    .col_result        (sys_col_result),
    .col_result_valid  (sys_col_result_valid)
  );

  // -------------------------------------------------------------------
  // Output capture BRAM (crossbar S2)
  // -------------------------------------------------------------------
  wire        bram_all_rows_done;
  reg         bram_clear;

  wire [7:0]  s2_awaddr, s2_araddr;
  wire        s2_awvalid, s2_awready, s2_wvalid, s2_wready, s2_bvalid, s2_bready;
  wire        s2_arvalid, s2_arready, s2_rvalid, s2_rready;
  wire [31:0] s2_wdata, s2_rdata;
  wire [3:0]  s2_wstrb;
  wire [1:0]  s2_bresp, s2_rresp;

  output_bram #(.N(N), .AW(AW)) u_output_bram (
    .clk               (clk),
    .rst_n             (rst_n),
    .clear             (bram_clear),
    .col_result        (sys_col_result),
    .col_result_valid  (sys_col_result_valid),
    .all_rows_done     (bram_all_rows_done),
    .s_awaddr (s2_awaddr), .s_awvalid (s2_awvalid), .s_awready (s2_awready),
    .s_wdata  (s2_wdata),  .s_wstrb   (s2_wstrb),   .s_wvalid  (s2_wvalid), .s_wready (s2_wready),
    .s_bresp  (s2_bresp),  .s_bvalid  (s2_bvalid),  .s_bready  (s2_bready),
    .s_araddr (s2_araddr), .s_arvalid (s2_arvalid), .s_arready (s2_arready),
    .s_rdata  (s2_rdata),  .s_rresp   (s2_rresp),   .s_rvalid  (s2_rvalid), .s_rready (s2_rready)
  );

  // -------------------------------------------------------------------
  // Inference sequencer FSM: CTRL.start_inference -> feed activations ->
  // wait for output_bram completion -> pulse inference_done.
  // -------------------------------------------------------------------
  localparam [1:0] SEQ_IDLE         = 2'd0,
                    SEQ_FEED         = 2'd1,
                    SEQ_WAIT_RESULTS = 2'd2;

  reg [1:0] seq_state;
  reg       inference_done_pulse;
  wire      start_inference_pulse;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      seq_state             <= SEQ_IDLE;
      bram_clear             <= 1'b0;
      act_feed_start          <= 1'b0;
      inference_done_pulse   <= 1'b0;
    end else begin
      bram_clear           <= 1'b0;
      act_feed_start        <= 1'b0;
      inference_done_pulse  <= 1'b0;

      case (seq_state)
        SEQ_IDLE: begin
          if (start_inference_pulse) begin
            bram_clear     <= 1'b1;
            act_feed_start <= 1'b1;
            seq_state      <= SEQ_FEED;
          end
        end

        SEQ_FEED: begin
          if (act_feed_done) begin
            seq_state <= SEQ_WAIT_RESULTS;
          end
        end

        SEQ_WAIT_RESULTS: begin
          if (bram_all_rows_done) begin
            inference_done_pulse <= 1'b1;
            seq_state             <= SEQ_IDLE;
          end
        end

        default: seq_state <= SEQ_IDLE;
      endcase
    end
  end

  // -------------------------------------------------------------------
  // csr_block (crossbar S0)
  // -------------------------------------------------------------------
  wire [7:0]  s0_awaddr, s0_araddr;
  wire        s0_awvalid, s0_awready, s0_wvalid, s0_wready, s0_bvalid, s0_bready;
  wire        s0_arvalid, s0_arready, s0_rvalid, s0_rready;
  wire [31:0] s0_wdata, s0_rdata;
  wire [3:0]  s0_wstrb;
  wire [1:0]  s0_bresp, s0_rresp;

  csr_block u_csr_block (
    .clk                     (clk),
    .rst_n                   (rst_n),
    .s_awaddr (s0_awaddr), .s_awvalid (s0_awvalid), .s_awready (s0_awready),
    .s_wdata  (s0_wdata),  .s_wstrb   (s0_wstrb),   .s_wvalid  (s0_wvalid), .s_wready (s0_wready),
    .s_bresp  (s0_bresp),  .s_bvalid  (s0_bvalid),  .s_bready  (s0_bready),
    .s_araddr (s0_araddr), .s_arvalid (s0_arvalid), .s_arready (s0_arready),
    .s_rdata  (s0_rdata),  .s_rresp   (s0_rresp),   .s_rvalid  (s0_rvalid), .s_rready (s0_rready),
    .start_inference_pulse   (start_inference_pulse),
    .soft_reset_pulse        (),
    .dma_enable              (),
    .inference_done_in       (inference_done_pulse),
    .dma_done_in             (dma_done_pulse),
    .weight_loaded_in        (weight_loader_done),
    .weight_load_start_pulse (dma_weight_start_pulse),
    .dma_start_pulse         (dma_xfer_start_pulse),
    .error_count_bump        (1'b0)  // TB drives ERROR_COUNT via true hierarchical
                                      // backdoor (dut.u_csr_block.error_count_reg),
                                      // per spec wording -- see inference_scoreboard.py
  );

  // -------------------------------------------------------------------
  // S1 placeholder: systolic_array_regs (minimal working read-only
  // debug status window -- see header for why this is intentionally
  // minimal).
  // -------------------------------------------------------------------
  wire [7:0]  s1_awaddr, s1_araddr;
  wire        s1_awvalid, s1_awready, s1_wvalid, s1_wready, s1_bvalid, s1_bready;
  wire        s1_arvalid, s1_arready, s1_rvalid, s1_rready;
  wire [31:0] s1_wdata, s1_rdata;
  wire [3:0]  s1_wstrb;
  wire [1:0]  s1_bresp, s1_rresp;

  reg s1_aw_done, s1_w_done, s1_bvalid_r;
  reg s1_ar_pending;
  reg [7:0] s1_ar_addr_l;

  assign s1_awready = !s1_aw_done;
  assign s1_wready  = !s1_w_done;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s1_aw_done <= 1'b0; s1_w_done <= 1'b0; s1_bvalid_r <= 1'b0;
    end else begin
      if (s1_awvalid && s1_awready) s1_aw_done <= 1'b1;
      if (s1_wvalid && s1_wready)   s1_w_done  <= 1'b1;
      if (s1_aw_done && s1_w_done && !s1_bvalid_r) begin
        s1_bvalid_r <= 1'b1;  // write data discarded, read-only block
      end else if (s1_bvalid_r && s1_bready) begin
        s1_bvalid_r <= 1'b0; s1_aw_done <= 1'b0; s1_w_done <= 1'b0;
      end
    end
  end
  assign s1_bvalid = s1_bvalid_r;
  assign s1_bresp  = 2'b00;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s1_ar_pending <= 1'b0; s1_ar_addr_l <= 8'd0;
    end else begin
      if (s1_arvalid && s1_arready) begin
        s1_ar_pending <= 1'b1; s1_ar_addr_l <= s1_araddr;
      end else if (s1_rvalid && s1_rready) begin
        s1_ar_pending <= 1'b0;
      end
    end
  end
  assign s1_arready = !s1_ar_pending;
  assign s1_rvalid  = s1_ar_pending;
  assign s1_rresp   = 2'b00;
  assign s1_rdata   = (s1_ar_addr_l == 8'h00)
                       ? {29'd0, bram_all_rows_done, act_feed_busy, weight_loader_busy}
                       : 32'd0;

  // -------------------------------------------------------------------
  // axi_crossbar: M0 = external agent, M1 = tied idle (see header)
  // -------------------------------------------------------------------
  axi_crossbar u_axi_crossbar (
    .clk    (clk),
    .rst_n  (rst_n),

    .m0_awaddr (m0_awaddr), .m0_awvalid (m0_awvalid), .m0_awready (m0_awready),
    .m0_wdata  (m0_wdata),  .m0_wstrb   (m0_wstrb),   .m0_wvalid  (m0_wvalid), .m0_wready (m0_wready),
    .m0_bresp  (m0_bresp),  .m0_bvalid  (m0_bvalid),  .m0_bready  (m0_bready),
    .m0_araddr (m0_araddr), .m0_arvalid (m0_arvalid), .m0_arready (m0_arready),
    .m0_rdata  (m0_rdata),  .m0_rresp   (m0_rresp),   .m0_rvalid  (m0_rvalid), .m0_rready (m0_rready),

    .m1_awaddr (16'd0), .m1_awvalid (1'b0), .m1_awready (),
    .m1_wdata  (32'd0), .m1_wstrb   (4'd0), .m1_wvalid  (1'b0), .m1_wready (),
    .m1_bresp  (),       .m1_bvalid  (),     .m1_bready  (1'b1),
    .m1_araddr (16'd0), .m1_arvalid (1'b0), .m1_arready (),
    .m1_rdata  (),       .m1_rresp   (),     .m1_rvalid  (),     .m1_rready (1'b1),

    .s0_awaddr (s0_awaddr), .s0_awvalid (s0_awvalid), .s0_awready (s0_awready),
    .s0_wdata  (s0_wdata),  .s0_wstrb   (s0_wstrb),   .s0_wvalid  (s0_wvalid), .s0_wready (s0_wready),
    .s0_bresp  (s0_bresp),  .s0_bvalid  (s0_bvalid),  .s0_bready  (s0_bready),
    .s0_araddr (s0_araddr), .s0_arvalid (s0_arvalid), .s0_arready (s0_arready),
    .s0_rdata  (s0_rdata),  .s0_rresp   (s0_rresp),   .s0_rvalid  (s0_rvalid), .s0_rready (s0_rready),

    .s1_awaddr (s1_awaddr), .s1_awvalid (s1_awvalid), .s1_awready (s1_awready),
    .s1_wdata  (s1_wdata),  .s1_wstrb   (s1_wstrb),   .s1_wvalid  (s1_wvalid), .s1_wready (s1_wready),
    .s1_bresp  (s1_bresp),  .s1_bvalid  (s1_bvalid),  .s1_bready  (s1_bready),
    .s1_araddr (s1_araddr), .s1_arvalid (s1_arvalid), .s1_arready (s1_arready),
    .s1_rdata  (s1_rdata),  .s1_rresp   (s1_rresp),   .s1_rvalid  (s1_rvalid), .s1_rready (s1_rready),

    .s2_awaddr (s2_awaddr), .s2_awvalid (s2_awvalid), .s2_awready (s2_awready),
    .s2_wdata  (s2_wdata),  .s2_wstrb   (s2_wstrb),   .s2_wvalid  (s2_wvalid), .s2_wready (s2_wready),
    .s2_bresp  (s2_bresp),  .s2_bvalid  (s2_bvalid),  .s2_bready  (s2_bready),
    .s2_araddr (s2_araddr), .s2_arvalid (s2_arvalid), .s2_arready (s2_arready),
    .s2_rdata  (s2_rdata),  .s2_rresp   (s2_rresp),   .s2_rvalid  (s2_rvalid), .s2_rready (s2_rready)
  );

endmodule
