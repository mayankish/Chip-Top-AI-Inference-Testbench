//=============================================================================
// Module:      csr_block
// Description: Control/Status Register block for the AI inference chip.
//              AXI4-Lite slave, 32-bit registers. Register map:
//                0x000 CTRL         R/W  bit0=start_inference (write-1-
//                                        pulse, self-clearing), bit1=
//                                        soft_reset (write-1-pulse,
//                                        self-clearing), bit2=dma_enable
//                0x004 STATUS       RO   bit0=inference_done, bit1=
//                                        dma_done, bit2=weight_loaded
//                0x008 MATRIX_DIM   R/W  bits[3:0]=N (default 8)
//                0x00C INFER_COUNT  RO   increments each completed
//                                        inference
//                0x010 ERROR_COUNT  RO   increments on scoreboard
//                                        mismatch (driven by the tb via
//                                        backdoor, per spec)
//                0x014 INTERRUPT_EN R/W  bit0=infer_done_en, bit1=
//                                        dma_done_en
//              start_inference/soft_reset (see below) are exposed as
//              1-cycle pulses for chip_top.v's inference sequencer to
//              consume; inference_done/dma_done/weight_loaded are
//              inputs driven by the rest of chip_top and latched here
//              for the STATUS register.
//
//              AUTO-CLEAR FIX (found by chip_top.v's back-to-back
//              integration smoke test, not by standalone simulation):
//              STATUS bits are one-shot "sticky" latches, matching how
//              real completion/interrupt-style status bits usually
//              behave -- but the first version of this module only
//              cleared weight_loaded_st / dma_done_st on soft_reset.
//              For a second (or Nth) weight load / DMA transfer in the
//              SAME simulation (no soft_reset in between, exactly what
//              test_back_to_back.py / test_random_regression.py /
//              test_stress.py all do), a driver polling "STATUS bit ==
//              1" would see the PREVIOUS load's stale '1' immediately
//              and return before the new load actually finished --
//              racing ahead and reading the array/output_bram mid-load.
//              Fixed by clearing weight_loaded_st the instant a NEW
//              weight load genuinely starts (weight_load_start_pulse,
//              wired in chip_top.v from the same ld_start pulse that
//              (re)arms weight_loader.v), and dma_done_st the instant
//              ANY new DMA transfer starts (dma_start_pulse, wired from
//              axi4s_dma.v's own xfer_start_pulse). inference_done_st
//              already had the equivalent behaviour from the start (it
//              is cleared by start_inference_pulse, see below) and
//              needed no change.
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.1
//=============================================================================
`timescale 1ns/1ps

module csr_block (
  input  wire        clk,
  input  wire         rst_n,

  // AXI4-Lite slave
  input  wire [7:0]   s_awaddr,
  input  wire         s_awvalid,
  output reg          s_awready,
  input  wire [31:0]  s_wdata,
  input  wire [3:0]   s_wstrb,
  input  wire         s_wvalid,
  output reg          s_wready,
  output reg  [1:0]   s_bresp,
  output reg          s_bvalid,
  input  wire         s_bready,
  input  wire [7:0]   s_araddr,
  input  wire         s_arvalid,
  output reg          s_arready,
  output reg  [31:0]  s_rdata,
  output reg  [1:0]   s_rresp,
  output reg          s_rvalid,
  input  wire         s_rready,

  // Pulses out to chip_top's inference sequencer
  output reg          start_inference_pulse,
  output reg          soft_reset_pulse,
  output wire         dma_enable,

  // Status inputs from the rest of chip_top (each a 1-cycle pulse in;
  // latched here until the next soft_reset / next start_inference /
  // next respective start pulse -- see AUTO-CLEAR FIX above)
  input  wire          inference_done_in,
  input  wire          dma_done_in,
  input  wire          weight_loaded_in,

  // Start-of-operation pulses, used only to clear the corresponding
  // sticky STATUS bit so polling code re-synchronizes correctly on the
  // second and later use (see AUTO-CLEAR FIX above).
  input  wire          weight_load_start_pulse,
  input  wire          dma_start_pulse,

  // Backdoor error-count bump (per spec: "driven by tb via backdoor" --
  // exposed as a real port anyway so it can be driven either from real
  // scoreboard-equivalent RTL or poked directly by the testbench).
  input  wire          error_count_bump
);

  localparam [7:0] REG_CTRL         = 8'h00,
                    REG_STATUS       = 8'h04,
                    REG_MATRIX_DIM   = 8'h08,
                    REG_INFER_COUNT  = 8'h0C,
                    REG_ERROR_COUNT  = 8'h10,
                    REG_INTERRUPT_EN = 8'h14;

  localparam integer DEFAULT_MATRIX_DIM = 8;

  reg [31:0] ctrl_reg;
  reg [31:0] matrix_dim_reg;
  reg [31:0] infer_count_reg;
  reg [31:0] error_count_reg;
  reg [31:0] interrupt_en_reg;
  reg        inference_done_st;
  reg        dma_done_st;
  reg        weight_loaded_st;

  assign dma_enable = ctrl_reg[2];

  // ---------------------------------------------------------------------
  // AXI4-Lite bus decode (single-outstanding-transaction slave, same
  // proven pattern as P5's axi4l_slave_if.v: latch AW/W independently as
  // they arrive, fire one reg_wr_en pulse once both are in).
  // ---------------------------------------------------------------------
  reg        aw_latched, w_latched;
  reg [7:0]  aw_addr_latched;
  reg [31:0] w_data_latched;
  wire       reg_wr_en = aw_latched && w_latched;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s_awready <= 1'b0; aw_latched <= 1'b0; aw_addr_latched <= 8'd0;
      s_wready  <= 1'b0; w_latched  <= 1'b0; w_data_latched  <= 32'd0;
      s_bvalid  <= 1'b0; s_bresp    <= 2'b00;
    end else begin
      s_awready <= 1'b0;
      s_wready  <= 1'b0;

      if (s_awvalid && !aw_latched && !reg_wr_en) begin
        aw_addr_latched <= s_awaddr;
        aw_latched      <= 1'b1;
        s_awready       <= 1'b1;
      end
      if (s_wvalid && !w_latched && !reg_wr_en) begin
        w_data_latched <= s_wdata;
        w_latched      <= 1'b1;
        s_wready       <= 1'b1;
      end

      if (reg_wr_en) begin
        aw_latched <= 1'b0;
        w_latched  <= 1'b0;
        s_bvalid   <= 1'b1;
        s_bresp    <= 2'b00;
      end else if (s_bvalid && s_bready) begin
        s_bvalid <= 1'b0;
      end
    end
  end

  // ---------------------------------------------------------------------
  // Register writes + status latching + pulse generation
  // ---------------------------------------------------------------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ctrl_reg               <= 32'd0;
      matrix_dim_reg          <= DEFAULT_MATRIX_DIM;
      infer_count_reg         <= 32'd0;
      error_count_reg         <= 32'd0;
      interrupt_en_reg        <= 32'd0;
      start_inference_pulse   <= 1'b0;
      soft_reset_pulse        <= 1'b0;
      inference_done_st       <= 1'b0;
      dma_done_st             <= 1'b0;
      weight_loaded_st        <= 1'b0;
    end else begin
      start_inference_pulse <= 1'b0;
      soft_reset_pulse      <= 1'b0;

      if (reg_wr_en && aw_addr_latched == REG_CTRL) begin
        // bit0/bit1 are write-1-to-pulse (self-clearing); bit2 is a
        // normal persistent level bit.
        start_inference_pulse <= w_data_latched[0];
        soft_reset_pulse      <= w_data_latched[1];
        ctrl_reg[2]           <= w_data_latched[2];
      end
      if (reg_wr_en && aw_addr_latched == REG_MATRIX_DIM) begin
        matrix_dim_reg <= {28'd0, w_data_latched[3:0]};
      end
      if (reg_wr_en && aw_addr_latched == REG_INTERRUPT_EN) begin
        interrupt_en_reg <= {30'd0, w_data_latched[1:0]};
      end

      // STATUS latching: each bit is cleared the instant its
      // corresponding NEW operation starts (so a poll loop can never
      // read a stale '1' left over from a previous operation) and set
      // once that operation's completion pulse arrives. soft_reset
      // additionally force-clears everything and zeroes the counters.
      if (soft_reset_pulse) begin
        inference_done_st <= 1'b0;
        dma_done_st       <= 1'b0;
        weight_loaded_st  <= 1'b0;
        infer_count_reg   <= 32'd0;
        error_count_reg   <= 32'd0;
      end else begin
        if (start_inference_pulse) inference_done_st <= 1'b0;
        if (inference_done_in) begin
          inference_done_st <= 1'b1;
          infer_count_reg   <= infer_count_reg + 1'b1;
        end

        if (dma_start_pulse) dma_done_st <= 1'b0;
        if (dma_done_in)     dma_done_st <= 1'b1;

        if (weight_load_start_pulse) weight_loaded_st <= 1'b0;
        if (weight_loaded_in)        weight_loaded_st <= 1'b1;

        if (error_count_bump) error_count_reg <= error_count_reg + 1'b1;
      end
    end
  end

  // ---------------------------------------------------------------------
  // Reads
  // ---------------------------------------------------------------------
  reg       ar_latched;
  reg [7:0] ar_addr_latched;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s_arready  <= 1'b0; ar_latched <= 1'b0; ar_addr_latched <= 8'd0;
      s_rvalid   <= 1'b0; s_rresp    <= 2'b00; s_rdata <= 32'd0;
    end else begin
      s_arready <= 1'b0;
      if (s_arvalid && !ar_latched && !s_rvalid) begin
        ar_addr_latched <= s_araddr;
        ar_latched      <= 1'b1;
        s_arready       <= 1'b1;
      end

      if (ar_latched && !s_rvalid) begin
        ar_latched <= 1'b0;
        s_rvalid   <= 1'b1;
        s_rresp    <= 2'b00;
        case (ar_addr_latched)
          REG_CTRL:         s_rdata <= ctrl_reg;
          REG_STATUS:       s_rdata <= {29'd0, weight_loaded_st, dma_done_st, inference_done_st};
          REG_MATRIX_DIM:   s_rdata <= matrix_dim_reg;
          REG_INFER_COUNT:  s_rdata <= infer_count_reg;
          REG_ERROR_COUNT:  s_rdata <= error_count_reg;
          REG_INTERRUPT_EN: s_rdata <= interrupt_en_reg;
          default:          s_rdata <= 32'd0;
        endcase
      end else if (s_rvalid && s_rready) begin
        s_rvalid <= 1'b0;
      end
    end
  end

endmodule
