//=============================================================================
// Module:      axi4s_dma
// Description: Descriptor-driven memory-to-stream DMA (simplified from
//              the author's AXI4_STREAM_DMA repo for SOC integration).
//              An AXI4-Lite slave programs one descriptor (src_addr,
//              xfer_len in 64-bit beats, dst_sel), then a write-1-pulse
//              start bit kicks off an internal FSM (IDLE -> STREAM ->
//              DONE -> IDLE) that walks `xfer_len` beats out of an
//              internal source memory and presents them on an
//              AXI4-Stream master interface (TDATA/TVALID/TREADY/
//              TLAST/TKEEP), one beat per cycle while TVALID is high.
//
//              FSM HISTORY: the first version of this module used a
//              4-state IDLE->FETCH->STREAM->DONE FSM that needed two
//              cycles per beat (one to register mem[rd_ptr] into
//              m_axis_tdata, one to hold the handshake), but only
//              actually refreshed TDATA on the FETCH cycle while
//              TVALID stayed asserted across BOTH cycles. With
//              TREADY tied permanently high downstream (as chip_top.v
//              does), that is a genuine AXI4-Stream protocol violation:
//              a receiver is entitled to treat every cycle TVALID&&TREADY
//              are both high as a distinct, consumed beat, so presenting
//              stale TDATA on the second of those two cycles silently
//              duplicated every beat and corrupted the receiver's beat
//              count. This was caught by chip_top.v's integration smoke
//              test (weight loads produced an all-zero, not identity,
//              weight matrix) -- not by standalone compilation, since
//              the bug is a timing/protocol defect, not a syntax error.
//              Fixed by collapsing FETCH into STREAM: the next beat's
//              mem[] read and TDATA/TLAST update now happen in the same
//              cycle as the handshake that advances rd_ptr, so TVALID
//              stays high continuously across a burst while TDATA
//              changes every single cycle, one beat per handshake.
//
//              xfer_start_pulse: a plain wire alias of the internal
//              CTRL-write-1 start pulse, added so chip_top.v can feed
//              csr_block's dma_start_pulse input (clearing the sticky
//              STATUS.dma_done bit at the start of each new transfer --
//              see csr_block.v's AUTO-CLEAR FIX for why this is
//              needed).
//
//              programmed_dst_sel: a combinational alias of dst_sel_reg
//              (the just-programmed descriptor field, valid from the
//              REG_DSTSEL write onward -- unlike dst_sel_out, which only
//              updates the cycle AFTER xfer_start_pulse fires). Added so
//              chip_top.v can qualify weight_load_start_pulse as "a NEW
//              transfer is starting AND it is destined for the weight
//              bus" on the SAME cycle xfer_start_pulse is high; using
//              dst_sel_out for that purpose would read the PREVIOUS
//              transfer's dst_sel for one cycle too long and reintroduce
//              the very race csr_block.v's AUTO-CLEAR FIX was meant to
//              close (found by chip_top.v's back-to-back smoke test).
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.3
//=============================================================================
`timescale 1ns/1ps

module axi4s_dma #(
  parameter integer MEM_DEPTH = 256   // 256 x 64-bit words = 2KB source memory
) (
  input  wire        clk,
  input  wire         rst_n,

  // AXI4-Lite slave: descriptor programming
  input  wire [7:0]   s_awaddr,
  input  wire         s_awvalid,
  output reg           s_awready,
  input  wire [31:0]  s_wdata,
  input  wire [3:0]   s_wstrb,
  input  wire         s_wvalid,
  output reg           s_wready,
  output reg  [1:0]   s_bresp,
  output reg           s_bvalid,
  input  wire         s_bready,
  input  wire [7:0]   s_araddr,
  input  wire         s_arvalid,
  output reg           s_arready,
  output reg  [31:0]  s_rdata,
  output reg  [1:0]   s_rresp,
  output reg           s_rvalid,
  input  wire         s_rready,

  // AXI4-Stream master
  output reg  [63:0]  m_axis_tdata,
  output reg           m_axis_tvalid,
  input  wire         m_axis_tready,
  output reg           m_axis_tlast,
  output reg  [7:0]   m_axis_tkeep,

  output reg  [1:0]   dst_sel_out,        // latched dst_sel for this transfer, valid while busy/at done
  output reg           dma_done,           // 1-cycle completion pulse
  output wire          xfer_start_pulse,   // 1-cycle pulse, same cycle as the internal start_pulse
  output wire [1:0]    programmed_dst_sel  // combinational dst_sel_reg -- see header
);

  localparam [7:0] REG_CTRL     = 8'h00,
                    REG_SRCADDR = 8'h04,
                    REG_XFERLEN = 8'h08,
                    REG_DSTSEL  = 8'h0C,
                    REG_STATUS  = 8'h10;

  localparam [1:0] ST_IDLE   = 2'd0,
                    ST_STREAM = 2'd1,
                    ST_DONE   = 2'd2;

  // Backdoor-writable source memory (see module header).
  reg [63:0] mem [0:MEM_DEPTH-1];

  reg [31:0] src_addr_reg;
  reg [31:0] xfer_len_reg;
  reg [1:0]  dst_sel_reg;
  reg        start_pulse;
  reg        busy;

  assign xfer_start_pulse   = start_pulse;
  assign programmed_dst_sel = dst_sel_reg;

  reg [1:0]        state;
  reg [31:0]       beat_cnt;
  reg [$clog2(MEM_DEPTH)-1:0] rd_ptr;

  // ---------------------------------------------------------------------
  // AXI4-Lite bus decode (same proven pattern as csr_block.v)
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
        aw_addr_latched <= s_awaddr; aw_latched <= 1'b1; s_awready <= 1'b1;
      end
      if (s_wvalid && !w_latched && !reg_wr_en) begin
        w_data_latched <= s_wdata; w_latched <= 1'b1; s_wready <= 1'b1;
      end
      if (reg_wr_en) begin
        aw_latched <= 1'b0; w_latched <= 1'b0; s_bvalid <= 1'b1; s_bresp <= 2'b00;
      end else if (s_bvalid && s_bready) begin
        s_bvalid <= 1'b0;
      end
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      src_addr_reg <= 32'd0;
      xfer_len_reg <= 32'd0;
      dst_sel_reg  <= 2'd0;
      start_pulse  <= 1'b0;
    end else begin
      start_pulse <= 1'b0;
      if (reg_wr_en && aw_addr_latched == REG_CTRL)     start_pulse  <= w_data_latched[0];
      if (reg_wr_en && aw_addr_latched == REG_SRCADDR)  src_addr_reg <= w_data_latched;
      if (reg_wr_en && aw_addr_latched == REG_XFERLEN)  xfer_len_reg <= w_data_latched;
      if (reg_wr_en && aw_addr_latched == REG_DSTSEL)   dst_sel_reg  <= w_data_latched[1:0];
    end
  end

  reg       ar_latched;
  reg [7:0] ar_addr_latched;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s_arready <= 1'b0; ar_latched <= 1'b0; ar_addr_latched <= 8'd0;
      s_rvalid  <= 1'b0; s_rresp    <= 2'b00; s_rdata <= 32'd0;
    end else begin
      s_arready <= 1'b0;
      if (s_arvalid && !ar_latched && !s_rvalid) begin
        ar_addr_latched <= s_araddr; ar_latched <= 1'b1; s_arready <= 1'b1;
      end
      if (ar_latched && !s_rvalid) begin
        ar_latched <= 1'b0; s_rvalid <= 1'b1; s_rresp <= 2'b00;
        case (ar_addr_latched)
          REG_CTRL:     s_rdata <= {31'd0, busy};
          REG_SRCADDR:  s_rdata <= src_addr_reg;
          REG_XFERLEN:  s_rdata <= xfer_len_reg;
          REG_DSTSEL:   s_rdata <= {30'd0, dst_sel_reg};
          REG_STATUS:   s_rdata <= {30'd0, dma_done, busy};
          default:      s_rdata <= 32'd0;
        endcase
      end else if (s_rvalid && s_rready) begin
        s_rvalid <= 1'b0;
      end
    end
  end

  // ---------------------------------------------------------------------
  // Transfer FSM: one beat presented per cycle while TVALID is high
  // (see header for why the earlier two-cycle-per-beat design was
  // replaced).
  // ---------------------------------------------------------------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state         <= ST_IDLE;
      busy          <= 1'b0;
      beat_cnt      <= 32'd0;
      rd_ptr        <= {$clog2(MEM_DEPTH){1'b0}};
      m_axis_tdata  <= 64'd0;
      m_axis_tvalid <= 1'b0;
      m_axis_tlast  <= 1'b0;
      m_axis_tkeep  <= 8'd0;
      dma_done      <= 1'b0;
      dst_sel_out   <= 2'd0;
    end else begin
      dma_done <= 1'b0;

      case (state)
        ST_IDLE: begin
          m_axis_tvalid <= 1'b0;
          if (start_pulse) begin
            busy          <= 1'b1;
            rd_ptr        <= src_addr_reg[$clog2(MEM_DEPTH)-1:0];
            beat_cnt      <= 32'd0;
            dst_sel_out   <= dst_sel_reg;
            m_axis_tdata  <= mem[src_addr_reg[$clog2(MEM_DEPTH)-1:0]];
            m_axis_tkeep  <= 8'hFF;
            m_axis_tlast  <= (xfer_len_reg == 32'd1);
            m_axis_tvalid <= 1'b1;
            state         <= ST_STREAM;
          end
        end

        ST_STREAM: begin
          if (m_axis_tvalid && m_axis_tready) begin
            if (beat_cnt == xfer_len_reg - 1'b1) begin
              m_axis_tvalid <= 1'b0;
              state         <= ST_DONE;
            end else begin
              beat_cnt      <= beat_cnt + 1'b1;
              rd_ptr        <= rd_ptr + 1'b1;
              m_axis_tdata  <= mem[rd_ptr + 1'b1];
              m_axis_tlast  <= (beat_cnt + 1'b1 == xfer_len_reg - 1'b1);
              // tvalid/tkeep hold, state stays ST_STREAM: next beat is
              // presented on the very next cycle, no extra fetch cycle.
            end
          end
        end

        ST_DONE: begin
          busy     <= 1'b0;
          dma_done <= 1'b1;
          state    <= ST_IDLE;
        end

        default: state <= ST_IDLE;
      endcase
    end
  end

endmodule
