//=============================================================================
// Module:      axi_crossbar
// Description: 2-master, 3-slave AXI4-Lite interconnect.
//              Masters: M0 (tb_axi_agent -- external verification/CPU
//              access) and M1 (dma_internal -- reserved for axi4s_dma
//              bus-master use, e.g. a future dst_sel=2 output-BRAM
//              readback path; chip_top.v currently ties M1's request
//              inputs off, see chip_top.v header for why).
//              Slaves, address-decoded from the low 16 bits of the
//              incoming address:
//                S0 = csr_block          0x0000-0x0FFF
//                S1 = systolic_array_regs 0x1000-0x1FFF (debug/status
//                     window; systolic_array.v itself has no native AXI
//                     port, so this exposes a minimal read-only status
//                     register -- see chip_top.v)
//                S2 = output_bram        0x2000-0x2FFF
//              Arbitration: M0 has fixed priority over M1 (grant M0
//              whenever it requests; M1 only gets the bus on cycles M0
//              does not request). With exactly two masters and one
//              having strict priority, this degenerates from "round
//              robin" to "priority with automatic fallback to the other
//              master when the priority master is idle" -- documented
//              here since the spec's "round-robin with M0 higher
//              priority" wording is ambiguous with only two masters.
//              A transaction, once granted, holds the grant until its
//              own AW/W/B or AR/R handshake fully completes (no
//              mid-transaction preemption).
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.0
//=============================================================================
`timescale 1ns/1ps

module axi_crossbar (
  input  wire        clk,
  input  wire         rst_n,

  // ---- Master 0 (tb_axi_agent) ----
  input  wire [15:0]  m0_awaddr,  input wire m0_awvalid, output wire m0_awready,
  input  wire [31:0]  m0_wdata,   input wire [3:0] m0_wstrb, input wire m0_wvalid, output wire m0_wready,
  output wire [1:0]   m0_bresp,   output wire m0_bvalid,  input  wire m0_bready,
  input  wire [15:0]  m0_araddr,  input wire m0_arvalid, output wire m0_arready,
  output wire [31:0]  m0_rdata,   output wire [1:0] m0_rresp, output wire m0_rvalid, input wire m0_rready,

  // ---- Master 1 (dma_internal) ----
  input  wire [15:0]  m1_awaddr,  input wire m1_awvalid, output wire m1_awready,
  input  wire [31:0]  m1_wdata,   input wire [3:0] m1_wstrb, input wire m1_wvalid, output wire m1_wready,
  output wire [1:0]   m1_bresp,   output wire m1_bvalid,  input  wire m1_bready,
  input  wire [15:0]  m1_araddr,  input wire m1_arvalid, output wire m1_arready,
  output wire [31:0]  m1_rdata,   output wire [1:0] m1_rresp, output wire m1_rvalid, input wire m1_rready,

  // ---- Slave 0: csr_block ----
  output wire [7:0]   s0_awaddr,  output wire s0_awvalid, input wire s0_awready,
  output wire [31:0]  s0_wdata,   output wire [3:0] s0_wstrb, output wire s0_wvalid, input wire s0_wready,
  input  wire [1:0]   s0_bresp,   input  wire s0_bvalid,  output wire s0_bready,
  output wire [7:0]   s0_araddr,  output wire s0_arvalid, input wire s0_arready,
  input  wire [31:0]  s0_rdata,   input  wire [1:0] s0_rresp, input wire s0_rvalid, output wire s0_rready,

  // ---- Slave 1: systolic_array_regs ----
  output wire [7:0]   s1_awaddr,  output wire s1_awvalid, input wire s1_awready,
  output wire [31:0]  s1_wdata,   output wire [3:0] s1_wstrb, output wire s1_wvalid, input wire s1_wready,
  input  wire [1:0]   s1_bresp,   input  wire s1_bvalid,  output wire s1_bready,
  output wire [7:0]   s1_araddr,  output wire s1_arvalid, input wire s1_arready,
  input  wire [31:0]  s1_rdata,   input  wire [1:0] s1_rresp, input wire s1_rvalid, output wire s1_rready,

  // ---- Slave 2: output_bram ----
  output wire [7:0]   s2_awaddr,  output wire s2_awvalid, input wire s2_awready,
  output wire [31:0]  s2_wdata,   output wire [3:0] s2_wstrb, output wire s2_wvalid, input wire s2_wready,
  input  wire [1:0]   s2_bresp,   input  wire s2_bvalid,  output wire s2_bready,
  output wire [7:0]   s2_araddr,  output wire s2_arvalid, input wire s2_arready,
  input  wire [31:0]  s2_rdata,   input  wire [1:0] s2_rresp, input wire s2_rvalid, output wire s2_rready
);

  localparam [1:0] SEL_S0 = 2'd0, SEL_S1 = 2'd1, SEL_S2 = 2'd2, SEL_NONE = 2'd3;

  function [1:0] decode_sel(input [15:0] addr);
    begin
      if (addr[15:12] == 4'h0)      decode_sel = SEL_S0;
      else if (addr[15:12] == 4'h1) decode_sel = SEL_S1;
      else if (addr[15:12] == 4'h2) decode_sel = SEL_S2;
      else                          decode_sel = SEL_NONE;
    end
  endfunction

  // -------------------------------------------------------------------
  // Write-channel arbitration: grant persists from AW acceptance
  // through B handshake.
  // -------------------------------------------------------------------
  reg        wr_busy;
  reg        wr_grant_m1;  // 0 = M0 granted, 1 = M1 granted

  wire wr_want_m0 = m0_awvalid;
  wire wr_want_m1 = m1_awvalid;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wr_busy     <= 1'b0;
      wr_grant_m1 <= 1'b0;
    end else begin
      if (!wr_busy) begin
        if (wr_want_m0) begin
          wr_busy <= 1'b1; wr_grant_m1 <= 1'b0;
        end else if (wr_want_m1) begin
          wr_busy <= 1'b1; wr_grant_m1 <= 1'b1;
        end
      end else begin
        // Release once this master's B response has been accepted.
        if ((!wr_grant_m1 && m0_bvalid && m0_bready) ||
            (wr_grant_m1  && m1_bvalid && m1_bready)) begin
          wr_busy <= 1'b0;
        end
      end
    end
  end

  wire [15:0] wr_addr = wr_grant_m1 ? m1_awaddr : m0_awaddr;
  wire [1:0]  wr_sel  = decode_sel(wr_addr);

  assign m0_awready = wr_busy && !wr_grant_m1 && (wr_sel==SEL_S0 ? s0_awready : wr_sel==SEL_S1 ? s1_awready : wr_sel==SEL_S2 ? s2_awready : 1'b1);
  assign m0_wready   = wr_busy && !wr_grant_m1 && (wr_sel==SEL_S0 ? s0_wready  : wr_sel==SEL_S1 ? s1_wready  : wr_sel==SEL_S2 ? s2_wready  : 1'b1);
  assign m0_bvalid   = wr_busy && !wr_grant_m1 && (wr_sel==SEL_S0 ? s0_bvalid  : wr_sel==SEL_S1 ? s1_bvalid  : wr_sel==SEL_S2 ? s2_bvalid  : 1'b1);
  assign m0_bresp    = (wr_sel==SEL_S0) ? s0_bresp : (wr_sel==SEL_S1) ? s1_bresp : (wr_sel==SEL_S2) ? s2_bresp : 2'b11;

  assign m1_awready = wr_busy && wr_grant_m1 && (wr_sel==SEL_S0 ? s0_awready : wr_sel==SEL_S1 ? s1_awready : wr_sel==SEL_S2 ? s2_awready : 1'b1);
  assign m1_wready   = wr_busy && wr_grant_m1 && (wr_sel==SEL_S0 ? s0_wready  : wr_sel==SEL_S1 ? s1_wready  : wr_sel==SEL_S2 ? s2_wready  : 1'b1);
  assign m1_bvalid   = wr_busy && wr_grant_m1 && (wr_sel==SEL_S0 ? s0_bvalid  : wr_sel==SEL_S1 ? s1_bvalid  : wr_sel==SEL_S2 ? s2_bvalid  : 1'b1);
  assign m1_bresp    = (wr_sel==SEL_S0) ? s0_bresp : (wr_sel==SEL_S1) ? s1_bresp : (wr_sel==SEL_S2) ? s2_bresp : 2'b11;

  assign s0_awaddr = wr_addr[7:0]; assign s0_awvalid = wr_busy && (wr_sel==SEL_S0);
  assign s1_awaddr = wr_addr[7:0]; assign s1_awvalid = wr_busy && (wr_sel==SEL_S1);
  assign s2_awaddr = wr_addr[7:0]; assign s2_awvalid = wr_busy && (wr_sel==SEL_S2);

  wire [31:0] wr_data = wr_grant_m1 ? m1_wdata : m0_wdata;
  wire [3:0]  wr_strb = wr_grant_m1 ? m1_wstrb : m0_wstrb;
  wire        wr_wvalid_in = wr_grant_m1 ? m1_wvalid : m0_wvalid;
  assign s0_wdata = wr_data; assign s0_wstrb = wr_strb; assign s0_wvalid = wr_busy && wr_wvalid_in && (wr_sel==SEL_S0);
  assign s1_wdata = wr_data; assign s1_wstrb = wr_strb; assign s1_wvalid = wr_busy && wr_wvalid_in && (wr_sel==SEL_S1);
  assign s2_wdata = wr_data; assign s2_wstrb = wr_strb; assign s2_wvalid = wr_busy && wr_wvalid_in && (wr_sel==SEL_S2);

  wire wr_bready_in = wr_grant_m1 ? m1_bready : m0_bready;
  assign s0_bready = wr_busy && (wr_sel==SEL_S0) && wr_bready_in;
  assign s1_bready = wr_busy && (wr_sel==SEL_S1) && wr_bready_in;
  assign s2_bready = wr_busy && (wr_sel==SEL_S2) && wr_bready_in;

  // -------------------------------------------------------------------
  // Read-channel arbitration: same structure, independent of writes.
  // -------------------------------------------------------------------
  reg rd_busy;
  reg rd_grant_m1;

  wire rd_want_m0 = m0_arvalid;
  wire rd_want_m1 = m1_arvalid;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd_busy     <= 1'b0;
      rd_grant_m1 <= 1'b0;
    end else begin
      if (!rd_busy) begin
        if (rd_want_m0) begin
          rd_busy <= 1'b1; rd_grant_m1 <= 1'b0;
        end else if (rd_want_m1) begin
          rd_busy <= 1'b1; rd_grant_m1 <= 1'b1;
        end
      end else begin
        if ((!rd_grant_m1 && m0_rvalid && m0_rready) ||
            (rd_grant_m1  && m1_rvalid && m1_rready)) begin
          rd_busy <= 1'b0;
        end
      end
    end
  end

  wire [15:0] rd_addr = rd_grant_m1 ? m1_araddr : m0_araddr;
  wire [1:0]  rd_sel  = decode_sel(rd_addr);

  assign m0_arready = rd_busy && !rd_grant_m1 && (rd_sel==SEL_S0 ? s0_arready : rd_sel==SEL_S1 ? s1_arready : rd_sel==SEL_S2 ? s2_arready : 1'b1);
  assign m0_rvalid   = rd_busy && !rd_grant_m1 && (rd_sel==SEL_S0 ? s0_rvalid  : rd_sel==SEL_S1 ? s1_rvalid  : rd_sel==SEL_S2 ? s2_rvalid  : 1'b1);
  assign m0_rdata    = (rd_sel==SEL_S0) ? s0_rdata : (rd_sel==SEL_S1) ? s1_rdata : (rd_sel==SEL_S2) ? s2_rdata : 32'd0;
  assign m0_rresp    = (rd_sel==SEL_S0) ? s0_rresp : (rd_sel==SEL_S1) ? s1_rresp : (rd_sel==SEL_S2) ? s2_rresp : 2'b11;

  assign m1_arready = rd_busy && rd_grant_m1 && (rd_sel==SEL_S0 ? s0_arready : rd_sel==SEL_S1 ? s1_arready : rd_sel==SEL_S2 ? s2_arready : 1'b1);
  assign m1_rvalid   = rd_busy && rd_grant_m1 && (rd_sel==SEL_S0 ? s0_rvalid  : rd_sel==SEL_S1 ? s1_rvalid  : rd_sel==SEL_S2 ? s2_rvalid  : 1'b1);
  assign m1_rdata    = (rd_sel==SEL_S0) ? s0_rdata : (rd_sel==SEL_S1) ? s1_rdata : (rd_sel==SEL_S2) ? s2_rdata : 32'd0;
  assign m1_rresp    = (rd_sel==SEL_S0) ? s0_rresp : (rd_sel==SEL_S1) ? s1_rresp : (rd_sel==SEL_S2) ? s2_rresp : 2'b11;

  assign s0_araddr = rd_addr[7:0]; assign s0_arvalid = rd_busy && (rd_sel==SEL_S0);
  assign s1_araddr = rd_addr[7:0]; assign s1_arvalid = rd_busy && (rd_sel==SEL_S1);
  assign s2_araddr = rd_addr[7:0]; assign s2_arvalid = rd_busy && (rd_sel==SEL_S2);

  wire rd_rready_in = rd_grant_m1 ? m1_rready : m0_rready;
  assign s0_rready = rd_busy && (rd_sel==SEL_S0) && rd_rready_in;
  assign s1_rready = rd_busy && (rd_sel==SEL_S1) && rd_rready_in;
  assign s2_rready = rd_busy && (rd_sel==SEL_S2) && rd_rready_in;

endmodule
