//=============================================================================
// Module:      output_bram
// Description: Captures the systolic array's per-row east-edge output
//              stream (col_result / col_result_valid from systolic_array.v)
//              into an addressable NxN signed INT32 memory. Each row has
//              its own write counter: the k-th cycle that
//              col_result_valid[row] pulses writes into mem[row][k],
//              because activation columns are fed to systolic_array in
//              strict order j=0..N-1, so row `row`'s j-th valid pulse is
//              guaranteed to correspond to result[row][j] (see
//              docs/systolic_dataflow.md). `clear` must be pulsed by
//              chip_top's inference sequencer before each new inference
//              to reset the per-row counters for a fresh capture.
//
//              The verification scoreboard reads results via BACKDOOR
//              access to `mem` (dut.u_output_bram.mem[row*N+col].value).
//              `mem` is deliberately declared as a FLATTENED 1D array
//              (not `[0:N-1][0:N-1]`): Icarus Verilog's VPI layer does
//              not reliably support indexing true 2D unpacked arrays
//              from cocotb (confirmed empirically -- a 2D declaration
//              produced "mem[0] is not indexable" when the smoke test
//              tried mem[row][col]), so a 1D row-major layout
//              (mem[row*N+col]) is used instead, functionally identical
//              but backdoor-safe.
//              The AXI4-Lite slave port below exists for crossbar S2
//              completeness (address map / interconnect demonstration)
//              and read-side software visibility; its write channel is a
//              documented no-op (output_bram is populated only by the
//              systolic array's hardware datapath, never by the bus, so
//              writes are ACK'd with OKAY and discarded).
//              Read address decode (word-aligned, addr[7:0]):
//                addr[7:5] = row, addr[4:2] = col   -> mem[row*N+col]
//                addr == 8'hFC                      -> {31'd0, all_rows_done}
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.0
//=============================================================================
`timescale 1ns/1ps

module output_bram #(
  parameter integer N  = 8,
  parameter integer AW = 32
) (
  input  wire                     clk,
  input  wire                     rst_n,
  input  wire                     clear,

  input  wire signed [N*AW-1:0]   col_result,
  input  wire [N-1:0]             col_result_valid,
  output wire                     all_rows_done,

  // ---- AXI4-Lite slave (crossbar S2) ----
  input  wire [7:0]   s_awaddr,  input  wire s_awvalid, output wire s_awready,
  input  wire [31:0]  s_wdata,   input  wire [3:0] s_wstrb, input wire s_wvalid, output wire s_wready,
  output wire [1:0]   s_bresp,   output wire s_bvalid,  input  wire s_bready,
  input  wire [7:0]   s_araddr,  input  wire s_arvalid, output wire s_arready,
  output wire [31:0]  s_rdata,   output wire [1:0] s_rresp, output wire s_rvalid, input wire s_rready
);

  localparam integer CNT_W = $clog2(N + 1);

  // Backdoor-readable result memory: flattened 1D, row-major
  // (mem[row*N+col]) -- see header for why a true 2D array is avoided.
  reg signed [AW-1:0] mem [0:(N*N)-1];

  reg [CNT_W-1:0] wr_cnt [0:N-1];
  integer wi;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (wi = 0; wi < N; wi = wi + 1) begin
        wr_cnt[wi] <= {CNT_W{1'b0}};
      end
    end else if (clear) begin
      for (wi = 0; wi < N; wi = wi + 1) begin
        wr_cnt[wi] <= {CNT_W{1'b0}};
      end
    end else begin
      for (wi = 0; wi < N; wi = wi + 1) begin
        if (col_result_valid[wi] && wr_cnt[wi] < N) begin
          mem[wi*N + wr_cnt[wi]] <= col_result[wi*AW +: AW];
          wr_cnt[wi]              <= wr_cnt[wi] + 1'b1;
        end
      end
    end
  end

  wire [N-1:0] row_done;
  genvar gi;
  generate
    for (gi = 0; gi < N; gi = gi + 1) begin : g_row_done
      assign row_done[gi] = (wr_cnt[gi] == N);
    end
  endgenerate
  assign all_rows_done = &row_done;

  // ---- AXI4-Lite read channel: single-outstanding, 1-cycle latency ----
  reg       ar_pending;
  reg [7:0] ar_addr_l;

  assign s_arready = !ar_pending;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ar_pending <= 1'b0;
      ar_addr_l  <= 8'd0;
    end else begin
      if (s_arvalid && s_arready) begin
        ar_pending <= 1'b1;
        ar_addr_l  <= s_araddr;
      end else if (s_rvalid && s_rready) begin
        ar_pending <= 1'b0;
      end
    end
  end

  wire [2:0] rd_row = ar_addr_l[7:5];
  wire [2:0] rd_col = ar_addr_l[4:2];

  assign s_rvalid = ar_pending;
  assign s_rresp  = 2'b00;
  assign s_rdata  = (ar_addr_l == 8'hFC) ? {31'd0, all_rows_done}
                                          : mem[rd_row*N + rd_col];

  // ---- AXI4-Lite write channel: documented discard-with-OKAY sink ----
  reg aw_done, w_done, bvalid_r;
  reg [7:0] awaddr_l;

  assign s_awready = !aw_done;
  assign s_wready  = !w_done;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      aw_done  <= 1'b0;
      w_done   <= 1'b0;
      bvalid_r <= 1'b0;
      awaddr_l <= 8'd0;
    end else begin
      if (s_awvalid && s_awready) begin
        aw_done  <= 1'b1;
        awaddr_l <= s_awaddr;
      end
      if (s_wvalid && s_wready) begin
        w_done <= 1'b1;
      end
      if (aw_done && w_done && !bvalid_r) begin
        bvalid_r <= 1'b1;  // write data intentionally discarded, see header
      end else if (bvalid_r && s_bready) begin
        bvalid_r <= 1'b0;
        aw_done  <= 1'b0;
        w_done   <= 1'b0;
      end
    end
  end

  assign s_bvalid = bvalid_r;
  assign s_bresp  = 2'b00;

endmodule
