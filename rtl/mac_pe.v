//=============================================================================
// Module:      mac_pe
// Description: Single processing element of the weight-stationary systolic
//              array. Holds one INT8 weight stationary (captured once, on
//              the cycle w_valid is high -- see systolic_array.v for the
//              column-selective demux that pulses w_valid to exactly one
//              PE per row per load cycle). Every cycle a_valid is high, it
//              computes acc_out = acc_in + weight*a_in (registered INT8 x
//              INT8 -> INT32 multiply-accumulate) and forwards a_in to
//              a_out one cycle later (systolic activation pass-through).
//
//              DOCUMENTED DEVIATION from the original port sketch: an
//              acc_in input (and the resulting acc_out being a running
//              sum, not a bare product) was added. A weight-stationary PE
//              that holds only ONE scalar weight cannot, by itself,
//              produce a full dot-product output -- the partial sum must
//              be threaded through the row from neighbour to neighbour.
//              This was verified against a Python/numpy cycle-accurate
//              model (see docs/systolic_dataflow.md) before being coded
//              here, and is the same category of fix as the async-reset
//              correction in P3 or the level-triggered monitor fix in P5:
//              a genuine correctness requirement discovered while
//              implementing, not a stylistic choice.
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.0
//=============================================================================
`timescale 1ns/1ps

module mac_pe (
  input  wire               clk,
  input  wire               rst_n,

  input  wire [7:0]         w_in,
  input  wire [7:0]         a_in,
  input  wire               w_valid,
  input  wire               a_valid,
  input  wire signed [31:0] acc_in,     // partial sum from the west neighbour (0 for column 0)

  output reg  [7:0]         w_out,
  output reg  [7:0]         a_out,
  output reg  signed [31:0] acc_out,
  output reg                acc_valid,
  output reg                weight_loaded
);

  reg signed [7:0] weight_reg;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      w_out         <= 8'd0;
      a_out         <= 8'd0;
      acc_out       <= 32'sd0;
      acc_valid     <= 1'b0;
      weight_reg    <= 8'sd0;
      weight_loaded <= 1'b0;
    end else begin
      // Weight capture: systolic_array.v only pulses w_valid to this PE
      // on the one cycle its own column's data is present, so a plain
      // "capture whenever valid" is correct and needs no local counter.
      if (w_valid) begin
        weight_reg    <= $signed(w_in);
        weight_loaded <= 1'b1;
      end
      w_out <= w_in;  // pass-through, for observability / debug (ILA) use

      // Activation pass-through (south, one row per cycle -- wired by
      // systolic_array.v) and local MAC into the eastward-flowing psum.
      //
      // NOTE: acc_in/acc_out MUST be declared `signed` (not just cast
      // with $signed() inline) -- Verilog's signed-arithmetic rule says
      // an expression is only evaluated as signed if EVERY operand in
      // it is signed. A signed product added to a plain-unsigned
      // acc_in would silently zero-extend (not sign-extend) the
      // product before the add, corrupting every negative partial sum.
      // This was caught by comparing RTL output against the
      // Python/numpy golden model before this module was considered
      // done -- see docs/systolic_dataflow.md.
      if (a_valid) begin
        a_out     <= a_in;
        acc_out   <= acc_in + ($signed(weight_reg) * $signed(a_in));
        acc_valid <= 1'b1;
      end else begin
        acc_valid <= 1'b0;
      end
    end
  end

endmodule
