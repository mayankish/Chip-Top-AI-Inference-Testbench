//=============================================================================
// Module:      systolic_array
// Description: NxN (default 8x8) weight-stationary systolic array of
//              mac_pe cells computing result = weights @ activations
//              (standard INT8 x INT8 -> INT32 matrix multiply, matching
//              tb/golden/matmul_golden.py exactly). Dataflow, verified
//              against a Python/numpy cycle-accurate model before this
//              RTL was written (see docs/systolic_dataflow.md):
//                - weight[row][col] is captured stationary into
//                  PE(row,col), loaded column-by-column over N cycles.
//                - activation column j (all N rows) is presented once per
//                  cycle on the external a_in/a_valid bus; internally,
//                  lane k (destined for array COLUMN k) is delayed by k
//                  cycles so the diagonal wavefront lines up -- the
//                  caller does not need to pre-skew anything.
//                - the partial sum flows EAST within each row (west
//                  edge tied to 0), accumulating over the K=N reduction
//                  dimension as it crosses columns 0..N-1.
//                - result[row][j] is valid at the east edge of row `row`,
//                  column N-1, exactly (N-1)+row+j cycles after the
//                  first activation column is presented.
//
//              RE-ARM FIX (found by chip_top.v's back-to-back
//              integration smoke test, not by standalone simulation):
//              the weight-load counter used to clear `weight_loaded`
//              ONLY on reset, so a SECOND weight load (e.g.
//              test_back_to_back.py's per-inference weight reload)
//              would find weight_loaded already =1 and pe_w_valid's
//              demux (`w_valid && !weight_loaded && ...`) permanently
//              gated off -- the array would silently keep computing
//              with the FIRST load's stale weights forever after. Fixed
//              by re-arming (load_col_cnt<-0, weight_loaded<-0)
//              whenever w_valid is observed LOW, which is guaranteed to
//              happen for at least one cycle between any two loads
//              (weight_loader.v always drops w_valid between its DONE
//              and the next ld_start) -- so the array is always ready
//              for a fresh column 0 the next time w_valid rises.
//
//              PE-GRID EDGE-INDEXING FIX (found via a user's local
//              `iverilog -Wall` run reporting "returning 'bx for out of
//              bounds array access pe_acc_out[0][-1]" etc. -- not
//              reproduced by every Icarus build/version, but a real
//              defect regardless): the PE grid's west/north edge inputs
//              were originally built with a runtime ternary,
//              e.g. `acc_in_this = (c==0) ? {AW{1'b0}} : pe_acc_out[r][c-1]`.
//              Even though the c==0 branch never SELECTS
//              pe_acc_out[r][c-1] at runtime, Icarus still elaborates
//              (and bounds-checks) BOTH ternary operands for every
//              genvar iteration, including c==0 where c-1 is a
//              genuinely out-of-range index into the [0:N-1] array --
//              some Icarus builds warn about this, some silently don't;
//              either way it is imprecise RTL. Fixed by replacing the
//              runtime ternary with a genvar-conditioned `generate if`,
//              so the out-of-range index is never elaborated at all for
//              c==0 (respectively r==0) -- semantically identical
//              behavior, cleaner elaboration.
// Author:      Mayank Kumar Singh
// Date:        2026-07-11
// Version:     1.2
//=============================================================================
`timescale 1ns/1ps

module systolic_array #(
  parameter integer N  = 8,   // array dimension (rows = cols = reduction depth)
  parameter integer DW = 8,   // operand width (INT8)
  parameter integer AW = 32   // accumulator width (INT32)
) (
  input  wire             clk,
  input  wire             rst_n,

  // Weight load: N lanes (one per row), one column of the weight matrix
  // presented per cycle while w_valid is high, for N consecutive cycles.
  input  wire [N*DW-1:0]  w_in,
  input  wire             w_valid,
  output reg              weight_loaded,

  // Activation feed: N lanes (one per systolic-array column / reduction
  // index k), one COLUMN of the activation matrix presented per cycle
  // while a_valid is high, for N consecutive cycles. No external
  // pre-skewing required -- see module header.
  input  wire [N*DW-1:0]  a_in,
  input  wire             a_valid,

  // Flat concatenation of every PE's current accumulator (mostly for
  // debug/ILA visibility -- see output_bram.v for the module that turns
  // the per-row east-edge stream into a stable, addressable result).
  // Declared `signed`: acc_out is signed end-to-end (see mac_pe.v's
  // note on why acc_in/acc_out cannot be plain unsigned).
  output wire signed [N*N*AW-1:0] result,

  // East-edge (column N-1) per-row outputs: the module output_bram.v
  // actually consumes, to capture each result[row][j] as it exits.
  output wire signed [N*AW-1:0]   col_result,
  output wire        [N-1:0]      col_result_valid
);

  // -------------------------------------------------------------------
  // Weight load: a single counter selects which column is "live" this
  // cycle; only that column's PEs (across all N rows) get w_valid.
  // Re-arms to column 0 / weight_loaded=0 whenever w_valid is low (see
  // header) so a second and subsequent load are captured correctly.
  // -------------------------------------------------------------------
  localparam integer COL_CNT_W = $clog2(N + 1);
  reg [COL_CNT_W-1:0] load_col_cnt;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      load_col_cnt  <= {COL_CNT_W{1'b0}};
      weight_loaded <= 1'b0;
    end else if (!w_valid) begin
      load_col_cnt  <= {COL_CNT_W{1'b0}};
      weight_loaded <= 1'b0;
    end else if (!weight_loaded) begin
      if (load_col_cnt == N - 1) begin
        weight_loaded <= 1'b1;
      end else begin
        load_col_cnt <= load_col_cnt + 1'b1;
      end
    end
  end

  wire [N-1:0] pe_w_valid;
  genvar gc;
  generate
    for (gc = 0; gc < N; gc = gc + 1) begin : g_w_valid_demux
      assign pe_w_valid[gc] = w_valid && !weight_loaded && (load_col_cnt == gc);
    end
  endgenerate

  // -------------------------------------------------------------------
  // Activation feed: per-lane (per array-column) shift register giving
  // lane k a k-cycle delay, so column k's north edge sees the diagonal
  // wavefront described in the module header.
  // -------------------------------------------------------------------
  wire [N*DW-1:0] a_col_in   [0:N-1];  // a_col_in[k]   = delayed data for column k's north edge
  wire            a_col_valid[0:N-1];  // a_col_valid[k]= delayed valid for column k's north edge

  genvar gk;
  generate
    for (gk = 0; gk < N; gk = gk + 1) begin : g_skew
      if (gk == 0) begin : g_skew_zero
        assign a_col_in[gk]    = a_in[gk*DW +: DW];
        assign a_col_valid[gk] = a_valid;
      end else begin : g_skew_delay
        reg [DW-1:0] delay_data  [0:gk-1];
        reg          delay_valid [0:gk-1];
        integer di;
        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) begin
            for (di = 0; di < gk; di = di + 1) begin
              delay_data[di]  <= {DW{1'b0}};
              delay_valid[di] <= 1'b0;
            end
          end else begin
            delay_data[0]  <= a_in[gk*DW +: DW];
            delay_valid[0] <= a_valid;
            for (di = 1; di < gk; di = di + 1) begin
              delay_data[di]  <= delay_data[di-1];
              delay_valid[di] <= delay_valid[di-1];
            end
          end
        end
        assign a_col_in[gk]    = delay_data[gk-1];
        assign a_col_valid[gk] = delay_valid[gk-1];
      end
    end
  endgenerate

  // -------------------------------------------------------------------
  // PE grid: row = output row, column = reduction index (k). Weight
  // pass-through (w_out) is chained west->east for observability only
  // (see mac_pe.v); it is not load-bearing for correctness since each
  // column is loaded directly via pe_w_valid. Activation pass-through
  // (a_out) chains north->south within a column, and its "freshness"
  // reuses acc_valid directly: mac_pe registers a_out and updates
  // acc_out on exactly the same condition (its a_valid input), so
  // acc_valid doubles as "a_out is fresh this cycle" with no separate
  // chain needed. The partial sum (acc_in/acc_out) chains west->east
  // within a row, and is signed end-to-end (see mac_pe.v).
  //
  // West/north edge inputs (c==0 for acc_in_this; r==0 for a_in_this /
  // a_valid_this) are selected with a genvar-conditioned `generate if`
  // rather than a runtime ternary, so the out-of-range [r][-1] / [-1][c]
  // index is never elaborated at all -- see "PE-GRID EDGE-INDEXING FIX"
  // in the module header.
  // -------------------------------------------------------------------
  wire        [DW-1:0] pe_w_out         [0:N-1][0:N-1];
  wire        [DW-1:0] pe_a_out         [0:N-1][0:N-1];
  wire signed [AW-1:0] pe_acc_out       [0:N-1][0:N-1];
  wire                 pe_acc_valid     [0:N-1][0:N-1];
  wire                 pe_weight_loaded [0:N-1][0:N-1];

  genvar r, c;
  generate
    for (r = 0; r < N; r = r + 1) begin : g_row
      for (c = 0; c < N; c = c + 1) begin : g_col
        wire        [DW-1:0] w_in_this;
        wire signed [AW-1:0] acc_in_this;
        wire        [DW-1:0] a_in_this;
        wire                 a_valid_this;

        assign w_in_this = w_in[r*DW +: DW];  // row r's weight lane; only pe_w_valid[c] gates capture

        if (c == 0) begin : g_west_edge
          assign acc_in_this = {AW{1'b0}};
        end else begin : g_west_mid
          assign acc_in_this = pe_acc_out[r][c-1];
        end

        if (r == 0) begin : g_north_edge
          assign a_in_this    = a_col_in[c];
          assign a_valid_this = a_col_valid[c];
        end else begin : g_north_mid
          assign a_in_this    = pe_a_out[r-1][c];
          assign a_valid_this = pe_acc_valid[r-1][c];
        end

        mac_pe u_mac_pe (
          .clk           (clk),
          .rst_n         (rst_n),
          .w_in          (w_in_this),
          .a_in          (a_in_this),
          .w_valid       (pe_w_valid[c]),
          .a_valid       (a_valid_this),
          .acc_in        (acc_in_this),
          .w_out         (pe_w_out[r][c]),
          .a_out         (pe_a_out[r][c]),
          .acc_out       (pe_acc_out[r][c]),
          .acc_valid     (pe_acc_valid[r][c]),
          .weight_loaded (pe_weight_loaded[r][c])
        );
      end
    end
  endgenerate

  genvar fr, fc;
  generate
    for (fr = 0; fr < N; fr = fr + 1) begin : g_flat_row
      for (fc = 0; fc < N; fc = fc + 1) begin : g_flat_col
        assign result[(fr*N+fc)*AW +: AW] = pe_acc_out[fr][fc];
      end
    end
  endgenerate

  genvar rr;
  generate
    for (rr = 0; rr < N; rr = rr + 1) begin : g_col_result
      assign col_result[rr*AW +: AW] = pe_acc_out[rr][N-1];
      assign col_result_valid[rr]    = pe_acc_valid[rr][N-1];
    end
  endgenerate

endmodule
