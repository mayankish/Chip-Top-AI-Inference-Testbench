//=============================================================================
// Module:      weight_loader
// Description: Adapter between a single-shot flattened NxN weight matrix
//              (e.g. captured whole from an AXI4-Stream DMA burst into a
//              holding register) and systolic_array's column-streaming
//              w_in/w_valid interface, which wants one column (N lanes)
//              per cycle for N consecutive cycles.
//              3-state FSM: IDLE -> LOAD -> DONE -> IDLE.
//                IDLE: waits for ld_start.
//                LOAD: drives w_in = column `col_cnt` of weight_flat,
//                      w_valid=1, for N cycles (col_cnt 0..N-1).
//                DONE: pulses `done` for exactly 1 cycle, then returns
//                      to IDLE.
//              weight_flat layout: row-major, weight_flat[(row*N+col)*DW
//              +: DW] = weights[row][col] (matches
//              tb/golden/matmul_golden.py's row-major numpy convention).
// Author:      Mayank Kumar Singh
// Date:        2026-07-10
// Version:     1.0
//=============================================================================
`timescale 1ns/1ps

module weight_loader #(
  parameter integer N  = 8,
  parameter integer DW = 8
) (
  input  wire                clk,
  input  wire                rst_n,

  input  wire                ld_start,
  input  wire [N*N*DW-1:0]   weight_flat,

  output reg                 busy,
  output reg                 done,

  output reg  [N*DW-1:0]     w_in,
  output reg                 w_valid
);

  localparam [1:0] ST_IDLE = 2'd0,
                    ST_LOAD = 2'd1,
                    ST_DONE = 2'd2;

  localparam integer CNT_W = $clog2(N + 1);

  reg [1:0]        state;
  reg [CNT_W-1:0]  col_cnt;
  reg [N*N*DW-1:0] weight_flat_hold;

  integer li;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state            <= ST_IDLE;
      col_cnt          <= {CNT_W{1'b0}};
      w_in             <= {(N*DW){1'b0}};
      w_valid          <= 1'b0;
      busy             <= 1'b0;
      done             <= 1'b0;
      weight_flat_hold <= {(N*N*DW){1'b0}};
    end else begin
      done <= 1'b0;  // 1-cycle pulse by default

      case (state)
        ST_IDLE: begin
          w_valid <= 1'b0;
          busy    <= 1'b0;
          if (ld_start) begin
            weight_flat_hold <= weight_flat;
            col_cnt          <= {CNT_W{1'b0}};
            state            <= ST_LOAD;
            busy             <= 1'b1;
          end
        end

        ST_LOAD: begin
          // Present column `col_cnt`: lane r = weights[r][col_cnt] =
          // weight_flat_hold[(r*N+col_cnt)*DW +: DW].
          for (li = 0; li < N; li = li + 1) begin
            w_in[li*DW +: DW] <= weight_flat_hold[(li*N + col_cnt)*DW +: DW];
          end
          w_valid <= 1'b1;
          if (col_cnt == N - 1) begin
            state <= ST_DONE;
          end else begin
            col_cnt <= col_cnt + 1'b1;
          end
        end

        ST_DONE: begin
          w_valid <= 1'b0;
          busy    <= 1'b0;
          done    <= 1'b1;
          state   <= ST_IDLE;
        end

        default: state <= ST_IDLE;
      endcase
    end
  end

endmodule
