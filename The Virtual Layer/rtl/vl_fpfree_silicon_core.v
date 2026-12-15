// =============================================================================
// LT-2: Floating-Point-Free Silicon Core (`vl_fpfree_silicon_core.v`)
//
// Synthesizable Verilog-2001 deterministic compute tile combining:
//   1. `vl_sylvester_fwht8`: Multiplier-free 8-point Sylvester Fast Walsh-Hadamard
//      Transform (H_8 = H_2^{\otimes 3}, 24 integer add/sub ops, 0 multipliers, 0 floats).
//   2. `vl_ternary_mac8`: Multiplier-free 8-lane ternary MAC (w_i in {-1, 0, +1},
//      2-bit encoded: 2'b00=0, 2'b01=+1, 2'b11=-1, 2'b10=0 fail-safe; 0 multipliers).
//   3. `vl_fpfree_silicon_tile`: Full zero-float tile integrating:
//      - `vl_sylvester_fwht8`
//      - `vl_ternary_mac8`
//      - `vdna_q16_mul_tie_even` (canonical Q16.16 ties-to-even scaler)
//      - `istar_ct_lane` (16 KiB L1 BRAM Cayley LUT for binary icosahedral group 2I)
//
// Zero floating-point types (`real`/`shortreal`), zero latches, bit-exact with
// Python and C11 (`gcc -mno-sse -mno-sse2 -mno-mmx`, FP_COMPUTE_COUNT == 0).
// =============================================================================
`timescale 1ns/1ps

module vl_sylvester_fwht8 (
    input  wire signed [31:0] x0,
    input  wire signed [31:0] x1,
    input  wire signed [31:0] x2,
    input  wire signed [31:0] x3,
    input  wire signed [31:0] x4,
    input  wire signed [31:0] x5,
    input  wire signed [31:0] x6,
    input  wire signed [31:0] x7,
    output wire signed [31:0] y0,
    output wire signed [31:0] y1,
    output wire signed [31:0] y2,
    output wire signed [31:0] y3,
    output wire signed [31:0] y4,
    output wire signed [31:0] y5,
    output wire signed [31:0] y6,
    output wire signed [31:0] y7
);
    // Stage 1: stride-1 butterflies (pure integer add/sub, 0 multipliers)
    wire signed [31:0] s1_0 = x0 + x1;
    wire signed [31:0] s1_1 = x0 - x1;
    wire signed [31:0] s1_2 = x2 + x3;
    wire signed [31:0] s1_3 = x2 - x3;
    wire signed [31:0] s1_4 = x4 + x5;
    wire signed [31:0] s1_5 = x4 - x5;
    wire signed [31:0] s1_6 = x6 + x7;
    wire signed [31:0] s1_7 = x6 - x7;

    // Stage 2: stride-2 butterflies (pure integer add/sub, 0 multipliers)
    wire signed [31:0] s2_0 = s1_0 + s1_2;
    wire signed [31:0] s2_1 = s1_1 + s1_3;
    wire signed [31:0] s2_2 = s1_0 - s1_2;
    wire signed [31:0] s2_3 = s1_1 - s1_3;
    wire signed [31:0] s2_4 = s1_4 + s1_6;
    wire signed [31:0] s2_5 = s1_5 + s1_7;
    wire signed [31:0] s2_6 = s1_4 - s1_6;
    wire signed [31:0] s2_7 = s1_5 - s1_7;

    // Stage 3: stride-4 butterflies (pure integer add/sub, 0 multipliers)
    assign y0 = s2_0 + s2_4;
    assign y1 = s2_1 + s2_5;
    assign y2 = s2_2 + s2_6;
    assign y3 = s2_3 + s2_7;
    assign y4 = s2_0 - s2_4;
    assign y5 = s2_1 - s2_5;
    assign y6 = s2_2 - s2_6;
    assign y7 = s2_3 - s2_7;
endmodule


module vl_ternary_mac8 (
    input  wire signed [31:0] y0,
    input  wire signed [31:0] y1,
    input  wire signed [31:0] y2,
    input  wire signed [31:0] y3,
    input  wire signed [31:0] y4,
    input  wire signed [31:0] y5,
    input  wire signed [31:0] y6,
    input  wire signed [31:0] y7,
    input  wire        [15:0] w_packed, // 8 x 2-bit ternary: 00=0, 01=+1, 11=-1, 10=0
    output reg  signed [31:0] acc_out
);
    // Sign-extend each 32-bit lane to 36 bits for overflow-free accumulation
    wire signed [35:0] e0 = {{4{y0[31]}}, y0};
    wire signed [35:0] e1 = {{4{y1[31]}}, y1};
    wire signed [35:0] e2 = {{4{y2[31]}}, y2};
    wire signed [35:0] e3 = {{4{y3[31]}}, y3};
    wire signed [35:0] e4 = {{4{y4[31]}}, y4};
    wire signed [35:0] e5 = {{4{y5[31]}}, y5};
    wire signed [35:0] e6 = {{4{y6[31]}}, y6};
    wire signed [35:0] e7 = {{4{y7[31]}}, y7};

    // Multiplier-free ternary selection (pure mux + negate)
    wire signed [35:0] t0 = (w_packed[1:0]   == 2'b01) ? e0 : ((w_packed[1:0]   == 2'b11) ? -e0 : 36'sd0);
    wire signed [35:0] t1 = (w_packed[3:2]   == 2'b01) ? e1 : ((w_packed[3:2]   == 2'b11) ? -e1 : 36'sd0);
    wire signed [35:0] t2 = (w_packed[5:4]   == 2'b01) ? e2 : ((w_packed[5:4]   == 2'b11) ? -e2 : 36'sd0);
    wire signed [35:0] t3 = (w_packed[7:6]   == 2'b01) ? e3 : ((w_packed[7:6]   == 2'b11) ? -e3 : 36'sd0);
    wire signed [35:0] t4 = (w_packed[9:8]   == 2'b01) ? e4 : ((w_packed[9:8]   == 2'b11) ? -e4 : 36'sd0);
    wire signed [35:0] t5 = (w_packed[11:10] == 2'b01) ? e5 : ((w_packed[11:10] == 2'b11) ? -e5 : 36'sd0);
    wire signed [35:0] t6 = (w_packed[13:12] == 2'b01) ? e6 : ((w_packed[13:12] == 2'b11) ? -e6 : 36'sd0);
    wire signed [35:0] t7 = (w_packed[15:14] == 2'b01) ? e7 : ((w_packed[15:14] == 2'b11) ? -e7 : 36'sd0);

    wire signed [35:0] sum36 = ((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7));

    localparam signed [35:0] MAX_I32 =  36'sd2147483647;
    localparam signed [35:0] MIN_I32 = -36'sd2147483648;

    always @(*) begin
        if (sum36 > MAX_I32) begin
            acc_out = 32'sh7FFFFFFF;
        end else if (sum36 < MIN_I32) begin
            acc_out = 32'sh80000000;
        end else begin
            acc_out = sum36[31:0];
        end
    end
endmodule


module vl_fpfree_silicon_tile #(
    parameter CAYLEY_HEX_FILE = "istar_cayley_128x128.hex"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire signed [31:0] x0,
    input  wire signed [31:0] x1,
    input  wire signed [31:0] x2,
    input  wire signed [31:0] x3,
    input  wire signed [31:0] x4,
    input  wire signed [31:0] x5,
    input  wire signed [31:0] x6,
    input  wire signed [31:0] x7,
    input  wire        [15:0] w_packed,
    input  wire signed [31:0] scale_q16,
    input  wire        [6:0]  istar_a,
    input  wire        [6:0]  istar_b,
    output wire signed [31:0] fwht_y0,
    output wire signed [31:0] fwht_y1,
    output wire signed [31:0] fwht_y2,
    output wire signed [31:0] fwht_y3,
    output wire signed [31:0] fwht_y4,
    output wire signed [31:0] fwht_y5,
    output wire signed [31:0] fwht_y6,
    output wire signed [31:0] fwht_y7,
    output wire signed [31:0] ternary_acc,
    output wire signed [31:0] q16_scaled_out,
    output wire        [6:0]  istar_y,
    output wire               istar_trap,
    output wire               istar_valid
);
    vl_sylvester_fwht8 u_fwht (
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .x4(x4), .x5(x5), .x6(x6), .x7(x7),
        .y0(fwht_y0), .y1(fwht_y1), .y2(fwht_y2), .y3(fwht_y3),
        .y4(fwht_y4), .y5(fwht_y5), .y6(fwht_y6), .y7(fwht_y7)
    );

    vl_ternary_mac8 u_tmac (
        .y0(fwht_y0), .y1(fwht_y1), .y2(fwht_y2), .y3(fwht_y3),
        .y4(fwht_y4), .y5(fwht_y5), .y6(fwht_y6), .y7(fwht_y7),
        .w_packed(w_packed),
        .acc_out(ternary_acc)
    );

    vdna_q16_mul_tie_even u_q16 (
        .a(ternary_acc),
        .b(scale_q16),
        .out_q16(q16_scaled_out)
    );

    istar_ct_lane #(
        .INIT_FILE(CAYLEY_HEX_FILE)
    ) u_cayley_lut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .a(istar_a),
        .b(istar_b),
        .y(istar_y),
        .trap(istar_trap),
        .valid(istar_valid)
    );
endmodule
