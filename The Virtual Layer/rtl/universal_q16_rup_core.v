// universal_q16_rup_core.v
// Hardened Fixed-Weight Universal Ternary Q16.16 Binary-Attention Transformer Core
// 0 Floating-Point Cells | 0 Hardware Multipliers ($mul) | Internal k_q16 (Anti-Spoof)
// Overflow-free domain: max(2*N_VARS, 1 + N_CLAUSES + N_VARS) < 32768
// Exact 0-LSB parity with Python, Rust (vl-core), and 0-import WASM (vl_wasm.wasm)
// on BOTH boolean {0, 65536} AND fractional Q16.16 states.
//
// Compositional proof-carrying hierarchy (4 verified leaves + pure structural top):
//   1. `q16_clause_unit`       — 1-clause Head A (unit/conflict) + Head B (direct conflict)
//   2. `q16_lit_acc_unit`      — 1-literal attention-value gather across N_CLAUSES clauses
//   3. `q16_lit_ffn_unit`      — 1-literal Big-M-free masked monotone ReLU update
//   4. `q16_conf_readout_unit` — direct + variable-pair contradiction readout & clamp
//   5. `universal_q16_rup_core`— pure structural wiring of the 4 verified leaf modules

module q16_clause_unit #(
    parameter integer N_VARS = 6
)(
    input  wire signed [32*(2*N_VARS)-1:0] a_in_flat,
    input  wire        [2*N_VARS-1:0]      clause_lits,
    input  wire                            active,
    output reg  signed [31:0]              attnA_out,
    output reg  signed [31:0]              attnB_out
);
    localparam integer L             = 2 * N_VARS;
    localparam signed [31:0] Q16_ONE = 32'sd65536;

    function signed [31:0] q16_relu;
        input signed [31:0] z;
        begin
            q16_relu = (z > 32'sd0) ? z : 32'sd0;
        end
    endfunction

    function signed [31:0] q16_heaviside;
        input signed [31:0] z;
        begin
            q16_heaviside = q16_relu(z + Q16_ONE) - q16_relu(z);
        end
    endfunction

    integer i;
    reg signed [31:0] f_q16, k_q16, a_i;

    always @* begin
        f_q16 = 32'sd0;
        k_q16 = 32'sd0;
        a_i   = 32'sd0;
        if (active) begin
            for (i = 0; i < L; i = i + 1) begin
                a_i = a_in_flat[32*i +: 32];
                if (clause_lits[i ^ 1])
                    f_q16 = f_q16 + a_i;
                if (clause_lits[i])
                    k_q16 = k_q16 + Q16_ONE;
            end
            attnA_out = q16_heaviside((f_q16 - k_q16) + Q16_ONE);
            attnB_out = q16_heaviside(f_q16 - k_q16);
        end else begin
            attnA_out = 32'sd0;
            attnB_out = 32'sd0;
        end
    end
endmodule

module q16_lit_acc_unit #(
    parameter integer N_CLAUSES = 10
)(
    input  wire signed [32*N_CLAUSES-1:0] attnA_flat,
    input  wire        [N_CLAUSES-1:0]    lit_present,
    input  wire        [N_CLAUSES-1:0]    clause_active,
    output reg  signed [31:0]             u_acc_out
);
    integer j;
    always @* begin
        u_acc_out = 32'sd0;
        for (j = 0; j < N_CLAUSES; j = j + 1) begin
            if (clause_active[j] && lit_present[j])
                u_acc_out = u_acc_out + $signed(attnA_flat[32*j +: 32]);
        end
    end
endmodule

module q16_lit_ffn_unit (
    input  wire signed [31:0] a_in,
    input  wire signed [31:0] a_neg_in,
    input  wire signed [31:0] u_acc,
    output wire signed [31:0] a_next
);
    localparam signed [31:0] Q16_ONE = 32'sd65536;

    function signed [31:0] q16_relu;
        input signed [31:0] z;
        begin
            q16_relu = (z > 32'sd0) ? z : 32'sd0;
        end
    endfunction

    function signed [31:0] q16_clamp_unit;
        input signed [31:0] z;
        begin
            q16_clamp_unit = q16_relu(z) - q16_relu(z - Q16_ONE);
        end
    endfunction

    wire signed [31:0] u_sat   = q16_clamp_unit(u_acc);
    wire signed [31:0] delta_a = q16_relu(u_sat - a_neg_in);
    assign a_next = Q16_ONE - q16_relu(Q16_ONE - (a_in + delta_a));
endmodule

module q16_conf_readout_unit #(
    parameter integer N_VARS    = 6,
    parameter integer N_CLAUSES = 10
)(
    input  wire signed [31:0]              conf_in,
    input  wire signed [32*N_CLAUSES-1:0]  attnB_flat,
    input  wire signed [32*(2*N_VARS)-1:0] a_next_flat,
    output reg  signed [31:0]              conf_out
);
    localparam signed [31:0] Q16_ONE = 32'sd65536;

    function signed [31:0] q16_relu;
        input signed [31:0] z;
        begin
            q16_relu = (z > 32'sd0) ? z : 32'sd0;
        end
    endfunction

    function signed [31:0] q16_clamp_unit;
        input signed [31:0] z;
        begin
            q16_clamp_unit = q16_relu(z) - q16_relu(z - Q16_ONE);
        end
    endfunction

    integer j, v;
    reg signed [31:0] c_direct, c_var, a_pos, a_neg;

    always @* begin
        c_direct = 32'sd0;
        for (j = 0; j < N_CLAUSES; j = j + 1) begin
            c_direct = c_direct + $signed(attnB_flat[32*j +: 32]);
        end
        c_var = 32'sd0;
        for (v = 0; v < N_VARS; v = v + 1) begin
            a_pos = a_next_flat[32*(2*v)     +: 32];
            a_neg = a_next_flat[32*(2*v + 1) +: 32];
            c_var = c_var + q16_relu((a_pos + a_neg) - Q16_ONE);
        end
        conf_out = q16_clamp_unit(conf_in + c_direct + c_var);
    end
endmodule

module universal_q16_rup_core #(
    parameter integer N_VARS    = 6,
    parameter integer N_CLAUSES = 10
)(
    input  wire signed [32*(2*N_VARS)-1:0]        a_in_flat,
    input  wire signed [31:0]                     conf_in,
    input  wire        [N_CLAUSES*(2*N_VARS)-1:0] clause_lits_flat,
    input  wire        [N_CLAUSES-1:0]            clause_active,
    output wire signed [32*(2*N_VARS)-1:0]        a_out_flat,
    output wire signed [31:0]                     conf_out
);
    localparam integer L = 2 * N_VARS;

    wire signed [32*N_CLAUSES-1:0] attnA_flat;
    wire signed [32*N_CLAUSES-1:0] attnB_flat;

    genvar gj, gi;
    generate
        for (gj = 0; gj < N_CLAUSES; gj = gj + 1) begin : gen_clause
            q16_clause_unit #(
                .N_VARS(N_VARS)
            ) u_cl (
                .a_in_flat(a_in_flat),
                .clause_lits(clause_lits_flat[gj*L +: L]),
                .active(clause_active[gj]),
                .attnA_out(attnA_flat[32*gj +: 32]),
                .attnB_out(attnB_flat[32*gj +: 32])
            );
        end
    endgenerate

    generate
        for (gi = 0; gi < L; gi = gi + 1) begin : gen_lit
            wire [N_CLAUSES-1:0] lit_col;
            wire signed [31:0]   u_acc_i;

            for (gj = 0; gj < N_CLAUSES; gj = gj + 1) begin : gen_col
                assign lit_col[gj] = clause_lits_flat[gj*L + gi];
            end

            q16_lit_acc_unit #(
                .N_CLAUSES(N_CLAUSES)
            ) u_acc (
                .attnA_flat(attnA_flat),
                .lit_present(lit_col),
                .clause_active(clause_active),
                .u_acc_out(u_acc_i)
            );

            q16_lit_ffn_unit u_ffn (
                .a_in(a_in_flat[32*gi +: 32]),
                .a_neg_in(a_in_flat[32*(gi ^ 1) +: 32]),
                .u_acc(u_acc_i),
                .a_next(a_out_flat[32*gi +: 32])
            );
        end
    endgenerate

    q16_conf_readout_unit #(
        .N_VARS(N_VARS),
        .N_CLAUSES(N_CLAUSES)
    ) u_conf (
        .conf_in(conf_in),
        .attnB_flat(attnB_flat),
        .a_next_flat(a_out_flat),
        .conf_out(conf_out)
    );
endmodule
