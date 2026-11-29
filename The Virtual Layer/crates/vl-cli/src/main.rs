use std::env;
use std::time::Instant;
use vl_core::{
    domain_sha256_bytes, gf2_affine_pow_col_major, gf2_affine_steps_col_major,
    gf2_byte_program_exec, gf2_operator_pow_col_major, lcg_jump_matrix_u64, lcg_jump_monoid_u64,
    reversible_shear_jump_u32, sha256_bytes,
};

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("selftest");

    match cmd {
        "selftest" => {
            let dg = sha256_bytes(b"The Virtual Layer");
            let dom = domain_sha256_bytes(b"vl.cli.selftest.v1", b"ok").expect("domain digest");
            let y1 = lcg_jump_monoid_u64(
                6364136223846793005,
                1442695040888963407,
                (1u64 << 61) - 1,
                7,
                1_000_000_000_000,
            );
            let y2 = lcg_jump_matrix_u64(
                6364136223846793005,
                1442695040888963407,
                (1u64 << 61) - 1,
                7,
                1_000_000_000_000,
            );
            assert_eq!(y1, y2, "dual derivation mismatch");
            let sh = reversible_shear_jump_u32(0xCAFE_1234, 0x0005_0000, 100_000).expect("shear");
            let sh_back = reversible_shear_jump_u32(sh, 0x0005_0000, -100_000).expect("inv shear");
            assert_eq!(sh_back, 0xCAFE_1234);
            println!(
                "{{\"status\":\"PASS\",\"sha256\":\"{}\",\"domain_sha256\":\"{}\",\"lcg_jump\":{},\"shear_roundtrip\":true}}",
                to_hex(&dg),
                to_hex(&dom),
                y1
            );
        }
        "bench-gf2" => {
            // Symmetric Rust-vs-Rust 64-byte (512-bit) byte-mixing program (512 ops/cycle) vs Four-Russians pow
            let n_words = 8usize;
            let w = 512usize;
            let mut ops = Vec::with_capacity(512);
            for round in 0..2u32 {
                for i in 0..64u32 {
                    ops.push((i << 8) | (((i + 7 + round * 11) % 64) << 16)); // opcode 0 = xor
                    ops.push(2 | (i << 8) | ((((i + round) % 7) + 1) << 16)); // opcode 2 = rotl
                    ops.push(1 | (i << 8) | (((i * 29 + 13 + round) & 0xFF) << 16)); // opcode 1 = xor_const
                    ops.push((i << 8) | (((i + 31) % 64) << 16)); // opcode 0 = xor
                }
            }
            // Compile symbolic (A_cols, b) directly by probing basis bits via gf2_byte_program_exec!
            let zero_in = [0u8; 64];
            let mut zero_out = [0u8; 64];
            gf2_byte_program_exec(&ops, &zero_in, 1, &mut zero_out);
            let mut b = [0u64; 8];
            for u in 0..8 {
                b[u] = u64::from_le_bytes(zero_out[8 * u..8 * (u + 1)].try_into().unwrap());
            }
            let mut a_cols = vec![0u64; w * n_words];
            for j in 0..w {
                let mut probe_in = [0u8; 64];
                probe_in[j >> 3] = 1u8 << (j & 7);
                let mut probe_out = [0u8; 64];
                gf2_byte_program_exec(&ops, &probe_in, 1, &mut probe_out);
                for u in 0..8 {
                    let word =
                        u64::from_le_bytes(probe_out[8 * u..8 * (u + 1)].try_into().unwrap());
                    a_cols[j * n_words + u] = word ^ b[u];
                }
            }

            let mut seed_bytes = [0u8; 64];
            for (i, slot) in seed_bytes.iter_mut().enumerate() {
                *slot = ((i * 19 + 5) & 0xFF) as u8;
            }
            let mut x0 = [0u64; 8];
            for u in 0..8 {
                x0[u] = u64::from_le_bytes(seed_bytes[8 * u..8 * (u + 1)].try_into().unwrap());
            }

            let mut out_prog = [0u8; 64];
            let mut out_steps = [0u64; 8];
            let mut out_pow = [0u64; 8];
            let mut op_a = vec![0u64; w * n_words];
            let mut op_b = [0u64; 8];
            let mut out_warm = [0u64; 8];

            for &steps in &[50u64, 100, 150, 200, 250, 500, 2000] {
                let iters = 300u32;
                let t0 = Instant::now();
                for _ in 0..iters {
                    gf2_byte_program_exec(&ops, &seed_bytes, steps, &mut out_prog);
                }
                let dt_prog = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    gf2_affine_pow_col_major(&a_cols, &b, &x0, n_words, steps, &mut out_pow);
                }
                let dt_pow = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                gf2_operator_pow_col_major(&a_cols, &b, n_words, steps, &mut op_a, &mut op_b);
                let t2 = Instant::now();
                for _ in 0..iters {
                    gf2_affine_steps_col_major(&op_a, &op_b, &x0, n_words, 1, &mut out_warm);
                }
                let dt_warm = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                gf2_affine_steps_col_major(&a_cols, &b, &x0, n_words, steps, &mut out_steps);
                let mut pow_bytes = [0u8; 64];
                for u in 0..8 {
                    pow_bytes[8 * u..8 * (u + 1)].copy_from_slice(&out_pow[u].to_le_bytes());
                }
                assert_eq!(out_steps, out_pow);
                assert_eq!(out_steps, out_warm);
                assert_eq!(out_prog, pow_bytes);
                println!(
                    "steps={:5} | prog_exec_us={:7.2} | cold_pow_us={:7.2} ({:.2}x) | warm_after_us={:5.2} ({:.1}x)",
                    steps,
                    dt_prog,
                    dt_pow,
                    dt_prog / dt_pow,
                    dt_warm,
                    dt_prog / dt_warm
                );
            }
        }
        _ => {
            eprintln!("Usage: vl-cli [selftest|bench-gf2]");
            std::process::exit(2);
        }
    }
}
