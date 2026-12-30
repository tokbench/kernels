// tokbench-meta: target=generic arch=any requires=none tier=safe model=antigravity-ai author=tokbench
#![forbid(unsafe_code)]

#[inline(always)]
fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let mut exp = ((h >> 10) & 0x1F) as u32;
    let mut mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 1;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FF;
            sign | ((exp + 112) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Safe Rust 4-row blocked Q4_0 x Q8_0 GEMV (zero unsafe, LLVM auto-vectorizable).
pub fn q4_gemv(weights: &[u8], x: &[u8], y: &mut [f32], rows: usize, cols: usize) {
    let nb = cols / 32;
    let row_stride = nb * 18;

    // Pre-decode x scales and zero-point sums once on stack (for typical cols <= 16384)
    let mut x_d = [0.0f32; 512];
    let mut x_sum8 = [0i32; 512];
    let use_cache = nb <= 512;
    if use_cache {
        for b in 0..nb {
            let xb = &x[b * 36..b * 36 + 36];
            x_d[b] = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
            let mut s = 0i32;
            for j in 0..32 {
                s += (xb[4 + j] as i8) as i32;
            }
            x_sum8[b] = s * 8;
        }
    }

    let mut r = 0usize;
    while r + 4 <= rows {
        let mut acc = [0.0f32; 4];
        let base0 = r * row_stride;
        for b in 0..nb {
            let xb = &x[b * 36..b * 36 + 36];
            let dx = if use_cache { x_d[b] } else { f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]) };
            let xs8 = if use_cache {
                x_sum8[b]
            } else {
                let mut s = 0i32;
                for j in 0..32 { s += (xb[4 + j] as i8) as i32; }
                s * 8
            };
            let xq = &xb[4..36];

            for lane in 0..4 {
                let off = base0 + lane * row_stride + b * 18;
                let wb = &weights[off..off + 18];
                let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
                let mut dot = 0i32;
                for j in 0..16 {
                    let p = wb[2 + j];
                    dot += ((p & 0x0F) as i32) * ((xq[j] as i8) as i32)
                        + ((p >> 4) as i32) * ((xq[j + 16] as i8) as i32);
                }
                acc[lane] += (dw * dx) * ((dot - xs8) as f32);
            }
        }
        y[r] = acc[0];
        y[r + 1] = acc[1];
        y[r + 2] = acc[2];
        y[r + 3] = acc[3];
        r += 4;
    }

    while r < rows {
        let mut acc = 0.0f32;
        let row_base = r * row_stride;
        for b in 0..nb {
            let xb = &x[b * 36..b * 36 + 36];
            let dx = if use_cache { x_d[b] } else { f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]) };
            let xs8 = if use_cache {
                x_sum8[b]
            } else {
                let mut s = 0i32;
                for j in 0..32 { s += (xb[4 + j] as i8) as i32; }
                s * 8
            };
            let xq = &xb[4..36];
            let wb = &weights[row_base + b * 18..row_base + b * 18 + 18];
            let dw = fp16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
            let mut dot = 0i32;
            for j in 0..16 {
                let p = wb[2 + j];
                dot += ((p & 0x0F) as i32) * ((xq[j] as i8) as i32)
                    + ((p >> 4) as i32) * ((xq[j + 16] as i8) as i32);
            }
            acc += (dw * dx) * ((dot - xs8) as f32);
        }
        y[r] = acc;
        r += 1;
    }
}
