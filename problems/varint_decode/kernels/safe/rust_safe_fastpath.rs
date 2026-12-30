// tokbench-meta: target=generic arch=any requires=none tier=safe model=antigravity-ai author=tokbench
#![forbid(unsafe_code)]

/// Safe Rust unrolled fast-path LEB128 decoder (zero unsafe).
pub fn varint_decode(src: &[u8], dst: &mut [u64]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut pos = 0usize;
    let len = src.len();

    for slot in dst.iter_mut() {
        if pos + 10 <= len {
            let b0 = src[pos];
            if b0 < 0x80 {
                *slot = b0 as u64;
                pos += 1;
                continue;
            }
            let b1 = src[pos + 1];
            if b1 < 0x80 {
                *slot = ((b0 & 0x7F) as u64) | ((b1 as u64) << 7);
                pos += 2;
                continue;
            }
            let b2 = src[pos + 2];
            if b2 < 0x80 {
                *slot = ((b0 & 0x7F) as u64)
                    | (((b1 & 0x7F) as u64) << 7)
                    | ((b2 as u64) << 14);
                pos += 3;
                continue;
            }
            let b3 = src[pos + 3];
            if b3 < 0x80 {
                *slot = ((b0 & 0x7F) as u64)
                    | (((b1 & 0x7F) as u64) << 7)
                    | (((b2 & 0x7F) as u64) << 14)
                    | ((b3 as u64) << 21);
                pos += 4;
                continue;
            }
        }

        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            if pos >= len {
                return 0;
            }
            let b = src[pos];
            pos += 1;
            if shift == 63 {
                if b > 1 {
                    return 0;
                }
                val |= (b as u64) << 63;
                break;
            }
            val |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        *slot = val;
    }
    pos
}
