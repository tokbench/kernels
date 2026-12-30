// tokbench-meta: target=generic arch=any requires=none tier=safe model=antigravity-ai author=tokbench
#![forbid(unsafe_code)]

/// Safe Rust raw LZ4 block decoder with fast slice copies & overlapping match support (zero unsafe).
pub fn lz4_block_decode(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    if src.is_empty() {
        return Some(0);
    }
    let mut ip = 0usize;
    let mut op = 0usize;
    let slen = src.len();
    let dcap = dst.len();

    while ip < slen {
        let token = src[ip];
        ip += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if ip >= slen { return None; }
                let s = src[ip] as usize;
                ip += 1;
                lit_len = lit_len.checked_add(s)?;
                if s != 255 { break; }
            }
        }

        if lit_len > slen - ip || lit_len > dcap - op {
            return None;
        }
        if lit_len > 0 {
            dst[op..op + lit_len].copy_from_slice(&src[ip..ip + lit_len]);
            ip += lit_len;
            op += lit_len;
        }

        if ip == slen {
            return if (token & 0x0F) == 0 { Some(op) } else { None };
        }

        if slen - ip < 2 {
            return None;
        }
        let offset = (src[ip] as usize) | ((src[ip + 1] as usize) << 8);
        ip += 2;
        if offset == 0 || offset > op {
            return None;
        }

        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                if ip >= slen { return None; }
                let s = src[ip] as usize;
                ip += 1;
                match_len = match_len.checked_add(s)?;
                if s != 255 { break; }
            }
        }

        if match_len > dcap - op {
            return None;
        }

        let start = op - offset;
        if offset >= match_len {
            dst.copy_within(start..start + match_len, op);
            op += match_len;
        } else if offset == 1 {
            let b = dst[start];
            dst[op..op + match_len].fill(b);
            op += match_len;
        } else {
            // Safe chunked doubling copy for overlapping matches
            let mut written = 0usize;
            while written < match_len {
                let avail = offset + written;
                let chunk = avail.min(match_len - written);
                dst.copy_within(start..start + chunk, op + written);
                written += chunk;
            }
            op += match_len;
        }
    }
    Some(op)
}
