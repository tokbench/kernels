// tokbench-meta: target=generic arch=any requires=none tier=safe model=antigravity-ai author=tokbench
#![forbid(unsafe_code)]

#[inline(always)]
fn branchless_lower_bound(arr: &[u32], mut lo: usize, hi: usize, target: u32) -> usize {
    let mut len = hi - lo;
    while len > 1 {
        let half = len >> 1;
        let mid = lo + half;
        if arr[mid] < target {
            lo = mid;
        }
        len -= half;
    }
    if lo < hi && arr[lo] < target { lo + 1 } else { lo }
}

fn intersect_galloping(small: &[u32], large: &[u32], out: &mut [u32]) -> usize {
    let mut k = 0usize;
    let mut j = 0usize;
    let m = large.len();
    for &target in small {
        if j >= m {
            break;
        }
        if large[j] < target {
            let mut step = 1usize;
            let mut lo = j;
            while lo + step < m && large[lo + step] < target {
                lo += step;
                step <<= 1;
            }
            let hi = (lo + step + 1).min(m);
            j = branchless_lower_bound(large, lo, hi, target);
            if j >= m {
                break;
            }
        }
        if large[j] == target {
            out[k] = target;
            k += 1;
            j += 1;
        }
    }
    k
}

/// Safe Rust adaptive galloping + block-skipping intersection (zero unsafe).
pub fn u32_intersect(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return 0;
    }
    if n.saturating_mul(8) < m {
        return intersect_galloping(a, b, out);
    }
    if m.saturating_mul(8) < n {
        return intersect_galloping(b, a, out);
    }

    let mut i = 0usize;
    let mut j = 0usize;
    let mut k = 0usize;

    while i + 4 <= n && j + 4 <= m {
        let a_hi = a[i + 3];
        let b_hi = b[j + 3];
        if a_hi < b[j] {
            i += 4;
            continue;
        }
        if b_hi < a[i] {
            j += 4;
            continue;
        }
        let a_block = &a[i..i + 4];
        let b_block = &b[j..j + 4];
        for &va in a_block {
            if va == b_block[0] || va == b_block[1] || va == b_block[2] || va == b_block[3] {
                out[k] = va;
                k += 1;
            }
        }
        if a_hi <= b_hi {
            i += 4;
        }
        if b_hi <= a_hi {
            j += 4;
        }
    }

    while i < n && j < m {
        let va = a[i];
        let vb = b[j];
        if va == vb {
            out[k] = va;
            k += 1;
            i += 1;
            j += 1;
        } else if va < vb {
            i += 1;
        } else {
            j += 1;
        }
    }
    k
}
