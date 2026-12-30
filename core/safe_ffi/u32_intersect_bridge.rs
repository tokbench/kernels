// Frozen FFI bridge for `u32_intersect` (Safe Rust tier).

#[unsafe(no_mangle)]
pub extern "C" fn pb_u32_intersect(
    a: *const u32,
    n: usize,
    b: *const u32,
    m: usize,
    out: *mut u32,
) -> usize {
    if n == 0 || m == 0 || a.is_null() || b.is_null() || out.is_null() {
        return 0;
    }
    let sa = unsafe { core::slice::from_raw_parts(a, n) };
    let sb = unsafe { core::slice::from_raw_parts(b, m) };
    let cap = n.min(m);
    let sout = unsafe { core::slice::from_raw_parts_mut(out, cap) };
    pb_kernel::u32_intersect(sa, sb, sout)
}
