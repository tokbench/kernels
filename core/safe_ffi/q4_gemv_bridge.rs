// Frozen FFI bridge for `q4_gemv` (Safe Rust tier).
// Passes raw byte slices of packed Q4_0 blocks (18 bytes/block) and Q8_0 blocks
// (4-byte f32 scale + 32 i8 weights = 36 bytes/block) so kernel code needs ZERO unsafe.

#[unsafe(no_mangle)]
pub extern "C" fn pb_q4_gemv(
    weights: *const u8,
    x: *const u8,
    y: *mut f32,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 || weights.is_null() || x.is_null() || y.is_null() {
        return;
    }
    let nb = cols / 32;
    let w_bytes = unsafe { core::slice::from_raw_parts(weights, rows * nb * 18) };
    let x_bytes = unsafe { core::slice::from_raw_parts(x, nb * 36) };
    let y_slice = unsafe { core::slice::from_raw_parts_mut(y, rows) };
    pb_kernel::q4_gemv(w_bytes, x_bytes, y_slice, rows, cols);
}
