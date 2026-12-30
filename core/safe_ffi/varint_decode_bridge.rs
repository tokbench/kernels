// Frozen FFI bridge for `varint_decode` (Safe Rust tier).
// Submitted kernel crate `pb_kernel` is compiled with `rustc -F unsafe_code`.

#[unsafe(no_mangle)]
pub extern "C" fn pb_varint_decode(
    src: *const u8,
    src_len: usize,
    dst: *mut u64,
    count: usize,
) -> usize {
    if count == 0 {
        return 0;
    }
    if src.is_null() || dst.is_null() {
        return 0;
    }
    let src_slice = unsafe { core::slice::from_raw_parts(src, src_len) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, count) };
    pb_kernel::varint_decode(src_slice, dst_slice)
}
