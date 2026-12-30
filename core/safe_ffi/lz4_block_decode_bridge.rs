// Frozen FFI bridge for `lz4_block_decode` (Safe Rust tier).

#[unsafe(no_mangle)]
pub extern "C" fn pb_lz4_block_decode(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> usize {
    if src_len == 0 {
        return 0;
    }
    if src.is_null() || dst.is_null() {
        return usize::MAX;
    }
    let src_slice = unsafe { core::slice::from_raw_parts(src, src_len) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, dst_cap) };
    pb_kernel::lz4_block_decode(src_slice, dst_slice).unwrap_or(usize::MAX)
}
