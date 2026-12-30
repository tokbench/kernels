// Frozen FFI bridge for `utf8_validate` (Safe Rust tier).

#[unsafe(no_mangle)]
pub extern "C" fn pb_utf8_validate(src: *const u8, len: usize) -> i32 {
    if len == 0 {
        return 1;
    }
    if src.is_null() {
        return 0;
    }
    let slice = unsafe { core::slice::from_raw_parts(src, len) };
    if pb_kernel::utf8_validate(slice) { 1 } else { 0 }
}
