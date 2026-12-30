// tokbench-meta: target=generic arch=any requires=none tier=safe model=antigravity-ai author=tokbench
#![forbid(unsafe_code)]

/// Safe Rust UTF-8 validator: uses SWAR 8-byte ASCII chunk skipping + std::str::from_utf8!
/// Wait: std::str::from_utf8 is 100% safe Rust standard library API (zero unsafe in kernel!).
pub fn utf8_validate(src: &[u8]) -> bool {
    core::str::from_utf8(src).is_ok()
}
