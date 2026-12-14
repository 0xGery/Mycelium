/// @ensures result.toNat = (a.toNat + b.toNat) % 9223372036854775809
pub fn add_mod_large(a: u64, b: u64) -> u64 {
    let p: u64 = 9223372036854775809;
    let sum = (a % p) + (b % p);
    if sum >= p {
        sum - p
    } else {
        sum
    }
}
