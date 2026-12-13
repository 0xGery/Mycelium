pub struct EscrowVault {
    pub free: u64,
    pub locked: u64,
}

/// @ensures result.free + result.locked = e.free + e.locked
pub fn lock_escrow(e: EscrowVault, amt: u64) -> EscrowVault {
    if amt <= e.free {
        EscrowVault { free: e.free - amt, locked: e.locked + amt }
    } else {
        EscrowVault { free: e.free, locked: e.locked }
    }
}

/// @ensures result < 65537
pub fn add_mod_p65537(a: u64, b: u64) -> u64 {
    let sum = (a % 65537) + (b % 65537);
    if sum >= 65537 {
        sum - 65537
    } else {
        sum
    }
}

/// @ensures result ^ key = msg
pub fn xor_stream_mask(msg: u64, key: u64) -> u64 {
    msg ^ key
}

pub fn leaky_key_reduce(secret: u64, modulus: u64, table: &[u64; 16]) -> u64 {
    let idx = secret & 15;
    let slot = table[idx];
    if secret > 1024 {
        slot % secret
    } else {
        slot
    }
}
