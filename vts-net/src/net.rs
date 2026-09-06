//! Small networking helpers for the Wi-Fi transport path.

use std::net::{IpAddr, Ipv4Addr};

/// This machine's non-loopback, non-link-local IPv4 addresses on interfaces that are up - i.e. the
/// addresses a phone on the same network would dial to reach [`crate::PhoneLink`]. Private LAN
/// ranges (192.168/16, 10/8, 172.16/12) are listed first since those are almost always the right
/// one; ties break on the numeric address so the order is stable frame to frame.
pub fn local_ipv4_addresses() -> Vec<Ipv4Addr> {
    let Ok(interfaces) = if_addrs::get_if_addrs() else {
        log::warn!("could not enumerate network interfaces for the Wi-Fi connection hint");
        return Vec::new();
    };

    let mut addrs: Vec<Ipv4Addr> = interfaces
        .into_iter()
        .filter(|iface| iface.is_oper_up() && !iface.is_loopback() && !iface.is_link_local())
        .filter_map(|iface| match iface.ip() {
            IpAddr::V4(v4) => Some(v4),
            IpAddr::V6(_) => None,
        })
        .collect();

    addrs.sort_by_key(|addr| (!is_private_v4(*addr), addr.octets()));
    addrs.dedup();
    addrs
}

fn is_private_v4(addr: Ipv4Addr) -> bool {
    let [a, b, ..] = addr.octets();
    a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_ranges_are_recognised() {
        assert!(is_private_v4(Ipv4Addr::new(192, 168, 1, 10)));
        assert!(is_private_v4(Ipv4Addr::new(10, 0, 0, 5)));
        assert!(is_private_v4(Ipv4Addr::new(172, 20, 3, 4)));
        assert!(!is_private_v4(Ipv4Addr::new(172, 15, 0, 1)));
        assert!(!is_private_v4(Ipv4Addr::new(8, 8, 8, 8)));
    }

    #[test]
    fn enumeration_runs_and_excludes_loopback() {
        // Can't assert on specific addresses in CI, but it must not return 127.x or panic.
        for addr in local_ipv4_addresses() {
            assert!(!addr.is_loopback());
            assert!(!addr.is_link_local());
        }
    }
}
