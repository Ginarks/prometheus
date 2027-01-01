//! Fail-closed VPN/Tor privacy guard and NanoGPT `.onion` / SOCKS5h helpers.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::memory::default_data_dir;
use crate::remote_catalog::{resolve_env_or_dotenv, resolve_remote_base_url};

pub const NANOGPT_TOR_BASE: &str =
    "http://nanogpt5wwal7shnauuilouj3gaewmk7lskqxdmxlbfz5ho4tdqeh2id.onion/api/v1";
pub const NANOGPT_SUBSCRIPTION_USAGE_URL: &str =
    "https://api.nano-gpt.com/api/subscription/v1/usage";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum VpnMode {
    #[default]
    Off,
    Mullvad,
    Tor,
}

impl VpnMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mullvad" | "vpn" | "on" | "true" | "1" => VpnMode::Mullvad,
            "tor" | "socks" | "socks5" | "socks5h" | "onion" => VpnMode::Tor,
            _ => VpnMode::Off,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            VpnMode::Off => "off",
            VpnMode::Mullvad => "mullvad",
            VpnMode::Tor => "tor",
        }
    }
}

pub fn parse_tor_proxy_host_port() -> (String, u16) {
    let raw = resolve_env_or_dotenv(&["GIN_REMOTE_TOR_PROXY", "GIN_WEB_PROXY"])
        .unwrap_or_else(|| "socks5h://127.0.0.1:9050".into());
    let cleaned = raw
        .trim()
        .trim_start_matches("socks5h://")
        .trim_start_matches("socks5://")
        .trim_start_matches("tor://");
    if let Some((host, port_s)) = cleaned.rsplit_once(':')
        && let Ok(port) = port_s.trim().parse::<u16>()
        && port > 0
    {
        return (if host.trim().is_empty() { "127.0.0.1" } else { host.trim() }.into(), port);
    }
    ("127.0.0.1".into(), 9050)
}

pub fn resolve_vpn_mode() -> VpnMode {
    if let Some(env_v) = resolve_env_or_dotenv(&["GIN_REQUIRE_VPN"]) {
        return VpnMode::parse(&env_v);
    }
    let sp = default_data_dir().join("settings.json");
    if let Ok(raw) = std::fs::read_to_string(sp)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(m) = val.get("require_vpn").and_then(|x| x.as_str())
    {
        return VpnMode::parse(m);
    }
    VpnMode::Off
}

/// Resolve base URL, switching to NanoGPT `.onion` hidden service when `vpn == Tor` unless already `.onion`.
pub fn resolve_vpn_aware_base_url(vpn: VpnMode) -> String {
    if vpn == VpnMode::Tor {
        let custom = resolve_env_or_dotenv(&["GIN_REMOTE_URL", "OPENAI_BASE_URL", "NANOGPT_BASE_URL"]);
        if let Some(u) = custom
            && u.to_ascii_lowercase().contains(".onion")
        {
            return u.trim_end_matches('/').to_string();
        }
        return NANOGPT_TOR_BASE.to_string();
    }
    resolve_remote_base_url()
}

pub fn check_android_vpn_interface() -> (bool, String) {
    if let Ok(route) = std::fs::read_to_string("/proc/net/route") {
        for line in route.lines().skip(1) {
            if let Some(iface) = line.split('\t').next().map(str::trim)
                && (iface.starts_with("tun") || iface.starts_with("wg") || iface.starts_with("ppp"))
                && iface[iface.len().saturating_sub(1)..]
                    .chars()
                    .all(|c| c.is_ascii_digit())
            {
                return (true, format!("VPN tunnel interface active ({iface})"));
            }
        }
    }
    (false, "no active tun/wg VPN interface found".to_string())
}

pub fn check_mullvad_status() -> (bool, String) {
    match Command::new("mullvad").arg("status").output() {
        Ok(out) => {
            let txt = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let low = txt.to_ascii_lowercase();
            let first = txt.lines().map(str::trim).find(|s| !s.is_empty()).unwrap_or("unknown");
            if out.status.success()
                && low.contains("connected")
                && !low.contains("disconnected")
                && !low.contains("blocked")
            {
                (true, first.to_string())
            } else {
                (false, format!("Mullvad not connected: {first}"))
            }
        }
        Err(_) => check_android_vpn_interface(),
    }
}

pub fn rotate_mullvad_relay(countries: &[&str]) -> (bool, String) {
    let pool = if countries.is_empty() {
        &["ch", "se", "de", "nl", "no", "fi"][..]
    } else {
        countries
    };
    let idx = (crate::sessions::unix_now_secs() as usize) % pool.len();
    let target = pool[idx].trim();
    if target.is_empty()
        || target.starts_with('-')
        || target.len() > 32
        || !target.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
    {
        return (false, format!("invalid Mullvad relay code '{target}'"));
    }
    let set_out = Command::new("mullvad")
        .args(["relay", "set", "location", target])
        .output();
    match set_out {
        Ok(o) if o.status.success() => {
            let _ = Command::new("mullvad").args(["reconnect", "--wait"]).output();
            let (ok, msg) = check_mullvad_status();
            (ok, format!("relay->{target}: {msg}"))
        }
        Ok(o) => (false, String::from_utf8_lossy(&o.stderr).trim().to_string()),
        Err(e) => (false, format!("mullvad CLI unavailable: {e}")),
    }
}

/// Probe local Tor SOCKS5 proxy via a non-blocking `\x05\x01\x00` greeting.
pub fn check_tor_socks(host: Option<&str>, port: Option<u16>) -> (bool, String) {
    let (def_h, def_p) = parse_tor_proxy_host_port();
    let h = host.unwrap_or(&def_h);
    let p = port.unwrap_or(def_p);
    let Ok(addr) = format!("{h}:{p}").parse::<SocketAddr>() else {
        return (false, format!("invalid SOCKS5 address {h}:{p}"));
    };
    let timeout = Duration::from_secs(2);
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, timeout) else {
        return (false, format!("Tor SOCKS5 unreachable at {h}:{p}"));
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    if stream.write_all(&[0x05, 0x01, 0x00]).is_err() {
        return (false, format!("Tor SOCKS5 write failed at {h}:{p}"));
    }
    let mut rep = [0u8; 2];
    match stream.read_exact(&mut rep) {
        Ok(()) if rep == [0x05, 0x00] => (true, format!("tor socks5h://{h}:{p} ready")),
        _ => (false, format!("unexpected SOCKS5 handshake at {h}:{p}")),
    }
}

/// Fail-closed check run before any remote API request leaves host.
pub fn verify_vpn_guard(mode: VpnMode) -> (bool, String) {
    match mode {
        VpnMode::Off => (true, "vpn-guard=off".into()),
        VpnMode::Mullvad => check_mullvad_status(),
        VpnMode::Tor => check_tor_socks(None, None),
    }
}

/// Strip embedded `user:pass@` URL credentials before logging or formatting remote URLs (`beads`).
pub fn scrub_url_credentials(raw_url: &str) -> String {
    if let Some(scheme_pos) = raw_url.find("://") {
        let rest = &raw_url[scheme_pos + 3..];
        let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..auth_end];
        if let Some(at_pos) = authority.rfind('@') {
            let user_info = &authority[..at_pos];
            let masked_user = user_info
                .split_once(':')
                .map(|(u, _)| format!("{u}:[REDACTED]"))
                .unwrap_or_else(|| "[REDACTED]".to_string());
            return format!(
                "{}{}{}",
                &raw_url[..scheme_pos + 3],
                masked_user,
                &rest[at_pos..]
            );
        }
    }
    raw_url.to_string()
}

/// Save active `require_vpn` setting cleanly in `~/.gintools/data/settings.json` with `0o600` mode.
pub fn persist_vpn_mode(mode: VpnMode, data_dir: &Path) {
    let sp = data_dir.join("settings.json");
    let mut val = std::fs::read_to_string(&sp)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("require_vpn".into(), Value::String(mode.as_str().into()));
        let _ = crate::system::atomic_write_bytes_with_mode(
            &sp,
            serde_json::to_string_pretty(&val).unwrap_or_default().as_bytes(),
            Some(0o600),
        );
    }
}
