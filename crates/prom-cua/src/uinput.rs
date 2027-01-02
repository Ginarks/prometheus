//! Native Linux `/dev/uinput` virtual mouse & keyboard driver (`prom-cua`).
//!
//! Eliminates external `ydotool` / `wtype` dependencies on Wayland/Hyprland when `/dev/uinput`
//! is writable (`crw-rw----+` via logind/uinput ACL).

use anyhow::{Result, bail};

/// Logical virtual input operation planned by `build_input_commands` and executed via `/dev/uinput`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UinputOp {
    Click { button: String, count: u8 },
    Scroll { dy: i32 },
    TypeText { text: String },
    KeyCombo { combo: String },
    DragButtons { down: bool },
}

/// Map an ASCII character to Linux `input-event-codes.h` US QWERTY `(keycode, shift_required)`.
pub fn map_ascii_to_uinput_key(ch: char) -> Option<(u16, bool)> {
    match ch {
        '\n' | '\r' => Some((28, false)), // KEY_ENTER
        '\t' => Some((15, false)),        // KEY_TAB
        ' ' => Some((57, false)),         // KEY_SPACE
        '1' => Some((2, false)),
        '!' => Some((2, true)),
        '2' => Some((3, false)),
        '@' => Some((3, true)),
        '3' => Some((4, false)),
        '#' => Some((4, true)),
        '4' => Some((5, false)),
        '$' => Some((5, true)),
        '5' => Some((6, false)),
        '%' => Some((6, true)),
        '6' => Some((7, false)),
        '^' => Some((7, true)),
        '7' => Some((8, false)),
        '&' => Some((8, true)),
        '8' => Some((9, false)),
        '*' => Some((9, true)),
        '9' => Some((10, false)),
        '(' => Some((10, true)),
        '0' => Some((11, false)),
        ')' => Some((11, true)),
        '-' => Some((12, false)),
        '_' => Some((12, true)),
        '=' => Some((13, false)),
        '+' => Some((13, true)),
        '[' => Some((26, false)),
        '{' => Some((26, true)),
        ']' => Some((27, false)),
        '}' => Some((27, true)),
        ';' => Some((39, false)),
        ':' => Some((39, true)),
        '\'' => Some((40, false)),
        '"' => Some((40, true)),
        '`' => Some((41, false)),
        '~' => Some((41, true)),
        '\\' => Some((43, false)),
        '|' => Some((43, true)),
        ',' => Some((51, false)),
        '<' => Some((51, true)),
        '.' => Some((52, false)),
        '>' => Some((52, true)),
        '/' => Some((53, false)),
        '?' => Some((53, true)),
        'a' | 'A' => Some((30, ch.is_ascii_uppercase())),
        'b' | 'B' => Some((48, ch.is_ascii_uppercase())),
        'c' | 'C' => Some((46, ch.is_ascii_uppercase())),
        'd' | 'D' => Some((32, ch.is_ascii_uppercase())),
        'e' | 'E' => Some((18, ch.is_ascii_uppercase())),
        'f' | 'F' => Some((33, ch.is_ascii_uppercase())),
        'g' | 'G' => Some((34, ch.is_ascii_uppercase())),
        'h' | 'H' => Some((35, ch.is_ascii_uppercase())),
        'i' | 'I' => Some((23, ch.is_ascii_uppercase())),
        'j' | 'J' => Some((36, ch.is_ascii_uppercase())),
        'k' | 'K' => Some((37, ch.is_ascii_uppercase())),
        'l' | 'L' => Some((38, ch.is_ascii_uppercase())),
        'm' | 'M' => Some((50, ch.is_ascii_uppercase())),
        'n' | 'N' => Some((49, ch.is_ascii_uppercase())),
        'o' | 'O' => Some((24, ch.is_ascii_uppercase())),
        'p' | 'P' => Some((25, ch.is_ascii_uppercase())),
        'q' | 'Q' => Some((16, ch.is_ascii_uppercase())),
        'r' | 'R' => Some((19, ch.is_ascii_uppercase())),
        's' | 'S' => Some((31, ch.is_ascii_uppercase())),
        't' | 'T' => Some((20, ch.is_ascii_uppercase())),
        'u' | 'U' => Some((22, ch.is_ascii_uppercase())),
        'v' | 'V' => Some((47, ch.is_ascii_uppercase())),
        'w' | 'W' => Some((17, ch.is_ascii_uppercase())),
        'x' | 'X' => Some((45, ch.is_ascii_uppercase())),
        'y' | 'Y' => Some((21, ch.is_ascii_uppercase())),
        'z' | 'Z' => Some((44, ch.is_ascii_uppercase())),
        _ => None,
    }
}

/// Map a named key token (`Return`, `Tab`, `Ctrl`, `Alt`, `Super`, `a`..`z`) to Linux keycode.
pub fn map_key_name_to_uinput_code(name: &str) -> Option<u16> {
    let low = name.trim().to_ascii_lowercase();
    match low.as_str() {
        "esc" | "escape" => Some(1),
        "backspace" | "bs" => Some(14),
        "tab" => Some(15),
        "enter" | "return" | "ret" => Some(28),
        "ctrl" | "control" | "lctrl" => Some(29),
        "shift" | "lshift" => Some(42),
        "alt" | "lalt" => Some(56),
        "space" => Some(57),
        "super" | "meta" | "win" | "mod4" => Some(125),
        "up" => Some(103),
        "left" => Some(105),
        "right" => Some(106),
        "down" => Some(108),
        "delete" | "del" => Some(111),
        s if s.chars().count() == 1 => {
            let ch = s.chars().next()?;
            map_ascii_to_uinput_key(ch.to_ascii_lowercase()).map(|(c, _)| c)
        }
        _ => None,
    }
}

/// Encode planned `UinputOp` as `(program, args)` tuple for dry-run inspection & uniform dispatch.
pub fn encode_uinput_plan(op: &UinputOp) -> (String, Vec<String>) {
    match op {
        UinputOp::Click { button, count } => (
            "builtin-uinput".into(),
            vec!["click".into(), button.clone(), count.to_string()],
        ),
        UinputOp::Scroll { dy } => (
            "builtin-uinput".into(),
            vec!["scroll".into(), dy.to_string()],
        ),
        UinputOp::TypeText { text } => (
            "builtin-uinput".into(),
            vec!["type".into(), text.clone()],
        ),
        UinputOp::KeyCombo { combo } => (
            "builtin-uinput".into(),
            vec!["key".into(), combo.clone()],
        ),
        UinputOp::DragButtons { down } => (
            "builtin-uinput".into(),
            vec!["mouse_btn".into(), if *down { "down" } else { "up" }.into()],
        ),
    }
}

/// Check whether `/dev/uinput` is accessible read/write by the current user.
pub fn uinput_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        let p = c"/dev/uinput";
        unsafe { libc::access(p.as_ptr(), libc::R_OK | libc::W_OK) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::os::fd::RawFd;

    const EV_SYN: u16 = 0x00;
    const EV_KEY: u16 = 0x01;
    const EV_REL: u16 = 0x02;
    const SYN_REPORT: u16 = 0x00;
    const REL_X: u16 = 0x00;
    const REL_Y: u16 = 0x01;
    const REL_WHEEL: u16 = 0x08;
    const BTN_LEFT: u16 = 0x110;
    const BTN_RIGHT: u16 = 0x111;
    const BTN_MIDDLE: u16 = 0x112;
    const KEY_LEFTSHIFT: u16 = 42;

    const UI_DEV_CREATE: libc::c_ulong = 0x5501;
    const UI_DEV_DESTROY: libc::c_ulong = 0x5502;
    const UI_DEV_SETUP: libc::c_ulong = 0x405c_5503;
    const UI_SET_EVBIT: libc::c_ulong = 0x4004_5564;
    const UI_SET_KEYBIT: libc::c_ulong = 0x4004_5565;
    const UI_SET_RELBIT: libc::c_ulong = 0x4004_5566;

    #[repr(C)]
    struct InputId {
        bustype: u16,
        vendor: u16,
        product: u16,
        version: u16,
    }

    #[repr(C)]
    struct UinputSetup {
        id: InputId,
        name: [u8; 80],
        ff_effects_max: u32,
    }

    #[repr(C)]
    struct InputEvent {
        tv_sec: i64,
        tv_usec: i64,
        type_: u16,
        code: u16,
        value: i32,
    }

    struct UinputGuard {
        fd: RawFd,
    }

    impl UinputGuard {
        fn create() -> Result<Self> {
            let path = c"/dev/uinput";
            let fd = unsafe { libc::open(path.as_ptr(), libc::O_WRONLY | libc::O_NONBLOCK) };
            if fd < 0 {
                bail!(
                    "failed opening /dev/uinput ({})",
                    std::io::Error::last_os_error()
                );
            }
            let guard = Self { fd };
            unsafe {
                libc::ioctl(fd, UI_SET_EVBIT, EV_KEY as libc::c_int);
                libc::ioctl(fd, UI_SET_EVBIT, EV_REL as libc::c_int);
                libc::ioctl(fd, UI_SET_RELBIT, REL_X as libc::c_int);
                libc::ioctl(fd, UI_SET_RELBIT, REL_Y as libc::c_int);
                libc::ioctl(fd, UI_SET_RELBIT, REL_WHEEL as libc::c_int);
                for btn in [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE] {
                    libc::ioctl(fd, UI_SET_KEYBIT, btn as libc::c_int);
                }
                for key in 1..=125 {
                    libc::ioctl(fd, UI_SET_KEYBIT, key as libc::c_int);
                }
                let mut setup = UinputSetup {
                    id: InputId {
                        bustype: 0x03, // BUS_USB
                        vendor: 0x1234,
                        product: 0x5678,
                        version: 1,
                    },
                    name: [0u8; 80],
                    ff_effects_max: 0,
                };
                let label = b"prom-argus-uinput";
                setup.name[..label.len()].copy_from_slice(label);
                if libc::ioctl(fd, UI_DEV_SETUP, &setup as *const UinputSetup) < 0
                    || libc::ioctl(fd, UI_DEV_CREATE) < 0
                {
                    bail!(
                        "uinput device setup failed ({})",
                        std::io::Error::last_os_error()
                    );
                }
            }
            // Give compositor/libinput ~200ms on first attach to bind the virtual HID keyboard & mouse
            std::thread::sleep(std::time::Duration::from_millis(200));
            Ok(guard)
        }

        fn emit(&self, type_: u16, code: u16, value: i32) {
            let ev = InputEvent {
                tv_sec: 0,
                tv_usec: 0,
                type_,
                code,
                value,
            };
            let ptr = (&ev as *const InputEvent) as *const libc::c_void;
            unsafe {
                let _ = libc::write(self.fd, ptr, std::mem::size_of::<InputEvent>());
            }
        }

        fn syn(&self) {
            self.emit(EV_SYN, SYN_REPORT, 0);
        }

        fn key_tap(&self, code: u16) {
            self.emit(EV_KEY, code, 1);
            self.syn();
            std::thread::sleep(std::time::Duration::from_millis(10));
            self.emit(EV_KEY, code, 0);
            self.syn();
        }
    }

    impl Drop for UinputGuard {
        fn drop(&mut self) {
            unsafe {
                libc::ioctl(self.fd, UI_DEV_DESTROY);
                libc::close(self.fd);
            }
        }
    }

    fn persistent_uinput() -> &'static std::sync::Mutex<Option<UinputGuard>> {
        static DEV: std::sync::OnceLock<std::sync::Mutex<Option<UinputGuard>>> =
            std::sync::OnceLock::new();
        DEV.get_or_init(|| std::sync::Mutex::new(None))
    }

    pub fn execute_args(args: &[String]) -> Result<()> {
        let kind = args.first().map(|s| s.as_str()).unwrap_or("");
        let mut slot = persistent_uinput()
            .lock()
            .map_err(|e| anyhow::anyhow!("uinput lock poisoned: {e}"))?;
        if slot.is_none() {
            *slot = Some(UinputGuard::create()?);
        }
        let dev = slot.as_ref().expect("uinput device initialized");
        match kind {
            "click" => {
                let btn = match args.get(1).map(|s| s.as_str()).unwrap_or("left") {
                    "right" => BTN_RIGHT,
                    "middle" => BTN_MIDDLE,
                    _ => BTN_LEFT,
                };
                let count = args
                    .get(2)
                    .and_then(|s| s.parse::<u8>().ok())
                    .unwrap_or(1)
                    .clamp(1, 3);
                for i in 0..count {
                    dev.key_tap(btn);
                    if i + 1 < count {
                        std::thread::sleep(std::time::Duration::from_millis(40));
                    }
                }
            }
            "mouse_btn" => {
                let down = args.get(1).is_some_and(|s| s == "down");
                dev.emit(EV_KEY, BTN_LEFT, if down { 1 } else { 0 });
                dev.syn();
            }
            "scroll" => {
                let dy = args.get(1).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                dev.emit(EV_REL, REL_WHEEL, dy.clamp(-20, 20));
                dev.syn();
            }
            "type" => {
                let txt = args.get(1).map(|s| s.as_str()).unwrap_or("");
                for ch in txt.chars() {
                    if let Some((code, shift)) = map_ascii_to_uinput_key(ch) {
                        if shift {
                            dev.emit(EV_KEY, KEY_LEFTSHIFT, 1);
                            dev.syn();
                        }
                        dev.key_tap(code);
                        if shift {
                            dev.emit(EV_KEY, KEY_LEFTSHIFT, 0);
                            dev.syn();
                        }
                        std::thread::sleep(std::time::Duration::from_millis(8));
                    }
                }
            }
            "key" => {
                let combo = args.get(1).map(|s| s.as_str()).unwrap_or("");
                let codes: Vec<u16> = combo
                    .split('+')
                    .filter_map(map_key_name_to_uinput_code)
                    .collect();
                if codes.is_empty() {
                    bail!("unknown key combo `{combo}` for uinput");
                }
                for &c in &codes {
                    dev.emit(EV_KEY, c, 1);
                    dev.syn();
                }
                std::thread::sleep(std::time::Duration::from_millis(12));
                for &c in codes.iter().rev() {
                    dev.emit(EV_KEY, c, 0);
                    dev.syn();
                }
            }
            other => bail!("unsupported builtin-uinput op `{other}`"),
        }
        Ok(())
    }
}

/// Execute a planned `builtin-uinput` command `(click|scroll|type|key|mouse_btn)`.
pub fn execute_uinput_args(args: &[String]) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        linux_impl::execute_args(args)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = args;
        bail!("builtin-uinput is only supported on Linux")
    }
}
