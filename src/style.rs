//! Terminal output helpers: one accent colour, thin rules, aligned numbers.

use std::io::IsTerminal;

/// Whether output may use colour.
#[derive(Debug, Clone, Copy)]
pub struct Style {
    color: bool,
}

impl Style {
    /// Colour is used when the stream is a terminal and `NO_COLOR` is unset.
    #[must_use]
    pub fn for_stdout() -> Self {
        Self {
            color: std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        }
    }

    /// Colour is used when the stream is a terminal and `NO_COLOR` is unset.
    #[must_use]
    pub fn for_stderr() -> Self {
        Self {
            color: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        }
    }

    /// No colour, for tests.
    #[must_use]
    pub fn plain() -> Self {
        Self { color: false }
    }

    fn wrap(self, code: &str, s: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_owned()
        }
    }

    /// The accent colour, `#3fd0c0`.
    #[must_use]
    pub fn accent(self, s: &str) -> String {
        self.wrap("38;2;63;208;192", s)
    }

    /// De-emphasised text.
    #[must_use]
    pub fn dim(self, s: &str) -> String {
        self.wrap("2", s)
    }

    /// Emphasised text.
    #[must_use]
    pub fn bold(self, s: &str) -> String {
        self.wrap("1", s)
    }

    /// A thin horizontal rule.
    #[must_use]
    pub fn rule(self, width: usize) -> String {
        self.dim(&"─".repeat(width))
    }
}

/// `1234567` as `1 234 567`.
#[must_use]
pub fn count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push('\u{202f}');
        }
        out.push(c);
    }
    out
}

/// A byte count with a binary unit.
#[must_use]
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_grouped() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(1_000), "1\u{202f}000");
        assert_eq!(count(1_234_567), "1\u{202f}234\u{202f}567");
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.5 KiB");
    }

    #[test]
    fn plain_style_adds_no_escapes() {
        let s = Style::plain();
        assert_eq!(s.accent("x"), "x");
        assert_eq!(s.rule(3), "───");
    }
}
