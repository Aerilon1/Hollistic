//! Interface text below the menu bar. Hollistic's interface is English only: [`tr`] returns its
//! argument and [`tr_args`] fills the `{}` placeholders. The calls stay in the panels so the
//! strings remain easy to find (and a language could be added again in one place).

use std::fmt::Display;

/// Kept for callers that set the drawing language each frame: English is the only one.
pub(crate) fn set_current(_language: &'static str) {}

/// One interface string: `text` itself.
pub(crate) fn tr(text: &str) -> &str {
    text
}

/// An interface string that carries values: each `{}` takes the next argument. A missing argument
/// leaves its placeholder out and extra ones are ignored, so this cannot panic.
pub(crate) fn tr_args(text: &str, args: &[&dyn Display]) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut rest = text;
    let mut n = 0;
    while let Some((before, after)) = rest.split_once("{}") {
        out.push_str(before);
        if let Some(arg) = args.get(n) {
            out.push_str(&arg.to_string());
        }
        n += 1;
        rest = after;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tr_args_fills_placeholders_in_order_and_never_panics() {
        assert_eq!(tr_args("{} of {}", &[&1, &2]), "1 of 2");
        assert_eq!(tr_args("{} of {}", &[&1]), "1 of ");
        assert_eq!(tr_args("plain", &[&1]), "plain");
        assert_eq!(tr("Keep"), "Keep");
    }
}
