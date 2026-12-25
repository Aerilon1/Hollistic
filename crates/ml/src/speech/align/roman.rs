//! Words as the aligner's alphabet ([`super::LABELS`]: `a`–`z` and the apostrophe).
//!
//! Latin script: lower case, `’` → `'`, canonical decomposition (NFD) with the combining marks
//! removed (`é` → `e`), then everything outside the alphabet dropped (punctuation, digits). The
//! reference recipe (torchaudio's MMS tutorial) does the same for Latin text.
//!
//! Other scripts: romanised with AnyAscii (`any_ascii`: per-character transliteration tables;
//! "Москва" → "moskva", "Ελλάδα" → "ellada", "हिन्दी" → "hindi", "東京" → "dongjing"), then as
//! above. The model was trained on the romanisations of a context-aware, per-language
//! romaniser; AnyAscii is simpler and less precise for some scripts (Chinese gets Mandarin
//! readings without tones, Japanese kanji too), but it places words where the old path failed.

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// `word` in the aligner's alphabet (empty when nothing of it is left: numbers, symbols).
pub fn normalise(word: &str) -> String {
    let lower = word.to_lowercase().replace('\u{2019}', "'");
    let mut base = strip_marks(&lower);
    // Letters outside a–z left after removing accents: another script (or ß, æ, ø, ł…), which
    // AnyAscii spells out; it reads the word before its marks were removed (Indic vowel signs
    // are combining marks).
    if base.chars().any(|c| c.is_alphabetic() && !c.is_ascii_alphabetic()) {
        base = strip_marks(&any_ascii::any_ascii(&lower).to_lowercase());
    }
    base.chars().filter(|c| c.is_ascii_lowercase() || *c == '\'').collect()
}

fn strip_marks(s: &str) -> String {
    s.nfd().filter(|c| !is_combining_mark(*c)).collect()
}

/// `word` as the aligner reads it: numbers and spoken symbols spelled out
/// ([`super::numbers`], English), else [`normalise`]. A word that would lose digits or symbols
/// to normalising and that the table can't spell is empty (not aligned: "1900s." is never
/// aligned by its "s"), so the transcriber's own time stays for it.
pub fn aligner_text(word: &str, language: Option<&str>) -> String {
    if !word.chars().any(super::numbers::is_spoken_symbol) {
        return normalise(word);
    }
    if !super::numbers::supported(language) {
        return String::new();
    }
    super::numbers::verbalise(word).map(|w| normalise(&w)).unwrap_or_default()
}
