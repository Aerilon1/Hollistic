//! The Whisper tokenizer: the Hugging Face `tokenizer.json` of each model through the
//! `tokenizers` crate, with the special tokens looked up by name (their ids differ between the
//! v1/v2 vocabulary of 51 865 tokens and the v3 one of 51 866), the non-speech suppress list and
//! the word splitting of faster-whisper's `Tokenizer`.

use std::path::Path;

/// Language codes Whisper knows, in token order (`<|en|>` … `<|yue|>`; v3 adds `yue`).
pub const LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro",
    "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu",
    "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo",
    "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
];

/// Languages written without spaces: words are split wherever the tokens decode to whole
/// characters.
const NO_SPACES: &[&str] = &["zh", "ja", "th", "lo", "my", "yue"];

/// The language separates its words with spaces (word texts carry their leading space).
pub fn spaces_between_words(language: &str) -> bool {
    !NO_SPACES.contains(&language)
}

/// ASCII punctuation (Python's `string.punctuation`).
pub const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    pub sot: u32,
    pub eot: u32,
    pub sot_prev: u32,
    pub sot_lm: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
    pub transcribe: u32,
    pub translate: u32,
    /// `(code, token)` of every language this vocabulary has.
    pub languages: Vec<(&'static str, u32)>,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Tokenizer, String> {
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Tokenizer::new(inner).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn new(inner: tokenizers::Tokenizer) -> Result<Tokenizer, String> {
        let id = |t: &str| inner.token_to_id(t).ok_or_else(|| format!("not a Whisper tokenizer (no {t})"));
        let no_timestamps = id("<|notimestamps|>")?;
        let no_speech = inner.token_to_id("<|nospeech|>").or_else(|| inner.token_to_id("<|nocaptions|>")).ok_or("not a Whisper tokenizer (no <|nospeech|>)")?;
        let languages = LANGUAGES.iter().filter_map(|l| inner.token_to_id(&format!("<|{l}|>")).map(|t| (*l, t))).collect();
        Ok(Tokenizer {
            sot: id("<|startoftranscript|>")?,
            eot: id("<|endoftext|>")?,
            sot_prev: id("<|startofprev|>")?,
            sot_lm: id("<|startoflm|>")?,
            no_speech,
            no_timestamps,
            timestamp_begin: no_timestamps + 1,
            transcribe: id("<|transcribe|>")?,
            translate: id("<|translate|>")?,
            languages,
            inner,
        })
    }

    /// The token of language `code`.
    pub fn language(&self, code: &str) -> Option<u32> {
        self.languages.iter().find(|(c, _)| *c == code).map(|(_, t)| *t)
    }

    /// `<|startoftranscript|><|lang|><|transcribe|>`.
    pub fn sot_sequence(&self, language: u32) -> Vec<u32> {
        self.sot_sequence_for(language, false)
    }

    /// The sequence of a task: `<|translate|>` in place of `<|transcribe|>` when
    /// `translate` (the task token is only ever in the prompt: [`Self::suppressed`] keeps both
    /// out of the generated tokens).
    pub fn sot_sequence_for(&self, language: u32, translate: bool) -> Vec<u32> {
        vec![self.sot, language, if translate { self.translate } else { self.transcribe }]
    }

    /// Text → token ids (no special tokens added).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text, false).map(|e| e.get_ids().to_vec()).unwrap_or_default()
    }

    /// The text of `tokens` (special and timestamp tokens are left out).
    pub fn decode(&self, tokens: &[u32]) -> String {
        let text: Vec<u32> = tokens.iter().copied().filter(|t| *t < self.eot).collect();
        self.inner.decode(&text, true).unwrap_or_default()
    }

    /// Like faster-whisper's `decode_with_timestamps` (timestamps as `<|1.24|>`).
    fn decode_with_timestamps(&self, tokens: &[u32]) -> String {
        let mut out = String::new();
        let mut run: Vec<u32> = Vec::new();
        for &t in tokens {
            if t >= self.timestamp_begin {
                out.push_str(&self.inner.decode(&run, true).unwrap_or_default());
                run.clear();
                out.push_str(&format!("<|{:.2}|>", f64::from(t - self.timestamp_begin) * 0.02));
            } else {
                run.push(t);
            }
        }
        out.push_str(&self.inner.decode(&run, true).unwrap_or_default());
        out
    }

    /// Tokens suppressed so the model doesn't write speaker tags or sound annotations
    /// (`♪`, `[MUSIC]`, `(laughs)`), keeping ordinary punctuation (openai's `non_speech_tokens`).
    pub fn non_speech_tokens(&self) -> Vec<u32> {
        let mut symbols: Vec<String> = "\"#()*+/:;<=>@[\\]^_`{|}~「」『』".chars().map(String::from).collect();
        symbols.extend("<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪".split(' ').map(String::from));
        let misc: Vec<String> = "♩♪♫♬♭♮♯".chars().map(String::from).collect();
        let mut out: Vec<u32> = Vec::new();
        for s in [" -", " '"] {
            if let Some(t) = self.encode(s).first() {
                out.push(*t);
            }
        }
        for (sym, is_misc) in symbols.iter().map(|s| (s, false)).chain(misc.iter().map(|s| (s, true))) {
            for tokens in [self.encode(sym), self.encode(&format!(" {sym}"))] {
                if let Some(first) = tokens.first()
                    && (tokens.len() == 1 || is_misc)
                {
                    out.push(*first);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The suppress list of a decode: the non-speech tokens (unless `verbatim`) and the special
    /// tokens that never belong in a transcript (faster-whisper's `get_suppressed_tokens`).
    pub fn suppressed(&self, verbatim: bool) -> Vec<u32> {
        let mut s = if verbatim { Vec::new() } else { self.non_speech_tokens() };
        s.extend([self.transcribe, self.translate, self.sot, self.sot_prev, self.sot_lm, self.no_speech]);
        s.sort_unstable();
        s.dedup();
        s
    }

    /// `tokens` grouped into words: `(text, tokens)` (faster-whisper's `split_to_word_tokens`).
    pub fn split_to_word_tokens(&self, tokens: &[u32], language: &str) -> Vec<(String, Vec<u32>)> {
        if NO_SPACES.contains(&language) { self.split_on_unicode(tokens) } else { self.split_on_spaces(tokens) }
    }

    fn split_on_unicode(&self, tokens: &[u32]) -> Vec<(String, Vec<u32>)> {
        const REPLACEMENT: char = '\u{fffd}';
        let full: Vec<char> = self.decode_with_timestamps(tokens).chars().collect();
        let mut out = Vec::new();
        let mut current: Vec<u32> = Vec::new();
        let mut offset = 0usize;
        for &t in tokens {
            current.push(t);
            let decoded = self.decode_with_timestamps(&current);
            let complete = match decoded.chars().position(|c| c == REPLACEMENT) {
                None => true,
                Some(i) => full.get(offset + i) == Some(&REPLACEMENT),
            };
            if complete {
                offset += decoded.chars().count();
                out.push((decoded, std::mem::take(&mut current)));
            }
        }
        out
    }

    fn split_on_spaces(&self, tokens: &[u32]) -> Vec<(String, Vec<u32>)> {
        let mut out: Vec<(String, Vec<u32>)> = Vec::new();
        for (sub, toks) in self.split_on_unicode(tokens) {
            let special = toks.first().is_some_and(|t| *t >= self.eot);
            let with_space = sub.starts_with(' ');
            // Python's `in` on strings: a substring test ("" counts).
            let punctuation = PUNCTUATION.contains(sub.trim());
            match out.last_mut() {
                Some((w, wt)) if !(special || with_space || punctuation) => {
                    w.push_str(&sub);
                    wt.extend(toks);
                }
                _ => out.push((sub, toks)),
            }
        }
        out
    }
}

// The Auto Captions popover lists the languages by name from the protocol crate.
#[cfg(test)]
mod language_names {
    use super::LANGUAGES;

    #[test]
    fn the_protocol_names_every_language_the_tokenizer_knows() {
        let named: Vec<&str> = effectcraft_ml_protocol::languages::WHISPER_LANGUAGES.iter().map(|(c, _)| *c).collect();
        assert_eq!(named, LANGUAGES);
    }
}
