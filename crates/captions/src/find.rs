//! Find and replace in caption text: where a search string matches (the Captions
//! panel's Transcript tab highlights these) and the text with matches replaced
//! (`captions.replace`). Positions are character offsets, not bytes.

/// Case folding for a match without "match case": the first lower-case character.
fn fold(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

fn same(a: char, b: char, match_case: bool) -> bool {
    a == b || (!match_case && fold(a) == fold(b))
}

/// Characters a whole word is made of (an apostrophe stays inside one: "don't").
fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '\'' || c == '’'
}

/// Every non-overlapping match of `find` in `text`, left to right, as `(start, end)` character
/// offsets. `whole_word`: the match is not part of a longer word ("colour" is not in "colourful").
/// An empty `find` matches nothing.
pub fn find_all(text: &str, find: &str, match_case: bool, whole_word: bool) -> Vec<(usize, usize)> {
    let t: Vec<char> = text.chars().collect();
    let f: Vec<char> = find.chars().collect();
    let mut out = vec![];
    if f.is_empty() || f.len() > t.len() {
        return out;
    }
    let mut i = 0;
    while i + f.len() <= t.len() {
        let hit = f.iter().enumerate().all(|(k, &fc)| t.get(i + k).is_some_and(|&tc| same(tc, fc, match_case)));
        if hit {
            let end = i + f.len();
            let before_ok = i == 0 || t.get(i - 1).is_none_or(|&c| !word_char(c));
            let after_ok = t.get(end).is_none_or(|&c| !word_char(c));
            if !whole_word || (before_ok && after_ok) {
                out.push((i, end));
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// `text` with matches of `find` replaced by `with`: all of them, or (`all: false`) only the first.
/// Returns the new text and how many matches were replaced.
pub fn replace(text: &str, find: &str, with: &str, match_case: bool, whole_word: bool, all: bool) -> (String, usize) {
    let mut hits = find_all(text, find, match_case, whole_word);
    if !all {
        hits.truncate(1);
    }
    if hits.is_empty() {
        return (text.to_string(), 0);
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + with.len());
    let mut at = 0;
    for &(a, b) in &hits {
        out.extend(chars.get(at..a).unwrap_or_default());
        out.push_str(with);
        at = b;
    }
    out.extend(chars.get(at..).unwrap_or_default());
    (out, hits.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_ignore_case_unless_asked() {
        assert_eq!(find_all("Colour and colour", "colour", false, false), vec![(0, 6), (11, 17)]);
        assert_eq!(find_all("Colour and colour", "colour", true, false), vec![(11, 17)]);
        assert!(find_all("anything", "", false, false).is_empty());
        assert!(find_all("a", "abc", false, false).is_empty());
    }

    #[test]
    fn whole_word_skips_longer_words() {
        assert_eq!(find_all("colourful colour colour's", "colour", false, true), vec![(10, 16)], "apostrophes stay inside a word");
        assert_eq!(find_all("colourful colour", "colour", false, false).len(), 2);
        assert_eq!(find_all("(colour)", "colour", false, true), vec![(1, 7)], "punctuation is a boundary");
    }

    #[test]
    fn replace_one_or_all_and_counts() {
        assert_eq!(replace("the colour of colour", "colour", "color", false, false, true), ("the color of color".to_string(), 2));
        assert_eq!(replace("the colour of colour", "colour", "color", false, false, false), ("the color of colour".to_string(), 1));
        assert_eq!(replace("colourful", "colour", "color", false, true, true), ("colourful".to_string(), 0));
        // A longer replacement, and text with other characters in it.
        assert_eq!(replace("gonna go", "gonna", "going to", false, false, true).0, "going to go");
        assert_eq!(replace("Ünïcode ünï", "ünï", "x", false, false, true), ("xcode x".to_string(), 2));
    }
}
