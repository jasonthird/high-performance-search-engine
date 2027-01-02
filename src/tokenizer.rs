//! A small hand-rolled tokenizer: lowercase, split on non-alphanumeric
//! characters (Unicode-aware), drop empty tokens, and optionally remove a
//! tiny hardcoded English stopword list.

/// Small hardcoded English stopword list (kept deliberately short for the MVP).
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

#[derive(Debug, Clone, Copy)]
pub struct Tokenizer {
    remove_stopwords: bool,
    /// When set, identifiers are indexed both as a whole (so exact names
    /// still match) and as camelCase / snake_case / dotted components.
    code_mode: bool,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Tokenizer {
    pub fn new(remove_stopwords: bool) -> Self {
        Self {
            remove_stopwords,
            code_mode: false,
        }
    }

    /// Enable or disable the code-oriented analyzer. Queries must use the
    /// same setting the index was built with.
    pub fn code(mut self, on: bool) -> Self {
        self.code_mode = on;
        self
    }

    pub fn with_flags(remove_stopwords: bool, code_mode: bool) -> Self {
        Self {
            remove_stopwords,
            code_mode,
        }
    }

    pub fn code_mode(&self) -> bool {
        self.code_mode
    }

    /// Tokenize a text into lowercase alphanumeric tokens.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        self.for_each_token(text, |t| tokens.push(t.to_owned()));
        tokens
    }

    /// Stream tokens through a callback without allocating per token: the
    /// callback receives a reusable scratch buffer. On aarch64, all-ASCII
    /// 16-byte chunks are classified and lowercased with NEON (one vector op
    /// sequence instead of 16 byte-loops); non-ASCII characters and other
    /// architectures take the scalar path.
    pub fn for_each_token(&self, text: &str, mut f: impl FnMut(&str)) {
        if self.code_mode {
            self.for_each_code_token(text, &mut f);
            return;
        }
        let mut token = String::with_capacity(32);
        let bytes = text.as_bytes();
        let mut i = 0;

        #[cfg(target_arch = "aarch64")]
        while i + 16 <= bytes.len() {
            let chunk: &[u8; 16] = bytes[i..i + 16].try_into().expect("16-byte chunk");
            let Some((lowered, mask)) = neon::classify16(chunk) else {
                // Non-ASCII in the window: handle one char scalar, retry.
                let ch = text[i..].chars().next().expect("char boundary");
                if ch.is_alphanumeric() {
                    token.extend(ch.to_lowercase());
                } else {
                    self.flush(&mut token, &mut f);
                }
                i += ch.len_utf8();
                continue;
            };
            // mask has nibble j = 0xF iff byte j is alphanumeric; walk runs
            // and append whole lowercased slices.
            let mut j = 0usize;
            while j < 16 {
                if (mask >> (4 * j)) & 1 == 1 {
                    let start = j;
                    while j < 16 && (mask >> (4 * j)) & 1 == 1 {
                        j += 1;
                    }
                    token.push_str(std::str::from_utf8(&lowered[start..j]).expect("ascii slice"));
                } else {
                    self.flush(&mut token, &mut f);
                    j += 1;
                }
            }
            i += 16;
        }

        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                if b.is_ascii_alphanumeric() {
                    token.push(b.to_ascii_lowercase() as char);
                } else {
                    self.flush(&mut token, &mut f);
                }
                i += 1;
            } else {
                // SAFETY of indexing: i is on a char boundary (ASCII bytes
                // advance by 1; multi-byte chars advance by their length).
                let ch = text[i..].chars().next().expect("char boundary");
                if ch.is_alphanumeric() {
                    token.extend(ch.to_lowercase());
                } else {
                    self.flush(&mut token, &mut f);
                }
                i += ch.len_utf8();
            }
        }
        self.flush(&mut token, &mut f);
    }

    fn flush(&self, token: &mut String, f: &mut impl FnMut(&str)) {
        let drop_token = token.is_empty() || (self.remove_stopwords && is_stopword(token));
        if !drop_token {
            f(token);
        }
        token.clear();
    }

    /// Code analyzer: keep each identifier intact (lowercased) and also
    /// emit its camelCase / snake_case / dotted pieces so both
    /// `getUserByOrganizationId` and "get user organization" retrieve it.
    fn for_each_code_token(&self, text: &str, f: &mut impl FnMut(&str)) {
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                if b.is_ascii_alphabetic() || b == b'_' {
                    let start = i;
                    let mut is_ascii = true;
                    i += 1;
                    while i < bytes.len() {
                        let nb = bytes[i];
                        if nb < 0x80 {
                            if nb.is_ascii_alphanumeric() || nb == b'_' {
                                i += 1;
                            } else if nb == b'.' {
                                if let Some(&after) = bytes.get(i + 1) {
                                    if after < 0x80 {
                                        if after.is_ascii_alphabetic() || after == b'_' {
                                            i += 1;
                                        } else {
                                            break;
                                        }
                                    } else if text[i + 1..]
                                        .chars()
                                        .next()
                                        .is_some_and(is_ident_start)
                                    {
                                        is_ascii = false;
                                        i += 1;
                                    } else {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        } else {
                            is_ascii = false;
                            let c = text[i..].chars().next().expect("char boundary");
                            if is_ident_continue(c) {
                                i += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    if is_ascii && (i - start) <= 256 {
                        self.emit_ascii_ident(&bytes[start..i], f);
                    } else {
                        self.emit_ident(&text[start..i], f);
                    }
                } else if b.is_ascii_digit() {
                    let start = i;
                    let mut is_ascii = true;
                    i += 1;
                    while i < bytes.len() {
                        let nb = bytes[i];
                        if nb < 0x80 {
                            if nb.is_ascii_alphanumeric() {
                                i += 1;
                            } else {
                                break;
                            }
                        } else {
                            is_ascii = false;
                            let c = text[i..].chars().next().expect("char boundary");
                            if c.is_alphanumeric() {
                                i += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    if is_ascii && (i - start) <= 256 {
                        let mut buf = [0u8; 256];
                        let raw = &bytes[start..i];
                        for (dst, &src) in buf[..raw.len()].iter_mut().zip(raw) {
                            *dst = src.to_ascii_lowercase();
                        }
                        let lower = std::str::from_utf8(&buf[..raw.len()]).expect("ascii");
                        self.emit_maybe_stop(lower, f);
                    } else {
                        let mut lower = String::new();
                        for c in text[start..i].chars() {
                            lower.extend(c.to_lowercase());
                        }
                        self.emit_maybe_stop(&lower, f);
                    }
                } else {
                    i += 1;
                }
            } else {
                let ch = text[i..].chars().next().expect("char boundary");
                let len = ch.len_utf8();
                if is_ident_start(ch) {
                    let start = i;
                    i += len;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().expect("char boundary");
                        if is_ident_continue(c) {
                            i += c.len_utf8();
                        } else if c == '.' {
                            let next = text[i + 1..].chars().next();
                            if next.is_some_and(is_ident_start) {
                                i += 1;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    self.emit_ident(&text[start..i], f);
                } else if ch.is_alphanumeric() {
                    let start = i;
                    i += len;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().expect("char boundary");
                        if c.is_alphanumeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    let mut lower = String::new();
                    for c in text[start..i].chars() {
                        lower.extend(c.to_lowercase());
                    }
                    self.emit_maybe_stop(&lower, f);
                } else {
                    i += len;
                }
            }
        }
    }

    /// Zero-allocation stack-buffer analyzer for ASCII identifiers <= 256 bytes.
    fn emit_ascii_ident(&self, raw: &[u8], f: &mut impl FnMut(&str)) {
        let mut buf = [0u8; 256];
        let n = raw.len();
        for (dst, &src) in buf[..n].iter_mut().zip(raw) {
            *dst = src.to_ascii_lowercase();
        }
        let full = std::str::from_utf8(&buf[..n]).expect("ascii");
        if !full.is_empty() && !(self.remove_stopwords && is_stopword(full)) {
            f(full);
        }

        let mut d_start = 0usize;
        while d_start <= n {
            let d_end = raw[d_start..]
                .iter()
                .position(|&b| b == b'.')
                .map_or(n, |p| d_start + p);
            if d_end > d_start {
                let dotted_lower = std::str::from_utf8(&buf[d_start..d_end]).expect("ascii");
                if dotted_lower != full {
                    self.emit_maybe_stop(dotted_lower, f);
                }
                let mut s_start = d_start;
                while s_start <= d_end {
                    let s_end = raw[s_start..d_end]
                        .iter()
                        .position(|&b| b == b'_')
                        .map_or(d_end, |p| s_start + p);
                    if s_end > s_start {
                        let snake_lower = std::str::from_utf8(&buf[s_start..s_end]).expect("ascii");
                        if snake_lower != full && snake_lower != dotted_lower {
                            self.emit_maybe_stop(snake_lower, f);
                        }
                        let mut p_start = s_start;
                        for idx in (s_start + 1)..s_end {
                            let prev = raw[idx - 1];
                            let curr = raw[idx];
                            let next = (idx + 1 < s_end).then(|| raw[idx + 1]);
                            let split = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
                                || (prev.is_ascii_uppercase()
                                    && curr.is_ascii_uppercase()
                                    && next.is_some_and(|c| c.is_ascii_lowercase()))
                                || (prev.is_ascii_alphabetic() && curr.is_ascii_digit())
                                || (prev.is_ascii_digit() && curr.is_ascii_alphabetic());
                            if split {
                                let part =
                                    std::str::from_utf8(&buf[p_start..idx]).expect("ascii");
                                if part != snake_lower && part != full && part != dotted_lower {
                                    self.emit_maybe_stop(part, f);
                                }
                                p_start = idx;
                            }
                        }
                        let part = std::str::from_utf8(&buf[p_start..s_end]).expect("ascii");
                        if part != snake_lower && part != full && part != dotted_lower {
                            self.emit_maybe_stop(part, f);
                        }
                    }
                    s_start = s_end + 1;
                }
            }
            d_start = d_end + 1;
        }
    }

    fn emit_ident(&self, span: &str, f: &mut impl FnMut(&str)) {
        let full = span.to_lowercase();
        // Never drop the original identifier: exact-name BM25 depends on it.
        // The one exception is a stopword (`the`, `to`): prose words in
        // comments and docs reach here as single-segment identifiers, and a
        // compound identifier can never equal a stopword.
        if !full.is_empty() && !(self.remove_stopwords && is_stopword(&full)) {
            f(&full);
        }
        for dotted in span.split('.') {
            if dotted.is_empty() {
                continue;
            }
            let dotted_lower = dotted.to_lowercase();
            if dotted_lower != full {
                self.emit_maybe_stop(&dotted_lower, f);
            }
            for snake in dotted.split('_') {
                if snake.is_empty() {
                    continue;
                }
                let snake_lower = snake.to_lowercase();
                if snake_lower != full && snake_lower != dotted_lower {
                    self.emit_maybe_stop(&snake_lower, f);
                }
                for part in camel_parts(snake) {
                    if part != snake_lower && part != full && part != dotted_lower {
                        self.emit_maybe_stop(&part, f);
                    }
                }
            }
        }
    }

    fn emit_maybe_stop(&self, token: &str, f: &mut impl FnMut(&str)) {
        if token.is_empty() {
            return;
        }
        if self.remove_stopwords && is_stopword(token) {
            return;
        }
        f(token);
    }
}

#[inline(always)]
fn is_stopword(token: &str) -> bool {
    (1..=5).contains(&token.len()) && STOPWORDS.binary_search(&token).is_ok()
}

fn is_ident_start(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_'
}

fn is_ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Split an underscore-free identifier on camelCase / PascalCase / digits.
/// `XMLHttpRequest` -> ["xml", "http", "request"].
fn camel_parts(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next = chars.get(i + 1).copied();
        let split = (prev.is_lowercase() && curr.is_uppercase())
            || (prev.is_uppercase()
                && curr.is_uppercase()
                && next.is_some_and(|n| n.is_lowercase()))
            || (prev.is_alphabetic() && curr.is_ascii_digit())
            || (prev.is_ascii_digit() && curr.is_alphabetic());
        if split {
            parts.push(chars[start..i].iter().collect::<String>().to_lowercase());
            start = i;
        }
    }
    parts.push(chars[start..].iter().collect::<String>().to_lowercase());
    parts
}

/// NEON classification of one all-ASCII 16-byte chunk.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// For an all-ASCII chunk, returns the lowercased bytes and a nibble
    /// mask (nibble j = 0xF iff byte j is ASCII alphanumeric). Returns None
    /// if the chunk contains any non-ASCII byte.
    #[inline]
    pub fn classify16(chunk: &[u8; 16]) -> Option<([u8; 16], u64)> {
        // SAFETY: NEON is baseline on aarch64 (guaranteed by the cfg);
        // loads/stores use 16-byte buffers of exactly the right size.
        unsafe {
            let v = vld1q_u8(chunk.as_ptr());
            if vmaxvq_u8(v) >= 0x80 {
                return None;
            }
            let lower = vorrq_u8(v, vdupq_n_u8(0x20));
            let alpha = vandq_u8(
                vcgeq_u8(lower, vdupq_n_u8(b'a')),
                vcleq_u8(lower, vdupq_n_u8(b'z')),
            );
            let digit = vandq_u8(vcgeq_u8(v, vdupq_n_u8(b'0')), vcleq_u8(v, vdupq_n_u8(b'9')));
            let alnum = vorrq_u8(alpha, digit);
            // Lowercase only the letters; digits and punctuation unchanged.
            let lowered_v = vbslq_u8(alpha, lower, v);
            let mut lowered = [0u8; 16];
            vst1q_u8(lowered.as_mut_ptr(), lowered_v);
            // Narrowing shift folds each byte's 0xFF/0x00 into a nibble of
            // a single u64 mask (the classic aarch64 movemask substitute).
            let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(alnum));
            let mask = vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles));
            Some((lowered, mask))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowercases_and_splits_on_non_alphanumeric() {
        let tok = Tokenizer::new(false);
        assert_eq!(
            tok.tokenize("Cheap PIZZA, in Montreal!"),
            vec!["cheap", "pizza", "in", "montreal"]
        );
    }

    #[test]
    fn removes_empty_tokens() {
        let tok = Tokenizer::new(false);
        assert_eq!(
            tok.tokenize("  --  hello   world -- "),
            vec!["hello", "world"]
        );
        assert!(tok.tokenize("...!!!").is_empty());
        assert!(tok.tokenize("").is_empty());
    }

    #[test]
    fn keeps_digits() {
        let tok = Tokenizer::new(false);
        assert_eq!(tok.tokenize("route 66 rocks"), vec!["route", "66", "rocks"]);
    }

    #[test]
    fn unicode_aware() {
        let tok = Tokenizer::new(false);
        assert_eq!(
            tok.tokenize("Crème Brûlée à Montréal"),
            vec!["crème", "brûlée", "à", "montréal"]
        );
    }

    /// The NEON fast path must produce byte-identical token streams to a
    /// pure scalar reference, across ASCII, Unicode, and boundary cases.
    #[test]
    fn vectorized_path_matches_scalar_reference() {
        let scalar_tokenize = |text: &str| -> Vec<String> {
            // Reference implementation: per-char, no chunking.
            let mut out = Vec::new();
            let mut token = String::new();
            for ch in text.chars() {
                if ch.is_alphanumeric() {
                    if ch.is_ascii() {
                        token.push(ch.to_ascii_lowercase());
                    } else {
                        token.extend(ch.to_lowercase());
                    }
                } else if !token.is_empty() {
                    out.push(std::mem::take(&mut token));
                }
            }
            if !token.is_empty() {
                out.push(token);
            }
            out
        };

        let tok = Tokenizer::new(false);
        let mut state = 0xfeedu64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let alphabet: Vec<char> =
            "aZ9 .,-_\u{e9}\u{4e2d}\u{1f600}\t\nABCxyz0123!?'\"\u{130}\u{df}|/"
                .chars()
                .collect();
        for _ in 0..500 {
            let len = (next() % 64) as usize;
            let text: String = (0..len)
                .map(|_| alphabet[next() as usize % alphabet.len()])
                .collect();
            assert_eq!(
                tok.tokenize(&text),
                scalar_tokenize(&text),
                "text: {text:?}"
            );
        }
        // Long pure-ASCII and mixed strings exercise full 16-byte chunks.
        let long = "The Quick Brown Fox Jumps Over 13 Lazy Dogs! ".repeat(20);
        assert_eq!(tok.tokenize(&long), scalar_tokenize(&long));
        let mixed =
            "caf\u{e9} r\u{e9}sum\u{e9}s 12345 ABCDEFGHIJKLMNOPQRSTUVWXYZ \u{4e2d}\u{6587} test"
                .repeat(8);
        assert_eq!(tok.tokenize(&mixed), scalar_tokenize(&mixed));
    }

    #[test]
    fn removes_stopwords_when_enabled() {
        let tok = Tokenizer::new(true);
        assert_eq!(
            tok.tokenize("the best pizza in the city"),
            vec!["best", "pizza", "city"]
        );
    }

    fn code_tok(stop: bool) -> Tokenizer {
        Tokenizer::new(stop).code(true)
    }

    #[test]
    fn camel_case_keeps_full_identifier_and_parts() {
        let tok = code_tok(false);
        let tokens = tok.tokenize("getUserByOrganizationId");
        assert!(
            tokens.contains(&"getuserbyorganizationid".into()),
            "{tokens:?}"
        );
        for part in ["get", "user", "by", "organization", "id"] {
            assert!(tokens.contains(&part.to_string()), "missing {part} in {tokens:?}");
        }
    }

    #[test]
    fn snake_case_keeps_full_identifier_and_parts() {
        let tok = code_tok(false);
        let tokens = tok.tokenize("get_user_by_organization_id");
        assert!(tokens.contains(&"get_user_by_organization_id".into()));
        for part in ["get", "user", "by", "organization", "id"] {
            assert!(tokens.contains(&part.to_string()), "missing {part} in {tokens:?}");
        }
    }

    #[test]
    fn screaming_snake_and_pascal_and_dotted_paths() {
        let tok = code_tok(false);
        let scream = tok.tokenize("GET_USER_BY_ORGANIZATION_ID");
        assert!(scream.contains(&"get_user_by_organization_id".into()));
        assert!(scream.contains(&"organization".into()));

        let pascal = tok.tokenize("UserService");
        assert!(pascal.contains(&"userservice".into()));
        assert!(pascal.contains(&"user".into()));
        assert!(pascal.contains(&"service".into()));

        let dotted = tok.tokenize("std.collections.HashMap");
        assert!(dotted.contains(&"std.collections.hashmap".into()));
        assert!(dotted.contains(&"std".into()));
        assert!(dotted.contains(&"collections".into()));
        assert!(dotted.contains(&"hashmap".into()));
        assert!(dotted.contains(&"hash".into()));
        assert!(dotted.contains(&"map".into()));
    }

    #[test]
    fn acronym_split_xml_http_request() {
        let tok = code_tok(false);
        let tokens = tok.tokenize("XMLHttpRequest");
        assert!(tokens.contains(&"xmlhttprequest".into()));
        assert!(tokens.contains(&"xml".into()));
        assert!(tokens.contains(&"http".into()));
        assert!(tokens.contains(&"request".into()));
    }

    #[test]
    fn code_mode_does_not_drop_full_identifier_stopword_parts() {
        // "by" is a stopword; the full identifier must still be indexed.
        let tok = code_tok(true);
        let tokens = tok.tokenize("getUserByOrganizationId");
        assert!(tokens.contains(&"getuserbyorganizationid".into()));
        assert!(!tokens.contains(&"by".into()));
        assert!(tokens.contains(&"user".into()));
    }

    #[test]
    fn default_tokenizer_still_splits_on_underscores() {
        let tok = Tokenizer::new(false);
        assert_eq!(
            tok.tokenize("get_user_id"),
            vec!["get", "user", "id"]
        );
        assert!(!tok.tokenize("get_user_id").contains(&"get_user_id".into()));
    }

    #[test]
    fn camel_parts_helper() {
        assert_eq!(
            camel_parts("getUserByOrganizationId"),
            vec!["get", "user", "by", "organization", "id"]
        );
        assert_eq!(
            camel_parts("HTTPSConnection"),
            vec!["https", "connection"]
        );
        assert_eq!(camel_parts("utf8Parser"), vec!["utf", "8", "parser"]);
    }

    #[test]
    fn code_mode_ascii_fast_path_matches_unicode_reference() {
        fn ref_emit_ident(tok: &Tokenizer, span: &str, out: &mut Vec<String>) {
            tok.emit_ident(span, &mut |t| out.push(t.to_owned()));
        }
        fn ref_code_tokenize(tok: &Tokenizer, text: &str) -> Vec<String> {
            let mut out = Vec::new();
            let bytes = text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let ch = text[i..].chars().next().unwrap();
                let len = ch.len_utf8();
                if is_ident_start(ch) {
                    let start = i;
                    i += len;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if is_ident_continue(c) {
                            i += c.len_utf8();
                        } else if c == '.' {
                            let next = text[i + 1..].chars().next();
                            if next.is_some_and(is_ident_start) {
                                i += 1;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    ref_emit_ident(tok, &text[start..i], &mut out);
                } else if ch.is_alphanumeric() {
                    let start = i;
                    i += len;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphanumeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    let mut lower = String::new();
                    for c in text[start..i].chars() {
                        lower.extend(c.to_lowercase());
                    }
                    tok.emit_maybe_stop(&lower, &mut |t| out.push(t.to_owned()));
                } else {
                    i += len;
                }
            }
            out
        }

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let alphabet: Vec<char> =
            "aAbBcC_012.() /-\t\n\u{e9}\u{3a3}\u{130}\u{df}"
                .chars()
                .collect();

        for stop in [false, true] {
            let tok = code_tok(stop);
            for _ in 0..1000 {
                let len = (next() % 80) as usize;
                let text: String = (0..len)
                    .map(|_| alphabet[next() as usize % alphabet.len()])
                    .collect();
                assert_eq!(tok.tokenize(&text), ref_code_tokenize(&tok, &text));
            }
            let long_ident = format!(
                "{}.{}",
                "getUserByOrganizationId_".repeat(12),
                "HTTPSConnectionPool"
            );
            assert!(long_ident.len() > 300);
            assert_eq!(
                tok.tokenize(&long_ident),
                ref_code_tokenize(&tok, &long_ident)
            );
            assert_eq!(tok.tokenize("ΓΕΣ"), ref_code_tokenize(&tok, "ΓΕΣ"));
        }
    }
}
