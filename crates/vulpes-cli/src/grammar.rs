//! Strict JSON grammar for constrained decoding: `JsonGrammar` validates a byte
//! stream incrementally; the decoder masks logits of tokens whose bytes would break
//! the grammar. Accepts exactly RFC 8259 JSON (one root value, trailing whitespace
//! allowed).

#[derive(Clone, Copy, Debug, PartialEq)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    /// Expecting any value.
    Value,
    /// After '[' or ',' in an array: value or ']'.
    ValueOrArrEnd,
    /// After '{': string key or '}'.
    KeyOrObjEnd,
    /// After ',' in an object: string key only.
    Key,
    /// After a key: ':'.
    Colon,
    /// After a value inside an object: ',' or '}'.
    AfterValueObj,
    /// After a value inside an array: ',' or ']'.
    AfterValueArr,
    InString { is_key: bool, esc: bool, uni: u8 },
    InNumber(Num),
    Lit(&'static [u8]),
    Done,
}

#[derive(Clone, Debug)]
pub struct JsonGrammar {
    mode: Mode,
    stack: Vec<u8>, // b'O' or b'A'
    /// If set, the root value must be a JSON object (the model is forced to start with '{').
    root_object: bool,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammar {
    pub fn new() -> Self {
        Self { mode: Mode::Value, stack: Vec::new(), root_object: false }
    }

    /// Like `new`, but the root value must be an object `{...}`.
    pub fn object() -> Self {
        Self { mode: Mode::Value, stack: Vec::new(), root_object: true }
    }

    /// Root value has been fully parsed; only whitespace is allowed afterwards.
    /// A number at the root is complete at end-of-input (no terminating byte needed).
    pub fn accepting(&self) -> bool {
        match self.mode {
            Mode::Done => true,
            Mode::InNumber(Num::Zero | Num::Int | Num::Frac | Num::ExpDigits) => self.stack.is_empty(),
            _ => false,
        }
    }

    fn value_done(&mut self) {
        self.mode = match self.stack.last() {
            None => Mode::Done,
            Some(b'O') => Mode::AfterValueObj,
            _ => Mode::AfterValueArr,
        };
    }

    fn close(&mut self, kind: u8) -> bool {
        if self.stack.last() == Some(&kind) {
            self.stack.pop();
            self.value_done();
            true
        } else {
            false
        }
    }

    fn start_value(&mut self, b: u8) -> Option<bool> {
        match b {
            b'{' => {
                self.stack.push(b'O');
                self.mode = Mode::KeyOrObjEnd;
                Some(true)
            }
            b'[' => {
                self.stack.push(b'A');
                self.mode = Mode::ValueOrArrEnd;
                Some(true)
            }
            b'"' => {
                self.mode = Mode::InString { is_key: false, esc: false, uni: 0 };
                Some(true)
            }
            b'-' => {
                self.mode = Mode::InNumber(Num::Minus);
                Some(true)
            }
            b'0' => {
                self.mode = Mode::InNumber(Num::Zero);
                Some(true)
            }
            b'1'..=b'9' => {
                self.mode = Mode::InNumber(Num::Int);
                Some(true)
            }
            b't' => {
                self.mode = Mode::Lit(b"rue");
                Some(true)
            }
            b'f' => {
                self.mode = Mode::Lit(b"alse");
                Some(true)
            }
            b'n' => {
                self.mode = Mode::Lit(b"ull");
                Some(true)
            }
            _ => None,
        }
    }

    /// Feed one byte. Returns false if the byte breaks the grammar; in that case
    /// the state must be treated as invalid (callers test on a clone).
    pub fn feed(&mut self, b: u8) -> bool {
        match self.mode {
            Mode::Value | Mode::ValueOrArrEnd => {
                if is_ws(b) {
                    return true;
                }
                if self.mode == Mode::ValueOrArrEnd && b == b']' {
                    return self.close(b'A');
                }
                if self.mode == Mode::Value && self.root_object && self.stack.is_empty() && b != b'{' {
                    return false;
                }
                match self.start_value(b) {
                    Some(ok) => ok,
                    None => false,
                }
            }
            Mode::KeyOrObjEnd => {
                if is_ws(b) {
                    return true;
                }
                if b == b'}' {
                    return self.close(b'O');
                }
                if b == b'"' {
                    self.mode = Mode::InString { is_key: true, esc: false, uni: 0 };
                    return true;
                }
                false
            }
            Mode::Key => {
                if is_ws(b) {
                    return true;
                }
                if b == b'"' {
                    self.mode = Mode::InString { is_key: true, esc: false, uni: 0 };
                    return true;
                }
                false
            }
            Mode::Colon => {
                if is_ws(b) {
                    return true;
                }
                if b == b':' {
                    self.mode = Mode::Value;
                    return true;
                }
                false
            }
            Mode::AfterValueObj => {
                if is_ws(b) {
                    return true;
                }
                if b == b',' {
                    self.mode = Mode::Key;
                    return true;
                }
                if b == b'}' {
                    return self.close(b'O');
                }
                false
            }
            Mode::AfterValueArr => {
                if is_ws(b) {
                    return true;
                }
                if b == b',' {
                    self.mode = Mode::Value;
                    return true;
                }
                if b == b']' {
                    return self.close(b'A');
                }
                false
            }
            Mode::InString { is_key, esc, uni } => {
                if uni > 0 {
                    if b.is_ascii_hexdigit() {
                        let left = uni - 1;
                        self.mode = Mode::InString { is_key, esc: false, uni: left };
                        return true;
                    }
                    return false;
                }
                if esc {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.mode = Mode::InString { is_key, esc: false, uni: 0 };
                            true
                        }
                        b'u' => {
                            self.mode = Mode::InString { is_key, esc: false, uni: 4 };
                            true
                        }
                        _ => false,
                    }
                } else {
                    match b {
                        b'"' => {
                            if is_key {
                                self.mode = Mode::Colon;
                            } else {
                                self.value_done();
                            }
                            true
                        }
                        b'\\' => {
                            self.mode = Mode::InString { is_key, esc: true, uni: 0 };
                            true
                        }
                        c if c < 0x20 => false,
                        _ => true,
                    }
                }
            }
            Mode::InNumber(st) => {
                let digit = b.is_ascii_digit();
                let next = match st {
                    Num::Minus => {
                        if b == b'0' {
                            Some(Num::Zero)
                        } else if digit {
                            Some(Num::Int)
                        } else {
                            return false;
                        }
                    }
                    Num::Zero => {
                        if b == b'.' {
                            Some(Num::Dot)
                        } else if b == b'e' || b == b'E' {
                            Some(Num::Exp)
                        } else if digit {
                            return false; // leading zero followed by a digit
                        } else {
                            self.value_done();
                            return self.feed(b);
                        }
                    }
                    Num::Int => {
                        if digit {
                            Some(Num::Int)
                        } else if b == b'.' {
                            Some(Num::Dot)
                        } else if b == b'e' || b == b'E' {
                            Some(Num::Exp)
                        } else {
                            self.value_done();
                            return self.feed(b);
                        }
                    }
                    Num::Dot => {
                        if digit {
                            Some(Num::Frac)
                        } else {
                            return false;
                        }
                    }
                    Num::Frac => {
                        if digit {
                            Some(Num::Frac)
                        } else if b == b'e' || b == b'E' {
                            Some(Num::Exp)
                        } else {
                            self.value_done();
                            return self.feed(b);
                        }
                    }
                    Num::Exp => {
                        if b == b'+' || b == b'-' {
                            Some(Num::ExpSign)
                        } else if digit {
                            Some(Num::ExpDigits)
                        } else {
                            return false;
                        }
                    }
                    Num::ExpSign => {
                        if digit {
                            Some(Num::ExpDigits)
                        } else {
                            return false;
                        }
                    }
                    Num::ExpDigits => {
                        if digit {
                            Some(Num::ExpDigits)
                        } else {
                            self.value_done();
                            return self.feed(b);
                        }
                    }
                };
                match next {
                    Some(ns) => {
                        self.mode = Mode::InNumber(ns);
                        true
                    }
                    None => false,
                }
            }
            Mode::Lit(rest) => {
                if rest.first() == Some(&b) {
                    if rest.len() == 1 {
                        self.value_done();
                    } else {
                        self.mode = Mode::Lit(&rest[1..]);
                    }
                    true
                } else {
                    false
                }
            }
            Mode::Done => is_ws(b),
        }
    }

    /// True if the whole byte string keeps the grammar valid.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        let mut g = self.clone();
        bytes.iter().all(|&b| g.feed(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(s: &str) -> bool {
        let mut g = JsonGrammar::new();
        let ok = s.as_bytes().iter().all(|&b| g.feed(b));
        ok && g.accepting()
    }

    #[test]
    fn accepts_valid_json() {
        assert!(valid("{}"));
        assert!(valid("[]"));
        assert!(valid(" { \"a\" : [ 1 , -2.5e+10 , true , false , null , \"x\\n\\u041f\" ] } \n"));
        assert!(valid("0"));
        assert!(valid("-0.5E-3"));
        assert!(valid("\"Привет\""));
        assert!(valid("[1,2,3]"));
        assert!(valid("{\"a\":{\"b\":{}}}"));
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(!valid(""));
        assert!(!valid("{"));
        assert!(!valid("[1,]"));
        assert!(!valid("{\"a\":1,}"));
        assert!(!valid("{a:1}"));
        assert!(!valid("01"));
        assert!(!valid("1."));
        assert!(!valid("1e"));
        assert!(!valid("-"));
        assert!(!valid("tru"));
        assert!(!valid("truex"));
        assert!(!valid("[1 2]"));
        assert!(!valid("\"abc"));
        assert!(!valid("\"a\nb\""));
        assert!(!valid("{} {}"));
        assert!(!valid("{\"a\":1]"));
        assert!(!valid("[1}"));
        assert!(!valid("\"\\x\""));
    }

    #[test]
    fn incremental_number_end_and_tokens() {
        // A number ends when a structural byte arrives; that byte is reprocessed.
        let mut g = JsonGrammar::new();
        for b in b"[12,34]" {
            assert!(g.feed(*b), "byte {}", *b as char);
        }
        assert!(g.accepting());
        // accepts_bytes does not mutate self
        let g2 = JsonGrammar::new();
        assert!(!g2.accepts_bytes(b"{bad"));
        assert!(g2.accepts_bytes(b"{\"k\":"));
    }
}
