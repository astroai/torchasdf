//! Writes a tree as YAML 1.1, so that PyYAML reads the same from it as we do.

use std::fmt::Write;

use bolide_base::{Error, Result};

use crate::tree::{Id, Tree, Value, base64, plain};

/// What the names of tags in the standard begin with. The file has `!` for it.
pub const STANDARD: &str = "tag:stsci.edu:asdf/";
/// A line of a list in brackets goes on in the next one from here on.
const WIDE: usize = 100;
/// A key that is longer needs a question mark in front of it. YAML allows 1,024 characters.
const LONG_KEY: usize = 500;

/// Everything below the root of a tree, as lines of text. The caller writes what comes in front of it, which is
/// `--- ` at the end of a line that has begun.
pub fn lines(tree: &Tree) -> Result<String> {
    // Whatever is at more than one place gets a name at the first one.
    let mut times = vec![0u32; tree.len()];
    let mut left = vec![tree.root()];
    while let Some(id) = left.pop() {
        times[id] = times[id].saturating_add(1);
        if times[id] == 1 {
            match &tree.node(id).value {
                Value::List(items) => left.extend(items),
                // Keys are written each time.
                Value::Map(pairs) => left.extend(pairs.iter().map(|(_, value)| value)),
                _ => {}
            }
        }
    }
    let (names, flat) = (vec![0; tree.len()], vec![None; tree.len()]);
    let mut text = Text { tree, times, names, count: 0, flat, out: String::new() };
    text.node(tree.root(), 0, false)?;
    if !text.out.ends_with('\n') {
        text.out.push('\n');
    }
    Ok(text.out)
}

struct Text<'a> {
    tree: &'a Tree,
    times: Vec<u32>,
    /// The number in the name of what is at several places, or 0.
    names: Vec<usize>,
    count: usize,
    /// Which lists are known to look better in brackets, or not to.
    flat: Vec<Option<bool>>,
    out: String,
}

impl Text<'_> {
    /// Something behind a key, behind the dash of a list, or behind `---`. Its lines are so far to the right, and the
    /// first of them goes on where the last one ended, if there is nothing in front of it `but_a_dash`.
    fn node(&mut self, id: Id, depth: usize, but_a_dash: bool) -> Result<()> {
        let Some(is_marked) = self.marks(id)? else { return Ok(()) };
        match &self.tree.node(id).value {
            Value::Map(pairs) if !pairs.is_empty() => {
                let mut is_inside = but_a_dash && !is_marked;
                for &(key, value) in pairs {
                    if !std::mem::take(&mut is_inside) {
                        self.line(depth);
                    }
                    self.key(key, depth)?;
                    self.below(value, depth)?;
                }
            }
            Value::List(items) if !items.is_empty() && !self.is_flat(id) => {
                let mut is_inside = but_a_dash && !is_marked;
                for &item in items {
                    if !std::mem::take(&mut is_inside) {
                        self.line(depth);
                    }
                    self.out.push_str("- ");
                    self.node(item, depth + 2, true)?;
                }
            }
            _ => self.flat(id, depth)?,
        }
        Ok(())
    }

    /// Something behind a key.
    fn below(&mut self, id: Id, depth: usize) -> Result<()> {
        self.out.push(' ');
        self.node(id, depth + 2, false)
    }

    /// Begin a line.
    fn line(&mut self, depth: usize) {
        let len = self.out.trim_end_matches(' ').len();
        self.out.truncate(len);
        if !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        self.out.extend(std::iter::repeat_n(' ', depth));
    }

    /// The name of something that is at several places, and its tag. None if the name is all there is to write, and
    /// otherwise whether there was anything.
    fn marks(&mut self, id: Id) -> Result<Option<bool>> {
        let node = self.tree.node(id);
        let is_shared = self.times[id] > 1 && matches!(node.value, Value::List(_) | Value::Map(_));
        if is_shared {
            if self.names[id] > 0 {
                let _ = write!(self.out, "*id{:03}", self.names[id]);
                return Ok(None);
            }
            self.count += 1;
            self.names[id] = self.count;
            let _ = write!(self.out, "&id{:03} ", self.count);
        }
        if let Some(tag) = &node.tag {
            let is_short = tag.strip_prefix(STANDARD).filter(|rest| !rest.is_empty());
            let is_usual = |c: char| c.is_ascii_alphanumeric() || "-_./".contains(c);
            match is_short {
                Some(rest) if rest.chars().all(is_usual) => _ = write!(self.out, "!{rest} "),
                _ if tag.is_empty() => return Err(Error::Argument("a tag needs a name".into())),
                _ => {
                    self.out.push_str("!<");
                    for byte in tag.bytes() {
                        match char::from(byte) {
                            c if is_usual(c) || ":;?@&=+$,~*'()[]".contains(c) => self.out.push(c),
                            _ => _ = write!(self.out, "%{byte:02X}"),
                        }
                    }
                    self.out.push_str("> ");
                }
            }
        }
        Ok(Some(is_shared || node.tag.is_some()))
    }

    fn key(&mut self, id: Id, depth: usize) -> Result<()> {
        let node = self.tree.node(id);
        if !matches!(node.value, Value::Text(_) | Value::Int(_) | Value::Bool(_) | Value::Long(_)) || node.tag.is_some()
        {
            return Err(Error::Argument("the keys of a map are texts, whole numbers, True or False".into()));
        }
        let from = self.out.len();
        self.leaf(id);
        if self.out.len() - from > LONG_KEY {
            self.out.insert_str(from, "? ");
            self.line(depth);
        }
        self.out.push(':');
        Ok(())
    }

    /// Whether this is a list of numbers and words, or of such lists, which looks better in brackets.
    fn is_flat(&mut self, id: Id) -> bool {
        if let Some(known) = self.flat[id] {
            return known;
        }
        // One that is in itself is not.
        self.flat[id] = Some(false);
        let is_flat = match &self.tree.node(id).value {
            Value::List(items) => items.iter().all(|item| self.is_flat(*item)),
            Value::Map(pairs) => pairs.is_empty(),
            _ => true,
        };
        self.flat[id] = Some(is_flat);
        is_flat
    }

    /// Something without lines of its own.
    fn flat(&mut self, id: Id, depth: usize) -> Result<()> {
        match &self.tree.node(id).value {
            Value::List(items) => {
                self.out.push('[');
                for (i, &item) in items.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                        let start = self.out.rfind('\n').map_or(0, |at| at + 1);
                        if self.out.len() - start > WIDE {
                            self.line(depth.max(1));
                        }
                    }
                    if self.marks(item)?.is_some() {
                        self.flat(item, depth)?;
                    }
                }
                self.out.push(']');
            }
            Value::Map(_) => self.out.push_str("{}"),
            _ => self.leaf(id),
        }
        Ok(())
    }

    fn leaf(&mut self, id: Id) {
        let node = self.tree.node(id);
        match &node.value {
            Value::Null => self.out.push_str("null"),
            Value::Bool(value) => self.out.push_str(if *value { "true" } else { "false" }),
            Value::Int(number) => _ = write!(self.out, "{number}"),
            Value::Long(digits) | Value::Time(digits) => self.out.push_str(digits),
            Value::Float(number) => self.out.push_str(&float(number.0)),
            Value::Bytes(bytes) if bytes.is_empty() => self.out.push_str("!!binary ''"),
            Value::Bytes(bytes) => _ = write!(self.out, "!!binary {}", base64(bytes)),
            Value::Text(text) if is_word(text) => self.out.push_str(text),
            Value::Text(text) => quote(text, &mut self.out),
            Value::List(_) | Value::Map(_) => unreachable!("this has lines, or brackets"),
        }
    }
}

/// The shortest digits that give this number again. A number of YAML 1.1 has a point, and a sign in its power.
pub fn float(number: f64) -> String {
    if number.is_nan() {
        return ".nan".into();
    }
    if number.is_infinite() {
        return if number > 0.0 { ".inf".into() } else { "-.inf".into() };
    }
    let text = format!("{number:?}");
    let Some((front, power)) = text.split_once('e') else { return text };
    let point = if front.contains('.') { "" } else { ".0" };
    let sign = if power.starts_with('-') { "" } else { "+" };
    format!("{front}{point}e{sign}{power}")
}

/// Whether this text needs no quotes, wherever it is.
fn is_word(text: &str) -> bool {
    let is_inside = |c: char| c.is_ascii_alphanumeric() || "_-./+()".contains(c);
    text.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '(' || c == '_')
        && !text.ends_with(' ')
        && text.len() <= WIDE
        && text.chars().all(|c| is_inside(c) || c == ' ')
        && matches!(plain(text), Value::Text(_))
}

fn quote(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            // These end a line, or are nothing that anybody can see.
            '\0'..'\x20' | '\x7f'..='\u{a0}' | '\u{2028}' | '\u{2029}' | '\u{feff}' | '\u{fffe}' | '\u{ffff}' => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            _ => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::Node;

    fn same(one: &Tree, a: Id, other: &Tree, b: Id) -> bool {
        let (left, right) = (one.node(a), other.node(b));
        left.tag == right.tag
            && match (&left.value, &right.value) {
                (Value::List(a), Value::List(b)) => {
                    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(one, *a, other, *b))
                }
                (Value::Map(a), Value::Map(b)) => {
                    a.len() == b.len()
                        && a.iter().zip(b).all(|(a, b)| same(one, a.0, other, b.0) && same(one, a.1, other, b.1))
                }
                (Value::Float(a), Value::Float(b)) => a.0.to_bits() == b.0.to_bits() || a.0.is_nan() && b.0.is_nan(),
                (a, b) => format!("{a:?}") == format!("{b:?}"),
            }
    }

    fn there_and_back(tree: &Tree) -> String {
        let text = lines(tree).unwrap();
        let head = "%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n--- ";
        let back = Tree::parse(&format!("{head}{text}...\n")).unwrap_or_else(|error| panic!("{error}\n{text}"));
        assert!(same(tree, tree.root(), &back, back.root()), "{text}");
        assert!(!text.contains("\n..."));
        text
    }

    #[test]
    fn a_tree_looks_as_people_write_it() {
        let text = "%TAG ! tag:stsci.edu:asdf/\n--- !core/asdf-1.1.0\n\
                    a: &x {b: [1, 2.5, [x, '1']], c: []}\nd: [*x, {e: !unit/unit-1.0.0 m, f: !<tag:a.org:g> {h: ~}}]\n\
                    i: [[1], [{j: k}]]\n";
        let text = there_and_back(&Tree::parse(text).unwrap());
        let wanted = "!core/asdf-1.1.0\na: &id001\n  b: [1, 2.5, [x, \"1\"]]\n  c: []\nd:\n  - *id001\n  \
                      - e: !unit/unit-1.0.0 m\n    f: !<tag:a.org:g>\n      h: null\ni:\n  - [1]\n  - - j: k\n";
        assert_eq!(text, wanted);
    }

    #[test]
    fn random_trees_are_the_same_when_they_are_read_again() {
        let mut seed = 7u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        let letters: Vec<char> =
            " :#-?[]{},&*!|>'\"%@`~=<\\/\n\t\r\0\u{1}\u{85}\u{a0}\u{2028}\u{feff}\u{1F600}äZe019._+".chars().collect();
        for _ in 0..3000 {
            let mut tree = Tree::default();
            let mut ids = vec![];
            for _ in 0..1 + below(25) {
                let text: String = (0..below(12)).map(|_| letters[below(letters.len())]).collect();
                let some: Vec<Id> = (0..below(5)).filter_map(|_| ids.get(below(ids.len().max(1))).copied()).collect();
                let value = match below(9) {
                    0 => Value::Int(below(1000) as i64 - 500),
                    1 => Value::Float(crate::tree::Float(f64::from_bits((below(1 << 31) as u64) << 33))),
                    2 => Value::Bool(below(2) == 0),
                    3 => Value::Null,
                    4 | 5 => Value::Text(text),
                    6 => Value::List(some),
                    _ => {
                        let keys = (0..some.len()).map(|i| {
                            let long = "k".repeat(if below(20) == 0 { 2000 } else { 0 });
                            tree.add_text(&format!("{text}{i}{long}"))
                        });
                        let keys: Vec<Id> = keys.collect();
                        Value::Map(keys.into_iter().zip(some).collect())
                    }
                };
                let can_have_tag = matches!(value, Value::Text(_) | Value::List(_) | Value::Map(_));
                let tags = ["tag:stsci.edu:asdf/core/x-1.0.0", "tag:example.org:a", "asdf://b.c/d#e%20 é!"];
                let tag = (can_have_tag && below(3) == 0).then(|| tags[below(3)].into());
                ids.push(tree.add(Node { tag, value }));
            }
            tree.set_root(ids[ids.len() - 1]);
            there_and_back(&tree);
        }
    }

    #[test]
    fn floats() {
        for (number, text) in [(1.0, "1.0"), (1e300, "1.0e+300"), (-1.5e-9, "-1.5e-9"), (0.1, "0.1"), (-0.0, "-0.0")] {
            assert_eq!(float(number), text);
        }
    }
}
