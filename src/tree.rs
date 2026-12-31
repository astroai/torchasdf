//! The tree of a file: YAML with the types that PyYAML gives to plain words, because the library asdf uses it.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::{Error, Result};
use saphyr_parser::{Event, Parser, ScalarStyle, Tag};

/// Lists in lists are not deeper than this. Whoever goes through a tree can call themselves for each level.
const DEEPEST: usize = 200;

/// The tags of complex numbers and of constants, without their versions.
pub const COMPLEX: &str = "tag:stsci.edu:asdf/core/complex-";
const CONSTANT: &str = "tag:stsci.edu:asdf/core/constant-";
/// What the tags of YAML itself begin with.
const YAML: &str = "tag:yaml.org,2002:";

/// Tags that the library asdf knows in files of version 1.5.0 of the standard and before, and in no newer one.
const OLD: [&str; 6] = [
    "core/column-1.0.0",
    "core/subclass_metadata-1.0.0",
    "core/table-1.0.0",
    "fits/fits-1.0.0",
    "time/time-1.1.0",
    "unit/quantity-1.1.0",
];

/// The number of a [`Node`] in its [`Tree`].
pub type Id = usize;

/// Something in the tree of a file.
#[derive(Debug, Hash)]
pub struct Node {
    /// What the file says that this is, in full, such as `tag:stsci.edu:asdf/core/ndarray-1.1.0`.
    pub tag: Option<Arc<str>>,
    pub value: Value,
}

#[derive(Debug, Hash)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    /// The digits of a number that does not fit in 64 bits.
    Long(String),
    Float(Float),
    Text(String),
    /// A day or a moment, as it is in the file.
    Time(String),
    List(Vec<Id>),
    Map(Vec<(Id, Id)>),
}

/// A number that can be hashed, to compare two readings of a file.
#[derive(Clone, Copy, Debug)]
pub struct Float(pub f64);

impl std::hash::Hash for Float {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// All nodes. One of them can be at several places, if the file refers to it.
#[derive(Debug, Hash)]
pub struct Tree {
    nodes: Vec<Node>,
    root: Id,
}

impl Default for Tree {
    /// That of a file which has none.
    fn default() -> Tree {
        Tree { nodes: vec![Node { tag: None, value: Value::Null }], root: 0 }
    }
}

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: its tree {what}")))
}

/// A list or a map that has not ended yet.
struct Open {
    id: Id,
    items: Vec<Id>,
    is_map: bool,
    /// How many levels are in what it has so far.
    depth: usize,
}

impl Node {
    pub fn new(value: Value) -> Node {
        Node { tag: None, value }
    }
}

impl Tree {
    /// Read the text between the first line of a file and its blocks.
    pub fn parse(text: &str) -> Result<Tree> {
        let mut nodes: Vec<Node> = vec![];
        let mut depths: Vec<usize> = vec![];
        let mut anchors = HashMap::new();
        let mut tags = HashMap::new();
        let mut open: Vec<Open> = vec![];
        let mut root = None;
        for event in Parser::new_from_str(text) {
            let event = match event {
                Ok((event, _)) => event,
                Err(error) => return damaged(format_args!("is no YAML: {error}")),
            };
            let done = match event {
                Event::Scalar(text, style, anchor, tag) => {
                    let is_key = open.last().is_some_and(|one| one.is_map && one.items.len().is_multiple_of(2));
                    if is_key && text == "<<" && style == ScalarStyle::Plain {
                        return Err(Error::Unsupported("the tree of this file merges maps with <<".into()));
                    }
                    let value = scalar(&text, style == ScalarStyle::Plain, tag.as_deref());
                    nodes.push(Node { tag: name_of(tag.as_deref(), &mut tags), value });
                    depths.push(0);
                    if anchor > 0 {
                        anchors.insert(anchor, nodes.len() - 1);
                    }
                    nodes.len() - 1
                }
                Event::Alias(anchor) => match anchors.get(&anchor) {
                    Some(&id) if open.iter().all(|one| one.id != id) => id,
                    _ => return damaged("refers to something that is not there, or to what it is in"),
                },
                Event::SequenceStart(anchor, tag) | Event::MappingStart(anchor, tag) if open.len() >= DEEPEST => {
                    let _ = (anchor, tag);
                    return damaged("is too deep");
                }
                Event::SequenceStart(anchor, ref tag) | Event::MappingStart(anchor, ref tag) => {
                    nodes.push(Node { tag: name_of(tag.as_deref(), &mut tags), value: Value::Null });
                    depths.push(0);
                    let id = nodes.len() - 1;
                    if anchor > 0 {
                        anchors.insert(anchor, id);
                    }
                    let is_map = matches!(event, Event::MappingStart(..));
                    open.push(Open { id, items: vec![], is_map, depth: 0 });
                    continue;
                }
                Event::SequenceEnd | Event::MappingEnd => {
                    let Some(one) = open.pop() else { return damaged("has an end without a beginning") };
                    if one.depth + open.len() >= DEEPEST {
                        return damaged("is too deep");
                    }
                    depths[one.id] = one.depth + 1;
                    nodes[one.id].value = match one.is_map {
                        true => Value::Map(pairs(&nodes, &one.items)?),
                        false => Value::List(one.items),
                    };
                    one.id
                }
                Event::DocumentStart(_) if root.is_some() => return damaged("has more than one document"),
                _ => continue,
            };
            match open.last_mut() {
                Some(one) => {
                    one.depth = one.depth.max(depths[done]);
                    one.items.push(done);
                }
                None => root = Some(done),
            }
        }
        let Some(root) = root else { return Ok(Tree::default()) };
        Ok(Tree { nodes, root })
    }

    pub fn root(&self) -> Id {
        self.root
    }

    pub fn node(&self, id: Id) -> &Node {
        &self.nodes[id]
    }

    /// Put something into the tree, which is nowhere in it until a list or a map has its number. What a list or a map
    /// has is there before it, so nothing can be in itself.
    ///
    /// # Panics
    /// If a list or a map has something that is not there.
    pub fn add(&mut self, node: Node) -> Id {
        let count = self.nodes.len();
        let is_there = match &node.value {
            Value::List(items) => items.iter().all(|id| *id < count),
            Value::Map(pairs) => pairs.iter().all(|(key, value)| (*key).max(*value) < count),
            _ => true,
        };
        assert!(is_there, "what is in a list or a map comes first");
        self.nodes.push(node);
        count
    }

    /// Put something in the place of a node. Whoever does this makes sure that nothing is in itself then.
    pub fn set(&mut self, id: Id, node: Node) {
        self.nodes[id] = node;
    }

    /// Whether something in it needs version 1.5.0 of the standard, and not 1.6.0.
    pub fn is_old(&self) -> bool {
        let tags = self.nodes.iter().filter_map(|node| node.tag.as_deref()?.strip_prefix(crate::yaml::STANDARD));
        tags.into_iter().any(|tag| OLD.contains(&tag))
    }

    /// Give another tag to everything with this one.
    pub fn rename(&mut self, tag: &str, new: &str) {
        let new: Arc<str> = new.into();
        for node in self.nodes.iter_mut().filter(|node| node.tag.as_deref() == Some(tag)) {
            node.tag = Some(new.clone());
        }
    }

    /// Add a text.
    pub fn add_text(&mut self, text: &str) -> Id {
        self.add(Node::new(Value::Text(text.into())))
    }

    /// Add a map with texts as keys.
    pub fn add_map(&mut self, tag: Option<&str>, pairs: Vec<(&str, Id)>) -> Id {
        let pairs = pairs.into_iter().map(|(name, value)| (self.add_text(name), value)).collect();
        self.add(Node { tag: tag.map(Arc::from), value: Value::Map(pairs) })
    }

    /// Add a list of whole numbers.
    pub fn add_ints(&mut self, numbers: impl IntoIterator<Item = i64>) -> Id {
        let items = numbers.into_iter().map(|number| self.add(Node::new(Value::Int(number)))).collect();
        self.add(Node::new(Value::List(items)))
    }

    pub fn set_root(&mut self, id: Id) {
        self.root = id;
    }

    /// Whether this is a text that stands for a complex number.
    pub fn is_complex(&self, id: Id) -> bool {
        let Node { tag, value } = self.node(id);
        matches!(value, Value::Text(_)) && tag.as_deref().is_some_and(|tag| tag.starts_with(COMPLEX))
    }

    /// How many nodes there are.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether there is nothing in it. A tree always has a root.
    pub fn is_empty(&self) -> bool {
        matches!(self.nodes[self.root].value, Value::Null)
    }

    /// What a map has under a name.
    pub fn get(&self, id: Id, name: &str) -> Option<Id> {
        let Value::Map(pairs) = &self.node(id).value else { return None };
        let has_name = |key: Id| matches!(&self.node(key).value, Value::Text(text) if text == name);
        pairs.iter().find(|(key, _)| has_name(*key)).map(|(_, value)| *value)
    }

    /// The node at a path such as `roman/data`, see [`Tree::names`].
    pub fn find(&self, path: &str) -> Option<Id> {
        self.follow(&self.names(path)?)
    }

    /// The names on the way from the root to something at a path such as `roman/data`. An item of a list has its number
    /// as a name. A name can have slashes in itself, and then the shortest one counts.
    pub fn names(&self, path: &str) -> Option<Vec<String>> {
        let mut names = vec![];
        let (mut at, mut rest) = (self.root, Some(path).filter(|path| !path.is_empty()));
        while let Some(path) = rest {
            let ends = path.match_indices('/').map(|(i, _)| i).chain([path.len()]);
            let found = ends.filter_map(|end| Some((end, self.child(at, &path[..end])?))).next();
            let (end, id) = match found {
                Some(found) => found,
                // A slash at the end.
                None if path.is_empty() => break,
                None => return None,
            };
            names.push(path[..end].to_owned());
            at = id;
            rest = path.get(end + 1..);
        }
        Some(names)
    }

    /// What is there if one goes on from the root to each of these names.
    pub fn follow(&self, names: &[String]) -> Option<Id> {
        names.iter().try_fold(self.root, |at, name| self.child(at, name))
    }

    /// The item with this name, or with this number in a list.
    pub fn child(&self, id: Id, name: &str) -> Option<Id> {
        match &self.node(id).value {
            Value::List(items) => items.get(name.parse::<usize>().ok()?).copied(),
            Value::Map(pairs) => pairs.iter().find(|(key, _)| self.name(*key) == name).map(|(_, value)| *value),
            _ => None,
        }
    }

    /// Keys and values, or nothing if this is no map.
    pub fn pairs(&self, id: Id) -> &[(Id, Id)] {
        match &self.node(id).value {
            Value::Map(pairs) => pairs,
            _ => &[],
        }
    }

    /// What a path calls the item under this key.
    pub fn name(&self, key: Id) -> Cow<'_, str> {
        match &self.node(key).value {
            Value::Text(text) | Value::Long(text) | Value::Time(text) => text.into(),
            Value::Int(number) => number.to_string().into(),
            Value::Bool(value) => value.to_string().into(),
            Value::Float(number) => number.0.to_string().into(),
            Value::Null | Value::List(_) | Value::Map(_) => "null".into(),
        }
    }

    /// The number, if it is a whole one.
    pub fn int(&self, id: Id) -> Option<i64> {
        match self.node(id).value {
            Value::Int(number) => Some(number),
            _ => None,
        }
    }

    pub fn text(&self, id: Id) -> Option<&str> {
        match &self.node(id).value {
            Value::Text(text) => Some(text),
            _ => None,
        }
    }

    pub fn list(&self, id: Id) -> Option<&[Id]> {
        match &self.node(id).value {
            Value::List(items) => Some(items),
            _ => None,
        }
    }
}

/// Keys and values of a map. If a key comes twice, its last value counts, as in PyYAML.
fn pairs(nodes: &[Node], items: &[Id]) -> Result<Vec<(Id, Id)>> {
    let mut places: HashMap<&str, usize> = HashMap::new();
    let mut pairs: Vec<(Id, Id)> = Vec::with_capacity(items.len() / 2);
    for pair in items.as_chunks::<2>().0 {
        let [key, value] = *pair;
        match &nodes[key].value {
            Value::Text(name) => {
                if let Some(&place) = places.get(name.as_str()) {
                    pairs[place].1 = value;
                    continue;
                }
                places.insert(name, pairs.len());
            }
            Value::List(_) | Value::Map(_) => return damaged("has a list or a map as a key"),
            _ => {}
        }
        pairs.push((key, value));
    }
    Ok(pairs)
}

fn name_of(tag: Option<&Tag>, known: &mut HashMap<String, Arc<str>>) -> Option<Arc<str>> {
    let tag = tag?;
    let name = format!("{}{}", tag.handle, tag.suffix);
    // A lone `!` says only that this is no plain word, and the value has the usual types already.
    let usual = ["str", "int", "float", "bool", "null", "timestamp", "seq", "map"];
    if name == "!" || name.strip_prefix(YAML).is_some_and(|name| usual.contains(&name)) {
        return None;
    }
    Some(known.entry(name).or_insert_with_key(|name| name.as_str().into()).clone())
}

/// A value from its text. Only words without quotes can be anything but a text.
fn scalar(text: &str, is_plain: bool, tag: Option<&Tag>) -> Value {
    let kind = tag.map(|tag| format!("{}{}", tag.handle, tag.suffix));
    // PyYAML writes days in brackets as `! '2026-01-01'`, and reads that as the word without quotes.
    if kind.as_deref() == Some("!") {
        return plain(text);
    }
    match kind.as_deref().map(|kind| kind.strip_prefix(YAML)) {
        // `!!float 1`
        Some(Some("float")) => match plain(text) {
            Value::Int(number) => Value::Float(Float(number as f64)),
            other => other,
        },
        Some(Some("int" | "bool" | "null" | "timestamp")) => plain(text),
        None if is_plain => plain(text),
        // A constant is whatever it would be without its tag.
        Some(None) if is_plain && kind.as_deref().is_some_and(|kind| kind.starts_with(CONSTANT)) => plain(text),
        // Something with a tag of its own is whatever its reader makes of the text.
        _ => Value::Text(text.into()),
    }
}

/// The two parts of a complex number, such as `(1.5-2j)`. The imaginary unit can also be an `i`.
pub fn complex(text: &str) -> Option<[f64; 2]> {
    let text = text.trim();
    let text = text.strip_prefix('(').map_or(Some(text), |text| text.strip_suffix(')'))?.trim();
    let number = |text: &str| text.parse::<f64>().ok();
    let Some(front) = text.strip_suffix(['i', 'j', 'I', 'J']) else { return Some([number(text)?, 0.0]) };
    // The last sign that belongs to no power is where the imaginary part begins.
    let signs = front.char_indices().filter(|(_, c)| matches!(c, '+' | '-'));
    let split = signs.filter(|(i, _)| !front[..*i].ends_with(['e', 'E'])).map(|(i, _)| i).next_back().unwrap_or(0);
    let (real, imaginary) = front.split_at(split);
    let real = if real.is_empty() { 0.0 } else { number(real)? };
    let imaginary = match imaginary {
        "" | "+" => 1.0,
        "-" => -1.0,
        _ => number(imaginary)?,
    };
    Some([real, imaginary])
}

/// The text for a complex number, as the schema of the standard has it.
pub fn complex_text([real, imaginary]: [f64; 2]) -> String {
    // Some NaNs have a minus, which Rust does not write.
    let sign = if imaginary.is_sign_negative() && !imaginary.is_nan() { "" } else { "+" };
    format!("{real:?}{sign}{imaginary:?}j").replace("NaN", "nan")
}

/// What a word without quotes is in YAML 1.1, as PyYAML understands it.
pub(crate) fn plain(text: &str) -> Value {
    match text {
        "" | "~" | "null" | "Null" | "NULL" => return Value::Null,
        "yes" | "Yes" | "YES" | "true" | "True" | "TRUE" | "on" | "On" | "ON" => return Value::Bool(true),
        "no" | "No" | "NO" | "false" | "False" | "FALSE" | "off" | "Off" | "OFF" => return Value::Bool(false),
        ".nan" | ".NaN" | ".NAN" => return Value::Float(Float(f64::NAN)),
        _ => {}
    }
    if !text.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | '.')) {
        return Value::Text(text.into());
    }
    let (sign, digits) = match text.as_bytes()[0] {
        b'-' => (-1.0, &text[1..]),
        b'+' => (1.0, &text[1..]),
        _ => (1.0, text),
    };
    if matches!(digits, ".inf" | ".Inf" | ".INF") {
        return Value::Float(Float(sign * f64::INFINITY));
    }
    if let Some(value) = whole(sign < 0.0, digits).or_else(|| real(sign, digits, sign < 0.0 || text.starts_with('+'))) {
        return value;
    }
    if is_time(text) { Value::Time(text.into()) } else { Value::Text(text.into()) }
}

fn whole(is_negative: bool, digits: &str) -> Option<Value> {
    let bytes = digits.as_bytes();
    let all = |rest: &str, is_digit: fn(u8) -> bool| {
        !rest.is_empty() && rest.bytes().all(|byte| byte == b'_' || is_digit(byte)) && rest.bytes().any(is_digit)
    };
    let (radix, rest) = match bytes {
        [b'0'] => (10, digits),
        [b'0', b'b', ..] => (2, &digits[2..]),
        [b'0', b'x', ..] => (16, &digits[2..]),
        [b'0', _, ..] => (8, digits),
        [b'1'..=b'9', ..] => (10, digits),
        _ => return None,
    };
    let is_digit: fn(u8) -> bool = match radix {
        2 => |byte| matches!(byte, b'0' | b'1'),
        8 => |byte| matches!(byte, b'0'..=b'7'),
        16 => |byte| byte.is_ascii_hexdigit(),
        _ => |byte| byte.is_ascii_digit(),
    };
    let (total, is_long) = if radix == 10 && rest.contains(':') {
        // Hours, minutes and seconds.
        let mut total = 0i128;
        for (i, part) in rest.split(':').enumerate() {
            let part = if i == 0 { part.replace('_', "") } else { part.to_owned() };
            let is_part = part.bytes().all(|byte| byte.is_ascii_digit()) && !part.is_empty();
            if !is_part || i > 0 && (part.len() > 2 || part.parse::<u8>().is_ok_and(|part| part > 59)) {
                return None;
            }
            total = total.checked_mul(60)?.checked_add(part.parse().ok()?)?;
        }
        (total, false)
    } else {
        if !all(rest, is_digit) {
            return None;
        }
        let rest: String = rest.chars().filter(|c| *c != '_').collect();
        match i128::from_str_radix(&rest, radix) {
            Ok(total) => (total, false),
            Err(_) if radix == 10 => {
                return Some(Value::Long(format!("{}{rest}", if is_negative { "-" } else { "" })));
            }
            Err(_) => (0, true),
        }
    };
    if is_long {
        return None;
    }
    let total = if is_negative { -total } else { total };
    Some(i64::try_from(total).map_or_else(|_| Value::Long(total.to_string()), Value::Int))
}

/// A number with a point. `1e5` has none, so it is a text in YAML 1.1.
fn real(sign: f64, digits: &str, has_sign: bool) -> Option<Value> {
    let (front, back) = digits.split_once('.')?;
    let is_number = |text: &str| text.bytes().all(|byte| byte.is_ascii_digit() || byte == b'_');
    if front.contains(':') {
        // Degrees, minutes and seconds.
        let mut total = 0.0;
        let parts: Vec<&str> = front.split(':').collect();
        for (i, part) in parts.iter().enumerate() {
            let is_last = i + 1 == parts.len();
            let is_right = is_number(part) && part.starts_with(|c: char| c.is_ascii_digit());
            if !is_right || i > 0 && (part.len() > 2 || part.contains('_') || part.parse::<u8>().ok()? > 59) {
                return None;
            }
            let text = if is_last { format!("{part}.{back}") } else { (*part).to_owned() };
            if is_last && !is_number(back) {
                return None;
            }
            total = total * 60.0 + text.replace('_', "").parse::<f64>().ok()?;
        }
        return Some(Value::Float(Float(sign * total)));
    }
    let (fraction, power) = match back.find(['e', 'E']) {
        Some(at) => (&back[..at], Some(&back[at + 1..])),
        None => (back, None),
    };
    let has_digits = match front {
        "" => !has_sign && fraction.starts_with(|c: char| c.is_ascii_digit()),
        _ => front.starts_with(|c: char| c.is_ascii_digit()),
    };
    let is_power = power.is_none_or(|power| {
        let rest = power.strip_prefix(['-', '+']);
        rest.is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit()))
    });
    if !has_digits || !is_number(front) || !is_number(fraction) || !is_power {
        return None;
    }
    let number: f64 = digits.replace('_', "").parse().ok()?;
    Some(Value::Float(Float(sign * number)))
}

/// `2026-12-05`, or with a time behind it.
pub fn is_time(text: &str) -> bool {
    let digits = |text: &mut &str, least: usize, most: usize| {
        let count = text.bytes().take(most).take_while(u8::is_ascii_digit).count();
        *text = &text[count..];
        count >= least
    };
    let is = |text: &mut &str, what: char| {
        let rest = text.strip_prefix(what);
        *text = rest.unwrap_or(text);
        rest.is_some()
    };
    let mut rest = text;
    let is_day = digits(&mut rest, 4, 4) && is(&mut rest, '-');
    let before = rest.len();
    if !(is_day && digits(&mut rest, 1, 2) && is(&mut rest, '-') && digits(&mut rest, 1, 2)) {
        return false;
    }
    if rest.is_empty() {
        return before == 5;
    }
    let blanks = rest.trim_start_matches([' ', '\t']);
    if !is(&mut rest, 'T') && !is(&mut rest, 't') {
        if blanks.len() == rest.len() {
            return false;
        }
        rest = blanks;
    }
    let is_clock = digits(&mut rest, 1, 2)
        && is(&mut rest, ':')
        && digits(&mut rest, 2, 2)
        && is(&mut rest, ':')
        && digits(&mut rest, 2, 2);
    if !is_clock {
        return false;
    }
    if is(&mut rest, '.') {
        digits(&mut rest, 0, usize::MAX);
    }
    rest = rest.trim_start_matches([' ', '\t']);
    if is(&mut rest, 'Z') || rest.is_empty() {
        return rest.is_empty();
    }
    (is(&mut rest, '-') || is(&mut rest, '+'))
        && digits(&mut rest, 1, 2)
        && (rest.is_empty() || is(&mut rest, ':') && digits(&mut rest, 2, 2) && rest.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_can_refer_to_what_it_had_before_and_not_to_what_is_around_it() {
        let tree = Tree::parse("a: &x [1, 2]\nb: *x\n").unwrap();
        assert_eq!(tree.get(tree.root(), "a"), tree.get(tree.root(), "b"));
        assert!(Tree::parse("a: &x [1, *x]").is_err());
        assert!(Tree::parse("a: *x").is_err());
    }

    #[test]
    fn depth_has_an_end_also_through_references() {
        assert!(Tree::parse(&"[".repeat(100_000)).is_err());
        assert!(Tree::parse(&format!("{}{}", "[".repeat(150), "]".repeat(150))).is_ok());
        let mut text = String::from("a0: &a0 [1]\n");
        for i in 1..400 {
            text += &format!("a{i}: &a{i} [*a{}]\n", i - 1);
        }
        assert!(Tree::parse(&text).is_err());
    }

    #[test]
    fn complex_numbers() {
        let same = |text: &str, real: f64, imaginary: f64| {
            let found = complex(text).unwrap_or_else(|| panic!("{text} is a number"));
            assert_eq!(found.map(f64::to_bits), [real, imaginary].map(f64::to_bits), "{text}");
        };
        same("1.5-2j", 1.5, -2.0);
        same("(1e+3+2E-1j)", 1e3, 0.2);
        same(" 3 ", 3.0, 0.0);
        same("-j", 0.0, -1.0);
        same("-2.5i", 0.0, -2.5);
        same("(-0-0j)", -0.0, -0.0);
        same("inf-infj", f64::INFINITY, f64::NEG_INFINITY);
        same("(nan+1J)", f64::NAN, 1.0);
        for number in [0.0, -0.0, 1.5, -1e300, 5e-324, f64::INFINITY] {
            same(&complex_text([number, -number]), number, -number);
        }
        assert_eq!(complex_text([1.0, -0.5]), "1.0-0.5j");
        assert!(
            complex(&complex_text([f64::NAN, -f64::NAN])).is_some_and(|parts| parts.iter().all(|part| part.is_nan()))
        );
        for wrong in ["", "j2", "1+", "(1", "1+2", "1+2k", "1 + 2j"] {
            assert_eq!(complex(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn a_key_that_comes_twice_has_its_last_value() {
        let tree = Tree::parse("{a: 1, b: 2, a: 3}").unwrap();
        assert_eq!(tree.int(tree.get(tree.root(), "a").unwrap()), Some(3));
        assert!(Tree::parse("a: {<<: {b: 1}}").is_err());
    }
}
