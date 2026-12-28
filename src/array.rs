//! What the tree says about an array.

use bolide_base::{Array, DType, Error, Result};

use crate::blocks::Layout;
use crate::tree::{Id, Tree, Value};

/// Something that a [`Description`] can have many of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Number(DType),
    /// So many bytes, filled up with zeros.
    Ascii(usize),
    /// So many characters of four bytes, filled up with zeros.
    Ucs4(usize),
}

impl Kind {
    pub fn size(self) -> usize {
        match self {
            Kind::Number(dtype) => dtype.size(),
            Kind::Ascii(len) => len,
            Kind::Ucs4(len) => 4 * len,
        }
    }

    /// The bytes that belong together when the order of bytes is another one.
    pub fn word(self) -> usize {
        match self {
            Kind::Number(dtype) => dtype.unit(),
            Kind::Ascii(_) => 1,
            Kind::Ucs4(_) => 4,
        }
    }
}

/// What the elements of an array are.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    One {
        kind: Kind,
        is_big: bool,
    },
    /// Records with named fields.
    Record {
        fields: Vec<Field>,
        size: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Field {
    pub name: String,
    pub of: Type,
    /// An array in each record, if there are any numbers.
    pub shape: Vec<u64>,
    /// Its first byte in the record.
    pub at: usize,
}

impl Type {
    pub fn size(&self) -> usize {
        match self {
            Type::One { kind, .. } => kind.size(),
            Type::Record { size, .. } => *size,
        }
    }
}

/// Where the elements are.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    Block(usize),
    /// In the tree itself.
    Inline(Id),
}

/// An array of a file.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Description {
    pub place: Place,
    pub of: Type,
    pub shape: Vec<u64>,
    /// The byte of the unpacked block at which the first element begins.
    pub offset: u64,
    /// The bytes from one index of each axis to the next one.
    pub strides: Vec<i64>,
    /// The node that says which elements have no value.
    pub mask: Option<Id>,
}

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

/// Whether a node is an array.
pub fn is_array(tree: &Tree, id: Id) -> bool {
    let tag = tree.node(id).tag.as_deref().unwrap_or_default();
    tag.starts_with("tag:stsci.edu:asdf/core/ndarray-")
}

fn is_big(tree: &Tree, id: Id, otherwise: bool) -> Result<bool> {
    match tree.get(id, "byteorder").map(|id| tree.text(id)) {
        None => Ok(otherwise),
        Some(Some("big")) => Ok(true),
        Some(Some("little")) => Ok(false),
        Some(_) => damaged("an array has an unknown order of bytes"),
    }
}

/// `is_big` is the order that counts if a field has none of its own.
fn type_of(tree: &Tree, id: Id, is_big_outside: bool) -> Result<Type> {
    let one = |kind| Ok(Type::One { kind, is_big: is_big_outside });
    if let Some(name) = tree.text(id) {
        let dtype = match name {
            "bool8" => DType::Bool,
            "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64" | "float16" | "float32"
            | "float64" | "complex64" | "complex128" => match DType::named(name) {
                Some(dtype) => dtype,
                None => return Err(Error::Unsupported(format!("no library has numbers of the type {name}"))),
            },
            _ => return Err(Error::Unsupported(format!("this file has an array of the unknown type {name:?}"))),
        };
        return one(Kind::Number(dtype));
    }
    let Some(items) = tree.list(id) else { return damaged("an array has no type") };
    if let [name, len] = items
        && let (Some(name @ ("ascii" | "ucs4")), Some(len)) = (tree.text(*name), tree.int(*len))
    {
        let Some(len) = usize::try_from(len).ok().filter(|len| *len < 1 << 32) else {
            return damaged("an array has texts of an impossible length");
        };
        return one(if name == "ascii" { Kind::Ascii(len) } else { Kind::Ucs4(len) });
    }
    let mut fields: Vec<Field> = Vec::with_capacity(items.len());
    let mut size = 0usize;
    for (i, &item) in items.iter().enumerate() {
        let (of, shape, name) = match tree.get(item, "datatype") {
            Some(of) => {
                let shape = tree.get(item, "shape").map_or(Ok(vec![]), |id| shape_of(tree, id))?;
                let name = tree.get(item, "name").and_then(|id| tree.text(id)).map(str::to_owned);
                (type_of(tree, of, is_big(tree, item, is_big_outside)?)?, shape, name)
            }
            None => (type_of(tree, item, is_big_outside)?, vec![], None),
        };
        let count = product(&shape).and_then(|count| usize::try_from(count).ok());
        let Some(end) = count.and_then(|n| n.checked_mul(of.size())).and_then(|n| size.checked_add(n)) else {
            return damaged("the records of an array are too large");
        };
        // The name that NumPy gives to a field without one.
        let name = name.filter(|name| !name.is_empty()).unwrap_or_else(|| format!("f{i}"));
        fields.push(Field { name, of, shape, at: size });
        size = end;
    }
    Ok(Type::Record { fields, size })
}

fn product(shape: &[u64]) -> Option<u64> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1u64, |total, &len| total.checked_mul(len))
}

fn shape_of(tree: &Tree, id: Id) -> Result<Vec<u64>> {
    let lens = tree.list(id).and_then(|items| {
        let lens = items.iter().map(|id| tree.int(*id).and_then(|len| u64::try_from(len).ok()));
        lens.collect::<Option<Vec<_>>>()
    });
    match lens {
        Some(lens) if lens.len() <= 64 => Ok(lens),
        _ => damaged("an array has an impossible shape"),
    }
}

impl Description {
    /// The array that a node is about.
    pub fn of(layout: &Layout, id: Id) -> Result<Description> {
        let tree = &layout.tree;
        let node = tree.node(id);
        if let Value::List(_) = node.value {
            return inline(tree, id, id);
        }
        let Some(source) = tree.get(id, "source") else {
            return match tree.get(id, "data") {
                Some(data) => inline(tree, id, data),
                None => damaged("an array has neither a block nor numbers"),
            };
        };
        if tree.get(id, "data").is_some() {
            return damaged("an array has both a block and numbers");
        }
        let number = match (tree.int(source), tree.text(source)) {
            (Some(number), _) => number,
            (_, Some(name)) => {
                return Err(Error::Unsupported(format!("the numbers of this array are in another file, {name:?}")));
            }
            _ => return damaged("an array has no block"),
        };
        // -1 is the last one.
        let count = layout.blocks.len();
        let number = if number < 0 { number + count as i64 } else { number };
        let Some(number) = usize::try_from(number).ok().filter(|number| *number < count) else {
            return damaged(format!("an array is in block {number}, and there are {count}"));
        };
        let Some(of) = tree.get(id, "datatype") else { return damaged("an array has no type") };
        let of = type_of(tree, of, is_big(tree, id, false)?)?;
        let size = of.size() as u64;
        let block = &layout.blocks[number];
        let offset = match tree.get(id, "offset").map(|id| tree.int(id).and_then(|at| u64::try_from(at).ok())) {
            None => 0,
            Some(Some(at)) => at,
            Some(None) => return damaged("an array begins at an impossible place"),
        };
        let strides = match tree.get(id, "strides") {
            None => None,
            Some(id) => {
                let strides =
                    tree.list(id).map(|items| items.iter().map(|id| tree.int(*id)).collect::<Option<Vec<_>>>());
                match strides {
                    Some(Some(strides)) => Some(strides),
                    _ => return damaged("an array has impossible strides"),
                }
            }
        };
        let Some(lens) = tree.get(id, "shape") else { return damaged("an array has no shape") };
        // A block that is open at its end can have any number of rows.
        let items = tree.list(lens).unwrap_or_default();
        let shape = match items.split_first() {
            Some((first, rest)) if tree.text(*first) == Some("*") => {
                let mut shape = vec![0];
                for len in rest {
                    match tree.int(*len).and_then(|len| u64::try_from(len).ok()) {
                        Some(len) => shape.push(len),
                        None => return damaged("an array has an impossible shape"),
                    }
                }
                let row = match &strides {
                    Some(strides) => strides.first().and_then(|stride| u64::try_from(*stride).ok()),
                    None => product(&shape[1..]).and_then(|count| count.checked_mul(size)),
                };
                shape[0] = match row {
                    Some(row @ 1..) => block.size.saturating_sub(offset) / row,
                    _ => 0,
                };
                shape
            }
            _ => shape_of(tree, lens)?,
        };
        let strides = match strides {
            Some(strides) if strides.len() == shape.len() => strides,
            Some(_) => return damaged("an array has as many strides as axes"),
            None => match dense(&shape, size) {
                Some(strides) => strides,
                None => return damaged("an array is too large"),
            },
        };
        let mask = tree.get(id, "mask").filter(|id| !matches!(tree.node(*id).value, Value::Null));
        let made = Description { place: Place::Block(number), of, shape, offset, strides, mask };
        made.check(block.size)?;
        Ok(made)
    }

    /// Every element is within the block, and all together are no more bytes than it has. So nobody can ask for more
    /// than there is.
    fn check(&self, size: u64) -> Result<()> {
        let all = product(&self.shape).and_then(|count| count.checked_mul(self.of.size() as u64));
        if all == Some(0) {
            return Ok(());
        }
        if all.is_none_or(|all| all > size) {
            return Err(Error::Unsupported(
                "an array of this file is larger than its block, so it repeats some bytes, or the file is damaged"
                    .into(),
            ));
        }
        let (mut low, mut high) = (i128::from(self.offset), i128::from(self.offset) + self.of.size() as i128);
        for (&len, &stride) in self.shape.iter().zip(&self.strides) {
            let far = i128::from(len - 1) * i128::from(stride);
            if far < 0 { low += far } else { high += far }
        }
        if low < 0 || high > i128::from(size) {
            return damaged("an array goes on behind the end of its block");
        }
        Ok(())
    }

    /// One field of the records.
    pub fn field(&self, name: &str) -> Result<Description> {
        let missing = |names: &[Field]| {
            let names: Vec<_> = names.iter().map(|field| field.name.as_str()).collect();
            Error::Argument(format!("there is no field {name:?}, but {}", names.join(", ")))
        };
        let Type::Record { fields, .. } = &self.of else {
            return Err(Error::Argument("this array has numbers and no fields".into()));
        };
        let field = fields.iter().find(|field| field.name == name).ok_or_else(|| missing(fields))?;
        let mut made = self.clone();
        if let Place::Inline(_) = self.place {
            return Err(Error::Unsupported("records in the tree. `file.tree` has them".into()));
        }
        made.of = field.of.clone();
        made.offset += field.at as u64;
        made.strides.extend(dense(&field.shape, field.of.size() as u64).unwrap_or_default());
        made.shape.extend(&field.shape);
        made.mask = None;
        Ok(made)
    }
}

/// The strides of an array without gaps.
fn dense(shape: &[u64], size: u64) -> Option<Vec<i64>> {
    let mut strides = vec![0; shape.len()];
    let mut next = i64::try_from(size).ok()?;
    for (stride, &len) in strides.iter_mut().zip(shape).rev() {
        *stride = next;
        next = next.checked_mul(i64::try_from(len.max(1)).ok()?)?;
    }
    Some(strides)
}

/// An array whose elements are in the tree.
fn inline(tree: &Tree, id: Id, data: Id) -> Result<Description> {
    let mut shape = vec![];
    let mut at = data;
    while let Some(items) = tree.list(at) {
        shape.push(items.len() as u64);
        match items.first() {
            Some(first) => at = *first,
            None => break,
        }
    }
    let of = match tree.get(id, "datatype") {
        Some(of) => type_of(tree, of, cfg!(target_endian = "big"))?,
        None => {
            let mut kind = None;
            let mut left = most_inline(tree);
            each_leaf(tree, data, &shape, &mut left, &mut |leaf| {
                kind = Some(wider(kind, tree, leaf)?);
                Ok(())
            })?;
            let kind = kind.unwrap_or(Kind::Number(DType::Float64));
            Type::One { kind, is_big: cfg!(target_endian = "big") }
        }
    };
    if let Type::Record { .. } = of {
        // The innermost lists are the records.
        shape.pop();
    }
    // An empty array says here how long its other axes are.
    if let Some(lens) = tree.get(id, "shape") {
        let lens = shape_of(tree, lens)?;
        if lens != shape && !(lens.contains(&0) && shape.contains(&0)) {
            return damaged("the numbers of an array have another shape than it says");
        }
        shape = lens;
    }
    let Some(strides) = dense(&shape, of.size() as u64) else { return damaged("an array is too large") };
    let mask = tree.get(id, "mask").filter(|id| !matches!(tree.node(*id).value, Value::Null));
    Ok(Description { place: Place::Inline(data), of, shape, offset: 0, strides, mask })
}

/// References could make a list endless in the tree of a small file.
fn most_inline(tree: &Tree) -> usize {
    64 * tree.len() + 1024
}

/// Calls `take` with each element below a node, in order. The lists have to be as long as `shape` says.
fn each_leaf(
    tree: &Tree,
    id: Id,
    shape: &[u64],
    left: &mut usize,
    take: &mut dyn FnMut(Id) -> Result<()>,
) -> Result<()> {
    *left = match left.checked_sub(1) {
        Some(left) => left,
        None => return damaged("an array in its tree repeats itself too often"),
    };
    match (shape.split_first(), tree.list(id)) {
        (None, None) => take(id),
        (Some((&len, rest)), Some(items)) if items.len() as u64 == len => {
            items.iter().try_for_each(|item| each_leaf(tree, *item, rest, left, take))
        }
        _ => damaged("the lists of an array have different lengths"),
    }
}

/// The type that has both what was there before and this element.
fn wider(before: Option<Kind>, tree: &Tree, leaf: Id) -> Result<Kind> {
    use DType::{Bool, Float64, Int64};
    let new = match &tree.node(leaf).value {
        Value::Bool(_) => Kind::Number(Bool),
        Value::Int(_) => Kind::Number(Int64),
        Value::Float(_) => Kind::Number(Float64),
        Value::Text(_) if tree.node(leaf).tag.is_some() => {
            return Err(Error::Unsupported("complex numbers in the tree. `file.tree` has them".into()));
        }
        Value::Text(text) => Kind::Ucs4(text.chars().count()),
        Value::Null => {
            return Err(Error::Unsupported("this array lacks some numbers. `file.tree` has the others".into()));
        }
        _ => return Err(Error::Unsupported("this array has no plain numbers. `file.tree` has what is there".into())),
    };
    Ok(match (before, new) {
        (None, new) => new,
        (Some(Kind::Ucs4(one)), Kind::Ucs4(other)) => Kind::Ucs4(one.max(other)),
        (Some(Kind::Number(one)), Kind::Number(other)) => Kind::Number(match (one, other) {
            (Float64, _) | (_, Float64) => Float64,
            (Int64, _) | (_, Int64) => Int64,
            _ => Bool,
        }),
        _ => return Err(Error::Unsupported("this array has numbers and texts. `file.tree` has both".into())),
    })
}

/// The bytes of an array in the tree, in the order of this machine.
pub fn inline_bytes(tree: &Tree, data: Id, of: &Type, shape: &[u64]) -> Result<Vec<u8>> {
    let Type::One { kind, .. } = of else {
        return Err(Error::Unsupported("records in the tree. `file.tree` has them".into()));
    };
    if shape.contains(&0) {
        return Ok(vec![]);
    }
    let mut bytes = vec![];
    let mut left = most_inline(tree);
    let most = most_inline(tree).saturating_mul(16);
    each_leaf(tree, data, shape, &mut left, &mut |leaf| {
        if bytes.len() + kind.size() > most {
            return damaged("an array in its tree is too large");
        }
        push(&mut bytes, *kind, &tree.node(leaf).value)
    })?;
    Ok(bytes)
}

fn push(bytes: &mut Vec<u8>, kind: Kind, value: &Value) -> Result<()> {
    let cannot = || Error::File(format!("the file is damaged: an array in its tree has a value that is not {kind:?}"));
    macro_rules! int {
        ($number:expr, $type:ty) => {
            bytes.extend(<$type>::try_from($number).map_err(|_| cannot())?.to_ne_bytes())
        };
    }
    match (kind, value) {
        (Kind::Ascii(len), Value::Text(text)) if text.is_ascii() && text.len() <= len => {
            bytes.extend(text.as_bytes());
            bytes.resize(bytes.len() + len - text.len(), 0);
        }
        (Kind::Ucs4(len), Value::Text(text)) if text.chars().count() <= len => {
            let end = bytes.len() + 4 * len;
            text.chars().for_each(|c| bytes.extend(u32::from(c).to_ne_bytes()));
            bytes.resize(end, 0);
        }
        (Kind::Number(DType::Bool), Value::Bool(value)) => bytes.push((*value).into()),
        (Kind::Number(DType::Bool), Value::Int(value @ (0 | 1))) => bytes.push(*value as u8),
        (Kind::Number(dtype), Value::Int(_) | Value::Bool(_) | Value::Long(_) | Value::Float(_)) => {
            let whole = match value {
                Value::Int(value) => Some(i128::from(*value)),
                Value::Bool(value) => Some(i128::from(*value)),
                Value::Long(text) => text.parse().ok(),
                _ => None,
            };
            let real = match (value, whole) {
                (Value::Float(value), _) => value.0,
                (_, Some(whole)) => whole as f64,
                _ => return Err(cannot()),
            };
            match (dtype, whole) {
                (DType::Float32, _) => bytes.extend((real as f32).to_ne_bytes()),
                (DType::Float64, _) => bytes.extend(real.to_ne_bytes()),
                (DType::Complex64, _) => bytes.extend([real as f32, 0.0].map(f32::to_ne_bytes).concat()),
                (DType::Complex128, _) => bytes.extend([real, 0.0].map(f64::to_ne_bytes).concat()),
                (DType::Int8, Some(n)) => int!(n, i8),
                (DType::Int16, Some(n)) => int!(n, i16),
                (DType::Int32, Some(n)) => int!(n, i32),
                (DType::Int64, Some(n)) => int!(n, i64),
                (DType::UInt8, Some(n)) => int!(n, u8),
                (DType::UInt16, Some(n)) => int!(n, u16),
                (DType::UInt32, Some(n)) => int!(n, u32),
                (DType::UInt64, Some(n)) => int!(n, u64),
                (DType::Float16, _) => {
                    return Err(Error::Unsupported("float16 in the tree. `file.tree` has the numbers".into()));
                }
                _ => return Err(cannot()),
            }
        }
        _ => return Err(cannot()),
    }
    Ok(())
}

/// Room for elements of this kind. Texts are bytes with one axis more.
pub fn room(kind: Kind, shape: &[usize]) -> Result<Array> {
    match kind {
        Kind::Number(dtype) => Array::new(dtype, shape),
        _ => Array::new(DType::UInt8, &[shape, &[kind.size()]].concat()),
    }
}
