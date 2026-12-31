//! What the tree says about an array.

use std::sync::Arc;

use bolide_base::{Array, DType, Error, Result};

use crate::blocks::Layout;
use crate::fits::{Data, Hdus, PREFIX};
use crate::inline::{self, Inline};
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

/// How the bytes of a file stand for an element. Only [`crate::fits`] has any but the usual form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    /// They are the number or the text itself.
    Usual,
    /// Half of the range of such numbers is missing, so their highest bit is the other way round.
    Shifted,
    /// The letter T stands for true.
    Letter,
    /// Texts are filled up with spaces.
    Spaces,
}

/// What the elements of an array are.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    One {
        kind: Kind,
        is_big: bool,
        form: Form,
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
    /// A type whose elements have the usual form.
    pub fn one(kind: Kind, is_big: bool) -> Type {
        Type::One { kind, is_big, form: Form::Usual }
    }

    pub fn size(&self) -> usize {
        match self {
            Type::One { kind, .. } => kind.size(),
            Type::Record { size, .. } => *size,
        }
    }

    /// Whether an ASDF file can have the bytes as they are.
    pub fn is_usual(&self) -> bool {
        match self {
            Type::One { form, .. } => *form == Form::Usual,
            Type::Record { fields, .. } => fields.iter().all(|field| field.of.is_usual()),
        }
    }
}

/// Where the elements are.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// In a file of FITS, those behind [`Layout::own`] are the data of its HDUs.
    Block(usize),
    /// The first block of another file, by the name that this one has for it. Whether the array is within that block is
    /// known only once somebody reads it, so that a tree does not open all files that it names.
    Outside(Arc<str>),
    /// In the tree itself.
    Inline(Arc<Inline>),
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
    /// The names of the fields that lead to this, if its elements are parts of records.
    pub fields: Vec<String>,
    /// How many of the axes the records have. The others are those of the array in each of them.
    pub outer: usize,
}

/// NumPy has no more axes either.
pub(crate) const MOST_AXES: usize = 64;
const MOST_FIELDS: usize = 1 << 16;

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
pub(crate) fn type_of(tree: &Tree, id: Id, is_big: bool) -> Result<Type> {
    type_in(tree, id, is_big, 0, &mut MOST_FIELDS.clone())
}

/// A type in so many others. With references, a small file could have one that is in itself, or one with more fields
/// than fit in the memory, so there can be only so many more.
fn type_in(tree: &Tree, id: Id, is_big_outside: bool, depth: usize, left: &mut usize) -> Result<Type> {
    let one = |kind| Ok(Type::one(kind, is_big_outside));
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
    match left.checked_sub(items.len()) {
        Some(rest) if depth < MOST_AXES => *left = rest,
        _ => return damaged("an array has too many fields"),
    }
    let mut fields: Vec<Field> = Vec::with_capacity(items.len());
    let mut size = 0usize;
    for (i, &item) in items.iter().enumerate() {
        let (of, shape, name) = match tree.get(item, "datatype") {
            Some(of) => {
                let shape = tree.get(item, "shape").map_or(Ok(vec![]), |id| shape_of(tree, id))?;
                let name = tree.get(item, "name").and_then(|id| tree.text(id)).map(str::to_owned);
                (type_in(tree, of, is_big(tree, item, is_big_outside)?, depth + 1, left)?, shape, name)
            }
            None => (type_in(tree, item, is_big_outside, depth + 1, left)?, vec![], None),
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

pub(crate) fn product(shape: &[u64]) -> Option<u64> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1u64, |total, &len| total.checked_mul(len))
}

pub(crate) fn shape_of(tree: &Tree, id: Id) -> Result<Vec<u64>> {
    let lens = tree.list(id).and_then(|items| {
        let lens = items.iter().map(|id| tree.int(*id).and_then(|len| u64::try_from(len).ok()));
        lens.collect::<Option<Vec<_>>>()
    });
    match lens {
        Some(lens) if lens.len() <= MOST_AXES => Ok(lens),
        _ => damaged("an array has an impossible shape"),
    }
}

impl Description {
    /// The array that a node is about.
    pub fn of(layout: &Layout, id: Id) -> Result<Description> {
        let tree = &layout.tree;
        let node = tree.node(id);
        if let Value::List(_) = node.value {
            return inline::describe(tree, id, id);
        }
        let Some(source) = tree.get(id, "source") else {
            return match tree.get(id, "data") {
                Some(data) => inline::describe(tree, id, data),
                None => damaged("an array has neither a block nor numbers"),
            };
        };
        if tree.get(id, "data").is_some() {
            return damaged("an array has both a block and numbers");
        }
        if let (Some(hdus), Some(name)) = (&layout.hdus, tree.text(source).and_then(|name| name.strip_prefix(PREFIX))) {
            return in_hdu(layout, hdus, name, mask_of(tree, id));
        }
        let number = match (tree.int(source), tree.text(source)) {
            (Some(number), _) => Ok(number),
            // An empty name, maybe with a place in it, is this file.
            (_, Some(name)) if name.is_empty() || name.starts_with('#') => Ok(0),
            (_, Some(name)) => Err(Arc::from(name)),
            _ => return damaged("an array has no block"),
        };
        let (place, block) = match number {
            Err(name) => (Place::Outside(name), None),
            Ok(number) => {
                // -1 is the last one.
                let count = layout.own;
                let number = if number < 0 { number + count as i64 } else { number };
                let Some(number) = usize::try_from(number).ok().filter(|number| *number < count) else {
                    return damaged(format!("an array is in block {number}, and there are {count}"));
                };
                (Place::Block(number), Some(&layout.blocks[number]))
            }
        };
        let Some(of) = tree.get(id, "datatype") else { return damaged("an array has no type") };
        let of = type_of(tree, of, is_big(tree, id, false)?)?;
        let size = of.size() as u64;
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
                let Some(block) = block else {
                    return Err(Error::Unsupported("an array of any length in another file".into()));
                };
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
        let outer = shape.len();
        let made = Description { place, of, shape, offset, strides, mask: mask_of(tree, id), fields: vec![], outer };
        if let Some(block) = block {
            made.check(block.size)?;
        }
        Ok(made)
    }

    /// Every element is within the block, and all together are no more bytes than it has. So nobody can ask for more
    /// than there is.
    pub(crate) fn check(&self, size: u64) -> Result<()> {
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
        made.of = field.of.clone();
        made.offset += field.at as u64;
        made.strides.extend(dense(&field.shape, field.of.size() as u64).unwrap_or_default());
        made.shape.extend(&field.shape);
        made.fields.push(field.name.clone());
        Ok(made)
    }
}

/// The array in an HDU of the FITS file. What the header there says counts, and the tree only repeats it.
fn in_hdu(layout: &Layout, hdus: &Hdus, source: &str, mask: Option<Id>) -> Result<Description> {
    let number = hdus.find(source)?;
    let hdu = &hdus.list[number];
    let Data { of, shape } = hdu.array.clone().map_err(|trouble| {
        Error::Unsupported(format!("torchasdf cannot read the HDU {source}, because {trouble}. torchfits may do so"))
    })?;
    let Some(strides) = dense(&shape, of.size() as u64) else { return damaged("an array is too large") };
    let (place, outer) = (Place::Block(layout.own + number), shape.len());
    let made = Description { place, of, shape, offset: 0, strides, mask, fields: vec![], outer };
    made.check(hdu.data.end - hdu.data.start)?;
    Ok(made)
}

/// What an array says about elements without a value.
pub(crate) fn mask_of(tree: &Tree, id: Id) -> Option<Id> {
    tree.get(id, "mask").filter(|id| !matches!(tree.node(*id).value, Value::Null))
}

/// The strides of an array without gaps.
pub(crate) fn dense(shape: &[u64], size: u64) -> Option<Vec<i64>> {
    let mut strides = vec![0; shape.len()];
    let mut next = i64::try_from(size).ok()?;
    for (stride, &len) in strides.iter_mut().zip(shape).rev() {
        *stride = next;
        next = next.checked_mul(i64::try_from(len.max(1)).ok()?)?;
    }
    Some(strides)
}

/// Room for elements of this kind. Texts are bytes with one axis more.
pub fn room(kind: Kind, shape: &[usize]) -> Result<Array> {
    match kind {
        Kind::Number(dtype) => Array::new(dtype, shape),
        _ => Array::new(DType::UInt8, &[shape, &[kind.size()]].concat()),
    }
}
