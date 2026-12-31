//! Arrays whose elements are in the tree.

use std::sync::Arc;

use bolide_base::{DType, Error, Result};

use crate::array::{Description, Field, Kind, MOST_AXES, Place, Type, dense, mask_of, shape_of, type_of};
use crate::tree::{COMPLEX, Float, Id, Node, Tree, Value, complex, complex_text};

/// An array in the tree, which becomes bytes before anybody reads parts of it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Inline {
    /// The node with all elements.
    pub data: Id,
    /// All numbers have their bytes in the order of this machine.
    pub of: Type,
    pub shape: Vec<u64>,
    /// Instead of each byte of an element, have one that says whether the element is missing.
    pub is_mask: bool,
}

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

/// The array of the node `id`, with its elements at `data`.
pub fn describe(tree: &Tree, id: Id, data: Id) -> Result<Description> {
    let said = tree.get(id, "shape").map(|lens| shape_of(tree, lens)).transpose()?;
    let of = tree.get(id, "datatype").map(|of| type_of(tree, of, false)).transpose()?.map(native);
    let mut shape = vec![];
    let mut at = data;
    while let Some(items) = tree.list(at) {
        // A record is a list as well. If nobody says how many axes there are, the first list that can be one is.
        let is_record = match (&of, &said) {
            (Some(Type::Record { .. }), Some(said)) => shape.len() == said.len(),
            (Some(of @ Type::Record { .. }), None) => fits(tree, at, of),
            _ => false,
        };
        if is_record {
            break;
        }
        // A list can be in itself.
        if shape.len() == MOST_AXES {
            return damaged("an array has an impossible shape");
        }
        shape.push(items.len() as u64);
        match items.first() {
            Some(first) => at = *first,
            None => break,
        }
    }
    let of = match of {
        Some(of) => of,
        None => {
            let mut kind = None;
            let mut left = most(tree);
            each_leaf(tree, data, &shape, &mut left, &mut |leaf| {
                kind = wider(kind, tree, leaf)?;
                Ok(())
            })?;
            native(Type::one(kind.unwrap_or(Kind::Number(DType::Float64)), false))
        }
    };
    // An empty array says here how long its other axes are.
    if let Some(said) = said {
        if said != shape && !(said.contains(&0) && shape.contains(&0)) {
            return damaged("the numbers of an array have another shape than it says");
        }
        shape = said;
    }
    let Some(strides) = dense(&shape, of.size() as u64) else { return damaged("an array is too large") };
    let outer = shape.len();
    let place = Place::Inline(Arc::new(Inline { data, of: of.clone(), shape: shape.clone(), is_mask: false }));
    Ok(Description { place, of, shape, offset: 0, strides, mask: mask_of(tree, id), fields: vec![], outer })
}

/// The same type with the bytes in the order of this machine.
fn native(of: Type) -> Type {
    match of {
        Type::One { kind, .. } => Type::one(kind, cfg!(target_endian = "big")),
        Type::Record { fields, size } => {
            let fields = fields.into_iter().map(|field| Field { of: native(field.of), ..field });
            Type::Record { fields: fields.collect(), size }
        }
    }
}

/// Whether a node has the lists that an element of this type has.
fn fits(tree: &Tree, id: Id, of: &Type) -> bool {
    let (Type::Record { fields, .. }, Some(items)) = (of, tree.list(id)) else {
        return matches!(of, Type::One { .. }) && tree.list(id).is_none();
    };
    items.len() == fields.len()
        && items.iter().zip(fields).all(|(item, field)| {
            let mut at = Some(*item);
            for len in &field.shape {
                at = at.and_then(|at| tree.list(at)).filter(|items| items.len() as u64 == *len).and_then(|items| {
                    // An empty one has nothing to look at.
                    items.first().copied()
                });
            }
            at.map_or(field.shape.contains(&0), |at| fits(tree, at, &field.of))
        })
}

/// References could make a list endless in the tree of a small file.
fn most(tree: &Tree) -> usize {
    64 * tree.len() + 1024
}

/// And a short text could claim to be a long one.
fn most_bytes(tree: &Tree) -> usize {
    16 * most(tree) + (1 << 20)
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
        (None, _) => take(id),
        (Some((&len, rest)), Some(items)) if items.len() as u64 == len => {
            items.iter().try_for_each(|item| each_leaf(tree, *item, rest, left, take))
        }
        _ => damaged("the lists of an array have different lengths"),
    }
}

/// The type that has both what was there before and this element.
fn wider(before: Option<Kind>, tree: &Tree, leaf: Id) -> Result<Option<Kind>> {
    use DType::{Bool, Complex128, Float64, Int64};
    let new = match &tree.node(leaf).value {
        // It stands for an element without a value.
        Value::Null => return Ok(before),
        Value::Bool(_) => Kind::Number(Bool),
        Value::Int(_) => Kind::Number(Int64),
        Value::Float(_) => Kind::Number(Float64),
        Value::Text(_) if tree.is_complex(leaf) => Kind::Number(Complex128),
        Value::Text(text) if tree.node(leaf).tag.is_none() => Kind::Ucs4(text.chars().count()),
        Value::List(_) => return damaged("the lists of an array have different lengths"),
        _ => return Err(Error::Unsupported("this array has no plain numbers. `file.tree` has what is there".into())),
    };
    Ok(Some(match (before, new) {
        (None, new) => new,
        (Some(Kind::Ucs4(one)), Kind::Ucs4(other)) => Kind::Ucs4(one.max(other)),
        (Some(Kind::Number(one)), Kind::Number(other)) => {
            let order = [Bool, Int64, Float64, Complex128];
            Kind::Number(order.into_iter().rfind(|dtype| [one, other].contains(dtype)).unwrap_or(other))
        }
        _ => return Err(Error::Unsupported("this array has numbers and texts. `file.tree` has both".into())),
    }))
}

impl Inline {
    /// All bytes, without gaps.
    pub fn bytes(&self, tree: &Tree) -> Result<Vec<u8>> {
        let mut bytes = vec![];
        if !self.shape.contains(&0) {
            let mut left = most(tree);
            each_leaf(tree, self.data, &self.shape, &mut left.clone(), &mut |leaf| {
                self.put(tree, leaf, &self.of, &mut left, &mut bytes)
            })?;
        }
        Ok(bytes)
    }

    fn put(&self, tree: &Tree, id: Id, of: &Type, left: &mut usize, bytes: &mut Vec<u8>) -> Result<()> {
        if bytes.len() + of.size() > most_bytes(tree) {
            return damaged("an array in its tree is too large");
        }
        match (of, &tree.node(id).value) {
            (Type::One { kind, .. }, value) => {
                let is_missing = matches!(value, Value::Null);
                if self.is_mask || is_missing {
                    bytes.resize(bytes.len() + kind.size(), (self.is_mask && is_missing).into());
                    return Ok(());
                }
                push(bytes, *kind, value, tree.is_complex(id))
            }
            (Type::Record { fields, .. }, Value::List(items)) if items.len() == fields.len() => {
                items.iter().zip(fields).try_for_each(|(item, field)| {
                    if field.shape.contains(&0) {
                        return Ok(());
                    }
                    let mut leaves = vec![];
                    each_leaf(tree, *item, &field.shape, left, &mut |leaf| {
                        leaves.push(leaf);
                        Ok(())
                    })?;
                    leaves.into_iter().try_for_each(|leaf| self.put(tree, leaf, &field.of, left, bytes))
                })
            }
            _ => damaged("a record in its tree has another number of fields than it says"),
        }
    }
}

/// Adds the bytes of a value to others, in the order of this machine. It is an error if the type does not have it.
/// Floats take the nearest number that they have.
pub fn push(bytes: &mut Vec<u8>, kind: Kind, value: &Value, is_complex: bool) -> Result<()> {
    let cannot = || {
        let name = match kind {
            Kind::Number(dtype) => dtype.name(),
            _ => "a text that is short enough",
        };
        Error::File(format!("the file is damaged: an array in its tree has a value that is not {name}"))
    };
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
        (Kind::Number(dtype @ (DType::Complex64 | DType::Complex128)), Value::Text(text)) if is_complex => {
            let parts = complex(text).ok_or_else(cannot)?;
            match dtype {
                DType::Complex64 => bytes.extend(parts.map(|part| (part as f32).to_ne_bytes()).concat()),
                _ => bytes.extend(parts.map(f64::to_ne_bytes).concat()),
            }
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
                (DType::Float16, _) => bytes.extend(half(real).to_ne_bytes()),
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
                _ => return Err(cannot()),
            }
        }
        _ => return Err(cannot()),
    }
    Ok(())
}

/// The bits of the float with 16 bits that is nearest to a number, or of the even one of two.
fn half(number: f64) -> u16 {
    let sign = (number.to_bits() >> 48) as u16 & 0x8000;
    let size = number.abs();
    if size.is_nan() {
        return sign | 0x7e00;
    }
    if size >= 65520.0 {
        return sign | 0x7c00;
    }
    // Numbers are a multiple of 2^-24, or of more if they are larger, so that 11 bits are enough.
    let step = ((size.to_bits() >> 52) as i32 - 1023 - 10).max(-24);
    let count = (size * 2f64.powi(-step)).round_ties_even() as u16;
    sign | ((((step + 24) as u16) << 10) + count)
}

/// What a float with 16 bits stands for.
fn double(bits: u16) -> f64 {
    let (power, rest) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    let size = match power {
        0 => rest * 2f64.powi(-24),
        31 if rest == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + rest) * 2f64.powi(power - 25),
    };
    if bits >> 15 == 1 { -size } else { size }
}

/// The node for one number, whose bytes are in the order of this machine.
pub fn value(dtype: DType, bytes: &[u8]) -> Result<Node> {
    macro_rules! number {
        ($type:ty) => {
            <$type>::from_ne_bytes(*bytes.first_chunk().expect("it is one number"))
        };
    }
    macro_rules! complex {
        ($type:ty) => {{
            let parts = bytes.as_chunks().0;
            let parts = [0, 1].map(|i| <$type>::from_ne_bytes(parts[i]).into());
            let tag = Some(format!("{COMPLEX}1.0.0").into());
            return Ok(Node { tag, value: Value::Text(complex_text(parts)) });
        }};
    }
    Ok(Node::new(match dtype {
        DType::Bool => Value::Bool(bytes[0] != 0),
        DType::Int8 => Value::Int(number!(i8).into()),
        DType::Int16 => Value::Int(number!(i16).into()),
        DType::Int32 => Value::Int(number!(i32).into()),
        DType::Int64 => Value::Int(number!(i64)),
        DType::UInt8 => Value::Int(number!(u8).into()),
        DType::UInt16 => Value::Int(number!(u16).into()),
        DType::UInt32 => Value::Int(number!(u32).into()),
        DType::UInt64 => {
            let number = number!(u64);
            i64::try_from(number).map_or_else(|_| Value::Long(number.to_string()), Value::Int)
        }
        DType::Float16 => Value::Float(Float(double(number!(u16)))),
        DType::Float32 => Value::Float(Float(number!(f32).into())),
        DType::Float64 => Value::Float(Float(number!(f64))),
        DType::Complex64 => complex!(f32),
        DType::Complex128 => complex!(f64),
        _ => return Err(Error::Argument(format!("ASDF has no type for {}", dtype.name()))),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_of_every_number_there_is_and_between_them() {
        for bits in (0..0x7c00).chain(0x8000..0xfc00) {
            let (number, next) = (double(bits), double(bits + 1));
            assert_eq!(half(number), bits);
            if next.is_finite() {
                let middle = (number + next) / 2.0;
                let even = bits + (bits & 1);
                assert_eq!(half(middle), even);
                assert_eq!(half(middle + (number - middle) * 1e-9), bits);
                assert_eq!(half(middle + (next - middle) * 1e-9), bits + 1);
            }
        }
        assert_eq!([65519.999, 65520.0, f64::INFINITY, 1e-300].map(half), [0x7bff, 0x7c00, 0x7c00, 0]);
        assert_eq!(half(f64::NAN) & 0x7fff, 0x7e00);
    }
}
