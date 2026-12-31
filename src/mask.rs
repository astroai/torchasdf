//! Elements without a value: which ones they are, and what to have in their place.

use bolide_base::index::repeated;
use bolide_base::{Array, DType, Error, Result, pool};

use crate::array::{Description, Kind, Place, Type, is_array};
use crate::blocks::Layout;
use crate::inline::{Inline, push};
use crate::read::{Open, Span, Wanted, read};
use crate::tree::{Float, Node, Value};

/// So many bytes are one piece of work for a thread.
const PART: usize = 1 << 20;

/// How an array says which of its elements have no value.
enum Missing<'a> {
    Nothing,
    /// Those that are equal to this number, or that are no numbers if this is none.
    Number(&'a Node),
    /// Those where this array has anything but 0. Its axes are those of the array from the second number on, and one
    /// of its axes can also have the length 1.
    Array(Box<Description>, usize),
}

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

fn missing<'a>(of: &Description, layout: &'a Layout) -> Result<Missing<'a>> {
    let Type::One { kind, .. } = of.of else {
        return Err(Error::Argument("records are read field by field".into()));
    };
    let Some(id) = of.mask else {
        return Ok(match &of.place {
            // Such an array can have `null` in the place of a number.
            Place::Inline(inline) if kind.size() > 0 => {
                let place = Place::Inline(Inline { is_mask: true, ..(**inline).clone() }.into());
                let one = Type::One { kind: Kind::Number(DType::Bool), is_big: false };
                Missing::Array(Box::new(Description { place, of: one, ..of.clone() }), 0)
            }
            _ => Missing::Nothing,
        });
    };
    if !is_array(&layout.tree, id) {
        return Ok(Missing::Number(layout.tree.node(id)));
    }
    let mut mask = Description::of(layout, id)?;
    // The mask of records can have the same fields, or say something about whole records.
    let has_fields = matches!(mask.of, Type::Record { .. });
    if has_fields {
        mask = of.fields.iter().try_fold(mask, |mask, name| mask.field(name))?;
    }
    let axes = if has_fields { of.shape.len() } else { of.outer };
    let first = axes.checked_sub(mask.shape.len());
    let fits = |first: usize| mask.shape.iter().zip(&of.shape[first..]).all(|(&len, &of)| len == 1 || len == of);
    match first.filter(|first| fits(*first)) {
        Some(first) => Ok(Missing::Array(Box::new(mask), first)),
        None => damaged("the mask of an array has another shape than the array"),
    }
}

/// The part of a mask that belongs to a box of its array.
fn box_of(mask: &Description, first: usize, wanted: &[Span]) -> Result<Vec<Span>> {
    let axes = first + mask.shape.len();
    let part = wanted.get(..axes).and_then(|wanted| repeated(wanted, &mask.shape));
    part.ok_or_else(|| Error::Argument("a box is not in the array".into()))
}

/// Read like [`read`], and find out which elements have no value: an array that is true there, or None if the file
/// says of no element that it is missing.
pub fn read_masked(open: &Open, wanted: &[Wanted]) -> Result<Vec<(Array, Option<Array>)>> {
    let missing: Vec<_> = wanted.iter().map(|one| missing(one.of, &open.layout)).collect::<Result<_>>()?;
    let mut all = wanted.to_vec();
    for (one, missing) in wanted.iter().zip(&missing) {
        if let Missing::Array(mask, first) = missing {
            let boxes: Vec<_> = one.boxes.iter().map(|wanted| box_of(mask, *first, wanted)).collect::<Result<_>>()?;
            let count = boxes.iter().map(|axes| axes.iter().map(|axis| axis.count).product::<usize>()).sum();
            all.push(Wanted { of: mask, boxes, shape: vec![count] });
        }
    }
    // All in one go, so that they are of the same version of the file.
    let mut arrays = read(open, &all)?;
    let mut masks = arrays.split_off(wanted.len()).into_iter();
    let mut made = vec![];
    for ((array, one), missing) in arrays.into_iter().zip(wanted).zip(missing) {
        let mask = match missing {
            Missing::Nothing => None,
            Missing::Number(node) => {
                let Type::One { kind, .. } = one.of.of else { unreachable!("this was read") };
                equal(&array, kind, node, &one.shape)?
            }
            Missing::Array(mask, first) => {
                let truth = truth(masks.next().expect("there is one for each"), &mask.of)?;
                Some(spread(truth, &mask, first, one)?)
            }
        };
        made.push((array, mask));
    }
    Ok(made)
}

/// Where the elements are equal to a number.
fn equal(array: &Array, kind: Kind, node: &Node, shape: &[usize]) -> Result<Option<Array>> {
    let Kind::Number(dtype) = kind else { return Ok(None) };
    let value = match &node.value {
        // Some programs write a point behind every number.
        Value::Float(Float(number)) if number.fract() == 0.0 && number.abs() < 1e18 => &Value::Int(*number as i64),
        value => value,
    };
    let mut wanted = vec![];
    if push(&mut wanted, kind, value, true).is_err() {
        // This type does not have the number, so no element is equal to it.
        return Ok(None);
    }
    let mut mask = Array::new(DType::Bool, shape)?;
    let (bytes, out) = (array.bytes(), mask.bytes_mut());
    macro_rules! compare {
        ($type:ty, $is_none:expr) => {{
            let wanted = <$type>::from_ne_bytes(*wanted.first_chunk().expect("it is one number"));
            let is_none = $is_none(wanted);
            mark(bytes, out, |bytes| {
                let number = <$type>::from_ne_bytes(bytes);
                number == wanted || is_none && $is_none(number)
            })
        }};
    }
    macro_rules! compare_complex {
        ($type:ty, $size:literal) => {{
            let parts = |bytes: &[u8; $size]| {
                let parts = bytes.as_chunks().0;
                [<$type>::from_ne_bytes(parts[0]), <$type>::from_ne_bytes(parts[1])]
            };
            let wanted = parts(wanted.first_chunk().expect("it is one number"));
            let is_none = |parts: [$type; 2]| parts[0].is_nan() || parts[1].is_nan();
            let wants_none = is_none(wanted);
            mark(bytes, out, |bytes| {
                let number = parts(&bytes);
                number == wanted || wants_none && is_none(number)
            })
        }};
    }
    match dtype {
        DType::Bool | DType::UInt8 | DType::Int8 => compare!(u8, |_| false),
        DType::UInt16 | DType::Int16 => compare!(u16, |_| false),
        DType::UInt32 | DType::Int32 => compare!(u32, |_| false),
        DType::UInt64 | DType::Int64 => compare!(u64, |_| false),
        DType::Float32 => compare!(f32, f32::is_nan),
        DType::Float64 => compare!(f64, f64::is_nan),
        DType::Float16 => {
            // Without its sign, everything above infinity is no number. There are two zeros.
            let wanted = u16::from_ne_bytes([wanted[0], wanted[1]]);
            let is_none = |bits: u16| bits & 0x7fff > 0x7c00;
            mark(bytes, out, |bytes| {
                let bits = u16::from_ne_bytes(bytes);
                bits == wanted && !is_none(bits) || is_none(wanted) && is_none(bits) || (wanted | bits) & 0x7fff == 0
            })
        }
        DType::Complex64 => compare_complex!(f32, 8),
        DType::Complex128 => compare_complex!(f64, 16),
        _ => return Err(Error::Unsupported(format!("a mask for numbers of the type {}", dtype.name()))),
    }
    Ok(Some(mask))
}

/// Ask about each number.
fn mark<const N: usize>(bytes: &[u8], out: &mut [u8], is: impl Fn([u8; N]) -> bool + Sync) {
    let parts = bytes.as_chunks::<N>().0.chunks(PART / N).zip(out.chunks_mut(PART / N)).collect();
    let done = pool::run_each(parts, pool::available(), |(numbers, out)| {
        out.iter_mut().zip(numbers).for_each(|(out, number)| *out = is(*number).into());
        Ok::<_, Error>(())
    });
    done.expect("nothing can go wrong");
}

/// Whether each number of a mask is anything but 0.
fn truth(mut mask: Array, of: &Type) -> Result<Array> {
    let Type::One { kind: Kind::Number(dtype), .. } = *of else {
        return damaged("the mask of an array has texts");
    };
    if dtype == DType::Bool {
        mask.bytes_mut().iter_mut().for_each(|byte| *byte = (*byte != 0).into());
        return Ok(mask);
    }
    let mut made = Array::new(DType::Bool, mask.shape())?;
    let (bytes, out) = (mask.bytes(), made.bytes_mut());
    // The zero of floats can have a sign.
    let sign = |size: usize| if cfg!(target_endian = "big") { 0 } else { size - 1 };
    let (size, is_float) = (dtype.size(), dtype.name().starts_with(['f', 'c']));
    for (number, out) in bytes.chunks(size).zip(out) {
        let unit = dtype.unit();
        let is_set = |(i, byte): (usize, &u8)| byte & if is_float && i % unit == sign(unit) { 0x7f } else { 0xff } != 0;
        *out = number.iter().enumerate().any(is_set).into();
    }
    Ok(made)
}

/// The part of a mask as somebody wants it: with an entry for each element, also along the axes that it does not have.
fn spread(truth: Array, mask: &Description, first: usize, one: &Wanted) -> Result<Array> {
    let parts: Vec<_> = one.boxes.iter().map(|axes| box_of(mask, first, axes)).collect::<Result<_>>()?;
    let count = |axes: &[Span]| axes.iter().map(|axis| axis.count).product::<usize>();
    if parts.iter().zip(&one.boxes).all(|(part, axes)| count(part) == count(axes)) {
        return truth.with_shape(&one.shape);
    }
    let mut made = Array::new(DType::Bool, &one.shape)?;
    let (mut from, mut out) = (truth.bytes(), made.bytes_mut());
    for (part, axes) in parts.iter().zip(&one.boxes) {
        // The bytes from one index to the next of each axis of the array, which are none if the mask has it only once.
        let mut steps = vec![0; axes.len()];
        let mut len = 1;
        for (i, axis) in part.iter().enumerate().rev() {
            if mask.shape[i] != 1 {
                steps[first + i] = len;
            }
            len *= axis.count;
        }
        let counts: Vec<_> = axes.iter().map(|axis| axis.count).zip(steps).collect();
        let part = out.split_off_mut(..counts.iter().map(|axis| axis.0).product()).expect("there is room for all");
        repeat(&from[..len], &counts, part);
        from = &from[len..];
    }
    Ok(made)
}

fn repeat(from: &[u8], axes: &[(usize, usize)], out: &mut [u8]) {
    let Some((&(count, step), rest)) = axes.split_first() else {
        out[0] = from[0];
        return;
    };
    if out.is_empty() {
        return;
    }
    let len = out.len() / count;
    if rest.is_empty() && step == 0 {
        return out.fill(from[0]);
    }
    if step == 0 {
        // The same comes again and again.
        let (one, others) = out.split_at_mut(len);
        repeat(from, rest, one);
        others.chunks_mut(len).for_each(|other| other.copy_from_slice(one));
        return;
    }
    out.chunks_mut(len).enumerate().for_each(|(i, out)| repeat(&from[i * step..], rest, out));
}

/// Put this number in the place of all elements without a value.
pub fn fill(array: &mut Array, mask: &Array, kind: Kind, number: &Value) -> Result<()> {
    let mut bytes = vec![];
    if !matches!(kind, Kind::Number(_)) || push(&mut bytes, kind, number, true).is_err() {
        let kind = if let Kind::Number(dtype) = kind { dtype.name() } else { "text" };
        return Err(Error::Argument(format!("this array has elements of the type {kind}, and fill is none")));
    }
    let size = bytes.len();
    let elements = PART / size;
    let parts = array.bytes_mut().chunks_mut(elements * size).zip(mask.bytes().chunks(elements)).collect();
    pool::run_each(parts, pool::available(), |(out, mask)| {
        for (out, is_missing) in out.chunks_exact_mut(size).zip(mask) {
            if *is_missing != 0 {
                out.copy_from_slice(&bytes);
            }
        }
        Ok(())
    })
}
