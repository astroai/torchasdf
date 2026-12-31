//! Objects of Python for what is in the tree, and for texts.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::python::Library;
use bolide_base::{Array, Error};
use pyo3::PyTypeInfo;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PyModule, PySet, PyString};

use super::{Dataset, Inner};
use crate::array::{Kind, is_array};
use crate::tree::{Id, Node, SET, Tree, Value, complex};

/// The tag of whole numbers of any length, without its version.
const INTEGER: &str = "tag:stsci.edu:asdf/core/integer-";

/// The classes in `_types.py`.
pub fn types(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("torchasdf._types")
}

/// What the tree has at a node. If the file refers to it from several places, all of them get the same object.
/// `names` lead to it from the root.
pub fn object<'py>(py: Python<'py>, file: &Arc<Inner>, id: Id, names: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
    Maker { py, file, names, made: HashMap::new() }.make(id)
}

struct Maker<'a, 'py> {
    py: Python<'py>,
    file: &'a Arc<Inner>,
    names: Vec<String>,
    made: HashMap<Id, Bound<'py, PyAny>>,
}

impl<'py> Maker<'_, 'py> {
    fn make(&mut self, id: Id) -> PyResult<Bound<'py, PyAny>> {
        if let Some(made) = self.made.get(&id) {
            return Ok(made.clone());
        }
        let made = self.build(id)?;
        self.made.insert(id, made.clone());
        Ok(made)
    }

    /// What is under this name in something that we are looking at.
    fn below(&mut self, name: &str, id: Id) -> PyResult<Bound<'py, PyAny>> {
        self.names.push(name.into());
        let made = self.make(id);
        self.names.pop();
        made
    }

    fn build(&mut self, id: Id) -> PyResult<Bound<'py, PyAny>> {
        let (py, tree) = (self.py, &self.file.layout.tree);
        // An array that we cannot read is what the file says about it. So is one whose name leads to another, which
        // happens if the keys of a map are both 1 and "1".
        if is_array(tree, id)
            && tree.follow(&self.names) == Some(id)
            && let Ok(dataset) = Dataset::new(self.file, self.names.clone(), &[])
        {
            return Ok(Bound::new(py, dataset)?.into_any());
        }
        let node = tree.node(id);
        if node.tag.as_deref().is_some_and(|tag| tag.starts_with(INTEGER))
            && let Some(digits) = tree.get(id, "string").and_then(|id| tree.text(id))
            && let Ok(number) = PyInt::type_object(py).call1((digits,))
        {
            return Ok(number);
        }
        Ok(match &node.value {
            Value::Null => py.None().into_bound(py),
            Value::Bool(value) => value.into_pyobject(py)?.to_owned().into_any(),
            Value::Int(number) => number.into_pyobject(py)?.into_any(),
            Value::Long(digits) => PyInt::type_object(py).call1((digits,))?,
            Value::Float(number) => PyFloat::new(py, number.0).into_any(),
            Value::Text(text) => match complex(text).filter(|_| tree.is_complex(id)) {
                Some([real, imaginary]) => PyComplex::from_doubles(py, real, imaginary).into_any(),
                None => tagged(node, PyString::new(py, text).into_any(), "TaggedStr")?,
            },
            Value::Bytes(bytes) => PyBytes::new(py, bytes).into_any(),
            Value::Time(text) => time(py, text)?.unwrap_or_else(|| PyString::new(py, text).into_any()),
            // These are there before what is in them, because that can lead back to them.
            Value::List(items) => {
                let made = tagged(node, PyList::empty(py).into_any(), "TaggedList")?;
                self.made.insert(id, made.clone());
                let list = made.cast::<PyList>()?;
                for (i, item) in items.iter().enumerate() {
                    list.append(self.below(&i.to_string(), *item)?)?;
                }
                made
            }
            Value::Map(pairs) if node.tag.as_deref() == Some(SET) => {
                let keys = pairs.iter().map(|(key, _)| self.make(*key)).collect::<PyResult<Vec<_>>>()?;
                PySet::new(py, keys)?.into_any()
            }
            Value::Map(pairs) => {
                let made = tagged(node, PyDict::new(py).into_any(), "TaggedDict")?;
                self.made.insert(id, made.clone());
                let dict = made.cast::<PyDict>()?;
                for (key, value) in pairs {
                    dict.set_item(self.make(*key)?, self.below(&tree.name(*key), *value)?)?;
                }
                made
            }
        })
    }
}

/// The same with the tag of the node, if it has one, as an object of this class.
fn tagged<'py>(node: &Node, value: Bound<'py, PyAny>, class: &str) -> PyResult<Bound<'py, PyAny>> {
    match &node.tag {
        Some(tag) => types(value.py())?.getattr(class)?.call1((value, &**tag)),
        None => Ok(value),
    }
}

/// A `date`, or a `datetime`, which has a time zone if the file says one. None if there is no such day.
fn time<'py>(py: Python<'py>, text: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let module = py.import("datetime")?;
    let (days, clock) = text.split_at(text.find(['T', 't', ' ', '\t']).unwrap_or(text.len()));
    let numbers =
        |text: &str, between: char| text.split(between).map(|part| part.parse().unwrap_or(0)).collect::<Vec<u32>>();
    let days = numbers(days, '-');
    if clock.is_empty() {
        return Ok(module.getattr("date")?.call1((days[0], days[1], days[2])).ok());
    }
    let clock = clock.trim_start_matches(['T', 't', ' ', '\t']);
    let (clock, zone) = clock.split_at(clock.find(['Z', '+', '-', ' ', '\t']).unwrap_or(clock.len()));
    let (clock, fraction) = clock.split_once('.').unwrap_or((clock, ""));
    let clock = numbers(clock, ':');
    // Python counts millionths, and leaves out what is less.
    let millionths: u32 = format!("{fraction:0<6.6}").parse().unwrap_or(0);
    let zone = zone.trim();
    let zone = if zone.is_empty() {
        None
    } else {
        let parts = numbers(zone.trim_start_matches(['Z', '+', '-']), ':');
        let minutes = 60 * parts[0] as i32 + parts.get(1).map_or(0, |part| *part as i32);
        let minutes = if zone.starts_with('-') { -minutes } else { minutes };
        let delta = module.getattr("timedelta")?.call1((0, 60 * minutes))?;
        module.getattr("timezone")?.call1((delta,)).ok()
    };
    let arguments = (days[0], days[1], days[2], clock[0], clock[1], clock[2], millionths, zone);
    Ok(module.getattr("datetime")?.call1(arguments).ok())
}

/// All arrays that can be read, by their paths. One that the tree names in several places has all of these paths.
pub fn arrays<'py>(py: Python<'py>, file: &Arc<Inner>) -> PyResult<Bound<'py, PyDict>> {
    let tree = &file.layout.tree;
    // A small file can have lists within each other several times, and so many paths that nobody could list them. Then
    // whatever is in such a list has only one.
    let most = tree.len() + (1 << 16);
    let all = Walk::new(tree, false, most).arrays(tree);
    let paths = all.or_else(|| Walk::new(tree, true, usize::MAX).arrays(tree)).unwrap_or_default();
    let dict = PyDict::new(py);
    for names in paths {
        if let Ok(dataset) = Dataset::new(file, names, &[]) {
            dict.set_item(dataset.path(), Bound::new(py, dataset)?)?;
        }
    }
    Ok(dict)
}

/// A way through all of a tree.
struct Walk {
    /// The names from the root to where it is.
    names: Vec<String>,
    /// The lists and maps that it does not go into, because it is in them.
    is_closed: Vec<bool>,
    /// Whether they stay closed.
    is_once: bool,
    /// How many steps it can still make.
    left: usize,
    found: Vec<Vec<String>>,
}

impl Walk {
    fn new(tree: &Tree, is_once: bool, left: usize) -> Walk {
        Walk { names: vec![], is_closed: vec![false; tree.len()], is_once, left, found: vec![] }
    }

    /// Where arrays are, or None if it would be too long.
    fn arrays(mut self, tree: &Tree) -> Option<Vec<Vec<String>>> {
        self.go(tree, tree.root())?;
        Some(self.found)
    }

    fn go(&mut self, tree: &Tree, id: Id) -> Option<()> {
        self.left = self.left.checked_sub(1)?;
        if is_array(tree, id) {
            self.found.push(self.names.clone());
            return Some(());
        }
        if std::mem::replace(&mut self.is_closed[id], true) {
            return Some(());
        }
        for (name, child) in children(tree, id) {
            self.names.push(name);
            self.go(tree, child)?;
            self.names.pop();
        }
        self.is_closed[id] = self.is_once;
        Some(())
    }
}

fn children(tree: &Tree, id: Id) -> Vec<(String, Id)> {
    match &tree.node(id).value {
        Value::List(items) => items.iter().enumerate().map(|(i, item)| (i.to_string(), *item)).collect(),
        _ => tree.pairs(id).iter().map(|(key, value)| (tree.name(*key).into_owned(), *value)).collect(),
    }
}

/// Texts as lists of `str`, or as an array of NumPy. `array` has their bytes along its last axis.
pub fn texts<'py>(py: Python<'py>, array: &Array, kind: Kind, library: Library) -> PyResult<Bound<'py, PyAny>> {
    let shape = &array.shape()[..array.shape().len() - 1];
    let count: usize = shape.iter().product();
    let size = kind.size();
    let mut texts = Vec::with_capacity(count);
    for i in 0..count {
        texts.push(text(&array.bytes()[i * size..][..size], kind)?);
    }
    if library == Library::NumPy {
        let longest = texts.iter().map(|text| text.chars().count()).max().unwrap_or(0).max(1);
        let flat = py.import("numpy")?.getattr("array")?.call1((texts, format!("U{longest}")))?;
        return flat.call_method1("reshape", (shape,));
    }
    nested(py, shape, &mut texts.iter())
}

pub fn text(bytes: &[u8], kind: Kind) -> Result<String, Error> {
    let wrong = || Error::File("the file is damaged: an array has a text with characters that do not exist".into());
    // Zeros fill up what is left behind a text.
    let text: String = match kind {
        Kind::Ucs4(_) => {
            let letters = bytes.as_chunks().0.iter().map(|letter| char::from_u32(u32::from_ne_bytes(*letter)));
            letters.collect::<Option<_>>().ok_or_else(wrong)?
        }
        _ => std::str::from_utf8(bytes).map_err(|_| wrong())?.into(),
    };
    Ok(text.trim_end_matches('\0').into())
}

fn nested<'a, 'py>(
    py: Python<'py>,
    shape: &[usize],
    texts: &mut impl Iterator<Item = &'a String>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some((&len, inner)) = shape.split_first() else {
        return Ok(PyString::new(py, texts.next().expect("there is one for each index")).into_any());
    };
    let list = PyList::empty(py);
    for _ in 0..len {
        list.append(nested(py, inner, texts)?)?;
    }
    Ok(list.into_any())
}
