//! Objects of Python for what is in the tree, and for texts.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::python::Library;
use bolide_base::{Array, Error};
use pyo3::PyTypeInfo;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyList, PyString};

use super::{Dataset, Inner};
use crate::array::{Kind, is_array};
use crate::tree::{Id, Tree, Value};

/// What the tree has at a node. If the file refers to it from several places, all of them get the same object.
pub fn object<'py>(py: Python<'py>, file: &Arc<Inner>, id: Id, path: String) -> PyResult<Bound<'py, PyAny>> {
    Maker { py, file, made: HashMap::new() }.make(id, path)
}

struct Maker<'a, 'py> {
    py: Python<'py>,
    file: &'a Arc<Inner>,
    made: HashMap<Id, Bound<'py, PyAny>>,
}

fn below(path: &str, name: &str) -> String {
    if path.is_empty() { name.into() } else { format!("{path}/{name}") }
}

impl<'py> Maker<'_, 'py> {
    fn make(&mut self, id: Id, path: String) -> PyResult<Bound<'py, PyAny>> {
        if let Some(made) = self.made.get(&id) {
            return Ok(made.clone());
        }
        let made = self.build(id, path)?;
        self.made.insert(id, made.clone());
        Ok(made)
    }

    fn build(&mut self, id: Id, path: String) -> PyResult<Bound<'py, PyAny>> {
        let (py, tree) = (self.py, &self.file.layout.tree);
        // An array that we cannot read is what the file says about it.
        if is_array(tree, id)
            && let Ok(dataset) = Dataset::new(self.file, path.clone(), vec![])
        {
            return Ok(Bound::new(py, dataset)?.into_any());
        }
        let node = tree.node(id);
        Ok(match &node.value {
            Value::Null => py.None().into_bound(py),
            Value::Bool(value) => value.into_pyobject(py)?.to_owned().into_any(),
            Value::Int(number) => number.into_pyobject(py)?.into_any(),
            Value::Long(digits) => PyInt::type_object(py).call1((digits,))?,
            Value::Float(number) => PyFloat::new(py, number.0).into_any(),
            Value::Text(text) => {
                let is_complex =
                    node.tag.as_deref().is_some_and(|tag| tag.starts_with("tag:stsci.edu:asdf/core/complex-"));
                let number = is_complex.then(|| PyComplex::type_object(py).call1((text,)).ok()).flatten();
                number.unwrap_or_else(|| PyString::new(py, text).into_any())
            }
            Value::Time(text) => time(py, text)?.unwrap_or_else(|| PyString::new(py, text).into_any()),
            Value::List(items) => {
                let list = PyList::empty(py);
                for (i, item) in items.iter().enumerate() {
                    list.append(self.make(*item, below(&path, &i.to_string()))?)?;
                }
                list.into_any()
            }
            Value::Map(pairs) => {
                let dict = PyDict::new(py);
                for (key, value) in pairs {
                    let name = below(&path, &tree.name(*key));
                    dict.set_item(self.make(*key, String::new())?, self.make(*value, name)?)?;
                }
                dict.into_any()
            }
        })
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

/// All arrays that can be read, by their paths.
pub fn arrays<'py>(py: Python<'py>, file: &Arc<Inner>) -> PyResult<Bound<'py, PyDict>> {
    let tree = &file.layout.tree;
    let dict = PyDict::new(py);
    // What the file refers to from several places counts only once.
    let mut seen = vec![false; tree.len()];
    let mut left = vec![(tree.root(), String::new())];
    while let Some((id, path)) = left.pop() {
        if std::mem::replace(&mut seen[id], true) {
            continue;
        }
        if is_array(tree, id) {
            if let Ok(dataset) = Dataset::new(file, path.clone(), vec![]) {
                dict.set_item(path, Bound::new(py, dataset)?)?;
            }
            continue;
        }
        left.extend(children(tree, id).into_iter().rev().map(|(name, child)| (child, below(&path, &name))));
    }
    Ok(dict)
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

fn text(bytes: &[u8], kind: Kind) -> Result<String, Error> {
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
