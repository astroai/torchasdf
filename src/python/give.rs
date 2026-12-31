//! Reads for Python, and makes tensors of what comes.

use std::sync::Arc;

use bolide_base::python::index::Selection;
use bolide_base::python::{Delivery, Goal};
use bolide_base::{Array, DType, Error};
use bolide_far::python::away;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};

use super::{Dataset, Inner, plain};
use crate::array::{Description, Kind, Type};
use crate::blocks::Layout;
use crate::mask::{fill, read_masked};
use crate::read::{Wanted, read};
use crate::tree::{Float, Value};

/// What somebody has said about the answer to one request.
pub struct Wish {
    goal: Goal,
    /// Whether masks come with the numbers.
    is_masked: bool,
    /// What to have in the place of elements without a value.
    fill: Option<Value>,
}

impl From<Goal> for Wish {
    fn from(goal: Goal) -> Wish {
        Wish { goal, is_masked: false, fill: None }
    }
}

impl Wish {
    pub fn new(goal: Goal, is_masked: bool, fill: Option<Bound<'_, PyAny>>) -> PyResult<Wish> {
        Ok(Wish { goal, is_masked, fill: fill.map(|fill| number(&fill)).transpose()? })
    }
}

/// A number of Python, or of another library that says it is one.
fn number(object: &Bound<'_, PyAny>) -> PyResult<Value> {
    if object.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(object.extract()?));
    }
    let py = object.py();
    if object.is_instance_of::<PyInt>() || object.hasattr("__index__")? && !object.is_instance_of::<PyFloat>() {
        let whole = py.import("operator")?.getattr("index")?.call1((object,))?;
        return match whole.extract::<i64>() {
            Ok(number) => Ok(Value::Int(number)),
            Err(_) => Ok(Value::Long(whole.str()?.extract()?)),
        };
    }
    if let Ok(number) = object.extract::<f64>() {
        return Ok(Value::Float(Float(number)));
    }
    let wrong = |_| PyTypeError::new_err("fill takes a number");
    let complex = py.get_type::<pyo3::types::PyComplex>().call1((object,)).map_err(wrong)?;
    Ok(Value::Text(complex.str()?.extract()?))
}

/// An array, or a field of its records. `names` lead to it from the root.
pub fn describe(layout: &Layout, names: &[String], fields: &[String]) -> bolide_base::Result<Description> {
    let path = names.join("/");
    let missing = || Error::Argument(format!("there is no {path:?} in the file"));
    let id = layout.tree.follow(names).ok_or_else(missing)?;
    if !crate::array::is_array(&layout.tree, id) {
        return Err(Error::Argument(format!("{path:?} is no array")));
    }
    fields.iter().try_fold(Description::of(layout, id)?, |about, name| about.field(name))
}

/// The fields of records that have elements, or the array itself.
fn leaves(about: &Description, found: &mut Vec<Description>) -> bolide_base::Result<()> {
    let Type::Record { fields, .. } = &about.of else {
        found.push(about.clone());
        return Ok(());
    };
    fields.iter().try_for_each(|field| leaves(&about.field(&field.name)?, found))
}

/// An error if nobody can have such tensors, before anything is read for them.
fn check(py: Python<'_>, goal: &Goal, of: &Type) -> PyResult<()> {
    match of {
        Type::One { kind: Kind::Number(dtype), .. } => goal.check(py, *dtype),
        Type::One { .. } => Ok(()),
        Type::Record { fields, .. } => fields.iter().try_for_each(|field| check(py, goal, &field.of)),
    }
}

/// The elements of a [`Dataset`], or of one field of its records, and which of them have no value.
pub type Part = (Array, Option<Array>);

/// Read a part of each of several arrays at once. The answer has what a [`Giver`] needs.
pub fn read_all(
    file: &Inner,
    py: Python<'_>,
    wanted: &[(&Dataset, Selection)],
    wish: &Wish,
) -> PyResult<Vec<Vec<Part>>> {
    wanted.iter().try_for_each(|(dataset, _)| check(py, &wish.goal, &dataset.about.of))?;
    away(py, || {
        file.file.with(|open| {
            let mut parts: Vec<Vec<(Selection, Description)>> = vec![];
            for (dataset, selection) in wanted {
                let mut about = dataset.about.clone();
                if !Arc::ptr_eq(&open.layout, &file.layout) {
                    about = describe(&open.layout, &dataset.names, &dataset.about.fields)?;
                    if about.of != dataset.about.of || about.shape != dataset.about.shape {
                        return Err(Error::File(format!(
                            "{:?} is another array since the file was opened. Open it again",
                            dataset.path()
                        )));
                    }
                }
                let mut found = vec![];
                leaves(&about, &mut found)?;
                let axes = about.shape.len();
                parts.push(
                    found.into_iter().map(|leaf| (selection.clone().with_axes(&leaf.shape[axes..]), leaf)).collect(),
                );
            }
            let all: Vec<Wanted> = parts
                .iter()
                .flatten()
                .map(|(part, of)| Wanted { of, boxes: part.boxes.clone(), shape: part.shape.clone() })
                .collect();
            let mut made = if wish.is_masked || wish.fill.is_some() {
                read_masked(open, &all)?
            } else {
                read(open, &all)?.into_iter().map(|array| (array, None)).collect()
            };
            for ((array, mask), one) in made.iter_mut().zip(&all) {
                if let (Some(number), Some(mask), Type::One { kind, .. }) = (&wish.fill, &mask, &one.of.of) {
                    fill(array, mask, *kind, number)?;
                }
                if wish.is_masked && mask.is_none() {
                    *mask = Some(Array::zeros(DType::Bool, &one.shape)?);
                }
            }
            let mut made = made.into_iter();
            Ok(parts.iter().map(|part| made.by_ref().take(part.len()).collect::<Vec<_>>()).collect())
        })
    })
}

/// Tensors of what [`read_all`] has read, one after the other.
pub struct Giver<'py, 'a, P> {
    py: Python<'py>,
    wish: &'a Wish,
    delivery: Delivery<'py>,
    parts: P,
}

impl<'py, 'a, P: Iterator<Item = Part>> Giver<'py, 'a, P> {
    pub fn new(py: Python<'py>, wish: &'a Wish, parts: P) -> Giver<'py, 'a, P> {
        Giver { py, wish, delivery: wish.goal.begin(py), parts }
    }

    /// The next tensor, or a dict of them for records.
    pub fn give(&mut self, of: &Type) -> PyResult<Bound<'py, PyAny>> {
        match of {
            Type::One { kind, .. } => {
                let (array, mask) = self.parts.next().expect("there is one for each field");
                let values = match kind {
                    Kind::Number(_) => self.delivery.give(array)?,
                    _ => plain::texts(self.py, &array, *kind, self.wish.goal.library())?,
                };
                match mask {
                    Some(mask) if self.wish.is_masked => {
                        plain::types(self.py)?.getattr("Masked")?.call1((values, self.delivery.give(mask)?))
                    }
                    _ => Ok(values),
                }
            }
            Type::Record { fields, .. } => {
                let dict = PyDict::new(self.py);
                for field in fields {
                    dict.set_item(&field.name, self.give(&field.of)?)?;
                }
                Ok(dict.into_any())
            }
        }
    }

    /// Wait until all of them have arrived.
    pub fn finish(self) -> PyResult<()> {
        self.delivery.finish()
    }
}
