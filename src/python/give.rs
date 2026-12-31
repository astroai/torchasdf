//! Reads for Python, and makes tensors of what comes.

use std::sync::Arc;

use bolide_base::python::Library;
use bolide_base::{Array, DType, Error};
use bolide_far::python::away;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};

use super::select::Selection;
use super::{Dataset, Inner, plain};
use crate::array::{Description, Kind, Type};
use crate::blocks::Layout;
use crate::mask::{fill, read_masked};
use crate::read::{Wanted, read};
use crate::tree::{Float, Value};

/// What tensors are made, and where.
pub struct Goal {
    pub library: Library,
    /// A device of PyTorch, if it is not the memory of this computer.
    pub device: Option<Py<PyAny>>,
}

impl Goal {
    pub fn new(library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        let Some(device) = device else { return Ok(Goal { library, device: None }) };
        if library != Library::PyTorch {
            return Err(PyTypeError::new_err(
                "device is for tensors of PyTorch. jax.device_put brings arrays of JAX to a GPU",
            ));
        }
        let device = device.py().import("torch")?.getattr("device")?.call1((device,))?;
        let is_here = device.getattr("type")?.extract::<String>()? == "cpu";
        Ok(Goal { library, device: (!is_here).then(|| device.unbind()) })
    }

    pub fn clone_ref(&self, py: Python<'_>) -> Goal {
        Goal { library: self.library, device: self.device.as_ref().map(|device| device.clone_ref(py)) }
    }

    fn give<'py>(&self, py: Python<'py>, array: Array, kind: Kind) -> PyResult<Bound<'py, PyAny>> {
        match (kind, &self.device) {
            (Kind::Number(_), Some(device)) => array.into_torch_on(device.bind(py)),
            (Kind::Number(_), None) => array.into_python(py, self.library),
            _ => plain::texts(py, &array, kind, self.library),
        }
    }
}

/// What somebody has said about the answer to one request.
#[derive(Default)]
pub struct Wish {
    /// None for that of the file.
    goal: Option<Goal>,
    /// Whether masks come with the numbers.
    is_masked: bool,
    /// What to have in the place of elements without a value.
    fill: Option<Value>,
}

impl Wish {
    pub fn new(
        before: &Goal,
        library: Option<Bound<'_, PyAny>>,
        device: Option<Bound<'_, PyAny>>,
        is_masked: bool,
        fill: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Wish> {
        let mut goal = None;
        if library.is_some() || device.is_some() {
            let library = library.map_or(Ok(before.library), |library| Library::of(&library))?;
            goal = Some(Goal::new(library, device)?);
        }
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

/// The elements of a [`Dataset`], or of one field of its records, and which of them have no value.
pub type Part = (Array, Option<Array>);

/// Read a part of each of several arrays at once. The answer has what [`give`] needs.
pub fn read_all(
    file: &Inner,
    py: Python<'_>,
    wanted: &[(&Dataset, Selection)],
    wish: &Wish,
) -> PyResult<Vec<Vec<Part>>> {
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
                parts.push(found.into_iter().map(|leaf| (selection.with_axes(&leaf.shape[axes..]), leaf)).collect());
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

/// A tensor, or a dict of them for records.
pub fn give<'py>(
    py: Python<'py>,
    of: &Type,
    parts: &mut impl Iterator<Item = Part>,
    file: &Goal,
    wish: &Wish,
) -> PyResult<Bound<'py, PyAny>> {
    match of {
        Type::One { kind, .. } => {
            let goal = wish.goal.as_ref().unwrap_or(file);
            let (array, mask) = parts.next().expect("there is one for each field");
            let values = goal.give(py, array, *kind)?;
            match mask {
                Some(mask) if wish.is_masked => {
                    let mask = goal.give(py, mask, Kind::Number(DType::Bool))?;
                    plain::types(py)?.getattr("Masked")?.call1((values, mask))
                }
                _ => Ok(values),
            }
        }
        Type::Record { fields, .. } => {
            let dict = PyDict::new(py);
            for field in fields {
                dict.set_item(&field.name, give(py, &field.of, parts, file, wish)?)?;
            }
            Ok(dict.into_any())
        }
    }
}
