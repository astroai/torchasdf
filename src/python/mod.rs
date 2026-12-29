//! The classes for Python.

mod plain;
mod select;

use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::python::Library;
use bolide_base::{Array, Error, recent};
use bolide_far::python::{Given, away};
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

use crate::array::{Description, Kind, Place, Type};
use crate::blocks::Layout;
use crate::file::File as Source;
use crate::read::{Wanted, check, read};
use select::Selection;

/// What tensors are made, and where.
struct Goal {
    library: Library,
    /// A device of PyTorch, if it is not the memory of this computer.
    device: Option<Py<PyAny>>,
}

impl Goal {
    fn new(library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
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

    fn give<'py>(&self, py: Python<'py>, array: Array, kind: Kind) -> PyResult<Bound<'py, PyAny>> {
        match (kind, &self.device) {
            (Kind::Number(_), Some(device)) => array.into_torch_on(device.bind(py)),
            (Kind::Number(_), None) => array.into_python(py, self.library),
            _ => plain::texts(py, &array, kind, self.library),
        }
    }
}

struct Inner {
    file: Source,
    /// What the file was when somebody opened it. Whoever asks for an array looks whether it still is.
    layout: Arc<Layout>,
    /// What was given to `open`, for another process.
    source: Py<PyAny>,
    goal: Goal,
}

/// An ASDF file. `file["roman/data"]` is an array, of which nothing is read yet, or whatever else is there.
#[pyclass(frozen, module = "torchasdf")]
struct File(Arc<Inner>);

/// An array in a file. An index such as `array[100:200, 50]` reads that part of it.
#[pyclass(frozen, module = "torchasdf")]
struct Dataset {
    file: Arc<Inner>,
    path: String,
    /// The names of the fields that lead to this one, if its elements are parts of records.
    fields: Vec<String>,
    about: Description,
}

fn describe(layout: &Layout, path: &str, fields: &[String]) -> bolide_base::Result<Description> {
    let id = layout.tree.find(path).ok_or_else(|| Error::Argument(format!("there is no {path:?} in the file")))?;
    if !crate::array::is_array(&layout.tree, id) {
        return Err(Error::Argument(format!("{path:?} is no array")));
    }
    fields.iter().try_fold(Description::of(layout, id)?, |about, name| about.field(name))
}

/// The fields of records that have elements, or the array itself.
fn leaves(about: &Description, name: String, found: &mut Vec<(String, Description)>) -> bolide_base::Result<()> {
    let Type::Record { fields, .. } = &about.of else {
        found.push((name, about.clone()));
        return Ok(());
    };
    fields.iter().try_for_each(|field| leaves(&about.field(&field.name)?, field.name.clone(), found))
}

/// Read a part of each of several arrays at once. The answer has what [`give_all`] needs.
fn read_all(file: &Inner, py: Python<'_>, wanted: &[(&Dataset, Selection)]) -> PyResult<Vec<Vec<Array>>> {
    away(py, || {
        file.file.with(|open| {
            let mut parts = vec![];
            for (dataset, selection) in wanted {
                let mut about = dataset.about.clone();
                if !Arc::ptr_eq(&open.layout, &file.layout) {
                    about = describe(&open.layout, &dataset.path, &dataset.fields)?;
                    if about.of != dataset.about.of || about.shape != dataset.about.shape {
                        return Err(Error::File(format!(
                            "{:?} is another array since the file was opened. Open it again",
                            dataset.path
                        )));
                    }
                }
                let mut found = vec![];
                leaves(&about, String::new(), &mut found)?;
                let axes = about.shape.len();
                parts.push(
                    found.into_iter().map(|(_, leaf)| (selection.with_axes(&leaf.shape[axes..]), leaf)).collect(),
                );
            }
            let parts: Vec<Vec<(Selection, Description)>> = parts;
            let all: Vec<Wanted> = parts
                .iter()
                .flatten()
                .map(|(part, of)| Wanted { of, boxes: part.boxes.clone(), shape: part.shape.clone() })
                .collect();
            let mut arrays = read(open, &all)?.into_iter();
            Ok(parts.iter().map(|part| arrays.by_ref().take(part.len()).collect::<Vec<_>>()).collect())
        })
    })
}

/// A tensor, or a dict of them for records.
fn give<'py>(
    py: Python<'py>,
    of: &Type,
    arrays: &mut impl Iterator<Item = Array>,
    goal: &Goal,
) -> PyResult<Bound<'py, PyAny>> {
    match of {
        Type::One { kind, .. } => goal.give(py, arrays.next().expect("there is one for each field"), *kind),
        Type::Record { fields, .. } => {
            let dict = PyDict::new(py);
            for field in fields {
                dict.set_item(&field.name, give(py, &field.of, arrays, goal)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

impl Dataset {
    fn new(file: &Arc<Inner>, path: String, fields: Vec<String>) -> bolide_base::Result<Dataset> {
        let about = describe(&file.layout, &path, &fields)?;
        Ok(Dataset { file: file.clone(), path, fields, about })
    }

    fn get<'py>(&self, py: Python<'py>, selection: Selection, goal: &Goal) -> PyResult<Bound<'py, PyAny>> {
        let arrays = read_all(&self.file, py, &[(self, selection)])?;
        give(py, &self.about.of, &mut arrays.into_iter().flatten(), goal)
    }

    /// The goal of the file, unless somebody wants another one.
    fn with_goal<'py>(
        &self,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
        work: impl FnOnce(&Goal) -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match goal_of(&self.file.goal, library, device)? {
            Some(goal) => work(&goal),
            None => work(&self.file.goal),
        }
    }
}

fn goal_of(
    before: &Goal,
    library: Option<Bound<'_, PyAny>>,
    device: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<Goal>> {
    if library.is_none() && device.is_none() {
        return Ok(None);
    }
    let library = library.map_or(Ok(before.library), |library| Library::of(&library))?;
    Goal::new(library, device).map(Some)
}

/// `dtype` of a type: a name, or a dict of the fields.
fn name_of<'py>(py: Python<'py>, of: &Type) -> PyResult<Bound<'py, PyAny>> {
    Ok(match of {
        Type::One { kind: Kind::Number(dtype), .. } => PyString::new(py, dtype.name()).into_any(),
        Type::One { .. } => PyString::new(py, "str").into_any(),
        Type::Record { fields, .. } => {
            let dict = PyDict::new(py);
            for field in fields {
                dict.set_item(&field.name, name_of(py, &field.of)?)?;
            }
            dict.into_any()
        }
    })
}

#[pymethods]
impl Dataset {
    /// Where it is in the file, such as "roman/data".
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.about.shape)
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.about.shape.len()
    }

    /// The name of the type, such as "float32", "str" for texts, or a dict with the types of the fields of records.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        name_of(py, &self.about.of)
    }

    /// How its bytes are packed: "lz4", "zlib", "bzp2" or None.
    #[getter]
    fn compression(&self) -> PyResult<Option<&'static str>> {
        match self.about.place {
            Place::Block(number) => Ok(self.file.layout.blocks[number].codec()?.name()),
            Place::Inline(_) => Ok(None),
        }
    }

    /// What says which elements have no value: a number that stands for that, an array which is true there, or None.
    /// Nothing is done with it here.
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.about.mask {
            Some(id) => plain::object(py, &self.file, id, format!("{}/mask", self.path)),
            None => Ok(py.None().into_bound(py)),
        }
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.about.shape.first().ok_or_else(|| PyTypeError::new_err("an array without axes has no length"));
        first.map(|len| *len as usize)
    }

    /// Read a part. A name gives a field of the records instead, of which nothing is read yet.
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        if let Ok(name) = key.extract::<String>() {
            let mut fields = self.fields.clone();
            fields.push(name);
            return Ok(Bound::new(py, Dataset::new(&self.file, self.path.clone(), fields)?)?.into_any());
        }
        self.get(py, Selection::of(key, &self.about.shape)?, &self.file.goal)
    }

    /// Read a part for another library, or to another device, than the file has. Without an index it is everything.
    #[pyo3(signature = (index=None, *, library=None, device=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        index: Option<Bound<'py, PyAny>>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let selection = Selection::of(&index, &self.about.shape)?;
        self.with_goal(library, device, |goal| self.get(py, selection, goal))
    }

    /// Many boxes of the same size, for example random crops of an image, as one tensor with a new first axis.
    ///
    /// `starts` has a row for each box, with its first index on the first axes of the array. `size` is how long the box
    /// is on the last of these axes. The others are gone in the result. Of axes behind them, all is read.
    #[pyo3(signature = (starts, size, *, library=None, device=None))]
    fn crops<'py>(
        &self,
        starts: &Bound<'py, PyAny>,
        size: Vec<u64>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let selection = Selection::crops(starts, &size, &self.about.shape)?;
        self.with_goal(library, device, |goal| self.get(starts.py(), selection, goal))
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let me = slf.get();
        let name = me.fields.iter().fold(format!("{:?}", me.path), |all, field| format!("{all}[{field:?}]"));
        let (shape, dtype) = (me.shape(slf.py())?.repr()?, me.dtype(slf.py())?);
        Ok(format!("<torchasdf.Dataset {name}: shape {shape}, dtype {dtype}>"))
    }

    /// For another process, which opens the file again.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let find = py.import("torchasdf._native")?.getattr("_dataset")?;
        let arguments = (File(self.file.clone()), &self.path, &self.fields);
        (find, arguments.into_pyobject(py)?).into_pyobject(py)
    }
}

/// The array of a file that has come from another process.
#[pyfunction]
fn _dataset(file: &File, path: String, fields: Vec<String>) -> PyResult<Dataset> {
    Ok(Dataset::new(&file.0, path, fields)?)
}

impl File {
    fn find(&self, path: &str) -> PyResult<usize> {
        self.0.layout.tree.find(path).ok_or_else(|| PyKeyError::new_err(path.to_owned()))
    }

    fn datasets(&self, paths: Vec<String>) -> PyResult<Vec<Dataset>> {
        Ok(paths.into_iter().map(|path| Dataset::new(&self.0, path, vec![])).collect::<Result<_, _>>()?)
    }

    /// The same part of several arrays, by their paths.
    fn read_parts<'py>(
        &self,
        py: Python<'py>,
        datasets: &[Dataset],
        parts: Vec<Selection>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let other = goal_of(&self.0.goal, library, device)?;
        let goal = other.as_ref().unwrap_or(&self.0.goal);
        let wanted: Vec<_> = datasets.iter().zip(parts).collect();
        let dict = PyDict::new(py);
        for (arrays, dataset) in read_all(&self.0, py, &wanted)?.into_iter().zip(datasets) {
            dict.set_item(&dataset.path, give(py, &dataset.about.of, &mut arrays.into_iter(), goal)?)?;
        }
        Ok(dict)
    }
}

#[pymethods]
impl File {
    /// Everything that the file says, as dicts and lists. Arrays are not read, but each is a `Dataset`.
    #[getter]
    fn tree<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        plain::object(py, &self.0, self.0.layout.tree.root(), String::new())
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let tree = &self.0.layout.tree;
        let keys = tree.pairs(tree.root()).iter().map(|(key, _)| tree.name(*key));
        PyList::new(py, keys.collect::<Vec<_>>())
    }

    /// What is at a path such as "roman/data" or "history/extensions/0/software".
    fn __getitem__<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyAny>> {
        let id = self.find(path)?;
        if crate::array::is_array(&self.0.layout.tree, id) {
            return Ok(Bound::new(py, Dataset::new(&self.0, path.into(), vec![])?)?.into_any());
        }
        plain::object(py, &self.0, id, path.into())
    }

    fn __contains__(&self, path: &str) -> bool {
        self.0.layout.tree.find(path).is_some()
    }

    /// What the file calls the kind of something, such as "tag:stsci.edu:asdf/core/ndarray-1.1.0", or None.
    fn tag(&self, path: &str) -> PyResult<Option<&str>> {
        Ok(self.0.layout.tree.node(self.find(path)?).tag.as_deref())
    }

    /// All arrays by their paths.
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        plain::arrays(py, &self.0)
    }

    /// Read the same part of several arrays at once, such as an image with its errors: a dict with a tensor for each
    /// path.
    #[pyo3(signature = (paths, index=None, *, library=None, device=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<String>,
        index: Option<Bound<'py, PyAny>>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let datasets = self.datasets(paths)?;
        let parts = datasets.iter().map(|dataset| Selection::of(&index, &dataset.about.shape));
        let parts = parts.collect::<PyResult<_>>()?;
        self.read_parts(py, &datasets, parts, library, device)
    }

    /// The same boxes of several arrays, as `Dataset.crops` has them.
    #[pyo3(signature = (paths, starts, size, *, library=None, device=None))]
    fn crops<'py>(
        &self,
        paths: Vec<String>,
        starts: &Bound<'py, PyAny>,
        size: Vec<u64>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let datasets = self.datasets(paths)?;
        let parts = datasets.iter().map(|dataset| Selection::crops(starts, &size, &dataset.about.shape));
        let parts = parts.collect::<PyResult<_>>()?;
        self.read_parts(starts.py(), &datasets, parts, library, device)
    }

    /// Compare all blocks with their checksums. The answer has the numbers of those that are not as they were written.
    fn check(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        away(py, || self.0.file.with(check))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let source = self.0.source.bind(py);
        // The bytes of a whole file are no name.
        match source.cast::<PyBytes>() {
            Ok(bytes) => Ok(format!("<torchasdf.File {} bytes>", bytes.as_bytes().len())),
            Err(_) => Ok(format!("<torchasdf.File {}>", source.repr()?)),
        }
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let open = py.import("torchasdf._native")?.getattr("open")?;
        let goal = &self.0.goal;
        let device = goal.device.as_ref().map(|device| device.bind(py).str()).transpose()?;
        (open, (&self.0.source, goal.library.name(), device).into_pyobject(py)?).into_pyobject(py)
    }
}

/// Open a path, an address such as "https://…" or "s3://…", a file that is open in Python, or bytes. `library` says
/// what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take. PyTorch can have
/// them on another `device`.
#[pyfunction]
#[pyo3(signature = (source, library=Library::PyTorch, device=None))]
fn open(source: &Bound<'_, PyAny>, library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<File> {
    let goal = Goal::new(library, device)?;
    let given = Given::of(source)?;
    let (file, Kept(layout)) = away(source.py(), || {
        let file = match given {
            Given::Path(path) => Source::at(path),
            Given::Bytes(bytes) => Source::of(Bytes(bytes), "bytes")?,
            Given::Store(store, name) => Source::from_store(store, &name)?,
        };
        let layout = file.with(|open| Ok(Kept(open.layout.clone())))?;
        Ok((file, layout))
    })?;
    Ok(File(Arc::new(Inner { file, layout, source: source.clone().unbind(), goal })))
}

/// The tree and the places of the blocks, of which two readings are compared.
struct Kept(Arc<Layout>);

impl std::hash::Hash for Kept {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.tree.hash(state);
        self.0.blocks.hash(state);
    }
}

/// Unpacked pieces stay in memory, so that the next cutout from the same place takes no time. This sets how many bytes
/// they can take, which are 256 MB otherwise.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    recent::limit(bytes);
}

/// Adds everything to a module. It relies on `gil_used` for the tensors.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<File>()?;
    module.add_class::<Dataset>()?;
    module.add_function(wrap_pyfunction!(open, module)?)?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(_dataset, module)?)
}
