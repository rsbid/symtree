//! Benchmark adapter for `catboost-sys` 0.1.6, the raw bindgen layer.
//!
//! Everything a raw caller has to do sits inside the timed call: category
//! hashing, pointer-vector construction and the C API call. Text strings are
//! prepared outside, as in the other adapters.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::ptr;
use std::time::Instant;

use catboost_sys as sys;
use ffi_bench_common as common;

struct Model(*mut sys::ModelCalcerHandle);

impl Model {
    fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let handle = unsafe { sys::ModelCalcerCreate() };
        if handle.is_null() {
            return Err("ModelCalcerCreate returned null".into());
        }
        let model = Self(handle);
        let path = CString::new(path.to_string_lossy().as_bytes())?;
        if unsafe { sys::LoadFullModelFromFile(model.0, path.as_ptr()) } {
            Ok(model)
        } else {
            Err(format!("LoadFullModelFromFile: {}", last_error()).into())
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { sys::ModelCalcerDelete(self.0) };
    }
}

fn last_error() -> String {
    let message = unsafe { sys::GetErrorString() };
    if message.is_null() {
        return String::from("unknown CatBoost error");
    }
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

struct PreparedRow {
    floats: Vec<f32>,
    cats: Vec<String>,
    texts: Vec<CString>,
}

#[derive(Clone, Copy)]
struct Shape {
    floats: usize,
    cats: usize,
    texts: usize,
}

fn prepare(row: &common::Row) -> Result<PreparedRow, Box<dyn std::error::Error>> {
    let texts = row
        .texts
        .iter()
        .map(|text| CString::new(text.as_str()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PreparedRow {
        floats: row.floats.clone(),
        cats: row.cats.clone(),
        texts,
    })
}

fn predict(
    model: *mut sys::ModelCalcerHandle,
    rows: &[PreparedRow],
    shape: Shape,
    output: &mut [f64],
) -> Result<(), Box<dyn std::error::Error>> {
    let hashed: Vec<Vec<c_int>> = rows
        .iter()
        .map(|row| {
            row.cats
                .iter()
                .map(|cat| unsafe { sys::GetStringCatFeatureHash(cat.as_ptr().cast(), cat.len()) })
                .collect()
        })
        .collect();
    let mut float_ptrs: Vec<*const f32> = rows.iter().map(|row| row.floats.as_ptr()).collect();
    let mut cat_ptrs: Vec<*const c_int> = hashed.iter().map(|row| row.as_ptr()).collect();
    let mut text_storage: Vec<Vec<*const c_char>> = rows
        .iter()
        .map(|row| row.texts.iter().map(|text| text.as_ptr()).collect())
        .collect();
    let mut text_ptrs: Vec<*mut *const c_char> = text_storage
        .iter_mut()
        .map(|row| row.as_mut_ptr())
        .collect();

    let ok = unsafe {
        sys::CalcModelPredictionWithHashedCatFeaturesAndTextFeatures(
            model,
            rows.len(),
            if shape.floats == 0 {
                ptr::null_mut()
            } else {
                float_ptrs.as_mut_ptr()
            },
            shape.floats,
            if shape.cats == 0 {
                ptr::null_mut()
            } else {
                cat_ptrs.as_mut_ptr()
            },
            shape.cats,
            if shape.texts == 0 {
                ptr::null_mut()
            } else {
                text_ptrs.as_mut_ptr()
            },
            shape.texts,
            output.as_mut_ptr(),
            output.len(),
        )
    };
    if ok {
        Ok(())
    } else {
        Err(format!("CalcModelPrediction: {}", last_error()).into())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = common::Args::parse()?;
    let (cats, texts) = common::feature_positions(&args.rows_file)?;
    let source = common::read_source(&args.rows_file)?;
    let rows = common::materialize(&source, args.rows);
    let prepared: Vec<PreparedRow> = rows
        .iter()
        .map(|row| common::split(row, &cats, &texts).and_then(|row| prepare(&row)))
        .collect::<Result<_, _>>()?;

    let shape = Shape {
        floats: rows[0].len() - cats.len() - texts.len(),
        cats: cats.len(),
        texts: texts.len(),
    };

    let mut loads = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let model = Model::load(&args.model)?;
        std::hint::black_box(unsafe { sys::GetTreeCount(model.0) });
        loads.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let model = Model::load(&args.model)?;
    let trees = unsafe { sys::GetTreeCount(model.0) };
    let model_floats = unsafe { sys::GetFloatFeaturesCount(model.0) };
    let model_cats = unsafe { sys::GetCatFeaturesCount(model.0) };
    if model_floats != shape.floats || model_cats != shape.cats {
        return Err(format!(
            "manifest shape {}/{} does not match model shape {}/{}",
            shape.floats, shape.cats, model_floats, model_cats
        )
        .into());
    }
    if !unsafe { sys::SetPredictionType(model.0, sys::EApiPredictionType_APT_RAW_FORMULA_VAL) } {
        return Err(format!("SetPredictionType: {}", last_error()).into());
    }

    let warm_count = (args.rows * args.warmup_percent / 100).max(1);
    let warm = prepared
        .get(..warm_count)
        .ok_or("warmup exceeds the batch")?;
    let mut output = vec![0.0; prepared.len()];
    let mut checksum = 0.0;
    for _ in 0..2 {
        predict(model.0, warm, shape, &mut output[..warm_count])?;
        checksum += output[..warm_count].iter().sum::<f64>();
        for row in warm {
            predict(model.0, std::slice::from_ref(row), shape, &mut output[..1])?;
            checksum += output[0];
        }
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let mut local = 0.0;
        for row in &prepared {
            predict(model.0, std::slice::from_ref(row), shape, &mut output[..1])?;
            local += output[0];
        }
        per_row.push(common::nanoseconds_per_row(start.elapsed(), prepared.len()));
        checksum += local;
    }

    let mut batch = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        predict(model.0, &prepared, shape, &mut output)?;
        batch.push(common::nanoseconds_per_row(start.elapsed(), prepared.len()));
        checksum += output.iter().sum::<f64>();
    }

    common::print_row(
        "catboost-sys",
        &args,
        trees,
        shape.floats + shape.cats + shape.texts,
        common::median(&mut loads),
        common::Timing {
            per_row,
            batch,
            checksum,
        },
    );
    Ok(())
}
