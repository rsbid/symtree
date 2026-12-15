//! JSON parsing and the CatBoost JSON reader.

pub(crate) mod value;

mod reader;

pub(crate) use reader::{check_class_layout, loss_from_params, read};
