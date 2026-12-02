//! JSON parsing and the CatBoost JSON reader.

pub(crate) mod value;

mod reader;

pub(crate) use reader::{loss_from_params, read};
