//! Metadata attached to vectors: a flat map from names to integers,
//! booleans or strings.

use crate::error::{Error, Result};
use serde_json::Value as Json;
use std::collections::HashMap;

/// Most attributes one vector may carry.
pub const MAX_ATTRS: usize = 32;
/// Longest attribute name, in bytes.
pub const MAX_NAME_LEN: usize = 64;
/// Longest string value, in bytes.
pub const MAX_STR_LEN: usize = 256;

/// One attribute value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scalar {
    /// A signed 64-bit integer.
    Int(i64),
    /// A boolean.
    Bool(bool),
    /// A UTF-8 string.
    Str(String),
}

/// The attributes of one vector, sorted by name, names unique.
pub type Attrs = Vec<(String, Scalar)>;

impl Scalar {
    /// Convert to JSON.
    #[must_use]
    pub fn to_json(&self) -> Json {
        match self {
            Scalar::Int(i) => Json::from(*i),
            Scalar::Bool(b) => Json::from(*b),
            Scalar::Str(s) => Json::from(s.as_str()),
        }
    }

    /// Convert from JSON, refusing anything that is not an integer, boolean or short string.
    ///
    /// # Errors
    /// Returns [`Error::Invalid`] with a description of what was found.
    pub fn from_json(v: &Json, what: &str) -> Result<Self> {
        match v {
            Json::Bool(b) => Ok(Scalar::Bool(*b)),
            Json::Number(n) => n.as_i64().map(Scalar::Int).ok_or_else(|| {
                Error::invalid(format!(
                    "{what}: {n} is not a 64-bit integer; attribute values may be integers, booleans or strings"
                ))
            }),
            Json::String(s) => {
                if s.len() > MAX_STR_LEN {
                    return Err(Error::invalid(format!(
                        "{what}: string is {} bytes, the limit is {MAX_STR_LEN}",
                        s.len()
                    )));
                }
                Ok(Scalar::Str(s.clone()))
            }
            other => Err(Error::invalid(format!(
                "{what}: expected an integer, boolean or string, found {}",
                json_kind(other)
            ))),
        }
    }
}

fn json_kind(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Number(_) => "a number",
        Json::String(_) => "a string",
        Json::Array(_) => "an array",
        Json::Object(_) => "an object",
    }
}

/// Check that a name is usable as an attribute or field name.
///
/// # Errors
/// Returns [`Error::Invalid`] for empty, long or `$`-prefixed names.
pub fn check_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > MAX_NAME_LEN {
        return Err(Error::invalid(format!(
            "attribute names must be 1 to {MAX_NAME_LEN} bytes, got {} bytes",
            name.len()
        )));
    }
    if name.starts_with('$') {
        return Err(Error::invalid(format!(
            "attribute name {name:?} starts with '$', which is reserved for filter operators"
        )));
    }
    Ok(())
}

/// Parse the `attrs` object of a request.
///
/// # Errors
/// Returns [`Error::Invalid`] when it is not an object of scalars within the limits.
pub fn attrs_from_json(v: &Json) -> Result<Attrs> {
    let Json::Object(map) = v else {
        return Err(Error::invalid(format!(
            "attrs must be an object, found {}",
            json_kind(v)
        )));
    };
    if map.len() > MAX_ATTRS {
        return Err(Error::invalid(format!(
            "attrs has {} entries, the limit is {MAX_ATTRS}",
            map.len()
        )));
    }
    let mut out: Attrs = Vec::with_capacity(map.len());
    for (name, value) in map {
        check_name(name)?;
        out.push((
            name.clone(),
            Scalar::from_json(value, &format!("attrs.{name}"))?,
        ));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Convert attributes to a JSON object.
#[must_use]
pub fn attrs_to_json(a: &Attrs) -> Json {
    Json::Object(a.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
}

// ---- binary encoding, shared by the log and snapshots ----

const TAG_INT: u8 = 0;
const TAG_BOOL: u8 = 1;
const TAG_STR: u8 = 2;

/// Append the binary form of `a` to `out`.
pub fn encode(a: &Attrs, out: &mut Vec<u8>) {
    out.extend_from_slice(&(a.len() as u16).to_le_bytes());
    for (name, v) in a {
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        match v {
            Scalar::Int(i) => {
                out.push(TAG_INT);
                out.extend_from_slice(&i.to_le_bytes());
            }
            Scalar::Bool(b) => {
                out.push(TAG_BOOL);
                out.push(u8::from(*b));
            }
            Scalar::Str(s) => {
                out.push(TAG_STR);
                out.extend_from_slice(&(s.len() as u16).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
        }
    }
}

/// Decode attributes from the front of `r`, enforcing every limit.
///
/// # Errors
/// Returns a description of the first problem; never panics on any input.
pub fn decode(r: &mut crate::codec::Reader<'_>) -> std::result::Result<Attrs, String> {
    let n = usize::from(r.u16()?);
    if n > MAX_ATTRS {
        return Err(format!("{n} attributes, limit {MAX_ATTRS}"));
    }
    let mut out: Attrs = Vec::with_capacity(n);
    for _ in 0..n {
        let len = usize::from(r.u8()?);
        if len == 0 || len > MAX_NAME_LEN {
            return Err(format!("attribute name of {len} bytes"));
        }
        let name = std::str::from_utf8(r.bytes(len)?)
            .map_err(|_| "attribute name is not UTF-8".to_owned())?
            .to_owned();
        if out.last().is_some_and(|(prev, _)| *prev >= name) {
            return Err("attribute names are not sorted and unique".to_owned());
        }
        let value = match r.u8()? {
            TAG_INT => Scalar::Int(r.i64()?),
            TAG_BOOL => match r.u8()? {
                0 => Scalar::Bool(false),
                1 => Scalar::Bool(true),
                b => return Err(format!("boolean byte {b}")),
            },
            TAG_STR => {
                let len = usize::from(r.u16()?);
                if len > MAX_STR_LEN {
                    return Err(format!("string of {len} bytes"));
                }
                Scalar::Str(
                    std::str::from_utf8(r.bytes(len)?)
                        .map_err(|_| "string value is not UTF-8".to_owned())?
                        .to_owned(),
                )
            }
            t => return Err(format!("unknown attribute tag {t}")),
        };
        out.push((name, value));
    }
    Ok(out)
}

// ---- interned form held inside the index ----

/// A value with strings replaced by dictionary ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IVal {
    /// Integer.
    Int(i64),
    /// Boolean.
    Bool(bool),
    /// Id of an interned string.
    Str(u32),
}

/// Dictionaries for attribute names and string values.
#[derive(Debug, Default, Clone)]
pub struct Interner {
    names: Vec<String>,
    name_ids: HashMap<String, u32>,
    strings: Vec<String>,
    string_ids: HashMap<String, u32>,
}

impl Interner {
    /// Id for a field name, adding it if new.
    pub fn field(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.name_ids.get(name) {
            return id;
        }
        let id = self.names.len() as u32;
        self.names.push(name.to_owned());
        self.name_ids.insert(name.to_owned(), id);
        id
    }

    /// Id for a field name that may not exist.
    #[must_use]
    pub fn find_field(&self, name: &str) -> Option<u32> {
        self.name_ids.get(name).copied()
    }

    /// Id for a string value that may not exist.
    #[must_use]
    pub fn find_string(&self, s: &str) -> Option<u32> {
        self.string_ids.get(s).copied()
    }

    /// Intern a scalar.
    pub fn intern(&mut self, v: &Scalar) -> IVal {
        match v {
            Scalar::Int(i) => IVal::Int(*i),
            Scalar::Bool(b) => IVal::Bool(*b),
            Scalar::Str(s) => {
                if let Some(&id) = self.string_ids.get(s.as_str()) {
                    return IVal::Str(id);
                }
                let id = self.strings.len() as u32;
                self.strings.push(s.clone());
                self.string_ids.insert(s.clone(), id);
                IVal::Str(id)
            }
        }
    }

    /// Turn an interned pair back into names and values.
    #[must_use]
    pub fn resolve(&self, items: &[(u32, IVal)]) -> Attrs {
        let mut out: Attrs = items
            .iter()
            .filter_map(|(f, v)| {
                let name = self.names.get(*f as usize)?.clone();
                let value = match v {
                    IVal::Int(i) => Scalar::Int(*i),
                    IVal::Bool(b) => Scalar::Bool(*b),
                    IVal::Str(s) => Scalar::Str(self.strings.get(*s as usize)?.clone()),
                };
                Some((name, value))
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Bytes held, roughly.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let s: usize = self
            .strings
            .iter()
            .chain(&self.names)
            .map(|s| s.len() + 56)
            .sum();
        s * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::Reader;
    use proptest::prelude::*;

    fn scalar() -> impl Strategy<Value = Scalar> {
        prop_oneof![
            any::<i64>().prop_map(Scalar::Int),
            any::<bool>().prop_map(Scalar::Bool),
            ".{0,40}".prop_map(Scalar::Str),
        ]
    }

    fn attrs() -> impl Strategy<Value = Attrs> {
        prop::collection::btree_map("[a-z][a-z0-9_]{0,20}", scalar(), 0..8)
            .prop_map(|m| m.into_iter().collect())
    }

    proptest! {
        #[test]
        fn encoding_round_trips(a in attrs()) {
            let mut buf = Vec::new();
            encode(&a, &mut buf);
            let mut r = Reader::new(&buf);
            prop_assert_eq!(decode(&mut r).unwrap(), a);
            prop_assert!(r.is_empty());
        }

        #[test]
        fn decoding_arbitrary_bytes_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..200)) {
            let _ = decode(&mut Reader::new(&bytes));
        }

        #[test]
        fn truncated_encodings_are_errors(a in attrs(), cut in any::<prop::sample::Index>()) {
            let mut buf = Vec::new();
            encode(&a, &mut buf);
            prop_assume!(!buf.is_empty());
            let cut = cut.index(buf.len());
            prop_assert!(decode(&mut Reader::new(&buf[..cut])).is_err());
        }
    }

    #[test]
    fn json_rules() {
        let ok = attrs_from_json(&serde_json::json!({"b": 1, "a": "x", "c": true})).unwrap();
        assert_eq!(ok[0].0, "a");
        assert!(attrs_from_json(&serde_json::json!({"a": 1.5})).is_err());
        assert!(attrs_from_json(&serde_json::json!({"a": null})).is_err());
        assert!(attrs_from_json(&serde_json::json!({"a": [1]})).is_err());
        assert!(attrs_from_json(&serde_json::json!({"$a": 1})).is_err());
        assert!(attrs_from_json(&serde_json::json!({"": 1})).is_err());
        assert!(attrs_from_json(&serde_json::json!([1])).is_err());
        let long = "x".repeat(MAX_STR_LEN + 1);
        assert!(attrs_from_json(&serde_json::json!({ "a": long })).is_err());
    }
}
