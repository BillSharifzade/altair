//! Metadata filters and the inverted index that answers them.
//!
//! A filter is a small JSON document in the style of MongoDB queries:
//!
//! ```json
//! {"colour": "red", "price": {"$gte": 5, "$lt": 20}, "$or": [{"tag": "a"}, {"tag": "b"}]}
//! ```
//!
//! Keys of an object are combined with AND. Evaluation does not look at
//! vectors at all: it turns the filter into a set of node ids by combining
//! posting lists, so the walk can test membership in constant time.

use crate::attrs::{IVal, Interner, MAX_NAME_LEN, Scalar};
use crate::error::{Error, Result};
use roaring::RoaringBitmap;
use serde_json::Value as Json;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;

/// Deepest nesting of `$and`, `$or` and `$not`.
pub const MAX_DEPTH: usize = 8;
/// Most conditions in one filter.
pub const MAX_CONDITIONS: usize = 64;
/// Most values in one `$in` list.
pub const MAX_IN_VALUES: usize = 1024;

/// One end of a range: the value and whether it is inclusive.
pub type Limit = (i64, bool);

/// A parsed filter.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    /// All must match.
    And(Vec<Filter>),
    /// At least one must match.
    Or(Vec<Filter>),
    /// The inner filter must not match.
    Not(Box<Filter>),
    /// A condition on one attribute.
    Field {
        /// Attribute name.
        name: String,
        /// The test.
        test: Test,
    },
}

/// A test on one attribute.
#[derive(Debug, Clone, PartialEq)]
pub enum Test {
    /// Equal to the value.
    Eq(Scalar),
    /// Not equal, which includes vectors without the attribute.
    Ne(Scalar),
    /// Equal to any listed value.
    In(Vec<Scalar>),
    /// Integer comparison.
    Range {
        /// Lower bound and whether it is inclusive.
        lo: Option<Limit>,
        /// Upper bound and whether it is inclusive.
        hi: Option<Limit>,
    },
    /// The attribute is present (`true`) or absent (`false`).
    Exists(bool),
}

struct Parser {
    conditions: usize,
}

impl Filter {
    /// Parse a filter from JSON.
    ///
    /// # Errors
    /// Returns [`Error::Invalid`] naming the path of the offending part.
    pub fn from_json(v: &Json) -> Result<Filter> {
        let mut p = Parser { conditions: 0 };
        p.object(v, 0, "filter")
    }
}

impl Parser {
    fn object(&mut self, v: &Json, depth: usize, path: &str) -> Result<Filter> {
        if depth > MAX_DEPTH {
            return Err(Error::invalid(format!(
                "{path}: filters may nest at most {MAX_DEPTH} levels"
            )));
        }
        let Json::Object(map) = v else {
            return Err(Error::invalid(format!("{path}: expected an object")));
        };
        if map.is_empty() {
            return Err(Error::invalid(format!(
                "{path}: an empty filter; leave the filter out to match everything"
            )));
        }
        let mut parts = Vec::with_capacity(map.len());
        for (key, val) in map {
            let here = format!("{path}.{key}");
            let part = match key.as_str() {
                "$and" | "$or" => {
                    let Json::Array(items) = val else {
                        return Err(Error::invalid(format!("{here}: expected an array")));
                    };
                    if items.is_empty() {
                        return Err(Error::invalid(format!("{here}: the list is empty")));
                    }
                    let kids = items
                        .iter()
                        .enumerate()
                        .map(|(i, it)| self.object(it, depth + 1, &format!("{here}[{i}]")))
                        .collect::<Result<Vec<_>>>()?;
                    if key == "$and" {
                        Filter::And(kids)
                    } else {
                        Filter::Or(kids)
                    }
                }
                "$not" => Filter::Not(Box::new(self.object(val, depth + 1, &here)?)),
                k if k.starts_with('$') => {
                    return Err(Error::invalid(format!(
                        "{here}: unknown operator; use $and, $or or $not at this level"
                    )));
                }
                name => {
                    if name.len() > MAX_NAME_LEN {
                        return Err(Error::invalid(format!(
                            "{here}: attribute name is too long"
                        )));
                    }
                    self.conditions += 1;
                    if self.conditions > MAX_CONDITIONS {
                        return Err(Error::invalid(format!(
                            "filters may hold at most {MAX_CONDITIONS} conditions"
                        )));
                    }
                    Filter::Field {
                        name: name.to_owned(),
                        test: Self::test(val, &here)?,
                    }
                }
            };
            parts.push(part);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Filter::And(parts)
        })
    }

    fn test(v: &Json, path: &str) -> Result<Test> {
        let Json::Object(ops) = v else {
            return Ok(Test::Eq(Scalar::from_json(v, path)?));
        };
        if ops.is_empty() {
            return Err(Error::invalid(format!("{path}: no operator given")));
        }
        let (mut lo, mut hi): (Option<Limit>, Option<Limit>) = (None, None);
        let mut single: Option<Test> = None;
        for (op, val) in ops {
            let here = format!("{path}.{op}");
            let int = |v: &Json| {
                v.as_i64().ok_or_else(|| {
                    Error::invalid(format!("{here}: range operators need a 64-bit integer"))
                })
            };
            match op.as_str() {
                "$gt" => lo = Some((int(val)?, false)),
                "$gte" => lo = Some((int(val)?, true)),
                "$lt" => hi = Some((int(val)?, false)),
                "$lte" => hi = Some((int(val)?, true)),
                "$eq" | "$ne" | "$in" | "$exists" => {
                    if single.is_some() {
                        return Err(Error::invalid(format!(
                            "{path}: combine only $gt, $gte, $lt and $lte in one condition"
                        )));
                    }
                    single = Some(match op.as_str() {
                        "$eq" => Test::Eq(Scalar::from_json(val, &here)?),
                        "$ne" => Test::Ne(Scalar::from_json(val, &here)?),
                        "$exists" => Test::Exists(val.as_bool().ok_or_else(|| {
                            Error::invalid(format!("{here}: expected true or false"))
                        })?),
                        _ => {
                            let Json::Array(items) = val else {
                                return Err(Error::invalid(format!("{here}: expected an array")));
                            };
                            if items.len() > MAX_IN_VALUES {
                                return Err(Error::invalid(format!(
                                    "{here}: at most {MAX_IN_VALUES} values"
                                )));
                            }
                            Test::In(
                                items
                                    .iter()
                                    .map(|i| Scalar::from_json(i, &here))
                                    .collect::<Result<_>>()?,
                            )
                        }
                    });
                }
                other => {
                    return Err(Error::invalid(format!(
                        "{here}: unknown operator {other:?}; known: $eq $ne $in $gt $gte $lt $lte $exists"
                    )));
                }
            }
        }
        match (single, lo.is_some() || hi.is_some()) {
            (Some(t), false) => Ok(t),
            (None, true) => Ok(Test::Range { lo, hi }),
            _ => Err(Error::invalid(format!(
                "{path}: range operators cannot be mixed with $eq, $ne, $in or $exists"
            ))),
        }
    }
}

/// Posting lists for every attribute value, plus the set of live nodes.
#[derive(Debug, Default, Clone)]
pub struct Postings {
    /// Nodes holding each string or boolean value.
    eq: HashMap<(u32, IVal), RoaringBitmap>,
    /// Nodes holding each integer value, ordered for range queries.
    ints: HashMap<u32, BTreeMap<i64, RoaringBitmap>>,
    /// Nodes holding each field at all.
    exists: HashMap<u32, RoaringBitmap>,
    /// Nodes that have not been deleted.
    live: RoaringBitmap,
}

impl Postings {
    /// The set of live nodes.
    #[must_use]
    pub fn live(&self) -> &RoaringBitmap {
        &self.live
    }

    /// Record a new live node.
    pub fn add(&mut self, id: u32, attrs: &[(u32, IVal)]) {
        self.live.insert(id);
        for &(field, val) in attrs {
            self.exists.entry(field).or_default().insert(id);
            match val {
                IVal::Int(i) => {
                    self.ints
                        .entry(field)
                        .or_default()
                        .entry(i)
                        .or_default()
                        .insert(id);
                }
                other => {
                    self.eq.entry((field, other)).or_default().insert(id);
                }
            }
        }
    }

    /// Forget a node that has been deleted.
    pub fn remove(&mut self, id: u32, attrs: &[(u32, IVal)]) {
        self.live.remove(id);
        for &(field, val) in attrs {
            if let Some(b) = self.exists.get_mut(&field) {
                b.remove(id);
                if b.is_empty() {
                    self.exists.remove(&field);
                }
            }
            match val {
                IVal::Int(i) => {
                    if let Some(tree) = self.ints.get_mut(&field) {
                        if let Some(b) = tree.get_mut(&i) {
                            b.remove(id);
                            if b.is_empty() {
                                tree.remove(&i);
                            }
                        }
                        if tree.is_empty() {
                            self.ints.remove(&field);
                        }
                    }
                }
                other => {
                    if let Some(b) = self.eq.get_mut(&(field, other)) {
                        b.remove(id);
                        if b.is_empty() {
                            self.eq.remove(&(field, other));
                        }
                    }
                }
            }
        }
    }

    fn eq_set(&self, field: u32, v: IVal) -> Cow<'_, RoaringBitmap> {
        let found = match v {
            IVal::Int(i) => self.ints.get(&field).and_then(|t| t.get(&i)),
            other => self.eq.get(&(field, other)),
        };
        found.map_or_else(|| Cow::Owned(RoaringBitmap::new()), Cow::Borrowed)
    }

    fn lookup(&self, interner: &Interner, s: &Scalar) -> Option<IVal> {
        match s {
            Scalar::Int(i) => Some(IVal::Int(*i)),
            Scalar::Bool(b) => Some(IVal::Bool(*b)),
            Scalar::Str(s) => interner.find_string(s).map(IVal::Str),
        }
    }

    /// The set of live nodes matching `f`.
    #[must_use]
    pub fn eval<'a>(&'a self, interner: &Interner, f: &Filter) -> Cow<'a, RoaringBitmap> {
        match f {
            Filter::And(kids) => {
                let mut sets: Vec<Cow<'a, RoaringBitmap>> =
                    kids.iter().map(|k| self.eval(interner, k)).collect();
                sets.sort_by_key(|s| s.len());
                let mut it = sets.into_iter();
                let Some(mut acc) = it.next() else {
                    return Cow::Borrowed(&self.live);
                };
                for s in it {
                    if acc.is_empty() {
                        break;
                    }
                    *acc.to_mut() &= &*s;
                }
                acc
            }
            Filter::Or(kids) => {
                let mut acc = RoaringBitmap::new();
                for k in kids {
                    acc |= &*self.eval(interner, k);
                }
                Cow::Owned(acc)
            }
            Filter::Not(inner) => {
                let mut all = self.live.clone();
                all -= &*self.eval(interner, inner);
                Cow::Owned(all)
            }
            Filter::Field { name, test } => {
                let Some(field) = interner.find_field(name) else {
                    return match test {
                        Test::Ne(_) | Test::Exists(false) => Cow::Borrowed(&self.live),
                        _ => Cow::Owned(RoaringBitmap::new()),
                    };
                };
                match test {
                    Test::Eq(s) => self.lookup(interner, s).map_or_else(
                        || Cow::Owned(RoaringBitmap::new()),
                        |v| self.eq_set(field, v),
                    ),
                    Test::Ne(s) => {
                        let mut all = self.live.clone();
                        if let Some(v) = self.lookup(interner, s) {
                            all -= &*self.eq_set(field, v);
                        }
                        Cow::Owned(all)
                    }
                    Test::In(list) => {
                        let mut acc = RoaringBitmap::new();
                        for s in list {
                            if let Some(v) = self.lookup(interner, s) {
                                acc |= &*self.eq_set(field, v);
                            }
                        }
                        Cow::Owned(acc)
                    }
                    Test::Range { lo, hi } => {
                        let mut acc = RoaringBitmap::new();
                        if let Some(tree) = self.ints.get(&field) {
                            let lo_b = lo.map_or(Bound::Unbounded, |(v, inc)| {
                                if inc {
                                    Bound::Included(v)
                                } else {
                                    Bound::Excluded(v)
                                }
                            });
                            let hi_b = hi.map_or(Bound::Unbounded, |(v, inc)| {
                                if inc {
                                    Bound::Included(v)
                                } else {
                                    Bound::Excluded(v)
                                }
                            });
                            if range_is_valid(lo_b, hi_b) {
                                for (_, b) in tree.range((lo_b, hi_b)) {
                                    acc |= b;
                                }
                            }
                        }
                        Cow::Owned(acc)
                    }
                    Test::Exists(true) => self
                        .exists
                        .get(&field)
                        .map_or_else(|| Cow::Owned(RoaringBitmap::new()), Cow::Borrowed),
                    Test::Exists(false) => {
                        let mut all = self.live.clone();
                        if let Some(b) = self.exists.get(&field) {
                            all -= b;
                        }
                        Cow::Owned(all)
                    }
                }
            }
        }
    }

    /// Bytes held, roughly.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let bm = |b: &RoaringBitmap| b.serialized_size() + 48;
        self.live.serialized_size()
            + self.eq.values().map(|b| bm(b) + 40).sum::<usize>()
            + self.exists.values().map(bm).sum::<usize>()
            + self
                .ints
                .values()
                .flat_map(BTreeMap::values)
                .map(|b| bm(b) + 48)
                .sum::<usize>()
    }
}

/// `BTreeMap::range` panics when the start is after the end; refuse those ranges first.
fn range_is_valid(lo: Bound<i64>, hi: Bound<i64>) -> bool {
    match (lo, hi) {
        (Bound::Included(a), Bound::Included(b)) => a <= b,
        (Bound::Included(a) | Bound::Excluded(a), Bound::Excluded(b)) => a < b,
        (Bound::Excluded(a), Bound::Included(b)) => a < b,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use serde_json::json;

    fn parse(v: &Json) -> Result<Filter> {
        Filter::from_json(v)
    }

    #[test]
    fn parses_the_documented_forms() {
        let f = parse(&json!({"colour": "red"})).unwrap();
        assert!(matches!(
            f,
            Filter::Field {
                test: Test::Eq(_),
                ..
            }
        ));
        let f = parse(&json!({"p": {"$gte": 5, "$lt": 20}})).unwrap();
        assert!(matches!(
            f,
            Filter::Field {
                test: Test::Range {
                    lo: Some((5, true)),
                    hi: Some((20, false))
                },
                ..
            }
        ));
        assert!(parse(&json!({"$or": [{"a": 1}, {"b": {"$in": ["x", "y"]}}], "c": true})).is_ok());
        assert!(parse(&json!({"$not": {"a": {"$exists": true}}})).is_ok());
    }

    #[test]
    fn rejects_malformed_filters_with_a_path() {
        for (v, needle) in [
            (json!({}), "empty"),
            (json!([1]), "expected an object"),
            (json!({"a": {"$bogus": 1}}), "filter.a.$bogus"),
            (json!({"a": {"$gt": "x"}}), "integer"),
            (json!({"a": {"$gt": 1, "$eq": 1}}), "cannot be mixed"),
            (json!({"$and": []}), "empty"),
            (json!({"$and": {"a": 1}}), "array"),
            (json!({"$nope": 1}), "unknown operator"),
            (json!({"a": null}), "null"),
            (json!({"a": 1.5}), "integer"),
            (json!({"a": {}}), "no operator"),
        ] {
            let e = parse(&v).unwrap_err().to_string();
            assert!(e.contains(needle), "{v}: {e}");
        }
    }

    #[test]
    fn depth_and_size_are_bounded() {
        let mut v = json!({"a": 1});
        for _ in 0..=MAX_DEPTH {
            v = json!({"$not": v});
        }
        assert!(parse(&v).is_err());
        let many: Vec<Json> = (0..=MAX_CONDITIONS)
            .map(|i| json!({format!("f{i}"): 1}))
            .collect();
        assert!(parse(&json!({"$and": many})).is_err());
        let big: Vec<i64> = (0..=MAX_IN_VALUES as i64).collect();
        assert!(parse(&json!({"a": {"$in": big}})).is_err());
    }

    /// A direct evaluator over the raw attributes, to check the posting lists against.
    fn naive(f: &Filter, attrs: &[(String, Scalar)]) -> bool {
        match f {
            Filter::And(k) => k.iter().all(|x| naive(x, attrs)),
            Filter::Or(k) => k.iter().any(|x| naive(x, attrs)),
            Filter::Not(x) => !naive(x, attrs),
            Filter::Field { name, test } => {
                let v = attrs.iter().find(|(n, _)| n == name).map(|(_, v)| v);
                match test {
                    Test::Eq(s) => v == Some(s),
                    Test::Ne(s) => v != Some(s),
                    Test::In(l) => v.is_some_and(|v| l.contains(v)),
                    Test::Exists(e) => v.is_some() == *e,
                    Test::Range { lo, hi } => match v {
                        Some(Scalar::Int(i)) => {
                            lo.is_none_or(|(b, inc)| if inc { *i >= b } else { *i > b })
                                && hi.is_none_or(|(b, inc)| if inc { *i <= b } else { *i < b })
                        }
                        _ => false,
                    },
                }
            }
        }
    }

    fn arb_attrs() -> impl Strategy<Value = Vec<(String, Scalar)>> {
        prop::collection::btree_map(
            prop::sample::select(vec!["a", "b", "c"]).prop_map(str::to_owned),
            prop_oneof![
                (0i64..6).prop_map(Scalar::Int),
                any::<bool>().prop_map(Scalar::Bool),
                prop::sample::select(vec!["x", "y", "z"]).prop_map(|s| Scalar::Str(s.to_owned())),
            ],
            0..4,
        )
        .prop_map(|m| m.into_iter().collect())
    }

    fn arb_scalar() -> impl Strategy<Value = Scalar> {
        prop_oneof![
            (-1i64..7).prop_map(Scalar::Int),
            any::<bool>().prop_map(Scalar::Bool),
            prop::sample::select(vec!["x", "y", "w"]).prop_map(|s| Scalar::Str(s.to_owned())),
        ]
    }

    fn arb_filter() -> impl Strategy<Value = Filter> {
        let name = prop::sample::select(vec!["a", "b", "c", "d"]).prop_map(str::to_owned);
        let leaf = (
            name,
            prop_oneof![
                arb_scalar().prop_map(Test::Eq),
                arb_scalar().prop_map(Test::Ne),
                prop::collection::vec(arb_scalar(), 0..3).prop_map(Test::In),
                any::<bool>().prop_map(Test::Exists),
                (
                    prop::option::of((-1i64..7, any::<bool>())),
                    prop::option::of((-1i64..7, any::<bool>()))
                )
                    .prop_filter("a range needs a bound", |(l, h)| l.is_some() || h.is_some())
                    .prop_map(|(lo, hi)| Test::Range { lo, hi }),
            ],
        )
            .prop_map(|(name, test)| Filter::Field { name, test });
        leaf.prop_recursive(3, 12, 3, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 1..3).prop_map(Filter::And),
                prop::collection::vec(inner.clone(), 1..3).prop_map(Filter::Or),
                inner.prop_map(|f| Filter::Not(Box::new(f))),
            ]
        })
    }

    proptest! {
        #[test]
        fn posting_lists_agree_with_direct_evaluation(
            nodes in prop::collection::vec(arb_attrs(), 1..60),
            deleted in prop::collection::vec(any::<bool>(), 60),
            f in arb_filter(),
        ) {
            let mut interner = Interner::default();
            let mut p = Postings::default();
            let mut stored = Vec::new();
            for (i, a) in nodes.iter().enumerate() {
                let items: Vec<(u32, IVal)> = a
                    .iter()
                    .map(|(n, v)| (interner.field(n), interner.intern(v)))
                    .collect();
                p.add(i as u32, &items);
                stored.push(items);
            }
            for (i, items) in stored.iter().enumerate() {
                if deleted[i] {
                    p.remove(i as u32, items);
                }
            }
            let got = p.eval(&interner, &f);
            for (i, a) in nodes.iter().enumerate() {
                let want = !deleted[i] && naive(&f, a);
                prop_assert_eq!(got.contains(i as u32), want, "node {} attrs {:?} filter {:?}", i, a, f);
            }
        }
    }
}
