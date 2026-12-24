//! Recording of a search, for the walk visualisation.

/// Receives the steps of a graph walk. The no-op implementation costs nothing.
pub(crate) trait Tracer {
    /// The walk starts a layer at `node`.
    fn enter(&mut self, layer: u8, node: u32, dist: f32);
    /// The walk moves to `node` and looks at its neighbours.
    fn expand(&mut self, layer: u8, node: u32, dist: f32);
    /// A neighbour `node` reached from `from` was scored. `kept` says whether it
    /// entered the candidate set.
    fn touch(&mut self, layer: u8, from: u32, node: u32, dist: f32, kept: bool);
    /// A candidate was rescored from its full vector.
    fn rescore(&mut self, node: u32, approx: f32, exact: f32);
}

/// Records nothing.
pub(crate) struct NoTrace;

impl Tracer for NoTrace {
    #[inline(always)]
    fn enter(&mut self, _: u8, _: u32, _: f32) {}
    #[inline(always)]
    fn expand(&mut self, _: u8, _: u32, _: f32) {}
    #[inline(always)]
    fn touch(&mut self, _: u8, _: u32, _: u32, _: f32, _: bool) {}
    #[inline(always)]
    fn rescore(&mut self, _: u32, _: f32, _: f32) {}
}

/// One step of a recorded walk. Node numbers are internal ids until the index
/// translates them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    /// The walk enters `layer` at `node`.
    Enter {
        /// Layer.
        layer: u8,
        /// Node.
        node: u32,
        /// Score of the node.
        dist: f32,
    },
    /// The walk expands `node`.
    Expand {
        /// Layer.
        layer: u8,
        /// Node.
        node: u32,
        /// Score of the node.
        dist: f32,
    },
    /// A neighbour was scored.
    Touch {
        /// Layer.
        layer: u8,
        /// Node it was reached from.
        from: u32,
        /// The neighbour.
        node: u32,
        /// Its score.
        dist: f32,
        /// Whether it entered the candidate set.
        kept: bool,
    },
    /// A candidate was rescored exactly.
    Rescore {
        /// Node.
        node: u32,
        /// Score used in the walk.
        approx: f32,
        /// Distance from the full vector.
        exact: f32,
    },
}

/// Collects events up to a limit.
#[derive(Debug, Default)]
pub(crate) struct Recorder {
    pub events: Vec<Event>,
    pub limit: usize,
    pub truncated: bool,
}

impl Recorder {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            events: Vec::new(),
            limit,
            truncated: false,
        }
    }

    fn push(&mut self, e: Event) {
        if self.events.len() < self.limit {
            self.events.push(e);
        } else {
            self.truncated = true;
        }
    }
}

impl Tracer for Recorder {
    fn enter(&mut self, layer: u8, node: u32, dist: f32) {
        self.push(Event::Enter { layer, node, dist });
    }
    fn expand(&mut self, layer: u8, node: u32, dist: f32) {
        self.push(Event::Expand { layer, node, dist });
    }
    fn touch(&mut self, layer: u8, from: u32, node: u32, dist: f32, kept: bool) {
        self.push(Event::Touch {
            layer,
            from,
            node,
            dist,
            kept,
        });
    }
    fn rescore(&mut self, node: u32, approx: f32, exact: f32) {
        self.push(Event::Rescore {
            node,
            approx,
            exact,
        });
    }
}
