//! A recall-against-throughput chart, drawn from the benchmark's own numbers.

use std::fmt::Write;

/// One curve: points of (recall, queries per second).
#[derive(Debug, Clone)]
pub struct Series {
    /// Legend text.
    pub name: String,
    /// `true` for the accent colour.
    pub accent: bool,
    /// Points ordered by increasing effort.
    pub points: Vec<(f64, f64)>,
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Render the chart as an SVG document. The x axis is recall, the y axis is
/// queries per second on a log scale.
#[must_use]
pub fn recall_qps(title: &str, subtitle: &str, series: &[Series]) -> String {
    let (w, h) = (760.0, 440.0);
    let (l, r, t, b) = (74.0, 24.0, 64.0, 56.0);
    let pts = series.iter().flat_map(|s| s.points.iter().copied());
    let mut lo_x = f64::MAX;
    let mut any = false;
    let (mut lo_y, mut hi_y) = (f64::MAX, f64::MIN);
    for (x, y) in pts {
        lo_x = lo_x.min(x);
        any = true;
        lo_y = lo_y.min(y);
        hi_y = hi_y.max(y);
    }
    if !any {
        (lo_x, lo_y, hi_y) = (0.8, 100.0, 10_000.0);
    }
    // Round the axes outwards to tidy values.
    let x0 = ((lo_x * 20.0).floor() / 20.0).clamp(0.0, 0.95);
    let x1 = 1.0f64;
    let y0 = 10f64.powf(lo_y.max(1.0).log10().floor());
    let y1 = 10f64.powf(hi_y.max(2.0).log10().ceil());
    let px = |x: f64| l + (x - x0) / (x1 - x0) * (w - l - r);
    let py = |y: f64| t + (1.0 - (y.max(y0).ln() - y0.ln()) / (y1.ln() - y0.ln())) * (h - t - b);
    let mut s = String::new();
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{}">
<style>
text{{font:12px "JetBrains Mono",ui-monospace,Menlo,Consolas,monospace;fill:#55605f}}
.bg{{fill:#fbfcfc}}.grid{{stroke:#e2e7e7;stroke-width:1}}.axis{{stroke:#9aa6a6;stroke-width:1}}
.t{{fill:#111818;font-size:14px}}.s{{fill:#55605f}}.lab{{fill:#111818}}
.c0{{stroke:#6f7b7b;fill:#6f7b7b}}.c1{{stroke:#16a595;fill:#16a595}}
.ln{{fill:none;stroke-width:2}}
@media (prefers-color-scheme:dark){{
text{{fill:#8a9696}}.bg{{fill:#0b0d0e}}.grid{{stroke:#1c2323}}.axis{{stroke:#4a5555}}
.t{{fill:#d6dcdc}}.lab{{fill:#d6dcdc}}.c0{{stroke:#8a9696;fill:#8a9696}}.c1{{stroke:#3fd0c0;fill:#3fd0c0}}}}
</style>
<rect class="bg" width="{w}" height="{h}"/>
<text class="t" x="{l}" y="26">{}</text>
<text class="s" x="{l}" y="44">{}</text>
"##,
        esc(title),
        esc(title),
        esc(subtitle)
    );
    // Gridlines: x every 0.05, y at each power of ten.
    let mut x = x0;
    while x <= x1 + 1e-9 {
        let xp = px(x);
        let _ = write!(
            s,
            r#"<line class="grid" x1="{xp:.1}" y1="{t}" x2="{xp:.1}" y2="{:.1}"/><text x="{xp:.1}" y="{:.1}" text-anchor="middle">{x:.2}</text>"#,
            h - b,
            h - b + 18.0
        );
        x += 0.05;
    }
    let mut yv = y0;
    while yv <= y1 * 1.0001 {
        let yp = py(yv);
        let label = if yv >= 1000.0 {
            format!("{}k", yv / 1000.0)
        } else {
            format!("{yv}")
        };
        let _ = write!(
            s,
            r#"<line class="grid" x1="{l}" y1="{yp:.1}" x2="{:.1}" y2="{yp:.1}"/><text x="{:.1}" y="{:.1}" text-anchor="end">{label}</text>"#,
            w - r,
            l - 8.0,
            yp + 4.0
        );
        yv *= 10.0;
    }
    let _ = write!(
        s,
        r#"<line class="axis" x1="{l}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/><line class="axis" x1="{l}" y1="{t}" x2="{l}" y2="{:.1}"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle">recall@10</text>
<text x="18" y="{:.1}" text-anchor="middle" transform="rotate(-90 18 {:.1})">queries per second, one thread (log)</text>
"#,
        h - b,
        w - r,
        h - b,
        h - b,
        (l + w - r) / 2.0,
        h - 14.0,
        (t + h - b) / 2.0,
        (t + h - b) / 2.0
    );
    for (i, se) in series.iter().enumerate() {
        let class = if se.accent { "c1" } else { "c0" };
        let path: Vec<String> = se
            .points
            .iter()
            .map(|&(x, y)| format!("{:.1},{:.1}", px(x.clamp(x0, x1)), py(y)))
            .collect();
        let _ = write!(
            s,
            r#"<polyline class="ln {class}" points="{}"/>"#,
            path.join(" ")
        );
        for &(x, y) in &se.points {
            let _ = write!(
                s,
                r#"<circle class="{class}" cx="{:.1}" cy="{:.1}" r="3"/>"#,
                px(x.clamp(x0, x1)),
                py(y)
            );
        }
        let ly = h - b - 14.0 - 18.0 * (series.len() - 1 - i) as f64;
        let _ = write!(
            s,
            r#"<line class="ln {class}" x1="{:.1}" y1="{ly:.1}" x2="{:.1}" y2="{ly:.1}"/><text class="lab" x="{:.1}" y="{:.1}">{}</text>"#,
            l + 14.0,
            l + 38.0,
            l + 46.0,
            ly + 4.0,
            esc(&se.name)
        );
    }
    s.push_str("</svg>\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn produces_well_formed_output_for_any_input() {
        for series in [
            vec![],
            vec![Series {
                name: "a<b".into(),
                accent: true,
                points: vec![(0.9, 1000.0), (0.99, 100.0)],
            }],
            vec![Series {
                name: "flat".into(),
                accent: false,
                points: vec![(1.0, 5.0)],
            }],
        ] {
            let svg = recall_qps("t", "s", &series);
            assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
            assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
        }
    }
}
