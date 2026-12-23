// Author: Lechnio (https://github.com/Lechnio)
//! The README's brute-force table (`assets/brute-force.svg`): how long trying
//! every password of a length takes for each format, coloured by whether that
//! is worth doing. The speeds are `bench_all` results on an RTX 4070 Ti SUPER
//! (the faster of CUDA and OpenCL); update them and run
//! `cargo test --release write_brute_force_table -- --ignored`.

/// Format and passwords per second.
const SPEEDS: &[(&str, f64)] = &[
    ("ZipCrypto (deflate)", 50.0e9),
    ("PDF R5 (Acrobat 9)", 11.3e9),
    ("PDF R2 (RC4 40-bit)", 2.4e9),
    ("PDF R4 AES-128 (document)", 824e6),
    ("PDF R3/R4 RC4 (document)", 715e6),
    ("PDF R3/R4 ($pdf$ hash)", 126e6),
    ("ZIP AES-128/256", 11.2e6),
    ("PDF R6/R7 (AES-256)", 266e3),
    ("RAR 3.x/4.x", 190e3),
    ("RAR5", 150e3),
    ("7z", 54.4e3),
];

/// Character sets: name and size.
const SETS: &[(&str, u32)] = &[("digits", 10), ("letters a-Z", 52), ("letters + digits", 62), ("all printable", 95)];
const LENGTHS: &[i32] = &[6, 8, 10];

const DAY: f64 = 86400.0;
const MONTH: f64 = 30.0 * DAY;
/// Beyond this the hardware will have changed before the search could end.
const DECADE: f64 = 10.0 * 31_557_600.0;

fn duration(s: f64) -> String {
    if s < 1.0 {
        return "<1 s".into();
    }
    for (unit, div) in [("y", 31_557_600.0), ("d", 86_400.0), ("h", 3600.0), ("min", 60.0), ("s", 1.0)] {
        if s >= div {
            let v = s / div;
            return match (unit, v) {
                ("y", v) if v >= 1000.0 => ">1000 y".into(),
                (_, v) if v >= 10.0 => format!("{v:.0} {unit}"),
                _ => format!("{v:.1} {unit}"),
            };
        }
    }
    unreachable!()
}

/// Fill and text colours: green under a day, orange under a month, red under
/// ten years, dark red beyond (not worth estimating: the hardware will change first).
fn colours(s: f64) -> (&'static str, &'static str) {
    if s < DAY {
        ("#d8efc4", "#27500a")
    } else if s < MONTH {
        ("#fbe1b4", "#633806")
    } else if s < DECADE {
        ("#f6c9c9", "#791f1f")
    } else {
        ("#7a1f1f", "#fbe3e3")
    }
}

fn svg() -> String {
    let (name_w, cell_w, row_h, head_h) = (200.0, 66.0, 26.0, 50.0);
    let width = name_w + cell_w * (SETS.len() * LENGTHS.len()) as f64 + 2.0;
    let height = head_h + row_h * SPEEDS.len() as f64 + 40.0;
    let text = |x: f64, y: f64, anchor: &str, weight: u32, size: u32, fill: &str, s: &str| {
        let s = s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        format!(r#"<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{fill}">{s}</text>"#)
    };
    let mut out = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">"#
    );
    out += &format!(r##"<rect width="{width}" height="{height}" rx="8" fill="#ffffff"/>"##);
    for (i, (set, _)) in SETS.iter().enumerate() {
        let x = name_w + cell_w * (i * LENGTHS.len()) as f64;
        out += &text(x + cell_w * 1.5, 20.0, "middle", 600, 13, "#2c2c2c", set);
        for (j, len) in LENGTHS.iter().enumerate() {
            out += &text(x + cell_w * (j as f64 + 0.5), 40.0, "middle", 400, 12, "#5e5e5e", &format!("{len} chars"));
        }
    }
    for (r, (name, speed)) in SPEEDS.iter().enumerate() {
        let y = head_h + row_h * r as f64;
        out += &text(8.0, y + 17.0, "start", 400, 13, "#2c2c2c", name);
        for (i, (_, size)) in SETS.iter().enumerate() {
            for (j, len) in LENGTHS.iter().enumerate() {
                let seconds = (*size as f64).powi(*len) / speed;
                let (fill, ink) = colours(seconds);
                let x = name_w + cell_w * (i * LENGTHS.len() + j) as f64;
                out += &format!(r##"<rect x="{}" y="{}" width="{}" height="{}" fill="{fill}" stroke="#ffffff" stroke-width="1.5"/>"##, x, y, cell_w, row_h);
                out += &text(x + cell_w / 2.0, y + 17.0, "middle", 400, 12, ink, &duration(seconds));
            }
        }
    }
    let legend_y = head_h + row_h * SPEEDS.len() as f64 + 24.0;
    let mut x = 8.0;
    for (label, s) in [("under a day", 1.0), ("under a month", DAY * 2.0), ("under 10 years", MONTH * 2.0), ("over 10 years", DECADE * 2.0)] {
        let (fill, _) = colours(s);
        out += &format!(r#"<rect x="{x}" y="{}" width="14" height="14" rx="3" fill="{fill}"/>"#, legend_y - 11.0);
        out += &text(x + 20.0, legend_y, "start", 400, 12, "#2c2c2c", label);
        x += 125.0;
    }
    out += &text(width - 8.0, legend_y, "end", 400, 12, "#5e5e5e", "every password of the length, RTX 4070 Ti SUPER");
    out += "</svg>\n";
    out
}

#[test]
#[ignore]
fn write_brute_force_table() {
    std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/brute-force.svg"), svg()).unwrap();
}

#[test]
fn durations_read_short() {
    assert_eq!(duration(0.5), "<1 s");
    assert_eq!(duration(90.0), "1.5 min");
    assert_eq!(duration(40.0 * 86400.0), "40 d");
    assert_eq!(duration(3e12), ">1000 y");
}
