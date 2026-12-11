//! e-1 CLI: verification, benchmarks, and deterministic artifact production
//! for the misaki_mincho atlas memory-representation experiment.
//!
//! Default run: load + validate the atlas, build the Unicode mapping, encode
//! every registered representation, verify byte-level determinism and exact
//! decode, write each artifact plus the shared Unicode index to the output
//! directory (default `target/e-1`), and benchmark decode, Unicode lookup,
//! and the raw uncompressed baseline.
//!
//! Deliberately clap-free: argument parsing is hand-rolled below.

// The library surface below is deliberately wider than what `main` itself
// exercises: unit tests and follow-up representations (e.g. the parts-based
// font) consume the rest of it.
#![allow(dead_code)]

mod atlas;
mod bench;
mod bitio;
mod checksum;
mod font;
mod formats;
mod glyph;
mod index;
mod jis;
mod ml;
mod parts;
mod range;
mod train;
#[cfg(feature = "gpu-training")]
mod train_gpu;

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bench::{Rng, measure};
use font::FontData;
use formats::GlyphFormat;
use jis::Cell;

const DEFAULT_BENCH_MS: u64 = 60;
const DEFAULT_BENCH_ROUNDS: u32 = 5;

fn default_font_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png")
}

fn default_out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/e-1")
}

const HELP: &str = "\
e-1 — misaki bitmap font representation experiment

USAGE:
  e-1 [OPTIONS]
  e-1 --ml-score <INPUT> <OUTPUT>

OPTIONS:
  --font <PATH>        Atlas PNG to load (default: source-fonts misaki_mincho.png)
  --out <DIR>          Output directory for artifacts (default: target/e-1)
  --ml-score <IN> <OUT> Score an MLA1 atlas batch (see src/ml.rs) against the real
                       font and write MLS1 candidate sizes to OUT; skips normal
                       atlas/font generation entirely
  --format <NAME>      Restrict to a format name; repeatable or comma-separated
  --list-formats       Print the representation registry and exit
  --verify-only        Verify encodings only; skip benchmarks
  --bench-ms <MS>      Calibration time target per scenario (default 60)
  --bench-rounds <N>   Timed rounds per scenario (default 5)
  --dump-cell <K:T>    Print the 8x8 glyph of atlas cell ku K, ten T and exit
  -h, --help           This help
";

struct Args {
    font: PathBuf,
    out: PathBuf,
    ml_score: Option<(PathBuf, PathBuf)>,
    only: Option<Vec<String>>,
    list_formats: bool,
    verify_only: bool,
    bench_ms: u64,
    bench_rounds: u32,
    dump_cell: Option<Cell>,
}

fn parse_args(argv: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut args = Args {
        font: default_font_path(),
        out: default_out_dir(),
        ml_score: None,
        only: None,
        list_formats: false,
        verify_only: false,
        bench_ms: DEFAULT_BENCH_MS,
        bench_rounds: DEFAULT_BENCH_ROUNDS,
        dump_cell: None,
    };
    let mut only: Vec<String> = Vec::new();
    let mut it = argv;
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} requires a value"));
        match a.as_str() {
            "--font" => args.font = PathBuf::from(value("--font")?),
            "--out" => args.out = PathBuf::from(value("--out")?),
            "--ml-score" => {
                let input = PathBuf::from(value("--ml-score")?);
                let output = PathBuf::from(
                    it.next()
                        .ok_or("--ml-score requires two arguments: INPUT OUTPUT")?,
                );
                args.ml_score = Some((input, output));
            }
            "--format" => {
                let v = value("--format")?;
                only.extend(v.split(',').map(|s| s.trim().to_string()));
            }
            "--list-formats" => args.list_formats = true,
            "--verify-only" => args.verify_only = true,
            "--bench-ms" => {
                args.bench_ms = value("--bench-ms")?
                    .parse()
                    .map_err(|_| "--bench-ms expects a number of milliseconds")?;
            }
            "--bench-rounds" => {
                args.bench_rounds = value("--bench-rounds")?
                    .parse()
                    .map_err(|_| "--bench-rounds expects a number")?;
                if args.bench_rounds == 0 {
                    return Err("--bench-rounds must be >= 1".into());
                }
            }
            "--dump-cell" => {
                let v = value("--dump-cell")?;
                let (k, t) = v
                    .split_once(':')
                    .ok_or("--dump-cell expects KU:TEN, e.g. 13:1")?;
                let ku = k.parse().map_err(|_| "--dump-cell KU must be a number")?;
                let ten = t.parse().map_err(|_| "--dump-cell TEN must be a number")?;
                args.dump_cell = Some(Cell::new(ku, ten).ok_or("--dump-cell out of 1..=94 range")?);
            }
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown option: {other}\n\n{HELP}")),
        }
    }
    args.only = (!only.is_empty()).then_some(only);
    Ok(args)
}

fn main() {
    let argv = std::env::args().skip(1);
    let args = match parse_args(argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), String> {
    // ---- Batch atlas scoring: handled before any ordinary atlas/font
    // generation, and independent of every other option.
    if let Some((input, output)) = args.ml_score {
        let summary = ml::run_ml_score(&input, &output)?;
        println!("{summary}");
        return Ok(());
    }

    let registry = formats::all_formats();

    if args.list_formats {
        let name_w = registry
            .iter()
            .map(|f| f.name().len())
            .max()
            .unwrap_or(14)
            .max(14);
        println!("registered representations:");
        for f in &registry {
            println!(
                "  {:<name_w$} id={:<2} {}",
                f.name(),
                f.id(),
                f.description(),
                name_w = name_w
            );
        }
        println!(
            "  {:<name_w$} ids {}..=255 free for extensions (e.g. a parts-based font)",
            "(free)",
            formats::ids::EXTENSION_BASE,
            name_w = name_w
        );
        return Ok(());
    }

    // ---- Load and validate the atlas.
    let t0 = Instant::now();
    let loaded = atlas::Atlas::load_png(&args.font)
        .map_err(|e| format!("loading {}: {e}", args.font.display()))?;
    println!(
        "atlas: {} ({} px, {} nonblank cells) in {:?}",
        args.font.display(),
        atlas::ATLAS_PIXELS,
        loaded.nonblank_count(),
        t0.elapsed()
    );

    if let Some(cell) = args.dump_cell {
        let g = loaded.cell(cell);
        let scalar = jis::scalar_for_cell(cell);
        println!(
            "cell {}-{} -> {:?} (shift-jis {:02X}{:02X}):",
            cell.ku,
            cell.ten,
            scalar,
            jis::jis_to_shift_jis(cell)[0],
            jis::jis_to_shift_jis(cell)[1]
        );
        for row in g.rows() {
            println!("{row:08b}");
        }
        return Ok(());
    }

    // ---- Build the font: mapping, index, duplicate resolution.
    let (font, report) =
        FontData::build(&loaded).map_err(|e| format!("atlas -> Unicode mapping failed: {e}"))?;
    print!("{}", report);
    let index = font.index().clone();

    // ---- Select formats.
    let selected: Vec<Box<dyn GlyphFormat>> = match &args.only {
        None => registry,
        Some(names) => {
            let mut chosen = Vec::new();
            for name in names {
                let f = registry.iter().find(|f| f.name() == name).ok_or_else(|| {
                    format!(
                        "unknown format {name:?}; known: {}",
                        registry
                            .iter()
                            .map(|f| f.name())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
                chosen.push(dyn_clone_boxed(f.as_ref()));
            }
            chosen
        }
    };

    // ---- Encode, verify determinism + exact decode, write artifacts.
    std::fs::create_dir_all(&args.out)
        .map_err(|e| format!("creating output dir {}: {e}", args.out.display()))?;
    let index_bytes = index.to_bytes();
    let index_path = args.out.join("unicode-index.bin");
    std::fs::write(&index_path, &index_bytes)
        .map_err(|e| format!("writing {}: {e}", index_path.display()))?;
    println!(
        "unicode-index.bin: {} bytes ({} scalars, {} pages) — shared by every format",
        index_bytes.len(),
        index.len(),
        index.page_count()
    );

    let mut encodings: Vec<(Box<dyn GlyphFormat>, Vec<u8>)> = Vec::new();
    // Name column adapts to the longest registered label (predictive
    // formats carry long descriptive names).
    let name_w = selected
        .iter()
        .map(|f| f.name().len())
        .max()
        .unwrap_or(14)
        .max(14);
    println!();
    println!(
        "{:<name_w$} {:>9} {:>12} {:>10} {:>8} {:>12}",
        "format",
        "blob B",
        "blob+index B",
        "vs raw",
        "vs atlas",
        "encode ms",
        name_w = name_w
    );
    let raw_bytes = font.raw_glyph_bytes();
    let atlas_bytes = atlas::Atlas::unpacked_bytes();
    for f in &selected {
        let t = Instant::now();
        let blob_bytes = f
            .encode(&font)
            .map_err(|e| format!("encoding {}: {e}", f.name()))?;
        let encode_ms = t.elapsed().as_secs_f64() * 1e3;
        let deterministic = f
            .encode_twice_is_identical(&font)
            .map_err(|e| format!("encoding {}: {e}", f.name()))?;
        if !deterministic {
            return Err(format!("{}: encoding is not deterministic", f.name()));
        }
        // Exact decode verification for every rank, straight from the blob.
        // Scoped so the blob borrow ends before `blob_bytes` moves into the
        // benchmark list.
        {
            let src = f
                .open(&blob_bytes, &index)
                .map_err(|e| format!("opening {} blob: {e}", f.name()))?;
            if src.glyph_count() != font.glyph_count() {
                return Err(format!(
                    "{}: glyph count {} != {}",
                    f.name(),
                    src.glyph_count(),
                    font.glyph_count()
                ));
            }
            for (r, want) in font.glyphs().iter().enumerate() {
                if src.glyph(r).expect("rank in range") != *want {
                    return Err(format!("{}: rank {r} decodes wrong", f.name()));
                }
            }
        }
        let path = args.out.join(format!("{}.bin", f.name()));
        std::fs::write(&path, &blob_bytes)
            .map_err(|e| format!("writing {}: {e}", path.display()))?;

        println!(
            "{:<name_w$} {:>9} {:>12} {:>8.1}% {:>9.1}% {:>12.2}",
            f.name(),
            blob_bytes.len(),
            blob_bytes.len() + index_bytes.len(),
            pct(blob_bytes.len(), raw_bytes),
            pct(blob_bytes.len(), atlas_bytes),
            encode_ms,
            name_w = name_w
        );
        encodings.push((dyn_clone_boxed(f.as_ref()), blob_bytes));
    }
    println!(
        "raw reference: {} B per-rank glyph blob ({} B with shared index); \
         unpacked 94x94 atlas = {atlas_bytes} B",
        raw_bytes,
        raw_bytes + index_bytes.len()
    );

    if args.verify_only {
        println!("verify-only: benchmarks skipped");
        return Ok(());
    }

    // ---- Benchmarks.
    let queries = build_queries(&index);
    let target = Duration::from_millis(args.bench_ms.clamp(1, 5_000));
    println!();
    println!(
        "benchmarks: calibration target {target:?}, {} timed rounds per scenario",
        args.bench_rounds
    );
    println!();
    println!(
        "{:<name_w$} {:>14} {:>14} {:>14} {:>12}",
        "format",
        "decode ns/g",
        "lookup ns/g",
        "index-only ns",
        "ops/round",
        name_w = name_w
    );
    for (f, blob_bytes) in &encodings {
        let src = f
            .open(blob_bytes, &index)
            .map_err(|e| format!("opening {} blob: {e}", f.name()))?;
        let count = src.glyph_count();

        // Scenario 1: rank -> exact glyph decode.
        let mut i = 0u64;
        let mut decode_f = || {
            let r = (i % count.max(1) as u64) as usize;
            i += 1;
            let g = src.glyph(r).expect("bench rank in range");
            black_box(g.bits())
        };
        let decode = measure(64, target, args.bench_rounds, &mut decode_f);

        // Scenario 2: Unicode codepoint -> lookup + exact decode, mixed with
        // missing codepoints that must return None. Uses the Result-returning
        // lookup so a decode failure would panic, not masquerade as a miss.
        let mut j = 0u64;
        let mut lookup_f = || {
            let (cp, _) = &queries[(j % queries.len() as u64) as usize];
            j += 1;
            let bits = match src.decode_by_unicode(*cp) {
                Ok(Some(g)) => g.bits(),
                Ok(None) => u64::MAX,
                Err(e) => panic!("{}: bench decode failed: {e}", f.name()),
            };
            black_box(bits)
        };
        let lookup = measure(64, target, args.bench_rounds, &mut lookup_f);

        // Scenario 3: index-only (codepoint -> rank), GOAL.md asks for this
        // to be benchmarked separately where useful.
        let mut k = 0u64;
        let mut index_f = || {
            let (cp, _) = &queries[(k % queries.len() as u64) as usize];
            k += 1;
            black_box(index.rank(*cp).map(|r| r as u64).unwrap_or(u64::MAX))
        };
        let index_only = measure(256, target, args.bench_rounds, &mut index_f);

        println!(
            "{:<name_w$} {:>14.1} {:>14.1} {:>14.1} {:>12}",
            f.name(),
            decode.ns_per_op_median,
            lookup.ns_per_op_median,
            index_only.ns_per_op_median,
            decode.ops_per_round,
            name_w = name_w
        );
    }

    println!();
    println!(
        "lookup scenario mixes {} present and {} deliberately missing codepoints",
        queries.iter().filter(|(_, hit)| *hit).count(),
        queries.iter().filter(|(_, hit)| !*hit).count()
    );
    println!("artifacts written to {}", args.out.display());
    Ok(())
}

fn pct(value: usize, reference: usize) -> f64 {
    if reference == 0 {
        0.0
    } else {
        (value as f64 / reference as f64 - 1.0) * 100.0
    }
}

/// Re-box a trait object (the CLI holds formats both as registry entries and
/// alongside their blobs). Built-in ids are recreated directly; extension
/// ids (e.g. a future parts-based font registered in [`formats::all_formats`])
/// are looked up in the registry, so integration needs no change here.
fn dyn_clone_boxed(f: &dyn GlyphFormat) -> Box<dyn GlyphFormat> {
    match f.id() {
        formats::ids::RAW => Box::new(formats::raw::Raw),
        formats::ids::DEDUP => Box::new(formats::dedup::Dedup),
        formats::ids::HUF_ROWPOS => Box::new(formats::huffman::RowHuffman::ROW8),
        formats::ids::HUF_ROW16 => Box::new(formats::huffman::RowHuffman::ROW16),
        formats::ids::HUF_ROW64 => Box::new(formats::huffman::RowHuffman::ROW64),
        formats::ids::HUF_PREVROW => Box::new(formats::huffman::PrevRowHuffman),
        formats::ids::ROWDICT => Box::new(formats::rowdict::RowDict),
        formats::ids::PACKED7 => Box::new(formats::packed7::Packed7),
        formats::ids::HUF7_ROW16 => Box::new(formats::huffman::Huf7Row16),
        formats::ids::HUF7_ROW64 => Box::new(formats::huffman::Huf7Row64),
        formats::ids::HUF7_SHARED => Box::new(formats::huffman::Huf7Shared64),
        formats::ids::HUF7_BAND => Box::new(formats::huffman::Huf7Band64),
        formats::ids::HUF7_BAND_TRANSPOSE => Box::new(formats::huffman::Huf7Band64Transpose),
        other => formats::all_formats()
            .into_iter()
            .find(|g| g.id() == other)
            .unwrap_or_else(|| panic!("unregistered format id {other}")),
    }
}

/// Deterministic benchmark query list: every present scalar plus interleaved
/// missing ones (neighbouring codepoints chosen from the index itself).
fn build_queries(index: &index::UnicodeIndex) -> Vec<(char, bool)> {
    let mut queries: Vec<(char, bool)> = Vec::new();
    let mut rng = Rng::new(0xE1_5EED_2026);
    // Fisher-Yates-ish shuffle with the deterministic rng.
    let mut present: Vec<char> = index.scalars().collect();
    for i in (1..present.len()).rev() {
        let j = (rng.next() as usize) % (i + 1);
        present.swap(i, j);
    }
    for (n, &cp) in present.iter().enumerate() {
        queries.push((cp, true));
        if n % 3 == 0 {
            // Find a missing scalar deterministically near the present one.
            let mut miss = None;
            for delta in [1u32, 2, 3, 5, 7, 11] {
                let cand = (cp as u32).wrapping_add(delta);
                if let Some(c) = char::from_u32(cand) {
                    if index.rank(c).is_none() {
                        miss = Some(c);
                        break;
                    }
                }
                let cand = (cp as u32).wrapping_sub(delta);
                if let Some(c) = char::from_u32(cand) {
                    if index.rank(c).is_none() {
                        miss = Some(c);
                        break;
                    }
                }
            }
            if let Some(c) = miss {
                queries.push((c, false));
            }
        }
    }
    queries
}

#[cfg(test)]
mod arg_tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Args, String> {
        parse_args(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn ml_score_takes_two_paths() {
        let args = parse(&["--ml-score", "batch.mla1", "scores.mls1"]).expect("parses");
        assert_eq!(
            args.ml_score,
            Some((PathBuf::from("batch.mla1"), PathBuf::from("scores.mls1")))
        );
        // Defaults of every other option are untouched.
        assert_eq!(args.font, default_font_path());
        assert_eq!(args.out, default_out_dir());
        assert!(!args.verify_only);
    }

    #[test]
    fn ml_score_requires_two_arguments() {
        assert!(
            parse(&["--ml-score", "batch.mla1"])
                .err()
                .expect("missing OUTPUT")
                .contains("--ml-score requires two arguments")
        );
        assert!(parse(&["--ml-score"]).is_err());
    }

    #[test]
    fn ml_score_coexists_with_options() {
        // Options after --ml-score still parse; scoring itself ignores them.
        let args = parse(&["--ml-score", "in", "out", "--bench-ms", "5"]).expect("parses");
        assert_eq!(args.bench_ms, 5);
        assert!(args.ml_score.is_some());
    }

    #[test]
    fn existing_behavior_unchanged() {
        assert!(parse(&[]).is_ok());
        let args = parse(&["--verify-only", "--format", "raw,dedup"]).expect("parses");
        assert!(args.verify_only);
        assert_eq!(
            args.only,
            Some(vec!["raw".to_string(), "dedup".to_string()])
        );
        assert!(args.ml_score.is_none());
        assert!(parse(&["--bogus"]).is_err());
        assert!(parse(&["--bench-rounds", "0"]).is_err());
    }
}
