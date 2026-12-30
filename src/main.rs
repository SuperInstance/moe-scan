//! `moe-scan` — static MoE structure analysis for GGUF files.
//!
//! Subcommands: `inventory` (metadata-only), `stats` (sampled per-expert
//! statistics), `hot-cold` (heuristic ranking). Exit codes: 0 = scanned
//! successfully · 1 = valid GGUF with **no MoE structure** found (diff(1)-style
//! negative) · 2 = usage or I/O error.

use std::process::ExitCode;
use std::time::Instant;

use moe_scan::{hot_cold_json, inventory, inventory_json, open, scan_layer, stats_json, ScanOptions, SCHEMA};

const USAGE: &str = "usage: moe-scan <inventory|stats|hot-cold> FILE.gguf [options]

  inventory  FILE.gguf [--json]
             MoE discovery from the tensor directory only (no data reads):
             naming pattern, layers, experts, dtypes, shapes, router metadata.

  stats      FILE.gguf [--layer N] [--sample-blocks M] [--full] [--json]
             Per-expert sampled statistics + router metrics. M = max quant
             super-blocks read per expert x role (default 64). --full reads
             every block (exact, slow on big models). --layer limits to one
             layer; without it all MoE layers are scanned.

  hot-cold   FILE.gguf [--top N] [--layer N] [--sample-blocks M] [--json]
             Heuristic hot/cold expert ranking (weight magnitude x router
             prior; not ground truth). Default top = 5.

Common: --version, -h/--help. Exit: 0 ok · 1 no MoE found · 2 error.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("moe-scan: error: {msg}");
            eprintln!("RESULT status=error msg=\"{msg}\"");
            ExitCode::from(2)
        }
    }
}

struct Flags {
    json: bool,
    layer: Option<u32>,
    sample_blocks: usize,
    full: bool,
    top: usize,
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        if args.is_empty() {
            return Err("no arguments\n{USAGE}".to_string());
        }
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--version") {
        println!("moe-scan {VERSION} (schema {SCHEMA})");
        return Ok(ExitCode::SUCCESS);
    }
    let cmd = args[0].as_str();
    if !matches!(cmd, "inventory" | "stats" | "hot-cold") {
        return Err(format!("unknown subcommand {cmd:?}\n{USAGE}"));
    }
    let mut file: Option<String> = None;
    let mut flags = Flags { json: false, layer: None, sample_blocks: 64, full: false, top: 5 };
    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "--json" => flags.json = true,
            "--full" => flags.full = true,
            "--layer" => {
                let v = args.get(i + 1).ok_or("--layer needs a value")?;
                flags.layer = Some(v.parse::<u32>().map_err(|_| format!("bad --layer {v:?}"))?);
                i += 1;
            }
            "--sample-blocks" => {
                let v = args.get(i + 1).ok_or("--sample-blocks needs a value")?;
                flags.sample_blocks = v.parse::<usize>().map_err(|_| format!("bad --sample-blocks {v:?}"))?;
                if flags.sample_blocks == 0 {
                    return Err("--sample-blocks must be >= 1".into());
                }
                i += 1;
            }
            "--top" => {
                let v = args.get(i + 1).ok_or("--top needs a value")?;
                flags.top = v.parse::<usize>().map_err(|_| format!("bad --top {v:?}"))?;
                i += 1;
            }
            s if s.starts_with("--") => return Err(format!("unknown flag {s:?}")),
            p => {
                if file.is_some() {
                    return Err("only one GGUF file is accepted (split GGUFs must be merged first for 0.1.0)".into());
                }
                file = Some(p.to_string());
            }
        }
        i += 1;
    }
    let file = file.ok_or_else(|| format!("no input file\n{USAGE}"))?;

    let t0 = Instant::now();
    let g = open(&file).map_err(|e| format!("{file}: {e}"))?;
    let inv = inventory(&g);
    let ms = t0.elapsed().as_millis();

    match cmd {
        "inventory" => {
            if inv.layers.is_empty() {
                if flags.json {
                    println!("{}", inventory_json(&inv, &file));
                } else {
                    println!("moe-scan {VERSION} {SCHEMA} inventory");
                    println!("file: {file}: no MoE expert tensors found (arch {:?}, {} tensors)", inv.architecture, inv.tensor_count);
                }
                println!("RESULT status=no-moe file={file} elapsed_ms={ms}");
                return Ok(ExitCode::from(1));
            }
            if flags.json {
                println!("{}", inventory_json(&inv, &file));
            } else {
                print_inventory_human(&inv, &file);
            }
            println!(
                "RESULT status=ok file={file} layers={} experts_per_layer={} pattern={} elapsed_ms={ms}",
                inv.layers.len(),
                inv.layers.first().map(|l| l.n_experts).unwrap_or(0),
                inv.layers.first().map(|l| l.pattern.as_str()).unwrap_or("none"),
            );
            Ok(ExitCode::SUCCESS)
        }
        "stats" | "hot-cold" => {
            if inv.layers.is_empty() {
                println!("RESULT status=no-moe file={file} elapsed_ms={ms}");
                return Ok(ExitCode::from(1));
            }
            let opts = ScanOptions { sample_blocks: flags.sample_blocks, full: flags.full };
            let layers: Vec<u32> = match flags.layer {
                Some(n) => {
                    if !inv.layers.iter().any(|l| l.layer == n) {
                        return Err(format!("layer {n} is not an MoE layer in this file"));
                    }
                    vec![n]
                }
                None => inv.layers.iter().map(|l| l.layer).collect(),
            };
            let t1 = Instant::now();
            let mut all = Vec::new();
            for l in &layers {
                all.push(scan_layer(&g, &inv, *l, &opts).map_err(|e| format!("layer {l}: {e}"))?);
            }
            let sms = t1.elapsed().as_millis();
            if cmd == "stats" {
                if flags.json {
                    println!("{}", stats_json(&inv, &file, &all, &opts));
                } else {
                    print_stats_human(&inv, &all, &opts, flags.top);
                }
                println!(
                    "RESULT status=ok file={file} section=stats mode={} layers_scanned={} experts_scanned={} bytes_read={} elapsed_ms={sms}",
                    if opts.full { "exact" } else { "sampled" },
                    all.len(),
                    all.iter().map(|l| l.experts.len()).sum::<usize>(),
                    all.iter().map(|l| l.bytes_read).sum::<u64>(),
                );
            } else {
                if flags.json {
                    println!("{}", hot_cold_json(&inv, &file, &all, flags.top));
                } else {
                    for ls in &all {
                        println!("layer {}:", ls.layer);
                        for (tag, ids) in [("hot ", ls.hot_order.iter().take(flags.top).copied().collect::<Vec<_>>()), ("cold", ls.hot_order.iter().rev().take(flags.top).copied().collect::<Vec<_>>())] {
                            let cells: Vec<String> = ids
                                .iter()
                                .map(|id| format!("#{id}={:.4}", ls.experts[*id].heat))
                                .collect();
                            println!("  {tag}: {}", cells.join(" "));
                        }
                    }
                }
                println!(
                    "RESULT status=ok file={file} section=hot-cold layers_scanned={} top={} bytes_read={} elapsed_ms={sms} caveat=heuristic"
                , all.len(), flags.top, all.iter().map(|l| l.bytes_read).sum::<u64>());
            }
            Ok(ExitCode::SUCCESS)
        }
        _ => unreachable!(),
    }
}

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_inventory_human(inv: &moe_scan::Inventory<'_>, file: &str) {
    println!("moe-scan {VERSION} {SCHEMA} inventory");
    println!(
        "file: {file} · {:.1} GiB · gguf v{} · arch {:?} · file_type {} · {} tensors · align {}",
        inv.file_size as f64 / (1u64 << 30) as f64,
        inv.gguf_version,
        inv.architecture.as_deref().unwrap_or("?"),
        inv.file_type.unwrap_or(0),
        inv.tensor_count,
        inv.alignment
    );
    let pat = inv.layers.first().map(|l| l.pattern.as_str()).unwrap_or("none");
    println!("moe layers: {} · naming pattern: {pat}", inv.layers.len());
    let (total_experts, total_bytes) = moe_scan::totals(inv);
    println!(
        "experts: {} per layer (observed) · metadata: n_expert={}, n_expert_used={} · fanout {}/{} · total {} experts, {:.2} GiB expert weights",
        inv.layers.first().map(|l| l.n_experts).unwrap_or(0),
        inv.routing.n_expert.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
        inv.routing.n_expert_used.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
        inv.routing.n_expert_used.unwrap_or(0),
        inv.routing.n_expert.unwrap_or(0),
        total_experts,
        total_bytes as f64 / (1u64 << 30) as f64
    );
    for l in &inv.layers[..1usize.min(inv.layers.len())] {
        print!("layer {} roles: ", l.layer);
        let mut first = true;
        for (k, ri) in &l.roles {
            if !first {
                print!(" · ");
            }
            first = false;
            print!("{} {} [{}]", k, ri.dtype, ri.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","));
            if let Some(b) = ri.bytes_per_expert {
                print!(" {b}B/expert");
            }
        }
        println!();
    }
    if !inv.shared_expert_tensors.is_empty() {
        println!("shared experts: {} tensors (e.g. {})", inv.shared_expert_tensors.len(), inv.shared_expert_tensors[0]);
    }
    let any_bias: Vec<&str> = inv.layers.iter().flat_map(|l| l.expert_bias.iter().map(|s| s.as_str())).take(2).collect();
    if !any_bias.is_empty() {
        println!("expert bias tensors: e.g. {} (gpt-oss style learned routing bias)", any_bias[0]);
    }
    if !inv.routing.keys.is_empty() {
        println!("expert metadata keys:");
        for (k, v) in &inv.routing.keys {
            println!("  {k} = {v}");
        }
    }
    for m in &inv.routing.mismatches {
        println!("MISMATCH: {m}");
    }
    if !inv.anomalies.is_empty() {
        println!("anomalies: {}", inv.anomalies.len());
        for a in inv.anomalies.iter().take(10) {
            println!("  {a}");
        }
    }
}

fn print_stats_human(inv: &moe_scan::Inventory<'_>, all: &[moe_scan::LayerStats], opts: &ScanOptions, top: usize) {
    let mode = if opts.full { "exact (full read)" } else { "sampled estimates" };
    println!("moe-scan {VERSION} {SCHEMA} stats · mode {mode} · sample_blocks {}", opts.sample_blocks);
    for ls in all {
        let li = inv.layers.iter().find(|l| l.layer == ls.layer).unwrap();
        println!("layer {} · {} experts · pattern {} · read {} bytes", ls.layer, li.n_experts, li.pattern.as_str(), ls.bytes_read);
        if let Some(h) = ls.router_entropy_bits {
            println!("  router prior entropy: {h:.4} bits (max {:.4})", (li.n_experts as f64).log2());
        }
        println!("  {:>6} {:>10} {:>10} {:>10} {:>10} {:>9} {:>8}", "expert", "heat", "gate_rms", "up_rms", "down_rms", "entropy", "r_share");
        let show: Vec<usize> = {
            let mut v: Vec<usize> = ls.hot_order.iter().take(top).copied().collect();
            for id in ls.hot_order.iter().rev().take(top) {
                if !v.contains(id) {
                    v.push(*id);
                }
            }
            v
        };
        for id in show {
            let e = &ls.experts[id];
            let rms = |k: &str| e.roles.get(k).map(|s| format!("{:.5}", s.scale_rms)).unwrap_or_else(|| "-".into());
            let ent = e.roles.get("gate").and_then(|s| s.code_entropy_bits).map(|x| format!("{x:.3}")).unwrap_or_else(|| "-".into());
            let share = e.router_share.map(|x| format!("{x:.4}")).unwrap_or_else(|| "-".into());
            println!("  {:>6} {:>10.5} {:>10} {:>10} {:>10} {:>9} {:>8}", e.id, e.heat, rms("gate"), rms("up"), rms("down"), ent, share);
        }
        if !ls.dead_candidates.is_empty() {
            println!("  dead candidates (all sampled scales zero): {:?}", ls.dead_candidates);
        }
        for n in &ls.notes {
            println!("  note: {n}");
        }
    }
}
