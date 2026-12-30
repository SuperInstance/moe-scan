//! Integration tests: synthetic mini-MoE GGUF fixtures (packed-3D and
//! per-expert naming) with exact expectations, plus #[ignore] real-file
//! tests for the fleet's Qwen3-VL-30B-A3B / gpt-oss GGUFs.

use std::fs;
use std::path::{Path, PathBuf};

use moe_scan::{inventory, open, scan_layer, ScanOptions};

// --- tiny GGUF v3 writer (test-only) --------------------------------------

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

enum KvVal {
    Str(String),
    U32(u32),
}
struct KV {
    key: String,
    val: KvVal,
}
struct TT {
    name: String,
    dtype: u32,
    dims: Vec<u64>,
    data: Vec<u8>,
}

fn write_gguf(path: &Path, kvs: &[KV], tensors: &[TT]) {
    let mut head: Vec<u8> = Vec::new();
    head.extend_from_slice(b"GGUF");
    put_u32(&mut head, 3);
    put_u64(&mut head, tensors.len() as u64);
    put_u64(&mut head, kvs.len() as u64);
    for kv in kvs {
        put_str(&mut head, &kv.key);
        match &kv.val {
            KvVal::Str(s) => {
                put_u32(&mut head, 8);
                put_str(&mut head, s);
            }
            KvVal::U32(x) => {
                put_u32(&mut head, 4);
                put_u32(&mut head, *x);
            }
        }
    }
    let mut off: u64 = 0;
    let mut dir: Vec<u8> = Vec::new();
    for t in tensors {
        put_str(&mut dir, &t.name);
        put_u32(&mut dir, t.dims.len() as u32);
        for d in &t.dims {
            put_u64(&mut dir, *d);
        }
        put_u32(&mut dir, t.dtype);
        put_u64(&mut dir, off);
        off += t.data.len() as u64;
        off = off.div_ceil(32) * 32;
    }
    let mut out = Vec::new();
    out.extend_from_slice(&head);
    out.extend_from_slice(&dir);
    let pad = (32 - (out.len() as u64 % 32)) % 32;
    out.extend_from_slice(&vec![0u8; pad as usize]);
    for t in tensors {
        out.extend_from_slice(&t.data);
        let pad = (32 - (t.data.len() as u64 % 32)) % 32;
        out.extend_from_slice(&vec![0u8; pad as usize]);
    }
    fs::write(path, out).unwrap();
}

const F16_025: u16 = 0x3400;
const F16_050: u16 = 0x3800;
const F16_075: u16 = 0x3A00;
const F16_100: u16 = 0x3C00;

/// One q4_K super-block: f16 d @0, f16 dmin @2, sixteen 6-bit scale/min
/// values @4..16, nibbles @16..144. Packs scale=`sc` for all 8 sub-blocks
/// and min=`min` for all 8, per the ggml interleave.
fn q4k_block(d: u16, dmin: u16, sc: u8, min: u8, qs: u8) -> Vec<u8> {
    let mut b = vec![0u8; 144];
    b[0..2].copy_from_slice(&d.to_le_bytes());
    b[2..4].copy_from_slice(&dmin.to_le_bytes());
    for j in 0..4usize {
        b[4 + j] = (sc & 0x3F) | ((sc >> 4) << 6);
        b[8 + j] = (min & 0x3F) | ((min >> 4) << 6);
        b[12 + j] = (sc & 0x0F) | ((min & 0x0F) << 4);
    }
    for x in &mut b[16..144] {
        *x = qs;
    }
    b
}

fn mxfp4_block(e: u8, qs: u8) -> Vec<u8> {
    let mut b = vec![0u8; 17];
    b[0] = e;
    for x in b[1..].iter_mut() {
        *x = qs;
    }
    b
}

fn q6k_block(d: u16, scale: i8) -> Vec<u8> {
    let mut b = vec![0u8; 210];
    for x in b[0..128].iter_mut() {
        *x = 0x0F;
    }
    for (i, x) in b[192..208].iter_mut().enumerate() {
        *x = if i < 12 { scale as u8 } else { (scale - 1) as u8 };
    }
    b[208..210].copy_from_slice(&d.to_le_bytes());
    b
}

fn expert_slice_q4k(d: u16, blocks_per_expert: usize, experts: usize) -> Vec<u8> {
    // sc=63, min=0, qs=0x0F -> every element scale = d*63, nibble entropy = 1 bit
    let blk = q4k_block(d, 0, 63, 0, 0x0F);
    let mut v = Vec::new();
    for _ in 0..blocks_per_expert * experts {
        v.extend_from_slice(&blk);
    }
    v
}

fn temp_path(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("moe-scan-it-{}-{}", std::process::id(), tag));
    fs::create_dir_all(&p).unwrap();
    p
}

fn kv(key: &str, val: KvVal) -> KV {
    KV { key: key.to_string(), val }
}
fn t(name: &str, dtype: u32, dims: &[u64], data: Vec<u8>) -> TT {
    TT { name: name.to_string(), dtype, dims: dims.to_vec(), data }
}
fn f32s(vals: &[f32]) -> Vec<u8> {
    let mut v = Vec::new();
    for x in vals {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

// --- fixture A: packed 3-D naming ------------------------------------------

fn build_packed(dir: &Path) -> PathBuf {
    // dims [64,64,4]: 4096 elems/expert = 16 q4_K blocks/expert
    let gate = expert_slice_q4k(F16_050, 16, 4);
    let up = expert_slice_q4k(F16_050, 16, 4);
    // down: per-expert super-block scale d = [0.25, 0.5, 1.0, 0.75]
    let down: Vec<u8> = [F16_025, F16_050, F16_100, F16_075]
        .into_iter()
        .flat_map(|d| expert_slice_q4k(d, 16, 1))
        .collect();
    // router dims [8,4]: ne0=8 (n_embd), ne1=4 experts; cols [1,1,1,2]
    let mut router = Vec::new();
    for e in 0..4usize {
        for _ in 0..8usize {
            router.extend_from_slice(&if e == 3 { 2.0f32 } else { 1.0f32 }.to_le_bytes());
        }
    }
    let kvs = vec![
        kv("general.architecture", KvVal::Str("testmoe".into())),
        kv("general.name", KvVal::Str("Test MoE packed".into())),
        kv("testmoe.expert_count", KvVal::U32(4)),
        kv("testmoe.experts_used", KvVal::U32(2)),
    ];
    let mut tensors = Vec::new();
    for lay in 0..2u32 {
        tensors.push(t(&format!("blk.{lay}.ffn_gate_exps.weight"), 12, &[64, 64, 4], gate.clone()));
        tensors.push(t(&format!("blk.{lay}.ffn_up_exps.weight"), 12, &[64, 64, 4], up.clone()));
        tensors.push(t(&format!("blk.{lay}.ffn_down_exps.weight"), 12, &[64, 64, 4], down.clone()));
        tensors.push(t(&format!("blk.{lay}.ffn_gate_inp.weight"), 0, &[8, 4], router.clone()));
        tensors.push(t(&format!("blk.{lay}.ffn_norm.weight"), 0, &[64], f32s(&[1.0; 64])));
    }
    // extras on layer 0 only: router bias, expert bias vector, shared expert
    tensors.push(t("blk.0.ffn_gate_inp.bias", 0, &[4], f32s(&[1.0, 0.0, 0.0, 0.0])));
    tensors.push(t("blk.0.ffn_gate_exps.bias", 0, &[4], f32s(&[0.5, 0.5, 0.5, 0.5])));
    tensors.push(t("blk.0.ffn_gate_shexp.weight", 12, &[64, 64], expert_slice_q4k(F16_050, 16, 1)));
    let p = dir.join("packed.gguf");
    write_gguf(&p, &kvs, &tensors);
    p
}

#[test]
fn packed_inventory_exact() {
    let dir = temp_path("packed");
    let file = build_packed(&dir);
    let g = open(&file).unwrap();
    let inv = inventory(&g);
    assert_eq!(inv.architecture.as_deref(), Some("testmoe"));
    assert_eq!(inv.layers.len(), 2);
    for l in &inv.layers {
        assert_eq!(l.pattern, moe_scan::Pattern::Packed3D);
        assert_eq!(l.n_experts, 4);
        assert_eq!(l.elems_per_expert, 4096);
        let gate = l.roles.get("gate").unwrap();
        assert_eq!(gate.dtype, "q4_K");
        assert_eq!(gate.dims, vec![64, 64, 4]);
        assert_eq!(gate.bytes_per_expert, Some(2304));
        assert_eq!(l.expert_bytes, 3 * 2304 * 4); // per-layer TOTAL expert bytes
        assert!(l.roles.contains_key("router"));
    }
    assert!(inv.layers[0].roles.contains_key("router_bias"));
    assert!(!inv.layers[1].roles.contains_key("router_bias"));
    assert!(inv.shared_expert_tensors.contains(&"blk.0.ffn_gate_shexp.weight".to_string()));
    assert_eq!(inv.layers[0].expert_bias, vec!["blk.0.ffn_gate_exps.bias".to_string()]);
    assert!(inv.anomalies.is_empty(), "anomalies: {:?}", inv.anomalies);
    assert_eq!(inv.routing.n_expert, Some(4));
    assert_eq!(inv.routing.n_expert_used, Some(2));
    assert!(inv.routing.mismatches.is_empty());
    fs::remove_dir_all(dir).ok();
}

#[test]
fn packed_stats_exact_values() {
    let dir = temp_path("packed-stats");
    let file = build_packed(&dir);
    let g = open(&file).unwrap();
    let inv = inventory(&g);
    let opts = ScanOptions { sample_blocks: 64, full: false }; // 64 >= 16 -> full coverage
    let ls = scan_layer(&g, &inv, 0, &opts).unwrap();
    let down_rms = [15.75f64, 31.5, 63.0, 47.25]; // d_e * 63
    for (e, exp) in ls.experts.iter().enumerate() {
        let wants = [("gate", 31.5f64), ("up", 31.5), ("down", down_rms[e])];
        for (role, want) in wants {
            let s = exp.roles.get(role).unwrap_or_else(|| panic!("expert {e} role {role} missing"));
            assert_eq!(s.blocks_total, 16);
            assert_eq!(s.blocks_sampled, 16);
            assert_eq!(s.bytes_read, 16 * 144);
            assert_eq!(s.scale_mean, want, "expert {e} {role} mean");
            assert_eq!(s.scale_max, want, "expert {e} {role} max");
            assert_eq!(s.scale_rms, want, "expert {e} {role} rms");
            assert_eq!(s.code_entropy_bits, Some(1.0));
        }
    }
    // router: l2 = sqrt(8)*[1,1,1,2]; bias [1,0,0,0]
    let l2 = ls.experts[0].router_l2.unwrap();
    assert_eq!(l2, (8.0f64).sqrt());
    assert_eq!(ls.experts[3].router_l2.unwrap(), 2.0 * (8.0f64).sqrt());
    assert_eq!(ls.experts[0].router_bias, Some(1.0));
    assert_eq!(ls.experts[1].router_bias, Some(0.0));
    let logits = [l2 + 1.0, l2, l2, 2.0 * (8.0f64).sqrt()];
    let want = moe_scan::softmax(&logits);
    for e in 0..4 {
        assert_eq!(ls.experts[e].router_share.unwrap(), want[e]);
    }
    let mut h = 0.0f64;
    for &p in &want {
        h -= p * p.log2();
    }
    assert_eq!(ls.router_entropy_bits, Some(h));
    // heat ranking: e3 dominates (magnitude + share), then e2, e0, e1
    assert_eq!(ls.hot_order, vec![3, 2, 0, 1]);
    assert!(ls.dead_candidates.is_empty());
    // sampling accounting with a cap below block count
    let opts2 = ScanOptions { sample_blocks: 4, full: false };
    let ls2 = scan_layer(&g, &inv, 1, &opts2).unwrap();
    for e in 0..4 {
        let s = ls2.experts[e].roles.get("gate").unwrap();
        assert_eq!(s.blocks_sampled, 4);
        assert_eq!(s.bytes_read, 4 * 144);
        assert_eq!(s.blocks_total, 16);
        // identical blocks -> sampled stats stay exact here
        assert_eq!(s.scale_rms, 31.5);
    }
    // json smoke
    let js = moe_scan::stats_json(&inv, "packed.gguf", &[ls], &opts);
    assert!(js.starts_with("{\"schema\":\"moe-scan/v1\",\"section\":\"stats\""));
    assert!(js.contains("\"scale_rms\":63"));
    fs::remove_dir_all(dir).ok();
}

// --- fixture B: per-expert naming ------------------------------------------

#[test]
fn per_expert_naming() {
    let dir = temp_path("pere");
    // layer 0: packed; layer 1: per-expert legacy names, 4 experts
    let mut tensors = Vec::new();
    tensors.push(t("blk.0.ffn_gate_exps.weight", 12, &[64, 64, 4], expert_slice_q4k(F16_050, 16, 4)));
    tensors.push(t("blk.0.ffn_up_exps.weight", 12, &[64, 64, 4], expert_slice_q4k(F16_050, 16, 4)));
    tensors.push(t("blk.0.ffn_down_exps.weight", 12, &[64, 64, 4], expert_slice_q4k(F16_050, 16, 4)));
    tensors.push(t("blk.0.ffn_gate_inp.weight", 0, &[8, 4], vec![0u8; 8 * 4 * 4]));
    let ds = [F16_025, F16_050, F16_075, F16_100];
    for (e, d) in ds.into_iter().enumerate() {
        tensors.push(t(&format!("blk.1.ffn_gate.{e}.weight"), 12, &[64, 64], expert_slice_q4k(d, 16, 1)));
        tensors.push(t(&format!("blk.1.ffn_up.{e}.weight"), 12, &[64, 64], expert_slice_q4k(F16_050, 16, 1)));
        tensors.push(t(&format!("blk.1.ffn_down.{e}.weight"), 12, &[64, 64], expert_slice_q4k(F16_050, 16, 1)));
    }
    let kvs = vec![
        kv("general.architecture", KvVal::Str("testmoe".into())),
        kv("testmoe.expert_count", KvVal::U32(4)),
    ];
    let file = dir.join("mixed.gguf");
    write_gguf(&file, &kvs, &tensors);

    let g = open(&file).unwrap();
    let inv = inventory(&g);
    assert_eq!(inv.layers.len(), 2);
    assert_eq!(inv.layers[0].pattern, moe_scan::Pattern::Packed3D);
    assert_eq!(inv.layers[1].pattern, moe_scan::Pattern::PerExpert);
    assert_eq!(inv.layers[1].n_experts, 4);
    assert_eq!(inv.layers[1].elems_per_expert, 4096);
    let opts = ScanOptions::default();
    let ls = scan_layer(&g, &inv, 1, &opts).unwrap();
    // gate rms = d_e * 63 = [15.75, 31.5, 47.25, 63]
    let want = [15.75f64, 31.5, 47.25, 63.0];
    for (e, x) in want.into_iter().enumerate() {
        assert_eq!(ls.experts[e].roles.get("gate").unwrap().scale_rms, x, "expert {e}");
        assert!(ls.experts[e].router_l2.is_none());
    }
    assert_eq!(ls.hot_order, vec![3, 2, 1, 0]);
    fs::remove_dir_all(dir).ok();
}

// --- fixture C: q6_K + mxfp4 dtypes -----------------------------------------

#[test]
fn other_dtypes() {
    let dir = temp_path("dtypes");
    // q6_K: d=0.5 with signed scales [2 x12, 1 x4]: mean = (12*1.0+4*0.5)/16 = 0.875
    let q6: Vec<u8> = (0..64).flat_map(|_| q6k_block(F16_050, 2)).collect();
    // mxfp4: e8m0=126 -> 2^-1 = 0.5 scale; 4 experts x 128 blocks
    let m4: Vec<u8> = (0..512).flat_map(|_| mxfp4_block(126, 0x11)).collect();
    let tensors = vec![
        t("blk.0.ffn_gate_exps.weight", 14, &[64, 64, 4], q6),
        t("blk.0.ffn_up_exps.weight", 12, &[64, 64, 4], expert_slice_q4k(F16_050, 16, 4)),
        t("blk.0.ffn_down_exps.weight", 39, &[64, 64, 4], m4),
        t("blk.0.ffn_gate_inp.weight", 0, &[8, 4], vec![0u8; 8 * 4 * 4]),
    ];
    let kvs = vec![kv("general.architecture", KvVal::Str("testmoe".into()))];
    let file = dir.join("dtypes.gguf");
    write_gguf(&file, &kvs, &tensors);
    let g = open(&file).unwrap();
    let inv = inventory(&g);
    assert_eq!(inv.layers[0].n_experts, 4);
    assert_eq!(inv.layers[0].roles.get("gate").unwrap().dtype, "q6_K");
    assert_eq!(inv.layers[0].roles.get("down").unwrap().dtype, "mxfp4");
    let ls = scan_layer(&g, &inv, 0, &ScanOptions::default()).unwrap();
    let g0 = ls.experts[0].roles.get("gate").unwrap();
    assert_eq!(g0.scale_mean, 0.875);
    assert_eq!(g0.scale_max, 1.0);
    assert_eq!(g0.code_entropy_bits, Some(1.0)); // ql bytes 0x0F -> two nibble codes
    let d0 = ls.experts[0].roles.get("down").unwrap();
    assert_eq!(d0.scale_rms, 0.5);
    // qs 0x11 -> nibble 1 only -> entropy 0
    assert_eq!(d0.code_entropy_bits, Some(0.0));
    fs::remove_dir_all(dir).ok();
}

// --- json determinism --------------------------------------------------------

#[test]
fn json_two_runs_identical() {
    let dir = temp_path("det");
    let file = build_packed(&dir);
    let g = open(&file).unwrap();
    let inv = inventory(&g);
    let opts = ScanOptions::default();
    let a = moe_scan::stats_json(&inv, "x.gguf", &[scan_layer(&g, &inv, 0, &opts).unwrap()], &opts);
    let b = moe_scan::stats_json(&inv, "x.gguf", &[scan_layer(&g, &inv, 0, &opts).unwrap()], &opts);
    assert_eq!(a, b);
    let ia = moe_scan::inventory_json(&inv, "x.gguf");
    assert!(ia.contains("\"schema\":\"moe-scan/v1\""));
    assert!(ia.contains("\"pattern\":\"packed_3d\""));
    fs::remove_dir_all(dir).ok();
}

// --- real-file tests (manual gate evidence; skipped by default) -------------

const QWEN3VL: &str = "/home/caseydigennaro/models/Qwen3-VL-30B-A3B-GGUF/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf";
const GOSS: &str = "/home/caseydigennaro/models/wide6local/gpt-oss-20b-MXFP4.gguf";

#[test]
#[ignore = "real 19 GB file; run manually: cargo test --release -- --ignored --nocapture"]
fn real_qwen3vl() {
    if !Path::new(QWEN3VL).exists() {
        println!("skip: {QWEN3VL} not present");
        return;
    }
    let t0 = std::time::Instant::now();
    let g = open(QWEN3VL).unwrap();
    let inv = inventory(&g);
    let ms = t0.elapsed().as_millis();
    println!(
        "REAL inventory: {ms} ms · arch {:?} · layers {} · experts/layer {} · pattern {:?} · tensors {}",
        inv.architecture,
        inv.layers.len(),
        inv.layers.first().map(|l| l.n_experts).unwrap_or(0),
        inv.layers.first().map(|l| l.pattern),
        inv.tensor_count
    );
    println!("routing keys: {:?}", inv.routing.keys);
    assert!(!inv.layers.is_empty());
    let l0 = &inv.layers[0];
    assert_eq!(l0.pattern, moe_scan::Pattern::Packed3D);
    assert!(ms < 5000, "inventory must be quick, got {ms} ms");
    // stats layer 0, default sampling
    let t1 = std::time::Instant::now();
    let ls = scan_layer(&g, &inv, 0, &ScanOptions::default()).unwrap();
    println!(
        "REAL stats layer0: {} ms · experts {} · bytes_read {}",
        t1.elapsed().as_millis(),
        ls.experts.len(),
        ls.bytes_read
    );
    assert_eq!(ls.experts.len(), l0.n_experts);
    let e = &ls.experts[ls.hot_order[0]];
    let gate = e.roles.get("gate").unwrap();
    println!(
        "hot expert #{}: gate rms {} max {} entropy {:?} blocks {}/{}",
        e.id, gate.scale_rms, gate.scale_max, gate.code_entropy_bits, gate.blocks_sampled, gate.blocks_total
    );
    assert!(gate.blocks_sampled <= 64);
    assert!(gate.scale_rms > 0.0);
    assert!(ls.router_entropy_bits.unwrap_or(0.0) > 1.0);
}

#[test]
#[ignore = "real 12 GB file; run manually"]
fn real_gpt_oss() {
    if !Path::new(GOSS).exists() {
        println!("skip: {GOSS} not present");
        return;
    }
    let t0 = std::time::Instant::now();
    let g = open(GOSS).unwrap();
    let inv = inventory(&g);
    println!(
        "REAL gpt-oss inventory: {} ms · arch {:?} · layers {} · experts {} · bias tensors {}",
        t0.elapsed().as_millis(),
        inv.architecture,
        inv.layers.len(),
        inv.layers.first().map(|l| l.n_experts).unwrap_or(0),
        inv.layers.iter().map(|l| l.expert_bias.len()).sum::<usize>()
    );
    println!("routing keys: {:?}", inv.routing.keys);
    assert_eq!(inv.architecture.as_deref(), Some("gpt-oss"));
    assert_eq!(inv.layers.len(), 24);
    assert_eq!(inv.layers[0].n_experts, 32); // gpt-oss-20b: 32 experts, top-4 (120b ships 128)
    let t1 = std::time::Instant::now();
    let ls = scan_layer(&g, &inv, 0, &ScanOptions { sample_blocks: 16, ..Default::default() }).unwrap();
    println!(
        "REAL gpt-oss stats layer0 (16 blocks): {} ms · bytes {}",
        t1.elapsed().as_millis(),
        ls.bytes_read
    );
    let e = &ls.experts[0];
    println!(
        "expert0 gate stats: {:?}",
        e.roles.get("gate").map(|s| (s.scale_rms, s.scale_max, s.code_entropy_bits))
    );
    assert!(e.roles.get("gate").unwrap().scale_rms > 0.0);
}
