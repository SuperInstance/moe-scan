//! # moe-scan
//!
//! Static analysis of **mixture-of-experts (MoE) GGUF** models: expert inventory,
//! per-expert weight statistics, and a hot/cold structure ranking — with **no
//! inference and no full-tensor loads**.
//!
//! Built on [`gguf_mmap`] (the only dependency). Tensor data is read in bounded
//! chunks, so a 19 GB MoE GGUF never materializes in RAM: statistics are
//! **sampled estimates** over each expert's quantization super-blocks unless
//! [`ScanOptions::full`] is requested.
//!
//! ## What it does
//!
//! * **Inventory** ([`inventory`]): classifies MoE tensors by *discovery*, not
//!   assumption — packed 3-D `[n_ff, n_embd, n_experts]` tensors
//!   (`blk.N.ffn_gate_exps.weight`), legacy per-expert tensors
//!   (`blk.N.ffn_gate.E.weight`), shared experts (`ffn_*_shexp`), routers
//!   (`ffn_gate_inp`), and per-expert bias variants (gpt-oss). Reports which
//!   naming pattern the file actually uses, per-role dtypes/shapes, and puts
//!   anything MoE-shaped-but-unclassifiable in `anomalies`.
//! * **Router fanout** ([`RoutingMeta`]): reads `*.expert_count` /
//!   `*.experts_used`-family metadata keys generically (never hardcoded to one
//!   architecture) and cross-validates against observed tensor dims.
//! * **Sampled statistics** ([`scan_layer`]): per expert × role, decodes only
//!   the quant metadata needed for magnitude: f16 super-block scales (and
//!   6-bit sub-block scales for q4_K, signed int8 scales for q6_K, E8M0 byte
//!   for mxfp4) plus a nibble histogram for 4-bit code entropy.
//! * **Hot/cold ranking** ([`ExpertStat::heat`]): a documented *heuristic*
//!   (see there) combining scale-RMS magnitude with router column-norm share.
//!   This is a weight-structure prior — not ground truth about token routing.
//!
//! ## Honesty
//!
//! * Sampled stats are estimates: `--sample-blocks N` (default 64) blocks per
//!   expert × role; the JSON reports `mode`, `blocks_sampled`, `blocks_total`.
//!   `full: true` makes every sampled value exact for the supported dtypes.
//! * `code_entropy_bits` for q6_K uses the low nibble of `ql` as a code
//!   proxy (the 2-bit `qh` extension is not decoded in 0.1.0).
//! * Hot/cold ordering from weight magnitude can be wrong: experts with small
//!   quant scales may still be frequently routed. Runtime routing traces are
//!   out of scope here.
//!
//! Provenance and concept attribution: see PROVENANCE.md in the repository.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gguf_mmap::{f16_to_f32, GgufFile, TensorInfo};

/// Output schema tag, stable across minor versions (like `weight-diff/v1`).
pub const SCHEMA: &str = "moe-scan/v1";

// ---------------------------------------------------------------------------
// Naming discovery
// ---------------------------------------------------------------------------

/// Which tensor-naming convention a file uses for its experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// `blk.N.ffn_gate_exps.weight` with a 3-D tensor whose last dim is the expert index.
    Packed3D,
    /// `blk.N.ffn_gate.E.weight` — one 2-D tensor per expert (legacy/Mixtral-era).
    PerExpert,
}

impl Pattern {
    /// Stable snake_case name for JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Pattern::Packed3D => "packed_3d",
            Pattern::PerExpert => "per_expert",
        }
    }
}

/// FFN role of a classified MoE tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    /// expert gate projection (`ffn_gate*`)
    Gate,
    /// expert up projection (`ffn_up*`)
    Up,
    /// expert down projection (`ffn_down*`)
    Down,
    /// shared expert gate (`ffn_gate_shexp`)
    SharedGate,
    /// shared expert up (`ffn_up_shexp`)
    SharedUp,
    /// shared expert down (`ffn_down_shexp`)
    SharedDown,
    /// router matrix (`ffn_gate_inp.weight`)
    Router,
    /// learned router bias vector (`ffn_gate_inp.bias`, gpt-oss)
    RouterBias,
    /// per-expert projection bias (`ffn_*_exps.bias`, gpt-oss)
    ExpertBias,
}

impl Role {
    /// Stable snake_case name for JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Gate => "gate",
            Role::Up => "up",
            Role::Down => "down",
            Role::SharedGate => "shared_gate",
            Role::SharedUp => "shared_up",
            Role::SharedDown => "shared_down",
            Role::Router => "router",
            Role::RouterBias => "router_bias",
            Role::ExpertBias => "expert_bias",
        }
    }
}

/// One classified expert-bearing tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeTensor {
    /// Layer index from `blk.N.*`.
    pub layer: u32,
    /// FFN role.
    pub role: Role,
    /// `Some(e)` only for [`Pattern::PerExpert`] tensors.
    pub expert: Option<usize>,
    /// Full tensor name as stored in the file.
    pub name: String,
}

/// Classify one tensor name into (layer, role, per-expert-index, ffn_family).
///
/// Returns `None` for non-MoE names; returns `Some((_, None, ..))` for
/// MoE-family names whose suffix could not be parsed (caller files them as
/// anomalies). `family` is the raw second token (`gate`, `up`, `down`, ...).
fn classify(name: &str) -> Option<(u32, Option<Role>, Option<usize>, String)> {
    // Components: blk | N | ffn_<family>[_<suffix>] | <weight|bias|E> [ | weight ]
    let mut it = name.split('.');
    if it.next()? != "blk" {
        return None;
    }
    let layer: u32 = it.next()?.parse().ok()?;
    let ffn = it.next()?;
    let rest = ffn.strip_prefix("ffn_")?;
    let mut parts = rest.splitn(2, '_');
    let family = parts.next()?;
    let suffix = parts.next();
    let role = match family {
        "gate" => Role::Gate,
        "up" => Role::Up,
        "down" => Role::Down,
        _ => return None,
    };
    let t3 = it.next();
    let r = match suffix {
        Some("exps") => match t3 {
            // packed: blk.N.ffn_gate_exps.weight
            Some("weight") | None => role,
            // gpt-oss per-expert projection bias: blk.N.ffn_gate_exps.bias
            Some("bias") => Role::ExpertBias,
            // per-expert on the exps name: blk.N.ffn_gate_exps.3[.weight]
            Some(e) => {
                let idx: usize = e.parse().ok()?;
                return Some((layer, Some(role), Some(idx), family.to_string()));
            }
        },
        Some("shexp") => match family {
            "gate" => Role::SharedGate,
            "up" => Role::SharedUp,
            _ => Role::SharedDown,
        },
        Some("inp") => match t3 {
            Some("weight") | None => Role::Router,
            Some("bias") => Role::RouterBias,
            Some(_) => return Some((layer, None, None, family.to_string())),
        },
        Some(_) => return Some((layer, None, None, family.to_string())),
        None => match t3 {
            // blk.N.ffn_gate.weight — dense FFN, not MoE.
            Some("weight") | None => return None,
            // legacy per-expert: blk.N.ffn_gate.3[.weight]
            Some(e) => {
                let idx: usize = e.parse().ok()?;
                return Some((layer, Some(role), Some(idx), family.to_string()));
            }
        },
    };
    Some((layer, Some(r), None, family.to_string()))
}

// ---------------------------------------------------------------------------
// Inventory
// ---------------------------------------------------------------------------

/// One discovered MoE layer's structure.
#[derive(Debug)]
pub struct LayerInventory {
    /// Layer index.
    pub layer: u32,
    /// Naming pattern the file uses (decided per layer from evidence).
    pub pattern: Pattern,
    /// Number of experts observed for this layer.
    pub n_experts: usize,
    /// Elements per expert per role (packed: `ne0*ne1`; per-expert: tensor elems).
    pub elems_per_expert: u64,
    /// Role -> (dtype name, dims, total tensor bytes, bytes per expert).
    pub roles: BTreeMap<&'static str, RoleInfo>,
    /// Total expert-weight bytes for this layer (gate+up+down).
    pub expert_bytes: u64,
    /// Per-expert projection bias tensors seen (gpt-oss), role -> name.
    pub expert_bias: Vec<String>,
    /// Every classified tensor belonging to this layer, by name.
    pub tensors: Vec<MoeTensor>,
}

/// Per-role tensor facts from the directory (no data reads).
#[derive(Debug)]
pub struct RoleInfo {
    /// ggml dtype name (`q4_K`, `f32`, ...).
    pub dtype: String,
    /// Dimensions in ggml order.
    pub dims: Vec<u64>,
    /// Total tensor bytes.
    pub bytes: u64,
    /// Bytes attributable to one expert slice, when applicable.
    pub bytes_per_expert: Option<u64>,
}

/// Router/fanout metadata, discovered generically across architectures.
#[derive(Debug, Default)]
pub struct RoutingMeta {
    /// Observed experts per layer (first layer's value; layers can differ).
    pub n_expert: Option<u64>,
    /// Observed experts used per token (metadata; may be absent).
    pub n_expert_used: Option<u64>,
    /// Metadata keys containing "expert", with their JSON-rendered values.
    pub keys: Vec<(String, String)>,
    /// Mismatches between metadata and tensor observations (honest reporting).
    pub mismatches: Vec<String>,
}

/// Full inventory of one GGUF file.
pub struct Inventory<'a> {
    /// Backing parsed file (metadata + tensor directory only).
    pub g: &'a GgufFile,
    /// `general.architecture`.
    pub architecture: Option<String>,
    /// `general.name`.
    pub general_name: Option<String>,
    /// `general.file_type` when present.
    pub file_type: Option<u64>,
    /// `general.alignment` in effect.
    pub alignment: u64,
    /// GGUF format version.
    pub gguf_version: u32,
    /// Total tensors in the directory.
    pub tensor_count: usize,
    /// File size in bytes.
    pub file_size: u64,
    /// Discovered MoE layers, ascending.
    pub layers: Vec<LayerInventory>,
    /// Shared-expert tensor names across all layers.
    pub shared_expert_tensors: Vec<String>,
    /// MoE-family tensors that could not be classified.
    pub anomalies: Vec<String>,
    /// Router metadata + cross-validation.
    pub routing: RoutingMeta,
}

/// Parse `path` (metadata + tensor directory only — no tensor data is read).
pub fn open<P: AsRef<std::path::Path>>(path: P) -> gguf_mmap::Result<GgufFile> {
    GgufFile::open(path)
}

/// Build the MoE inventory for an already-opened file. Pure metadata: cheap
/// enough to run in well under a second on 100 GB files.
pub fn inventory(g: &GgufFile) -> Inventory<'_> {
    let mut by_layer: BTreeMap<u32, Vec<MoeTensor>> = BTreeMap::new();
    let mut anomalies = Vec::new();

    for t in g.tensors() {
        match classify(&t.name) {
            None => {}
            Some((_, None, _, _)) => anomalies.push(t.name.clone()),
            Some((layer, Some(role), expert, _)) => {
                let _ = role;
                let _ = expert;
                let (_, r, e, _) = classify(&t.name).unwrap();
                by_layer.entry(layer).or_default().push(MoeTensor {
                    layer,
                    role: r.unwrap(),
                    expert: e,
                    name: t.name.clone(),
                });
            }
        }
    }

    let mut layers: Vec<LayerInventory> = Vec::new();
    let mut shared_expert_tensors = Vec::new();
    let mut observed_experts: Vec<(u32, usize)> = Vec::new();

    for (layer, mut ts) in by_layer {
        ts.sort_by(|a, b| a.name.cmp(&b.name));
        let info = |name: &str| g.tensors().iter().find(|x| x.name == name);

        // Decide pattern per layer from evidence.
        let packed: Vec<&MoeTensor> = ts.iter().filter(|m| m.role == Role::Gate || m.role == Role::Up || m.role == Role::Down).filter(|m| m.expert.is_none()).collect();
        let per_expert: Vec<&MoeTensor> = ts.iter().filter(|m| m.expert.is_some()).collect();
        let mut pattern = if !packed.is_empty() { Pattern::Packed3D } else { Pattern::PerExpert };
        let mut n_experts = 0usize;
        let mut elems_per_expert = 0u64;
        let mut roles: BTreeMap<&'static str, RoleInfo> = BTreeMap::new();
        let mut expert_bytes = 0u64;
        let mut layer_anomalies: Vec<String> = Vec::new();

        for m in &packed {
            let Some(ti) = info(&m.name) else { continue };
            let key = m.role.as_str();
            if matches!(m.role, Role::Gate | Role::Up | Role::Down) {
                let n_e = if ti.dims.len() == 3 { ti.dims[2] as usize } else { 0 };
                if n_e == 0 {
                    layer_anomalies.push(format!("{}: packed expert tensor has no 3rd dim", m.name));
                    continue;
                }
                if n_experts == 0 {
                    n_experts = n_e;
                    elems_per_expert = ti.dims[0] * ti.dims[1];
                } else if n_e != n_experts {
                    layer_anomalies.push(format!("{}: expert dim {n_e} != observed {n_experts}", m.name));
                }
                let bpe = ti.byte_len().map(|b| b / n_e as u64).unwrap_or(0);
                expert_bytes += bpe * n_e as u64;
                roles.insert(key, role_info(ti, Some(bpe)));
            }
        }
        if pattern == Pattern::PerExpert && !per_expert.is_empty() {
            let mut count = 0usize;
            let mut epe = 0u64;
            for m in &per_expert {
                let Some(ti) = info(&m.name) else { continue };
                let key = m.role.as_str();
                let idx = m.expert.unwrap();
                count = count.max(idx + 1);
                let total = ti.n_elems();
                epe = epe.max(total);
                roles.insert(key, role_info(ti, Some(ti.byte_len().unwrap_or(0))));
            }
            // verify contiguity 0..count
            let mut seen: Vec<usize> = per_expert.iter().filter_map(|m| m.expert).collect();
            seen.sort_unstable();
            seen.dedup();
            if seen.len() != count || seen.first().copied() != Some(0) || seen.last().copied() != Some(count - 1) {
                layer_anomalies.push(format!("layer {layer}: per-expert indices not contiguous 0..{count}"));
            }
            n_experts = count;
            elems_per_expert = epe;
            let _ = pattern;
            pattern = Pattern::PerExpert;
        }
        // shared experts + biases
        let mut expert_bias = Vec::new();
        for m in &ts {
            match m.role {
                Role::SharedGate | Role::SharedUp | Role::SharedDown => {
                    if let Some(ti) = info(&m.name) {
                        let bpe = ti.byte_len();
                        roles.insert(m.role.as_str(), role_info(ti, None));
                        let _ = bpe;
                        shared_expert_tensors.push(m.name.clone());
                    }
                }
                Role::Router | Role::RouterBias => {
                    if let Some(ti) = info(&m.name) {
                        roles.insert(m.role.as_str(), role_info(ti, None));
                    }
                }
                Role::ExpertBias => expert_bias.push(m.name.clone()),
                _ => {}
            }
        }
        anomalies.extend(layer_anomalies);
        if n_experts > 0 {
            observed_experts.push((layer, n_experts));
            layers.push(LayerInventory {
                layer,
                pattern,
                n_experts,
                elems_per_expert,
                roles,
                expert_bytes,
                expert_bias,
                tensors: ts.clone(),
            });
        }
    }

    // routing metadata, discovered generically
    let arch = g.architecture().map(str::to_string);
    let mut routing = RoutingMeta::default();
    for (k, v) in g.metadata() {
        if !k.contains("expert") {
            continue;
        }
        routing.keys.push((k.clone(), v.to_json()));
        let leaf = k.rsplit('.').next().unwrap_or("");
        if matches!(leaf, "expert_count" | "experts" | "n_experts" | "num_experts") {
            routing.n_expert = v.as_u64();
        } else if matches!(leaf, "experts_used" | "expert_used_count" | "n_experts_used" | "num_experts_used") {
            routing.n_expert_used = v.as_u64();
        }
    }
    if let Some(meta_n) = routing.n_expert {
        for (l, n) in &observed_experts {
            if meta_n as usize != *n {
                routing.mismatches.push(format!("metadata expert_count {meta_n} != layer {l} observed {n}"));
            }
        }
    }
    if let Some(first) = observed_experts.first() {
        routing.n_expert = routing.n_expert.or(Some(first.1 as u64));
    }

    Inventory {
        g,
        architecture: arch,
        general_name: g.general_name().map(str::to_string),
        file_type: g.file_type(),
        alignment: g.alignment(),
        gguf_version: g.version(),
        tensor_count: g.tensor_count(),
        file_size: g.file_size(),
        layers,
        shared_expert_tensors,
        anomalies,
        routing,
    }
}

fn role_info(ti: &TensorInfo, bytes_per_expert: Option<u64>) -> RoleInfo {
    RoleInfo {
        dtype: ti.dtype.to_string(),
        dims: ti.dims.clone(),
        bytes: ti.byte_len().unwrap_or(0),
        bytes_per_expert,
    }
}

// ---------------------------------------------------------------------------
// Sampled statistics
// ---------------------------------------------------------------------------

/// Sampling options for [`scan_layer`].
#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// Max quantization super-blocks sampled per expert × role. Ignored when
    /// `full` is set. Default 64.
    pub sample_blocks: usize,
    /// Read every block (exact statistics). Default false.
    pub full: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        ScanOptions { sample_blocks: 64, full: false }
    }
}

/// Statistics for one expert under one role.
#[derive(Clone, Debug, Default)]
pub struct RoleStat {
    /// Total quant blocks in this expert's slice.
    pub blocks_total: u64,
    /// Blocks actually decoded (capped by sampling).
    pub blocks_sampled: u64,
    /// Bytes read from disk for this expert × role.
    pub bytes_read: u64,
    /// Mean of per-element |effective scale| magnitudes (weight-magnitude proxy).
    pub scale_mean: f64,
    /// Max effective sub-block scale magnitude observed.
    pub scale_max: f64,
    /// RMS of per-element effective scale magnitude.
    pub scale_rms: f64,
    /// Shannon entropy (bits/nibble) of the pooled 4-bit code histogram; `None`
    /// when the dtype has no decodable nibble codes at a known offset.
    pub code_entropy_bits: Option<f64>,
    /// Why a field may be `None`/zero, e.g. "dtype f32: no code histogram".
    pub notes: Vec<&'static str>,
}

/// Per-expert combined statistics.
#[derive(Clone, Debug)]
pub struct ExpertStat {
    /// Expert id.
    pub id: usize,
    /// Role -> stats, for gate/up/down when present.
    pub roles: BTreeMap<&'static str, RoleStat>,
    /// L2 norm of this expert's router column (heuristic input).
    pub router_l2: Option<f64>,
    /// Softmax share over router L2 norms (+ learned bias when present).
    pub router_share: Option<f64>,
    /// Router bias value, when the model carries one (gpt-oss).
    pub router_bias: Option<f64>,
    /// Heuristic heat score — see the crate docs and this formula:
    ///
    /// ```text
    /// magnitude = cbrt(gate_rms · up_rms · down_rms)   (missing roles ignored)
    /// boost     = 1 + 2 · router_share · n_experts     (1..3; share is softmax)
    /// heat      = magnitude · boost
    /// ```
    ///
    /// **This is a heuristic, not ground truth.** Larger quant scales imply
    /// larger weights, which *may* imply more influence; the router term uses
    /// column norms as a prior because actual routing needs runtime traces.
    pub heat: f64,
}

/// One layer's scan result.
pub struct LayerStats {
    /// Layer index.
    pub layer: u32,
    /// Per-expert stats, ascending by id.
    pub experts: Vec<ExpertStat>,
    /// Entropy (bits) of the router share distribution.
    pub router_entropy_bits: Option<f64>,
    /// Expert ids ranked by heat, hottest first.
    pub hot_order: Vec<usize>,
    /// Experts with all sampled scales zero — never mattered in what was read.
    pub dead_candidates: Vec<usize>,
    /// Total bytes read for this layer.
    pub bytes_read: u64,
    /// Honest caveats.
    pub notes: Vec<String>,
}

/// Blocks per read window, chosen so windows are roughly 4 KiB.
fn blocks_per_window(blk_bytes: u64) -> u64 {
    (4096 / blk_bytes).max(1)
}

/// Decode the effective scale magnitudes of one quant block of `dtype`,
/// pushing per-element weighted (magnitude, weight) sums, plus nibble
/// histogram when the 4-bit code region is known.
///
/// Block layouts referenced from llama.cpp `ggml/src/ggml-common.h`
/// (`block_q4_K`, `block_q6_K`, `block_mxfp4`, …).
fn accumulate_block(
    dtype_code: u32,
    b: &[u8],
    sum: &mut f64,
    sum2: &mut f64,
    maxv: &mut f64,
    nelem_count: &mut u64,
    hist: &mut [u64; 16],
) {
    fn h_nibbles(bytes: &[u8], hist: &mut [u64; 16]) {
        for &x in bytes {
            hist[(x & 0xF) as usize] += 1;
            hist[(x >> 4) as usize] += 1;
        }
    }
    fn add(mag: f64, w: u64, sum: &mut f64, sum2: &mut f64, maxv: &mut f64, n: &mut u64) {
        *sum += mag * w as f64;
        *sum2 += mag * mag * w as f64;
        if mag > *maxv {
            *maxv = mag;
        }
        *n += w;
    }
    match dtype_code {
        // q4_K: d f16 @0, dmin f16 @2, 6-bit scales @4..16, qs @16..144 (256 elems)
        12 => {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
            let s = &b[4..16];
            for j in 0..8u64 {
                let (sc, _m) = scale_min_k4(j as i32, s);
                add(d * sc as f64, 32, sum, sum2, maxv, nelem_count);
            }
            h_nibbles(&b[16..144], hist);
        }
        // q6_K: ql @0..128, qh @128..192, i8 scales @192..208, d f16 @208 (256 elems)
        14 => {
            let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]])) as f64;
            for j in 0..16u64 {
                let sc = b[192 + j as usize] as i8 as f64;
                add((d * sc).abs(), 16, sum, sum2, maxv, nelem_count);
            }
            // proxy: low nibbles of ql (qh bits not composed in 0.1.0)
            for &x in &b[0..128] {
                hist[(x & 0xF) as usize] += 1;
                hist[(x >> 4) as usize] += 1;
            }
        }
        // mxfp4: e8m0 byte @0, 16 nibble bytes @1..17 (32 elems)
        39 => {
            let e = b[0];
            if e != 255 {
                add(f64::powi(2.0, e as i32 - 127), 32, sum, sum2, maxv, nelem_count);
            }
            h_nibbles(&b[1..17], hist);
        }
        // q5_K: d f16 @0, dmin @2, 6-bit scales @4..16, qh @16..48, qs @48..176
        13 => {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
            let s = &b[4..16];
            for j in 0..8u64 {
                let (sc, _m) = scale_min_k4(j as i32, s);
                add(d * sc as f64, 32, sum, sum2, maxv, nelem_count);
            }
            h_nibbles(&b[48..176], hist);
        }
        // 32-element types with f16 d at offset 0
        2 | 3 | 6 | 7 | 8 => {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
            add(d.abs(), 32, sum, sum2, maxv, nelem_count);
            match dtype_code {
                2 => h_nibbles(&b[2..18], hist),
                3 => h_nibbles(&b[4..20], hist),
                6 => h_nibbles(&b[6..22], hist),
                7 => h_nibbles(&b[8..24], hist),
                _ => {}
            }
        }
        // f32 / f16 / bf16 plain tensors
        0 => {
            for c in b.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs() as f64;
                add(v, 1, sum, sum2, maxv, nelem_count);
            }
        }
        1 | 30 => {
            for c in b.chunks_exact(2) {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                let v = if dtype_code == 1 { f16_to_f32(bits) } else { f32::from_bits((bits as u32) << 16) };
                add(v as f64, 1, sum, sum2, maxv, nelem_count);
            }
        }
        _ => {}
    }
}

/// Port of llama.cpp `get_scale_min_k4` (ggml-quants.c) semantics, written
/// from the layout: 16 6-bit values packed into 12 bytes. Returns
/// (scale, min) for sub-block `j` (0..8, 32 elements each).
fn scale_min_k4(j: i32, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        ((q[j as usize] & 63), (q[j as usize + 4] & 63))
    } else {
        let d = (q[(j + 4) as usize] & 0xF) | ((q[(j - 4) as usize] >> 6) << 4);
        let m = (q[(j + 4) as usize] >> 4) | ((q[j as usize] >> 6) << 4);
        (d, m)
    }
}

/// Whether `dtype_code` can contribute *scale* statistics in 0.1.0.
///
/// Deliberately absent: q2_K/q3_K (super-block scale is not at offset 0),
/// iq* and nvfp4 families — those experts are reported with a note, never
/// guessed from a wrong offset.
pub fn scale_support(dtype_code: u32) -> bool {
    matches!(dtype_code, 0 | 1 | 2 | 3 | 6 | 7 | 8 | 12 | 13 | 14 | 30 | 39)
}

struct Accum {
    sum: f64,
    sum2: f64,
    maxv: f64,
    n: u64,
    hist: [u64; 16],
    blocks: u64,
    bytes: u64,
}

impl Accum {
    fn new() -> Self {
        Accum { sum: 0.0, sum2: 0.0, maxv: 0.0, n: 0, hist: [0; 16], blocks: 0, bytes: 0 }
    }
    fn finish(self, total_blocks: u64, note: Option<&'static str>) -> RoleStat {
        let mut notes = Vec::new();
        if let Some(n) = note {
            notes.push(n);
        }
        RoleStat {
            blocks_total: total_blocks,
            blocks_sampled: self.blocks,
            bytes_read: self.bytes,
            scale_mean: if self.n > 0 { self.sum / self.n as f64 } else { 0.0 },
            scale_max: self.maxv,
            scale_rms: if self.n > 0 { (self.sum2 / self.n as f64).sqrt() } else { 0.0 },
            code_entropy_bits: entropy(self.hist),
            notes,
        }
    }
}

fn entropy(hist: [u64; 16]) -> Option<f64> {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return None;
    }
    let mut h = 0.0f64;
    for &c in &hist {
        if c > 0 {
            let p = c as f64 / total as f64;
            h -= p * p.log2();
        }
    }
    Some(h)
}

/// Scan one layer: sampled per-expert × role statistics + router metrics.
///
/// Sampling reads windows of ~4 KiB at deterministic strides within each
/// expert slice, capping at `opts.sample_blocks` blocks per expert × role
/// (or the whole slice when `opts.full`). Supported dtypes with unknown
/// scale layouts (q2_K/q3_K/iq*) are reported as notes, never guessed.
pub fn scan_layer(g: &GgufFile, inv: &Inventory<'_>, layer: u32, opts: &ScanOptions) -> gguf_mmap::Result<LayerStats> {
    let li = inv
        .layers
        .iter()
        .find(|l| l.layer == layer)
        .ok_or_else(|| gguf_mmap::Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, format!("no MoE layer {layer}"))))?;

    let mut notes = Vec::new();

    // gather tensors per role+expert
    let mut accs: BTreeMap<(usize, &'static str), Accum> = BTreeMap::new();
    let mut total_blocks_map: BTreeMap<(usize, &'static str), u64> = BTreeMap::new();
    let mut bytes_read = 0u64;

    for m in li.tensors.iter().filter(|m| matches!(m.role, Role::Gate | Role::Up | Role::Down)) {
        let Some(ti) = g.tensor(&m.name) else {
            notes.push(format!("{}: listed in inventory but missing from directory", m.name));
            continue;
        };
        let dc = ti.dtype.code;
        if !scale_support(dc) {
            notes.push(format!("{}: dtype {ti} unsupported for scale stats in 0.1.0 — skipped", m.name));
            continue;
        }
        let (blk, ts) = match (ti.dtype.blck_size(), ti.dtype.type_size()) {
            (Some(b), Some(s)) => (b as u64, s as u64),
            _ => continue,
        };
        // expert slices: (expert_id, elem_range)
        let slices: Vec<(usize, u64, u64)> = match li.pattern {
            Pattern::Packed3D if matches!(m.role, Role::Gate | Role::Up | Role::Down) => {
                let epe = li.elems_per_expert;
                (0..li.n_experts).map(|e| (e, e as u64 * epe, epe)).collect()
            }
            Pattern::PerExpert => vec![(m.expert.unwrap(), 0, ti.n_elems())],
            _ => continue, // router etc. handled separately
        };
        let role_key = m.role.as_str();
        for (e, elem_start, elem_count) in slices {
            let n_blocks = elem_count / blk;
            let byte_start = elem_start / blk * ts;
            let total_bytes = n_blocks * ts;
            total_blocks_map.insert((e, role_key), n_blocks);
            let bpw = blocks_per_window(ts).min(n_blocks.max(1));
            let want = if opts.full { n_blocks } else { (opts.sample_blocks as u64).min(n_blocks) };
            let n_windows = want.div_ceil(bpw).max(1);
            let acc = accs.entry((e, role_key)).or_insert_with(Accum::new);
            let mut done = 0u64;
            for wi in 0..n_windows {
                // deterministic stride over the expert slice
                let start_blk = if n_windows == 1 { 0 } else { (wi as u64 * (n_blocks - bpw.min(n_blocks))) / (n_windows - 1).max(1) };
                let start_blk = start_blk.min(n_blocks.saturating_sub(1));
                let count = bpw.min(n_blocks - start_blk).min(want - done);
                if count == 0 {
                    break;
                }
                let off = start_blk * ts;
                let chunk = g.read_tensor_chunk(ti, byte_start + off, (count * ts) as usize)?;
                acc.bytes += (count * ts) as u64;
                bytes_read += (count * ts) as u64;
                for (bi, b) in chunk.chunks_exact(ts as usize).enumerate() {
                    if bi as u64 >= count {
                        break;
                    }
                    accumulate_block(dc, b, &mut acc.sum, &mut acc.sum2, &mut acc.maxv, &mut acc.n, &mut acc.hist);
                    acc.blocks += 1;
                }
                done += count;
            }
            let _ = total_bytes;
        }
    }

    // router (names taken from the discovered inventory, not reconstructed)
    let mut router_cols: Vec<(usize, f64)> = Vec::new();
    let router_name = li.tensors.iter().find(|m| m.role == Role::Router).map(|m| m.name.clone());
    if let Some(rn) = router_name.as_deref() {
        if let Some(rt) = g.tensor(rn) {
            match read_router(g, rt, li.n_experts) {
                Ok(cols) => router_cols = cols,
                Err(e) => notes.push(format!("router {rn}: {e}")),
            }
        }
    }
    let mut bias: Vec<Option<f64>> = vec![None; li.n_experts];
    let bias_name = li.tensors.iter().find(|m| m.role == Role::RouterBias).map(|m| m.name.clone());
    if let Some(bt) = bias_name.as_deref().and_then(|n| g.tensor(n)) {
        if matches!(bt.dtype.code, 0) && (bt.n_elems() as usize) >= li.n_experts {
            if let Ok(b) = g.read_tensor_bytes(bt) {
                for (i, slot) in bias.iter_mut().enumerate().take(li.n_experts) {
                    *slot = Some(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as f64);
                }
            }
        }
    }

    // softmax over (l2 + bias)
    let mut logits: Vec<f64> = Vec::new();
    for e in 0..li.n_experts {
        let l2 = router_cols.iter().find(|(i, _)| *i == e).map(|(_, v)| *v);
        logits.push(l2.unwrap_or(0.0) + bias[e].unwrap_or(0.0));
    }
    let shares = softmax(&logits);
    let router_entropy_bits = entropy_of_dist(&shares).map(|h| h);

    let mut experts: Vec<ExpertStat> = Vec::new();
    for e in 0..li.n_experts {
        let mut roles: BTreeMap<&'static str, RoleStat> = BTreeMap::new();
        let mut rms: Vec<f64> = Vec::new();
        let mut dead = true;
        for key in ["gate", "up", "down"] {
            if let Some(acc) = accs.remove(&(e, key)) {
                let total_blocks = total_blocks_map.get(&(e, key)).copied().unwrap_or(0);
                let st = acc.finish(total_blocks, None);
                if st.scale_max > 0.0 || st.scale_rms > 0.0 {
                    dead = false;
                }
                if st.blocks_sampled == 0 {
                    dead = false; // no data of this dtype to judge
                }
                rms.push(st.scale_rms);
                roles.insert(key, st);
            }
        }
        let magnitude = if rms.is_empty() {
            0.0
        } else {
            let prod: f64 = rms.iter().product();
            prod.powf(1.0 / rms.len() as f64)
        };
        let share = if e < shares.len() { shares[e] } else { 0.0 };
        let boost = 1.0 + 2.0 * share * li.n_experts as f64;
        let heat = magnitude * boost;
        experts.push(ExpertStat {
            id: e,
            roles,
            router_l2: router_cols.iter().find(|(i, _)| *i == e).map(|(_, v)| *v),
            router_share: if router_cols.is_empty() { None } else { Some(share) },
            router_bias: bias[e],
            heat,
        });
        if dead && !experts.last().unwrap().roles.is_empty() {
            // all read scales were zero
        }
    }
    let dead_candidates: Vec<usize> = experts
        .iter()
        .filter(|x| !x.roles.is_empty() && x.roles.values().all(|r| r.blocks_sampled > 0 && r.scale_rms == 0.0 && r.scale_max == 0.0))
        .map(|x| x.id)
        .collect();
    let mut hot_order: Vec<usize> = experts.iter().map(|x| x.id).collect();
    hot_order.sort_by(|a, b| {
        let ha = experts[*a].heat;
        let hb = experts[*b].heat;
        hb.partial_cmp(&ha).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
    });

    Ok(LayerStats { layer, experts, router_entropy_bits, hot_order, dead_candidates, bytes_read, notes })
}

/// Read router columns (per-expert weight vectors) and return L2 norms.
fn read_router(g: &GgufFile, t: &TensorInfo, n_experts: usize) -> gguf_mmap::Result<Vec<(usize, f64)>> {
    let bytes = g.read_tensor_bytes(t)?;
    let (ne0, ne1) = (t.dims.first().copied().unwrap_or(0), t.dims.get(1).copied().unwrap_or(0));
    // find the expert axis: the dim equal to n_experts
    let (axis, row_len) = if ne0 as usize == n_experts && t.dims.len() >= 2 {
        (0usize, ne1)
    } else if ne1 as usize == n_experts {
        (1usize, ne0)
    } else {
        return Err(gguf_mmap::Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("router dims [{}] do not contain n_experts {n_experts}", t.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")),
        )));
    };
    let _ = axis;
    let n = t.n_elems() as usize;
    let vals: Vec<f32> = match t.dtype.code {
        0 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        1 => bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        30 => bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        d => {
            let _ = d;
            return Err(gguf_mmap::Error::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, "router dtype must be f32/f16/bf16")));
        }
    };
    if vals.len() != n {
        return Err(gguf_mmap::Error::Truncated);
    }
    let stride = if ne0 as usize == n_experts { n_experts as u64 } else { 1 };
    let col_start = |e: usize| if ne0 as usize == n_experts { e as u64 } else { e as u64 * ne0 };
    let mut out = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        let mut s = 0.0f64;
        let mut i = 0u64;
        while i < row_len {
            let idx = (col_start(e) + i * stride) as usize;
            let v = vals[idx] as f64;
            s += v * v;
            i += 1;
        }
        out.push((e, s.sqrt()));
    }
    Ok(out)
}

/// Numerically-stable softmax.
pub fn softmax(x: &[f64]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = exps.iter().sum();
    if s == 0.0 || !s.is_finite() {
        return exps.iter().map(|_| 1.0 / x.len() as f64).collect();
    }
    exps.iter().map(|v| v / s).collect()
}

fn entropy_of_dist(p: &[f64]) -> Option<f64> {
    if p.is_empty() {
        return None;
    }
    let mut h = 0.0;
    for &v in p {
        if v > 0.0 {
            h -= v * v.log2();
        }
    }
    Some(h)
}

// ---------------------------------------------------------------------------
// JSON rendering (moe-scan/v1) — hand-rolled, deterministic, zero-dep
// ---------------------------------------------------------------------------

/// Escape a string as a JSON literal.
pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Deterministic JSON float: fixed 6 significant decimals, no exponent drift.
pub fn jf(v: f64) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let a = v.abs();
    let s = if a >= 1e-4 && a < 1e9 {
        format!("{v:.6}")
    } else {
        format!("{v:.6e}")
    };
    if s.contains('.') && !s.contains('e') {
        let t = s.trim_end_matches('0').trim_end_matches('.');
        t.to_string()
    } else {
        s
    }
}

/// Render the inventory section of `moe-scan/v1` JSON.
pub fn inventory_json(inv: &Inventory<'_>, file: &str) -> String {
    let mut o = String::new();
    o.push_str(&format!(r#"{{"schema":"{SCHEMA}","section":"inventory","model":{{"file":{},"#, json_str(file)));
    o.push_str(&format!(
        r#""architecture":{},"general_name":{},"gguf_version":{},"alignment":{},"file_type":{},"tensor_count":{},"file_size":{},"sha256":null}},"#,
        opt_str(inv.architecture.as_deref()),
        opt_str(inv.general_name.as_deref()),
        inv.gguf_version,
        inv.alignment,
        inv.file_type.unwrap_or(0),
        inv.tensor_count,
        inv.file_size
    ));
    let pat = inv.layers.first().map(|l| l.pattern.as_str()).unwrap_or("none");
    o.push_str(&format!(r#""moe":{{"layers":{},"#, inv.layers.len()));
    o.push_str(&format!(r#""pattern":{},"#, json_str(pat)));
    o.push_str(&format!(
        r#""n_expert":{},"n_expert_used":{},"#,
        jopt_u64(inv.routing.n_expert),
        jopt_u64(inv.routing.n_expert_used)
    ));
    o.push_str(r#""metadata_keys":["#);
    for (i, (k, v)) in inv.routing.keys.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&format!(r#"{{"key":{},"value":{}}}"#, json_str(k), json_str(v)));
    }
    o.push_str(r#"],"mismatches":["#);
    for (i, m) in inv.routing.mismatches.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&json_str(m));
    }
    o.push_str(r#"],"shared_experts":["#);
    for (i, s) in inv.shared_expert_tensors.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&json_str(s));
    }
    o.push_str(r#"],"anomalies":["#);
    for (i, a) in inv.anomalies.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&json_str(a));
    }
    o.push_str(r#"],"per_layer":["#);
    for (i, l) in inv.layers.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&format!(
            r#"{{"layer":{},"pattern":{},"experts":{},"elems_per_expert":{},"expert_bytes":{},"#,
            l.layer,
            json_str(l.pattern.as_str()),
            l.n_experts,
            l.elems_per_expert,
            l.expert_bytes
        ));
        let bias_cells = l.expert_bias.iter().map(|s| json_str(s)).collect::<Vec<_>>().join(",");
        o.push_str(&format!(
            r#""roles":{{{}}},"expert_bias":[{}]}}"#,
            l.roles
                .iter()
                .map(|(k, ri)| {
                    let dims = ri.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                    let bpe = ri.bytes_per_expert.map(|b| b.to_string()).unwrap_or_else(|| "null".into());
                    format!(
                        r#"{}:{{"dtype":{},"dims":[{}],"bytes":{},"bytes_per_expert":{}}}"#,
                        json_str(k),
                        json_str(&ri.dtype),
                        dims,
                        ri.bytes,
                        bpe
                    )
                })
                .collect::<Vec<_>>()
                .join(","),
            bias_cells
        ));
    }
    o.push_str(r#"],"notes":["sha256 not computed: 0.1.0 performs targeted reads only","pattern discovered from tensor names, not assumed"]}}"#);
    o
}

fn opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => json_str(v),
        None => "null".to_string(),
    }
}

fn jopt_u64(v: Option<u64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

/// Render the full stats section (`moe-scan/v1`, section `stats`).
pub fn stats_json(inv: &Inventory<'_>, file: &str, stats: &[LayerStats], opts: &ScanOptions) -> String {
    let mut o = String::new();
    let mode = if opts.full { "exact" } else { "sampled" };
    o.push_str(&format!(
        r#"{{"schema":"{SCHEMA}","section":"stats","model":{{"file":{},"architecture":{}}},"#,
        json_str(file),
        opt_str(inv.architecture.as_deref())
    ));
    o.push_str(&format!(
        r#""stats":{{"mode":"{mode}","sample_blocks":{},"layers_scanned":{},"layers":["#,
        opts.sample_blocks,
        stats.len()
    ));
    for (i, ls) in stats.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&format!(
            r#"{{"layer":{},"bytes_read":{},"router_entropy_bits":{},"experts":["#,
            ls.layer,
            ls.bytes_read,
            ls.router_entropy_bits.map(jf).unwrap_or_else(|| "null".into())
        ));
        let expert_cells: Vec<String> = ls
            .experts
            .iter()
            .map(|e| {
                let role_cells: Vec<String> = e
                    .roles
                    .iter()
                    .map(|(k, s)| {
                        format!(
                            r#"{}:{{"blocks_total":{},"blocks_sampled":{},"bytes_read":{},"scale_mean":{},"scale_max":{},"scale_rms":{},"code_entropy_bits":{}}}"#,
                            json_str(k),
                            s.blocks_total,
                            s.blocks_sampled,
                            s.bytes_read,
                            jf(s.scale_mean),
                            jf(s.scale_max),
                            jf(s.scale_rms),
                            s.code_entropy_bits.map(jf).unwrap_or_else(|| "null".into())
                        )
                    })
                    .collect();
                format!(
                    r#"{{"id":{},"heat":{},"router_l2":{},"router_share":{},"router_bias":{},"roles":{{{}}}}}"#,
                    e.id,
                    jf(e.heat),
                    e.router_l2.map(jf).unwrap_or_else(|| "null".into()),
                    e.router_share.map(jf).unwrap_or_else(|| "null".into()),
                    e.router_bias.map(jf).unwrap_or_else(|| "null".into()),
                    role_cells.join(",")
                )
            })
            .collect();
        o.push_str(&expert_cells.join(","));
        let hot = ls.hot_order.iter().take(16).map(|id| id.to_string()).collect::<Vec<_>>().join(",");
        let dead = ls.dead_candidates.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        let notes = ls.notes.iter().map(|n| json_str(n)).collect::<Vec<_>>().join(",");
        o.push_str(&format!(r#"],"hot_order":[{hot}],"dead_candidates":[{dead}],"notes":[{notes}]}}"#));
    }
    let total_experts: usize = stats.iter().map(|l| l.experts.len()).sum();
    let total_bytes: u64 = stats.iter().map(|l| l.bytes_read).sum();
    let dead_cells: Vec<String> = stats
        .iter()
        .flat_map(|l| l.dead_candidates.iter().map(move |d| format!("[{},{}]", l.layer, d)))
        .collect();
    o.push_str(&format!(
        r#"],"summary":{{"total_experts_scanned":{},"total_bytes_read":{},"dead_candidates":[{}]}},"#,
        total_experts,
        total_bytes,
        dead_cells.join(",")
    ));
    o.push_str(r#""notes":["statistics are sampled estimates unless mode=exact","heat is a documented heuristic, not ground truth"]}}"#);
    o
}

/// Render the hot/cold section: per-layer top/bottom `top` experts by heat.
pub fn hot_cold_json(inv: &Inventory<'_>, file: &str, stats: &[LayerStats], top: usize) -> String {
    let mut o = String::new();
    o.push_str(&format!(
        r#"{{"schema":"{SCHEMA}","section":"hot-cold","model":{{"file":{},"architecture":{}}},"heuristic":"heat = geomean(gate,up,down scale_rms) * (1 + 2*router_share*n_experts)","layers":["#,
        json_str(file),
        opt_str(inv.architecture.as_deref())
    ));
    for (i, ls) in stats.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let cell = |ids: Vec<usize>| {
            ids.into_iter()
                .map(|id| format!(r#"{{"expert":{},"heat":{}}}"#, id, jf(ls.experts[id].heat)))
                .collect::<Vec<_>>()
                .join(",")
        };
        let hot = cell(ls.hot_order.iter().take(top).copied().collect());
        let cold = cell(ls.hot_order.iter().rev().take(top).copied().collect());
        o.push_str(&format!(r#"{{"layer":{},"hot":[{}],"cold":[{}]}}"#, ls.layer, hot, cold));
    }
    o.push_str(r#"],"notes":["weight-structure heuristic; runtime routing traces are out of scope for 0.1.0"]}}"#);
    o
}


/// Cross-layer expert totals for the human summary line.
pub fn totals(inv: &Inventory<'_>) -> (usize, u64) {
    let e: usize = inv.layers.iter().map(|l| l.n_experts).sum();
    let b: u64 = inv.layers.iter().map(|l| l.expert_bytes).sum();
    (e, b)
}

// ---------------------------------------------------------------------------
// Unit tests (library-level math; integration tests live in tests/scan.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_patterns() {
        assert_eq!(classify("blk.5.ffn_gate_exps.weight").unwrap().1, Some(Role::Gate));
        assert_eq!(classify("blk.5.ffn_down_exps.bias").unwrap().1, Some(Role::ExpertBias));
        assert_eq!(classify("blk.5.ffn_gate_inp.weight").unwrap().1, Some(Role::Router));
        assert_eq!(classify("blk.5.ffn_gate_inp.bias").unwrap().1, Some(Role::RouterBias));
        assert_eq!(classify("blk.5.ffn_up_shexp.weight").unwrap().1, Some(Role::SharedUp));
        let c = classify("blk.7.ffn_gate.3.weight").unwrap();
        assert_eq!((c.1, c.2), (Some(Role::Gate), Some(3)));
        assert!(classify("blk.7.attn_q.weight").is_none());
        assert!(classify("token_embd.weight").is_none());
        assert!(classify("blk.2.ffn_gate.weight").is_none(), "dense ffn_gate is ignored, not an anomaly");
    }

    #[test]
    fn q4k_scale_min_unpack() {
        // 16 distinct 6-bit values: s0..s7 scales, m0..m7 mins, packed per ggml.
        let s: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let m: [u8; 8] = [9, 10, 11, 12, 13, 14, 15, 16];
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] = (s[j] & 0x3F) | ((s[j + 4] >> 4) << 6); // low6 = s_j, top2 = bits 4-5 of s_{j+4}
            q[j + 4] = (m[j] & 0x3F) | ((m[j + 4] >> 4) << 6);
            q[j + 8] = (s[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4);
        }
        for j in 0..8 {
            let (d, mm) = scale_min_k4(j, &q);
            assert_eq!(d, s[j as usize], "scale {j}");
            assert_eq!(mm, m[j as usize], "min {j}");
        }
    }

    #[test]
    fn softmax_and_entropy_exact_cases() {
        let p = softmax(&[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p, vec![0.25; 4]);
        assert_eq!(entropy_of_dist(&p), Some(2.0));
        let h = entropy([128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128]);
        assert_eq!(h, Some(1.0));
    }

    #[test]
    fn jf_deterministic() {
        assert_eq!(jf(31.5), "31.5");
        assert_eq!(jf(0.0), "0");
        assert_eq!(jf(1.0 / 3.0), "0.333333");
        assert_eq!(jf(1e-9), "1.000000e-9");
        assert_eq!(jf(-2.5), "-2.5");
        assert_eq!(jf(f64::NAN), "null");
    }

    #[test]
    fn json_str_escapes() {
        let s = json_str("a\"b");
        assert_eq!(s.len(), 6, "s={s}");
        assert!(s.starts_with('"') && s.ends_with('"'));
        let t = json_str("\tx");
        assert_eq!(t.len(), 5, "t={t}");
    }
}
