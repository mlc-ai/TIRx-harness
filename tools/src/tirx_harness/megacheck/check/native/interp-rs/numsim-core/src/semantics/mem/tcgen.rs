use super::super::{OpError, OpResult, TcArch};
use crate::arena::ByteSpan;
use crate::dtype::Dtype;
use crate::program::{ReduxOp, TcShape};
use numsim_oplib::tcgen05::layouts::{
    cp_decode_word, cp_destination_lanes, cp_rows_words, ldst_location, tmem_address,
};
use numsim_oplib::tcgen05::ld::{spcompress_lane, LdReduction};
use numsim_oplib::tcgen05::smem_desc::{
    cp_source_span, decode_matrix_descriptor_for_layout, SharedWindow,
};

const WARP: usize = 32;
/// The descriptor start is a shared-window address, so the window is one
/// flat region based at 0.
const WINDOW: SharedWindow = SharedWindow::whole(0, 1 << 32);

fn narrow<T: TryFrom<usize>>(value: usize, what: &str) -> OpResult<T> {
    T::try_from(value).map_err(|_| OpError::invalid(format!("{what} {value} overflows")))
}

pub fn tcgen_ldst_registers(shape: TcShape, num: u16) -> OpResult<usize> {
    if !shape.valid_num(usize::from(num)) {
        return Err(OpError::invalid(format!(
            "tcgen05.ld/st {shape:?} has no .x{num} form"
        )));
    }
    Ok(shape.registers_per_num() * usize::from(num))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TcgenLdstPiece {
    pub tmem_lane: u32,
    pub column: u32,
    pub cell_byte: u8,
    pub reg_byte: u8,
    pub len: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TcgenLdstMap {
    /// Data registers per lane (`.red` / `.spcompress` outputs excluded).
    pub registers: usize,
    /// 2 for `.pack::16b` / `.unpack::16b`: two 16-bit halves in the low
    /// halves of two consecutive columns.
    pub pieces_per_register: usize,
    pieces: std::rc::Rc<[TcgenLdstPiece]>,
    runs: std::rc::Rc<[TcgenCellRun]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TcgenCellRun {
    pub tmem_lane: u32,
    pub column: u32,
    pub cells: u32,
}

impl TcgenLdstMap {
    pub fn pieces(&self, register: usize, lane: usize) -> &[TcgenLdstPiece] {
        let start = (register * WARP + lane) * self.pieces_per_register;
        &self.pieces[start..start + self.pieces_per_register]
    }

    pub fn all(&self) -> &[TcgenLdstPiece] {
        &self.pieces
    }

    /// Maximal runs of consecutive columns per lane, sorted by (lane,
    /// column); each cell appears once.
    pub fn cell_runs(&self) -> &[TcgenCellRun] {
        &self.runs
    }
}

/// A warp accesses only its 32-lane TMEM subpartition (`warp_in_cta % 4`); a
/// taddr lane below 32 is warp-relative, otherwise it must lie in that
/// subpartition.
pub fn tcgen_ldst_map(
    shape: TcShape,
    num: u16,
    pack16: bool,
    warp_in_cta: u32,
    taddr: u32,
) -> OpResult<TcgenLdstMap> {
    // Maps are pure in their inputs and shared (`Rc`) once built; kernels
    // issue the same few forms every iteration (perf).
    type Key = (TcShape, u16, bool, u32, u32);
    thread_local! {
        static MAPS: std::cell::RefCell<std::collections::HashMap<Key, TcgenLdstMap>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key: Key = (shape, num, pack16, warp_in_cta, taddr);
    if let Some(map) = MAPS.with(|maps| maps.borrow().get(&key).cloned()) {
        return Ok(map);
    }
    let map = build_ldst_map(shape, num, pack16, warp_in_cta, taddr)?;
    MAPS.with(|maps| {
        let mut maps = maps.borrow_mut();
        if maps.len() >= 1024 {
            maps.clear();
        }
        maps.insert(key, map.clone());
    });
    Ok(map)
}

fn cell_runs(pieces: &[TcgenLdstPiece]) -> Vec<TcgenCellRun> {
    let mut cells: Vec<(u32, u32)> = pieces.iter().map(|p| (p.tmem_lane, p.column)).collect();
    cells.sort_unstable();
    cells.dedup();
    let mut runs: Vec<TcgenCellRun> = Vec::new();
    for (lane, column) in cells {
        match runs.last_mut() {
            Some(run) if run.tmem_lane == lane && run.column + run.cells == column => run.cells += 1,
            _ => runs.push(TcgenCellRun { tmem_lane: lane, column, cells: 1 }),
        }
    }
    runs
}

fn build_ldst_map(
    shape: TcShape,
    num: u16,
    pack16: bool,
    warp_in_cta: u32,
    taddr: u32,
) -> OpResult<TcgenLdstMap> {
    let registers = tcgen_ldst_registers(shape, num)?;
    let per = if pack16 { 2 } else { 1 };
    let mut pieces = Vec::with_capacity(registers * WARP * per);
    for register in 0..registers {
        for lane in 0..WARP {
            let (row, column) = ldst_location(
                warp_in_cta as usize,
                taddr,
                0,
                0,
                shape,
                pack16,
                register,
                lane,
            )?;
            let row: u32 = narrow(row, "TMEM lane")?;
            let column: u32 = narrow(column, "TMEM column")?;
            if column >= crate::arena::addr::TMEM_COLS + 1 - per as u32 {
                return Err(OpError::invalid(format!(
                    "tcgen05.ld/st column {column} is outside TMEM"
                )));
            }
            if pack16 {
                for half in 0..2_u8 {
                    pieces.push(TcgenLdstPiece {
                        tmem_lane: row,
                        column: column + u32::from(half),
                        cell_byte: 0,
                        reg_byte: 2 * half,
                        len: 2,
                    });
                }
            } else {
                pieces.push(TcgenLdstPiece {
                    tmem_lane: row,
                    column,
                    cell_byte: 0,
                    reg_byte: 0,
                    len: 4,
                });
            }
        }
    }
    let runs = cell_runs(&pieces);
    Ok(TcgenLdstMap {
        registers,
        pieces_per_register: per,
        pieces: pieces.into(),
        runs: runs.into(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcgenLdRed(LdReduction);

impl TcgenLdRed {
    pub fn new(op: ReduxOp, ty: Dtype, abs: bool, nan: bool) -> OpResult<TcgenLdRed> {
        let max = match op {
            ReduxOp::Min => false,
            ReduxOp::Max => true,
            other => {
                return Err(OpError::invalid(format!(
                    "tcgen05.ld.red has no .{other:?} operator"
                )))
            }
        };
        if (abs || nan) && ty != Dtype::F32 {
            return Err(OpError::invalid("tcgen05.ld.red .abs/.NaN require .f32"));
        }
        Ok(TcgenLdRed(match ty {
            Dtype::F32 => LdReduction::F32 { max, abs, nan },
            Dtype::U32 => LdReduction::U32 { max },
            Dtype::S32 => LdReduction::I32 { max },
            other => {
                return Err(OpError::invalid(format!(
                    "tcgen05.ld.red type {other:?} is not f32/u32/s32"
                )))
            }
        }))
    }
}

/// Left fold over the loaded 32-bit words in register order: the values just
/// loaded, not a second read.
pub fn tcgen_ld_reduce(red: TcgenLdRed, values: &[u32]) -> OpResult<u32> {
    if values.len() < 2 {
        return Err(OpError::invalid("tcgen05.ld.red needs at least two values"));
    }
    Ok(red.0.reduce(values.iter().copied()).unwrap_or(0))
}

/// PTX ISA 9.4 9.7.18.8.3. Returns `num.div_ceil(32)` metadata words (one
/// 2-bit in-group index per kept value, 16 per word), then the `num / 2` kept
/// values. NaNs are chosen first; ties keep the lower index.
pub fn tcgen_ld_spcompress(
    values: &[u32],
    valid: &[bool],
    max: bool,
    abs: bool,
) -> OpResult<(Vec<u32>, Vec<bool>)> {
    if values.len() != valid.len() || values.len() < 4 || !values.len().is_multiple_of(4) {
        return Err(OpError::invalid(
            "tcgen05.ld.spcompress needs a multiple of four values with validity",
        ));
    }
    Ok(spcompress_lane(
        values,
        valid,
        max,
        abs,
        numsim_oplib::arith::sparse::sparse_pair_indices,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TcgenCpWord {
    pub src: ByteSpan,
    pub lanes: [u32; 4],
    pub lane_count: u8,
    pub column: u32,
}

impl TcgenCpWord {
    pub fn lanes(&self) -> &[u32] {
        &self.lanes[..usize::from(self.lane_count)]
    }
}

/// The same plan applies to the peer of a `cta_group::2` copy, reading the
/// peer's own shared window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TcgenCpPlan {
    pub words: Vec<TcgenCpWord>,
    pub decompress_bits: u8,
    pub lane_end: u32,
    pub column_end: u32,
}

impl TcgenCpPlan {
    /// For `Payload::TcgenCp`: `src[k]` decodes into cell `dst[k]`; multicast
    /// repeats a source span per lane.
    pub fn pairs(&self) -> (Vec<ByteSpan>, Vec<(u32, u32)>) {
        let cells = self.words.iter().map(|word| usize::from(word.lane_count)).sum();
        let mut src = Vec::with_capacity(cells);
        let mut dst = Vec::with_capacity(cells);
        for word in &self.words {
            for &lane in word.lanes() {
                src.push(word.src);
                dst.push((lane, word.column));
            }
        }
        (src, dst)
    }
}

fn cp_shape_code(rows: u16, bits: u16, multicast: u8) -> OpResult<u8> {
    use numsim_oplib::tcgen05::layouts::cp_shape::*;
    Ok(match (rows, bits, multicast) {
        (32, 128, 3) => WARPX4_32X128B,
        (64, 128, 1) => WARPX2_02_13_64X128B,
        (64, 128, 2) => WARPX2_01_23_64X128B,
        (128, 128, 0) => SHAPE_128X128B,
        (128, 256, 0) => SHAPE_128X256B,
        (4, 256, 0) => SHAPE_4X256B,
        _ => {
            return Err(OpError::invalid(format!(
                "tcgen05.cp has no .{rows}x{bits}b form with multicast code {multicast}"
            )))
        }
    })
}

fn decompress_code(bits: u8) -> OpResult<u8> {
    match bits {
        0 => Ok(0),
        4 => Ok(1),
        6 => Ok(2),
        other => Err(OpError::invalid(format!(
            "tcgen05.cp decompression b{other} is not b4x16_p64/b6x16_p32"
        ))),
    }
}

/// Memoized per thread (perf: every issue of the 32x128b warpx4 scale copy
/// replanned 128 swizzled source words, ~3 us).
#[allow(clippy::too_many_arguments)]
pub fn tcgen_cp_plan(
    rows: u16,
    bits: u16,
    multicast: u8,
    decompress_bits: u8,
    sdesc: u64,
    taddr: u32,
    cta_group: u8,
    arch: TcArch,
) -> OpResult<TcgenCpPlan> {
    type Key = (u16, u16, u8, u8, u64, u32, u8, TcArch);
    thread_local! {
        static PLANS: std::cell::RefCell<std::collections::HashMap<Key, std::rc::Rc<TcgenCpPlan>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key: Key = (rows, bits, multicast, decompress_bits, sdesc, taddr, cta_group, arch);
    if let Some(hit) = PLANS.with(|plans| plans.borrow().get(&key).cloned()) {
        return Ok((*hit).clone());
    }
    let plan = tcgen_cp_plan_uncached(rows, bits, multicast, decompress_bits, sdesc, taddr, cta_group, arch)?;
    PLANS.with(|plans| {
        let mut plans = plans.borrow_mut();
        if plans.len() >= 4096 {
            plans.clear();
        }
        plans.insert(key, std::rc::Rc::new(plan.clone()));
    });
    Ok(plan)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tcgen_cp_plan_uncached(
    rows: u16,
    bits: u16,
    multicast: u8,
    decompress_bits: u8,
    sdesc: u64,
    taddr: u32,
    cta_group: u8,
    arch: TcArch,
) -> OpResult<TcgenCpPlan> {
    if !matches!(cta_group, 0..=2) {
        return Err(OpError::invalid(format!(
            "raw tcgen05.cp cta_group must be 1 or 2, got {cta_group}"
        )));
    }
    let shape = cp_shape_code(rows, bits, multicast)?;
    let decompress = decompress_code(decompress_bits)?;
    let descriptor = decode_matrix_descriptor_for_layout(sdesc, arch)?;
    let (base_row, base_col) = tmem_address(taddr, 0, 0)?;
    let (source_rows, words) = cp_rows_words(shape)?;
    let column_end = base_col + words;
    if column_end > crate::arena::addr::TMEM_COLS as usize {
        return Err(OpError::invalid(format!(
            "raw tcgen05.cp TMEM columns [{base_col}, {column_end}) exceed TMEM"
        )));
    }
    let mut lane_end = 0;
    let mut plan = Vec::with_capacity(source_rows * words);
    for source_row in 0..source_rows {
        let destinations = cp_destination_lanes(shape, source_row)?;
        let mut lanes = [0_u32; 4];
        for (slot, &lane) in destinations.as_slice().iter().enumerate() {
            let lane = base_row + lane;
            if lane >= 128 {
                return Err(OpError::invalid(format!(
                    "raw tcgen05.cp TMEM lane {lane} is outside 128 lanes"
                )));
            }
            lane_end = lane_end.max(lane + 1);
            lanes[slot] = lane as u32;
        }
        for word in 0..words {
            let (offset, len) = cp_source_span(WINDOW, descriptor, source_row, word, decompress)?;
            plan.push(TcgenCpWord {
                src: ByteSpan::new(offset as u64, len as u64),
                lanes,
                lane_count: destinations.as_slice().len() as u8,
                column: (base_col + word) as u32,
            });
        }
    }
    Ok(TcgenCpPlan {
        words: plan,
        decompress_bits,
        lane_end: lane_end as u32,
        column_end: column_end as u32,
    })
}

pub fn tcgen_cp_decode(src: &[u8], decompress_bits: u8) -> OpResult<[u8; 4]> {
    let decompress = decompress_code(decompress_bits)?;
    if src.len() > 4 {
        return Err(OpError::invalid("tcgen05.cp source word exceeds 4 bytes"));
    }
    let mut packed = [0_u8; 4];
    packed[..src.len()].copy_from_slice(src);
    Ok(cp_decode_word(&packed, src.len(), decompress)?)
}

#[cfg(test)]
mod cp_plan_cache_tests {
    use super::*;

    #[test]
    fn memoized_cp_plans_equal_direct_plans() {
        let mut seed = 0x7c0f_fee1_u64;
        let mut next = move |bound: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % bound
        };
        let shapes = [(32_u16, 128_u16, 3_u8), (64, 128, 1), (64, 128, 2), (128, 128, 0), (128, 256, 0), (4, 256, 0), (64, 256, 1)];
        let (mut ok, mut err) = (0, 0);
        for _ in 0..3000 {
            let (rows, bits, multicast) = shapes[next(shapes.len() as u64) as usize];
            let decompress = [0_u8, 0, 4, 6, 5][next(5) as usize];
            let sdesc = numsim_oplib::tcgen05::encode::encode_matrix_descriptor(
                (next(1 << 10) as u32) << 4,
                next(64) as i64,
                next(128) as i64,
                next(5) as i64,
            );
            let sdesc = if next(10) == 0 { sdesc ^ (1 << (49 + next(3))) } else { sdesc };
            // Bit 14: accepted by the SM107 descriptor layout only.
            let sdesc = if next(4) == 0 { sdesc | (1 << 14) } else { sdesc };
            let lane = [0_u32, 0, 32, 64, 96, 100][next(6) as usize];
            let taddr = (lane << 16) | (next(520) as u32);
            let group = [1_u8, 2, 1, 3][next(4) as usize];
            let arch = [TcArch::Sm100, TcArch::Sm103, TcArch::Sm107][next(3) as usize];
            let direct = tcgen_cp_plan_uncached(rows, bits, multicast, decompress, sdesc, taddr, group, arch).map_err(|e| e.to_string());
            for _ in 0..2 {
                let memo = tcgen_cp_plan(rows, bits, multicast, decompress, sdesc, taddr, group, arch).map_err(|e| e.to_string());
                assert_eq!(memo, direct, "{rows}x{bits} mc{multicast} dc{decompress} sdesc {sdesc:#x} taddr {taddr:#x} group {group} {arch:?}");
            }
            // Neighbours differing in one key field each (a key missing a
            // field would serve the first plan for the second request).
            let neighbours = [
                (rows, bits, multicast ^ 1, decompress, sdesc, taddr, group, arch),
                (rows, bits, multicast, decompress ^ 4, sdesc, taddr, group, arch),
                (rows, bits, multicast, decompress, sdesc + 0x10, taddr, group, arch),
                (rows, bits, multicast, decompress, sdesc, taddr ^ 4, group, arch),
                (rows, bits, multicast, decompress, sdesc, taddr ^ (32 << 16), group, arch),
                (rows, bits, multicast, decompress, sdesc, taddr, 3 - group.min(2), arch),
                (rows, bits, multicast, decompress, sdesc | (1 << 46), taddr, group, TcArch::Sm103),
                (rows, bits ^ 384, multicast, decompress, sdesc, taddr, group, arch),
                (rows ^ 96, bits, multicast, decompress, sdesc, taddr, group, arch),
                (rows, bits, multicast, decompress, sdesc, taddr, group, TcArch::Sm100),
                (rows, bits, multicast, decompress, sdesc, taddr, group, TcArch::Sm103),
                (rows, bits, multicast, decompress, sdesc, taddr, group, TcArch::Sm107),
            ];
            for (r, b, m, d, sd, t, g, a) in neighbours {
                let want = tcgen_cp_plan_uncached(r, b, m, d, sd, t, g, a).map_err(|e| e.to_string());
                let memo = tcgen_cp_plan(r, b, m, d, sd, t, g, a).map_err(|e| e.to_string());
                assert_eq!(memo, want, "{r}x{b} mc{m} dc{d} sdesc {sd:#x} taddr {t:#x} group {g} {a:?}");
            }
            match &direct {
                Ok(plan) => {
                    ok += 1;
                    let (src, dst) = plan.pairs();
                    let mut k = 0;
                    for word in &plan.words {
                        for &lane in word.lanes() {
                            assert_eq!((src[k], dst[k]), (word.src, (lane, word.column)));
                            k += 1;
                        }
                    }
                    assert_eq!((src.len(), dst.len()), (k, k));
                }
                Err(_) => err += 1,
            }
        }
        assert!(ok > 300 && err > 100, "ok {ok} err {err}");
    }

}

#[cfg(test)]
mod run_tests {
    use super::*;

    #[test]
    fn ldst_cell_runs_cover_the_pieces_once() {
        for (shape, num, pack16) in [
            (TcShape::S32x32b, 8_u16, false),
            (TcShape::S32x32b, 4, true),
            (TcShape::S16x64b, 4, false),
            (TcShape::S16x256b, 2, false),
        ] {
            let map = tcgen_ldst_map(shape, num, pack16, 1, 0x20_0010).unwrap();
            assert_eq!(map, build_ldst_map(shape, num, pack16, 1, 0x20_0010).unwrap());
            let mut from_runs: Vec<(u32, u32)> = map
                .cell_runs()
                .iter()
                .flat_map(|r| (r.column..r.column + r.cells).map(move |c| (r.tmem_lane, c)))
                .collect();
            let mut from_pieces: Vec<(u32, u32)> = map.all().iter().map(|p| (p.tmem_lane, p.column)).collect();
            from_pieces.sort_unstable();
            from_pieces.dedup();
            let n = from_runs.len();
            from_runs.dedup();
            assert_eq!(from_runs.len(), n, "{shape:?}: a cell in two runs");
            assert_eq!(from_runs, from_pieces, "{shape:?}");
            assert!(map.cell_runs().len() <= 32, "{shape:?}: one run per lane expected");
        }
    }
}

#[cfg(test)]
mod spcompress_tests {
    use super::*;

    /// Independent model of PTX `tcgen05.ld.spcompress ... .sp::2:4 .f32.b2`.
    fn reference(values: &[f32], max: bool, abs: bool) -> (Vec<u32>, Vec<u32>) {
        let mut meta = vec![0u32; values.len().div_ceil(32)];
        let mut kept = Vec::new();
        for group in 0..values.len() / 4 {
            let v = &values[group * 4..group * 4 + 4];
            let key = |i: usize| if abs { v[i].abs() } else { v[i] };
            let mut order: Vec<usize> = (0..4).collect();
            order.sort_by(|&a, &b| {
                let (ka, kb) = (key(a), key(b));
                (!ka.is_nan()).cmp(&!kb.is_nan()).then_with(|| {
                    let ord = ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal);
                    if max { ord.reverse() } else { ord }
                })
            });
            let mut pick = [order[0], order[1]];
            pick.sort_unstable();
            for (j, &index) in pick.iter().enumerate() {
                let element = group * 2 + j;
                meta[element / 16] |= (index as u32) << ((element % 16) * 2);
                kept.push(v[index].to_bits());
            }
        }
        (meta, kept)
    }

    #[test]
    fn spcompress_matches_an_independent_selection_and_decompresses() {
        let mut seed = 0x1234_5678_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for num in [4usize, 8, 32, 128] {
            for (max, abs) in [(true, false), (false, false), (true, true), (false, true)] {
                for _ in 0..20 {
                    // Distinct finite values (no ties) plus at most two NaNs per group.
                    let values: Vec<f32> = (0..num)
                        .map(|i| if next() % 11 == 0 && i % 4 < 2 { f32::NAN } else { (next() % 20_000) as f32 / 7.0 - 1400.0 + i as f32 * 1e-3 })
                        .collect();
                    let words: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
                    let (out, valid) = tcgen_ld_spcompress(&words, &vec![true; num], max, abs).unwrap();
                    assert!(valid.iter().all(|&v| v));
                    let (meta, kept) = reference(&values, max, abs);
                    assert_eq!(out.len(), meta.len() + kept.len(), "num {num}");
                    assert_eq!(&out[..meta.len()], &meta[..], "metadata num {num} max {max} abs {abs}");
                    assert_eq!(&out[meta.len()..], &kept[..], "values num {num} max {max} abs {abs}");
                    for (element, &bits) in kept.iter().enumerate() {
                        let index = (meta[element / 16] >> ((element % 16) * 2)) & 3;
                        assert_eq!(words[(element / 2) * 4 + index as usize], bits);
                    }
                }
            }
        }
    }
}
