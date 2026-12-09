use super::*;

impl Program {
    /// Backends may assume a validated program; lowering output that fails
    /// here is a lowering bug.
    pub fn validate(&self) -> Result<(), ProgramError> {
        let at = |pc: usize, m: String| ProgramError::Invalid {
            pc: Some(pc as u32),
            message: m,
        };
        let glob = |m: String| ProgramError::Invalid {
            pc: None,
            message: m,
        };
        let n = self.code.len();
        if self.code_sites.len() != n {
            return Err(glob(format!(
                "code_sites has {} entries for {n} instrs",
                self.code_sites.len()
            )));
        }
        let nregs = self.regs.len();
        for (i, p) in self.permissions.iter().enumerate() {
            if let PermSource::Buffer { layout: Some(id), .. } | PermSource::Pointer { layout: Some(id), .. } = p.source {
                if id.0 as usize >= self.preds.len() {
                    return Err(glob(format!("permission {i}: layout program {} out of range", id.0)));
                }
            }
        }
        let ty_ok = |t: Ty| t.lanes >= 1 && t.bits() <= crate::dtype::MAX_VALUE_BITS;
        for (i, r) in self.regs.iter().enumerate() {
            if !ty_ok(r.ty) {
                return Err(glob(format!("r{i}: invalid type {}", r.ty)));
            }
        }
        for (i, k) in self.consts.iter().enumerate() {
            if !ty_ok(k.ty)
                || k.ty.bits() > 128
                || (k.ty.bits() < 128 && k.bits >> k.ty.bits() != 0)
            {
                return Err(glob(format!(
                    "k{i}: bits {:#x} do not fit {}",
                    k.bits, k.ty
                )));
            }
        }
        let np = self.host_abi.len();
        let mut dim_err: Option<String> = None;
        let mut check_dim = |e: &DimExpr, what: &str| {
            fn walk(e: &DimExpr, np: usize) -> bool {
                use DimExpr::*;
                match e {
                    Const(_) => true,
                    Param(p) => (p.0 as usize) < np,
                    Add(a, b)
                    | Sub(a, b)
                    | Mul(a, b)
                    | FloorDiv(a, b)
                    | CeilDiv(a, b)
                    | Min(a, b)
                    | Max(a, b) => walk(a, np) && walk(b, np),
                }
            }
            if dim_err.is_none() && !walk(e, np) {
                dim_err = Some(format!("{what}: DimExpr parameter out of range"));
            }
        };
        let t = &self.topology;
        for (i, d) in t.grid.iter().enumerate() {
            check_dim(d, &format!("grid[{i}]"));
        }
        check_dim(&t.dyn_smem_bytes, "dyn_smem_bytes");
        for (i, b) in self.buffers.iter().enumerate() {
            if !ty_ok(b.dtype) {
                return Err(glob(format!("b{i}: invalid dtype {}", b.dtype)));
            }
            if b.base_reg.is_some_and(|r| r.0 as usize >= nregs)
                || (b.base_reg.is_some() && b.base != 0)
            {
                return Err(glob(format!(
                    "b{i}: base_reg out of range or combined with a nonzero base"
                )));
            }
            if b.param_slot.is_some_and(|p| p.0 as usize >= np)
                || b.view_of
                    .is_some_and(|v| v.0 as usize >= self.buffers.len() || v.0 as usize == i)
            {
                return Err(glob(format!("b{i}: param_slot/view_of out of range")));
            }
            if b.address.is_some() && (b.space != Space::Global || b.param_slot.is_some() || b.view_of.is_some()) {
                return Err(glob(format!("b{i}: an address is only for a global buffer without parameter or parent")));
            }
            for d in b.shape.iter().chain(&b.strides).chain(b.byte_len.as_ref()).chain(b.address.as_ref()) {
                check_dim(d, &format!("b{i}"));
            }
        }
        for (i, slot) in self.host_abi.iter().enumerate() {
            if let ParamKind::ImplicitShape { buffer, .. } = slot.kind {
                let ok = self
                    .host_abi
                    .get(buffer.0 as usize)
                    .is_some_and(|b| b.kind == ParamKind::Buffer);
                if !ok {
                    return Err(glob(format!(
                        "param{i}: ImplicitShape.buffer is not a Buffer slot"
                    )));
                }
            }
            if slot.dtype.is_some_and(|t| !ty_ok(t))
                || slot.buf.is_some_and(|b| b.0 as usize >= self.buffers.len())
                || slot.implicit_base.is_some_and(|p| p.0 as usize >= np)
            {
                return Err(glob(format!("param{i}: dtype/buf/implicit_base invalid")));
            }
            for d in &slot.shape {
                check_dim(d, &format!("param{i}"));
            }
            if let Some(m) = &slot.tensor_map {
                for d in m
                    .global_dim
                    .iter()
                    .chain(&m.global_stride)
                    .chain(&m.box_dim)
                    .chain(&m.element_stride)
                    .chain(std::iter::once(&m.base_offset))
                {
                    check_dim(d, &format!("param{i}.tensor_map"));
                }
            }
        }
        if let Some(e) = dim_err {
            return Err(glob(e));
        }
        for (i, l) in self.layouts.iter().enumerate() {
            if l.entries.len() as u64 != l.lanes as u64 * l.slots as u64 {
                return Err(glob(format!("L{i}: entries length != lanes * slots")));
            }
        }
        let mut ranges: Vec<(u32, u32, usize)> = self
            .preds
            .iter()
            .enumerate()
            .map(|(i, p)| (p.start.0, p.end.0, i))
            .collect();
        ranges.sort_unstable();
        let main_end = ranges.first().map_or(n, |r| r.0 as usize);
        let mut cursor = main_end;
        for &(start, end, i) in &ranges {
            if start as usize != cursor || end < start || end as usize > n {
                return Err(glob(format!(
                    "pred {i}: ranges must be disjoint and tile code[{main_end}..]"
                )));
            }
            cursor = end as usize;
            let p = &self.preds[i];
            if p.arg.0 as usize >= nregs || p.result.0 as usize >= nregs {
                return Err(glob(format!("pred {i}: arg/result register out of range")));
            }
        }
        if cursor != n {
            return Err(glob(format!(
                "code[{cursor}..{n}] is neither main body nor a predicate"
            )));
        }
        if main_end > 0
            && !self.preds.is_empty()
            && !matches!(
                self.code[main_end - 1],
                Instr::Exit | Instr::Unsupported { .. }
            )
        {
            return Err(at(
                main_end - 1,
                "main body must end in Exit/Unsupported before predicate code".into(),
            ));
        }
        for pc in main_end..n {
            let ok = matches!(
                self.code[pc],
                Instr::Mov { .. }
                    | Instr::Unary { .. }
                    | Instr::Binary { .. }
                    | Instr::Ternary { .. }
                    | Instr::Compare { .. }
                    | Instr::Select { .. }
                    | Instr::Cast { .. }
                    | Instr::Ptx { .. }
                    | Instr::Load { .. }
                    | Instr::LoadAddr { .. }
                    | Instr::LoadRegIndexed { .. }
            );
            if !ok {
                return Err(at(
                    pc,
                    "instruction not allowed in a predicate sub-program".into(),
                ));
            }
        }
        for (pc, ins) in self.code.iter().enumerate() {
            if let Instr::TcgenMma(a) = ins {
                if a.lut_b != a.lut_b_addr.is_some() {
                    return Err(at(pc, "TcgenMma: lut_b_addr must be set iff lut_b".into()));
                }
                if let Some(d) = a.declared {
                    if let Err(e) = declared_mma_shape_legal(a.kind, a.cta_group, d) {
                        return Err(at(pc, format!("TcgenMma: declared {d:?}: {e}")));
                    }
                }
            }
            let s = self.code_sites[pc];
            if !s.is_none() && s.0 as usize >= self.sites.len() {
                return Err(at(pc, format!("site {s} out of range")));
            }
            let mut bad: Option<String> = None;
            ins.refs(&mut |r| {
                if bad.is_some() {
                    return;
                }
                let reg_ok = |x: Reg| (x.0 as usize) < nregs;
                bad = match r {
                    Ref::Use(Operand::Reg(x)) | Ref::Def(x, None) if !reg_ok(x) => {
                        Some(format!("{x} out of range"))
                    }
                    Ref::Use(Operand::Const(k)) if k.0 as usize >= self.consts.len() => {
                        Some(format!("{k} out of range"))
                    }
                    Ref::Def(x, Some(ty)) => {
                        if !reg_ok(x) {
                            Some(format!("{x} out of range"))
                        } else if !ty_ok(ty) || ty.bits() > self.regs[x.0 as usize].ty.bits() {
                            Some(format!(
                                "{ty} does not fit {x}: {}",
                                self.regs[x.0 as usize].ty
                            ))
                        } else {
                            None
                        }
                    }
                    Ref::Regs(base, len) if len == 0 || base.0 as usize + len as usize > nregs => {
                        Some(format!("register range {base}+{len} out of range"))
                    }
                    Ref::Ty(ty) if !ty_ok(ty) => Some(format!("invalid type {ty}")),
                    Ref::Buf(b) if b.0 as usize >= self.buffers.len() => {
                        Some(format!("{b} out of range"))
                    }
                    Ref::Str(x) if x.0 as usize >= self.strings.len() => {
                        Some(format!("{x} out of range"))
                    }
                    Ref::Layout(x) if x.0 as usize >= self.layouts.len() => {
                        Some(format!("{x} out of range"))
                    }
                    Ref::Op(x) if x.0 as usize >= self.ops.len() => {
                        Some(format!("{x} out of range"))
                    }
                    Ref::Pred(x) if x.0 as usize >= self.preds.len() => {
                        Some(format!("{x} out of range"))
                    }
                    Ref::Param(x) if x.0 as usize >= np => Some(format!("{x} out of range")),
                    Ref::Marker(x) if x.0 as usize >= self.markers.len() => {
                        Some(format!("{x} out of range"))
                    }
                    Ref::Perm(x) if x.0 as usize >= self.permissions.len() => {
                        Some(format!("{x} out of range"))
                    }
                    _ => None,
                };
            });
            if let Instr::LoadRegIndexed { dst, base, .. } = ins {
                if bad.is_none()
                    && self.regs[base.0 as usize].ty.bits() > self.regs[dst.0 as usize].ty.bits()
                {
                    bad = Some(format!("{dst} cannot hold an element of {base}"));
                }
            }
            if let Some(m) = bad {
                return Err(at(pc, m));
            }
        }
        enum Open {
            If {
                else_pc: Pc,
                end_pc: Pc,
            },
            Else {
                end_pc: Pc,
            },
            Loop {
                begin: Pc,
                end_pc: Pc,
                cond_seen: bool,
            },
        }
        let mut stack: Vec<Open> = Vec::new();
        for (pc, ins) in self.code[..main_end].iter().enumerate() {
            let here = Pc(pc as u32);
            match ins {
                Instr::If {
                    else_pc, end_pc, ..
                } => {
                    if else_pc.0 <= here.0 || end_pc.0 < else_pc.0 || end_pc.0 as usize >= main_end
                    {
                        return Err(at(pc, "bad If targets".into()));
                    }
                    stack.push(Open::If {
                        else_pc: *else_pc,
                        end_pc: *end_pc,
                    });
                }
                Instr::Else { end_pc } => match stack.pop() {
                    Some(Open::If {
                        else_pc,
                        end_pc: if_end,
                    }) if else_pc == here && if_end == *end_pc => {
                        stack.push(Open::Else { end_pc: *end_pc })
                    }
                    _ => return Err(at(pc, "Else does not match its If (else_pc/end_pc)".into())),
                },
                Instr::EndIf => match stack.pop() {
                    Some(Open::If { else_pc, end_pc }) if else_pc == here && end_pc == here => {}
                    Some(Open::Else { end_pc }) if end_pc == here => {}
                    _ => return Err(at(pc, "EndIf does not match its If/Else".into())),
                },
                Instr::LoopBegin { end_pc } => {
                    if end_pc.0 <= here.0 || end_pc.0 as usize >= main_end {
                        return Err(at(pc, "bad LoopBegin end_pc".into()));
                    }
                    stack.push(Open::Loop {
                        begin: here,
                        end_pc: *end_pc,
                        cond_seen: false,
                    });
                }
                Instr::LoopIf { end_pc, .. } => match stack.last_mut() {
                    Some(Open::Loop {
                        end_pc: e,
                        cond_seen,
                        ..
                    }) if e == end_pc && !*cond_seen => *cond_seen = true,
                    _ => return Err(at(
                        pc,
                        "LoopIf must be directly inside its own loop (once), end_pc = its LoopEnd"
                            .into(),
                    )),
                },
                Instr::Break | Instr::Continue => {
                    if !stack.iter().any(|o| matches!(o, Open::Loop { .. })) {
                        return Err(at(pc, "Break/Continue outside a loop".into()));
                    }
                }
                Instr::LoopEnd { head_pc } => match stack.pop() {
                    Some(Open::Loop {
                        begin,
                        end_pc,
                        cond_seen,
                    }) if end_pc == here && cond_seen => {
                        if head_pc.0 <= begin.0 || head_pc.0 >= here.0 {
                            return Err(at(pc, "LoopEnd head_pc must lie inside its loop".into()));
                        }
                    }
                    _ => {
                        return Err(at(
                            pc,
                            "LoopEnd does not match its LoopBegin (or the loop has no LoopIf)"
                                .into(),
                        ))
                    }
                },
                _ => {}
            }
        }
        if !stack.is_empty() {
            return Err(glob("unterminated control-flow frame".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ref {
    Use(Operand),
    Def(Reg, Option<Ty>),
    Regs(Reg, u32),
    Ty(Ty),
    Buf(Buf),
    Str(StrId),
    Layout(LayoutId),
    Op(OpId),
    Pred(PredId),
    Param(ParamId),
    Marker(MarkerId),
    Perm(PermId),
}

impl Instr {
    pub fn refs(&self, f: &mut dyn FnMut(Ref)) {
        use Instr::*;
        use Ref::*;
        fn opt(o: &Option<Operand>, f: &mut dyn FnMut(Ref)) {
            if let Some(o) = o {
                f(Use(*o));
            }
        }
        fn mods(m: &MemMods, f: &mut dyn FnMut(Ref)) {
            opt(&m.policy, f);
        }
        fn completion(c: &BulkCompletion, f: &mut dyn FnMut(Ref)) {
            if let BulkCompletion::Mbarrier { mbar, .. } = c {
                f(Use(*mbar));
            }
        }
        fn phase(p: &PhaseArg, f: &mut dyn FnMut(Ref)) {
            match p {
                PhaseArg::State(o) | PhaseArg::Parity(o) => f(Use(*o)),
            }
        }
        let pred_ty = |t: crate::dtype::Ty| crate::dtype::Ty::vector(Dtype::Pred, t.lanes);
        match self {
            Nop
            | Else { .. }
            | EndIf
            | LoopBegin { .. }
            | LoopEnd { .. }
            | Break
            | Continue
            | Exit
            | GridSync => {}
            AsyncCommit { .. } | AsyncWait { .. } | ClusterArrive { .. } | ClusterWait { .. } => {}
            SetMaxNReg { .. }
            | GridDepControl { .. }
            | TcgenRelinquish { .. }
            | TcgenWait { .. } => {}
            If { cond, .. } | LoopIf { cond, .. } => f(Use(*cond)),
            Assert { cond, msg } => {
                f(Use(*cond));
                if let Some(m) = msg {
                    f(Str(*m));
                }
            }
            Unsupported { reason } => f(Str(*reason)),
            Mov { dst, src } => {
                f(Def(*dst, None));
                f(Use(*src));
            }
            ReadSpecial { dst, .. } => f(Def(*dst, None)),
            ReadParam { dst, slot } => {
                f(Def(*dst, None));
                f(Param(*slot));
            }
            Unary { op, ty, dst, a } => {
                f(Ty(*ty));
                let out = if matches!(op, UnOp::IsNan | UnOp::IsInf | UnOp::IsFinite) {
                    pred_ty(*ty)
                } else {
                    *ty
                };
                f(Def(*dst, Some(out)));
                f(Use(*a));
            }
            Binary { ty, dst, a, b, .. } => {
                f(Ty(*ty));
                f(Def(*dst, Some(*ty)));
                f(Use(*a));
                f(Use(*b));
            }
            Ternary {
                ty, dst, a, b, c, ..
            } => {
                f(Ty(*ty));
                f(Def(*dst, Some(*ty)));
                f(Use(*a));
                f(Use(*b));
                f(Use(*c));
            }
            Compare { ty, dst, a, b, .. } => {
                f(Ty(*ty));
                f(Def(*dst, Some(pred_ty(*ty))));
                f(Use(*a));
                f(Use(*b));
            }
            Select {
                ty,
                dst,
                cond,
                a,
                b,
            } => {
                f(Ty(*ty));
                f(Def(*dst, Some(*ty)));
                f(Use(*cond));
                f(Use(*a));
                f(Use(*b));
            }
            Cast {
                from, to, dst, src, ..
            } => {
                f(Ty(*from));
                f(Def(*dst, Some(*to)));
                f(Use(*src));
            }
            Ptx {
                op,
                dsts,
                srcs,
                pred,
                ..
            } => {
                f(Op(*op));
                dsts.iter().for_each(|d| f(Def(*d, None)));
                srcs.iter().for_each(|s| f(Use(*s)));
                opt(pred, f);
            }
            LoadRegIndexed {
                dst,
                base,
                len,
                idx,
            } => {
                f(Def(*dst, None));
                f(Regs(*base, *len));
                f(Use(*idx));
            }
            StoreRegIndexed {
                base,
                len,
                idx,
                value,
            } => {
                f(Regs(*base, *len));
                f(Use(*idx));
                f(Use(*value));
            }
            Shfl {
                ty,
                dst,
                dst_pred,
                src,
                lane,
                clamp,
                membermask,
                ..
            } => {
                f(Ty(*ty));
                f(Def(*dst, Some(*ty)));
                if let Some(p) = dst_pred {
                    f(Def(*p, None));
                }
                [src, lane, clamp, membermask]
                    .iter()
                    .for_each(|o| f(Use(**o)));
            }
            Vote {
                dst,
                pred,
                membermask,
                ..
            } => {
                f(Def(*dst, None));
                f(Use(*pred));
                f(Use(*membermask));
            }
            Redux {
                ty,
                dst,
                src,
                membermask,
                ..
            } => {
                f(Ty(*ty));
                f(Def(*dst, Some(*ty)));
                f(Use(*src));
                f(Use(*membermask));
            }
            Elect {
                dst_pred,
                dst_lane,
                membermask,
            } => {
                f(Def(*dst_pred, None));
                if let Some(l) = dst_lane {
                    f(Def(*l, None));
                }
                f(Use(*membermask));
            }
            WarpSync { membermask } => f(Use(*membermask)),
            LdMatrix { dsts, addr, .. } => {
                dsts.iter().for_each(|d| f(Def(*d, None)));
                f(Use(*addr));
            }
            StMatrix { srcs, addr, .. } => {
                srcs.iter().for_each(|s| f(Use(*s)));
                f(Use(*addr));
            }
            Load {
                ty,
                dst,
                buf,
                offset,
                mods: m,
                ..
            } => {
                f(Def(*dst, Some(*ty)));
                f(Buf(*buf));
                f(Use(*offset));
                mods(m, f);
            }
            Store {
                ty,
                buf,
                offset,
                value,
                mods: m,
                ..
            } => {
                f(Ty(*ty));
                f(Buf(*buf));
                f(Use(*offset));
                f(Use(*value));
                mods(m, f);
            }
            LoadAddr {
                ty,
                dst,
                addr,
                mods: m,
                ..
            } => {
                f(Def(*dst, Some(*ty)));
                f(Use(*addr));
                mods(m, f);
            }
            StoreAddr {
                ty,
                addr,
                value,
                mods: m,
                ..
            } => {
                f(Ty(*ty));
                f(Use(*addr));
                f(Use(*value));
                mods(m, f);
            }
            AddrOf { dst, buf, offset } => {
                f(Def(*dst, Some(crate::dtype::Ty::U64)));
                f(Buf(*buf));
                f(Use(*offset));
            }
            Atom {
                ty,
                dst,
                addr,
                value,
                cmp,
                ..
            } => {
                f(Ty(*ty));
                if let Some(d) = dst {
                    f(Def(*d, Some(*ty)));
                }
                f(Use(*addr));
                f(Use(*value));
                opt(cmp, f);
            }
            StBulk { addr, size, .. } => {
                f(Use(*addr));
                f(Use(*size));
            }
            Discard { addr, .. } => f(Use(*addr)),
            Cvta { dst, src, .. } | Isspacep { dst, src, .. } | GetCtaRank { dst, src, .. } => {
                f(Def(*dst, None));
                f(Use(*src));
            }
            Mapa { dst, src, rank, .. } => {
                f(Def(*dst, None));
                f(Use(*src));
                f(Use(*rank));
            }
            CpAsync {
                dst,
                src,
                src_size,
                ignore_src,
                mods: m,
                ..
            } => {
                f(Use(*dst));
                f(Use(*src));
                opt(src_size, f);
                opt(ignore_src, f);
                mods(m, f);
            }
            CpAsyncMbarArrive { mbar, .. } => f(Use(*mbar)),
            BulkCopy(a) => {
                [a.dst, a.src, a.size].iter().for_each(|o| f(Use(*o)));
                completion(&a.completion, f);
                opt(&a.multicast, f);
                opt(&a.byte_mask, f);
                if let Some(io) = &a.ignore_oob {
                    opt(&io.ignore_bytes_left, f);
                    opt(&io.ignore_bytes_right, f);
                }
                mods(&a.mods, f);
            }
            Tma(a) => {
                f(Use(a.tmap));
                a.coords
                    .iter()
                    .chain(&a.im2col_offsets)
                    .for_each(|o| f(Use(*o)));
                f(Use(a.smem));
                completion(&a.completion, f);
                opt(&a.multicast, f);
                a.overrides.iter().for_each(|o| f(Use(o.value)));
                mods(&a.mods, f);
            }
            StAsync(a) => {
                f(Ty(a.ty));
                [a.value, a.addr].iter().for_each(|o| f(Use(*o)));
                opt(&a.mbar, f);
            }
            TensorMapReplace { tmap, value, .. } => {
                f(Use(*tmap));
                f(Use(*value));
            }
            TensorMapCopyFence { dst, src, .. } => {
                f(Use(*dst));
                f(Use(*src));
            }
            Barrier {
                kind, id, count, ..
            } => {
                if let BarKind::Red { pred, dst, .. } = kind {
                    f(Use(*pred));
                    f(Def(*dst, None));
                }
                f(Use(*id));
                opt(count, f);
            }
            MbarInit { mbar, count, .. } => {
                f(Use(*mbar));
                f(Use(*count));
            }
            MbarInval { mbar, .. } => f(Use(*mbar)),
            MbarArrive(a) => {
                f(Use(a.mbar));
                opt(&a.count, f);
                opt(&a.expect_tx, f);
                opt(&a.multicast, f);
                if let Some(s) = a.state {
                    f(Def(s, None));
                }
            }
            MbarTx {
                mbar,
                bytes,
                multicast,
                ..
            } => {
                f(Use(*mbar));
                f(Use(*bytes));
                opt(multicast, f);
            }
            MbarTestWait {
                mbar,
                phase: p,
                dst,
                report,
                report_value,
                ..
            } => {
                f(Use(*mbar));
                phase(p, f);
                for d in [dst, report, report_value].into_iter().flatten() {
                    f(Def(*d, None));
                }
            }
            MbarWait { mbar, phase: p, .. } => {
                f(Use(*mbar));
                phase(p, f);
            }
            MbarQuery { dst, op } => {
                f(Def(*dst, None));
                match op {
                    MbarQueryOp::PendingCount { state } => f(Use(*state)),
                    MbarQueryOp::CheckLayout { mbar, .. } => f(Use(*mbar)),
                }
            }
            Fence { kind, .. } => {
                if let FenceKind::TensormapAcquire { addr, .. } = kind {
                    f(Use(*addr));
                }
            }
            WaitUntil {
                dst,
                addr,
                ty,
                pred,
                captures,
                comparison,
                ..
            } => {
                f(Def(*dst, Some(*ty)));
                f(Use(*addr));
                f(Pred(*pred));
                captures.iter().for_each(|c| f(Use(Operand::Reg(*c))));
                if let Some(c) = comparison {
                    f(Use(c.threshold));
                }
            }
            ClcTryCancel { resp, mbar, .. } => {
                f(Use(*resp));
                f(Use(*mbar));
            }
            TcgenAlloc { dst, ncols, .. } => {
                f(Use(*dst));
                f(Use(*ncols));
            }
            TcgenDealloc { taddr, ncols, .. } => {
                f(Use(*taddr));
                f(Use(*ncols));
            }
            TcgenCommit {
                mbar, multicast, ..
            } => {
                f(Use(*mbar));
                opt(multicast, f);
            }
            TcgenLd(a) => {
                a.dsts.iter().for_each(|d| f(Def(*d, None)));
                f(Use(a.taddr));
                f(Use(a.row));
                f(Use(a.col));
                if let Some((_, regs)) = &a.red {
                    regs.iter().for_each(|d| f(Def(*d, None)));
                }
            }
            TcgenSt(a) => {
                a.srcs.iter().for_each(|s| f(Use(*s)));
                f(Use(a.taddr));
                f(Use(a.row));
                f(Use(a.col));
            }
            TcgenCp(a) => {
                f(Use(a.taddr));
                f(Use(a.row));
                f(Use(a.col));
                f(Use(a.sdesc));
            }
            TcgenMma(a) => {
                let ta = match a.a {
                    TcA::Smem(o) | TcA::Tmem(o) => o,
                };
                [a.d, ta, a.b_desc, a.idesc, a.enable_input_d]
                    .iter()
                    .for_each(|o| f(Use(*o)));
                if let Some((x, y, _)) = a.block_scale {
                    f(Use(x));
                    f(Use(y));
                }
                opt(&a.scale_input_d, f);
                opt(&a.sparse_meta, f);
                a.disable_output_lane.iter().for_each(|o| f(Use(*o)));
                opt(&a.lut_b_addr, f);
            }
            MarkerBegin { marker, values } => {
                f(Marker(*marker));
                values.iter().for_each(|o| f(Use(*o)));
            }
            MarkerPermission(a) => {
                f(Perm(a.perm));
                a.shape.iter().for_each(|o| f(Use(*o)));
                a.ranges.iter().flatten().for_each(|o| f(Use(*o)));
                a.ctas.iter().flatten().for_each(|o| f(Use(*o)));
                opt(&a.address, f);
            }
            MarkerEnd => {}
            Tile(t) => {
                for arg in &t.args {
                    match *arg {
                        TileArg::Region { buf, base, map } => {
                            f(Buf(buf));
                            f(Use(base));
                            f(Layout(map));
                        }
                        TileArg::Frag { first, map } => {
                            f(Use(Operand::Reg(first)));
                            f(Layout(map));
                        }
                        TileArg::Scalar(o) => f(Use(o)),
                    }
                }
                if let Some(c) = &t.completion {
                    completion(c, f);
                }
            }
        }
    }
}
