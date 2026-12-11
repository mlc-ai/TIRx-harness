use super::*;

fn lc<T: fmt::Debug>(x: T) -> String {
    format!("{x:?}").to_lowercase()
}

fn sem_scope(sem: Sem, scope: Scope) -> String {
    match sem {
        Sem::Weak => String::new(),
        s => format!(".{}.{}", lc(s), lc(scope)),
    }
}

impl fmt::Display for Instr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Instr::*;
        match self {
            If {
                cond,
                else_pc,
                end_pc,
                elect,
            } => {
                write!(
                    f,
                    "If {cond}{} else={else_pc} end={end_pc}",
                    if *elect { " elect" } else { "" }
                )
            }
            Else { end_pc } => write!(f, "Else end={end_pc}"),
            LoopBegin { end_pc } => write!(f, "LoopBegin end={end_pc}"),
            LoopIf { cond, end_pc } => write!(f, "LoopIf {cond} end={end_pc}"),
            LoopEnd { head_pc } => write!(f, "LoopEnd head={head_pc}"),
            Mov { dst, src } => write!(f, "Mov {dst} <- {src}"),
            ReadSpecial { dst, sreg } => write!(f, "ReadSpecial {dst} <- {sreg:?}"),
            ReadParam { dst, slot } => write!(f, "ReadParam {dst} <- {slot}"),
            Unary { op, ty, dst, a } => write!(f, "Unary {op:?}.{ty} {dst} <- {a}"),
            Binary { op, ty, dst, a, b } => write!(f, "Binary {op:?}.{ty} {dst} <- {a}, {b}"),
            Ternary {
                op,
                ty,
                dst,
                a,
                b,
                c,
            } => write!(f, "Ternary {op:?}.{ty} {dst} <- {a}, {b}, {c}"),
            Compare { op, ty, dst, a, b } => write!(f, "Compare {op:?}.{ty} {dst} <- {a}, {b}"),
            Select {
                ty,
                dst,
                cond,
                a,
                b,
            } => write!(f, "Select.{ty} {dst} <- {cond} ? {a} : {b}"),
            Cast {
                from, to, dst, src, ..
            } => write!(f, "Cast {to}.{from} {dst} <- {src}"),
            Ptx {
                op,
                dsts,
                srcs,
                pred,
                ..
            } => {
                if let Some(p) = pred {
                    write!(f, "@{p} ")?;
                }
                write!(f, "Ptx {op}")?;
                for (i, d) in dsts.iter().enumerate() {
                    write!(f, "{}{d}", if i == 0 { " " } else { ", " })?;
                }
                f.write_str(" <-")?;
                for (i, s) in srcs.iter().enumerate() {
                    write!(f, "{}{s}", if i == 0 { " " } else { ", " })?;
                }
                Ok(())
            }
            Load {
                ty,
                dst,
                buf,
                offset,
                sem,
                scope,
                ..
            } => {
                write!(
                    f,
                    "Load{} {ty} {dst} <- {buf}[{offset}]",
                    sem_scope(*sem, *scope)
                )
            }
            Store {
                ty,
                buf,
                offset,
                value,
                sem,
                scope,
                ..
            } => {
                write!(
                    f,
                    "Store{} {ty} {buf}[{offset}] <- {value}",
                    sem_scope(*sem, *scope)
                )
            }
            LoadAddr {
                ty,
                dst,
                addr,
                space,
                sem,
                scope,
                ..
            } => {
                write!(
                    f,
                    "LoadAddr{} {} {ty} {dst} <- [{addr}]",
                    sem_scope(*sem, *scope),
                    space.name()
                )
            }
            StoreAddr {
                ty,
                addr,
                space,
                value,
                sem,
                scope,
                ..
            } => {
                write!(
                    f,
                    "StoreAddr{} {} {ty} [{addr}] <- {value}",
                    sem_scope(*sem, *scope),
                    space.name()
                )
            }
            AddrOf { dst, buf, offset } => write!(f, "AddrOf {dst} <- {buf}[{offset}]"),
            Barrier {
                kind, id, count, ..
            } => {
                write!(f, "Barrier {kind:?} id={id}")?;
                if let Some(c) = count {
                    write!(f, " count={c}")?;
                }
                Ok(())
            }
            MbarInit { mbar, count, .. } => write!(f, "MbarInit [{mbar}] count={count}"),
            MbarArrive(a) => {
                write!(f, "MbarArrive [{}] {}", a.mbar, a.space.name())?;
                if let Some(tx) = a.expect_tx {
                    write!(f, " expect_tx={tx}")?;
                }
                Ok(())
            }
            MbarWait { mbar, phase, .. } => write!(f, "MbarWait [{mbar}] {phase:?}"),
            other => {
                let dbg = format!("{other:?}");
                f.write_str(&dbg)
            }
        }
    }
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = &self.topology;
        writeln!(
            f,
            "kernel {} grid={:?} cluster={:?} block={:?}",
            self.name, t.grid, t.cluster, t.block
        )?;
        for (i, k) in self.consts.iter().enumerate() {
            writeln!(f, "  k{i} = {} {:#x}", k.ty, k.bits)?;
        }
        for (i, p) in self.host_abi.iter().enumerate() {
            writeln!(f, "  param{i} {}: {:?}", p.name, p.kind)?;
        }
        for (i, b) in self.buffers.iter().enumerate() {
            writeln!(
                f,
                "  b{i} {}: {:?} {} base={}",
                b.name, b.space, b.dtype, b.base
            )?;
        }
        for (i, o) in self.ops.iter().enumerate() {
            writeln!(f, "  op{i} = {} {:?}", o.name, o.mods)?;
        }
        let mut depth = 0usize;
        for (pc, ins) in self.code.iter().enumerate() {
            if matches!(
                ins,
                Instr::Else { .. } | Instr::EndIf | Instr::LoopEnd { .. }
            ) {
                depth = depth.saturating_sub(1);
            }
            let site = self.code_sites.get(pc).copied().unwrap_or(SiteId::NONE);
            let at = if site.is_none() {
                String::new()
            } else {
                format!("  @{site}")
            };
            writeln!(f, "{pc:04}  {}{ins}{at}", "  ".repeat(depth))?;
            if matches!(
                ins,
                Instr::If { .. } | Instr::Else { .. } | Instr::LoopBegin { .. }
            ) {
                depth += 1;
            }
        }
        Ok(())
    }
}
