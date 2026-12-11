use super::*;

macro_rules! index_type {
    ($(#[$m:meta])* $name:ident, $prefix:literal) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        pub struct $name(pub u32);
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!($prefix, "{}"), self.0)
            }
        }
    };
}

index_type!(
    Reg, "r");
index_type!(
    Buf, "b");
index_type!(
    Pc, "@");
index_type!(
    ConstId, "k");
index_type!(
    StrId, "str");
index_type!(
    LayoutId, "L");
index_type!(
    PredId, "P");
index_type!(
    OpId, "op");
index_type!(
    ParamId, "param");
index_type!(
    MarkerId, "M");
index_type!(
    PermId, "perm");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Operand {
    Reg(Reg),
    Const(ConstId),
}

impl From<Reg> for Operand {
    fn from(r: Reg) -> Operand {
        Operand::Reg(r)
    }
}

impl From<ConstId> for Operand {
    fn from(c: ConstId) -> Operand {
        Operand::Const(c)
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Reg(r) => write!(f, "{r}"),
            Operand::Const(c) => write!(f, "{c}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Const {
    pub ty: Ty,
    pub bits: u128,
}
