use std::error::Error;
use std::fmt;
use std::ops::Range;


/// CUDA's 1024-thread CTA limit in 32-lane warps.
pub const MAX_WARPS_PER_CTA: usize = 32;

pub const MAX_CTAS_PER_CLUSTER: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaunchTopology {
    clusters: usize,
    ctas_per_cluster: usize,
    warps_per_cta: usize,
    warp_count: usize,
}

impl LaunchTopology {
    pub fn new(
        clusters: usize,
        ctas_per_cluster: usize,
        warps_per_cta: usize,
    ) -> Result<Self, TopologyError> {
        for (name, value) in [
            ("clusters", clusters),
            ("ctas_per_cluster", ctas_per_cluster),
            ("warps_per_cta", warps_per_cta),
        ] {
            if value == 0 {
                return Err(TopologyError::ZeroDimension { name });
            }
        }
        if warps_per_cta > MAX_WARPS_PER_CTA {
            return Err(TopologyError::DimensionTooLarge {
                name: "warps_per_cta",
                value: warps_per_cta,
                maximum: MAX_WARPS_PER_CTA,
            });
        }
        if ctas_per_cluster > MAX_CTAS_PER_CLUSTER {
            return Err(TopologyError::DimensionTooLarge {
                name: "ctas_per_cluster",
                value: ctas_per_cluster,
                maximum: MAX_CTAS_PER_CLUSTER,
            });
        }
        let warp_count = clusters
            .checked_mul(ctas_per_cluster)
            .and_then(|count| count.checked_mul(warps_per_cta))
            .ok_or(TopologyError::WarpCountOverflow)?;
        Ok(Self {
            clusters,
            ctas_per_cluster,
            warps_per_cta,
            warp_count,
        })
    }

    pub const fn clusters(self) -> usize {
        self.clusters
    }

    pub const fn ctas_per_cluster(self) -> usize {
        self.ctas_per_cluster
    }

    pub const fn warps_per_cta(self) -> usize {
        self.warps_per_cta
    }

    pub const fn cta_count(self) -> usize {
        self.clusters * self.ctas_per_cluster
    }

    pub const fn warp_count(self) -> usize {
        self.warp_count
    }

    pub const fn warps_per_cluster(self) -> usize {
        self.ctas_per_cluster * self.warps_per_cta
    }

    pub fn cluster_id_for_warp(self, warp_id: usize) -> Option<usize> {
        (warp_id < self.warp_count).then(|| warp_id / self.warps_per_cluster())
    }

    pub fn cluster_warp_range(self, cluster_id: usize) -> Option<Range<usize>> {
        if cluster_id >= self.clusters {
            return None;
        }
        let start = cluster_id * self.warps_per_cluster();
        Some(start..start + self.warps_per_cluster())
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyError {
    ZeroDimension {
        name: &'static str,
    },
    DimensionTooLarge {
        name: &'static str,
        value: usize,
        maximum: usize,
    },
    WarpCountOverflow,
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { name } => write!(f, "launch dimension {name} must be non-zero"),
            Self::DimensionTooLarge {
                name,
                value,
                maximum,
            } => write!(
                f,
                "launch dimension {name}={value} exceeds the supported maximum {maximum}"
            ),
            Self::WarpCountOverflow => write!(f, "launch warp count overflows usize"),
        }
    }
}

impl Error for TopologyError {}
