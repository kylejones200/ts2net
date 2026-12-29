//! Graph construction from time series, and statistics over the result.

mod metrics;
mod recurrence;
mod visibility;
mod windows;

pub use metrics::{
    build_adj, clustering_avg, core_numbers, ego_edge_counts, mean_shortest_path,
    triangles_per_node,
};
pub use recurrence::rn_adj_epsilon;
pub use visibility::{
    cross_visibility_edges, hvg_degrees, hvg_edges, hvg_edges_within, nvg_degrees,
    nvg_edges_at, nvg_edges_capped, nvg_edges_sweepline, nvg_edges_within, within_horizon,
};
pub use windows::{
    surrogate_features, window_count, window_features, Surrogate, Visibility, WINDOW_FEATURES,
};
