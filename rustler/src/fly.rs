use crate::common::{
    ArchivedAdj, ArchivedEdge, ArchivedNode, ArchivedOffsets, ArchivedSemType,
    ArchivedTableType, Offsets,
};
use clap::Parser;
use half::bf16;
use itertools::izip;
use memmap2::Mmap;
use numpy::PyArray1;
use pyo3::IntoPyObjectExt;
use pyo3::PyObject;
use pyo3::PyResult;
use pyo3::Python;
use pyo3::{pyclass, pymethods};
use rand::prelude::*;
use rand::seq::SliceRandom;
use rand::seq::index;
use rkyv::rancor::Error;
use rkyv::vec::ArchivedVec;
use std::collections::HashMap;
use std::env::var;
use std::fs;
use std::io::{BufReader, Read};
use std::str;
use std::time::Instant;

const MAX_F2P_NBRS: usize = 5;

#[derive(Clone)]
struct CellData {
    node_idx: i32,
    f2p_nbr_idxs: [i32; MAX_F2P_NBRS],
    table_name_idx: i32,
    col_name_idx: i32,
    class_value_idx: i32,
    col_name_values: Vec<bf16>,
    sem_type: i32,
    number_value: bf16,
    text_values: Vec<bf16>,
    datetime_value: bf16,
    boolean_value: bf16,
    scale_value: bf16,
    mask: bool,
    is_target: bool,
    is_task_node: bool,
    is_padding: bool,
}

impl CellData {
    fn new(d_text: usize) -> Self {
        Self {
            node_idx: -1,
            f2p_nbr_idxs: [-1; MAX_F2P_NBRS],
            table_name_idx: -1,
            col_name_idx: -1,
            class_value_idx: -1,
            col_name_values: vec![bf16::ZERO; d_text],
            sem_type: -1,
            number_value: bf16::ZERO,
            text_values: vec![bf16::ZERO; d_text],
            datetime_value: bf16::ZERO,
            boolean_value: bf16::ZERO,
            scale_value: bf16::ZERO,
            mask: false,
            is_target: false,
            is_task_node: false,
            is_padding: true,
        }
    }

    fn separator(d_text: usize) -> Self {
        let mut cell = Self::new(d_text);
        cell.is_padding = false;
        cell
    }
}

struct Vecs {
    node_idxs: Vec<i32>,
    f2p_nbr_idxs: Vec<i32>,
    table_name_idxs: Vec<i32>,
    col_name_idxs: Vec<i32>,
    class_value_idxs: Vec<i32>,
    col_name_values: Vec<bf16>,
    sem_types: Vec<i32>,
    number_values: Vec<bf16>,
    text_values: Vec<bf16>,
    datetime_values: Vec<bf16>,
    boolean_values: Vec<bf16>,
    scale_values: Vec<bf16>,
    masks: Vec<bool>,
    is_targets: Vec<bool>,
    is_task_nodes: Vec<bool>,
    is_padding: Vec<bool>,
    true_batch_size: usize,
}

struct Slices<'a> {
    node_idxs: &'a mut [i32],
    f2p_nbr_idxs: &'a mut [i32],
    table_name_idxs: &'a mut [i32],
    col_name_idxs: &'a mut [i32],
    class_value_idxs: &'a mut [i32],
    col_name_values: &'a mut [bf16],
    sem_types: &'a mut [i32],
    number_values: &'a mut [bf16],
    text_values: &'a mut [bf16],
    datetime_values: &'a mut [bf16],
    boolean_values: &'a mut [bf16],
    scale_values: &'a mut [bf16],
    masks: &'a mut [bool],
    is_targets: &'a mut [bool],
    is_task_nodes: &'a mut [bool],
    is_padding: &'a mut [bool],
}

impl Vecs {
    fn new(batch_size: usize, seq_len: usize, true_batch_size: usize, d_text: usize) -> Self {
        let l = batch_size * seq_len;
        Self {
            node_idxs: vec![-1; l],
            f2p_nbr_idxs: vec![-1; l * MAX_F2P_NBRS],
            table_name_idxs: vec![0; l],
            col_name_idxs: vec![0; l],
            class_value_idxs: vec![-1; l],
            col_name_values: vec![bf16::ZERO; l * d_text],
            sem_types: vec![0; l],
            number_values: vec![bf16::ZERO; l],
            text_values: vec![bf16::ZERO; l * d_text],
            datetime_values: vec![bf16::ZERO; l],
            boolean_values: vec![bf16::ZERO; l],
            scale_values: vec![bf16::ZERO; l],
            masks: vec![false; l],
            is_targets: vec![false; l],
            is_task_nodes: vec![false; l],
            is_padding: vec![true; l],
            true_batch_size,
        }
    }

    fn chunks_exact_mut(&mut self, seq_len: usize, d_text: usize) -> impl Iterator<Item = Slices> {
        izip!(
            self.node_idxs.chunks_exact_mut(seq_len),
            self.f2p_nbr_idxs.chunks_exact_mut(seq_len * MAX_F2P_NBRS),
            self.table_name_idxs.chunks_exact_mut(seq_len),
            self.col_name_idxs.chunks_exact_mut(seq_len),
            self.class_value_idxs.chunks_exact_mut(seq_len),
            self.col_name_values.chunks_exact_mut(seq_len * d_text),
            self.sem_types.chunks_exact_mut(seq_len),
            self.number_values.chunks_exact_mut(seq_len),
            self.text_values.chunks_exact_mut(seq_len * d_text),
            self.datetime_values.chunks_exact_mut(seq_len),
            self.boolean_values.chunks_exact_mut(seq_len),
            self.scale_values.chunks_exact_mut(seq_len),
            self.masks.chunks_exact_mut(seq_len),
            self.is_targets.chunks_exact_mut(seq_len),
            self.is_task_nodes.chunks_exact_mut(seq_len),
            self.is_padding.chunks_exact_mut(seq_len),
        )
        .map(
            |(
                node_idxs,
                f2p_nbr_idxs,
                table_name_idxs,
                col_name_idxs,
                class_value_idxs,
                col_name_values,
                sem_types,
                number_values,
                text_values,
                datetime_values,
                boolean_values,
                scale_values,
                masks,
                is_targets,
                is_task_nodes,
                is_padding,
            )| Slices {
                node_idxs,
                f2p_nbr_idxs,
                table_name_idxs,
                col_name_idxs,
                class_value_idxs,
                col_name_values,
                sem_types,
                number_values,
                text_values,
                datetime_values,
                boolean_values,
                scale_values,
                masks,
                is_targets,
                is_task_nodes,
                is_padding,
            },
        )
    }
    fn into_pyobject<'a>(self, py: Python<'a>) -> PyResult<Vec<PyObject>> {
        Ok(vec![
            ("node_idxs", PyArray1::from_vec(py, self.node_idxs))
                .into_py_any(py)
                .unwrap(),
            ("f2p_nbr_idxs", PyArray1::from_vec(py, self.f2p_nbr_idxs))
                .into_py_any(py)
                .unwrap(),
            (
                "table_name_idxs",
                PyArray1::from_vec(py, self.table_name_idxs),
            )
                .into_py_any(py)
                .unwrap(),
            ("col_name_idxs", PyArray1::from_vec(py, self.col_name_idxs))
                .into_py_any(py)
                .unwrap(),
            (
                "class_value_idxs",
                PyArray1::from_vec(py, self.class_value_idxs),
            )
                .into_py_any(py)
                .unwrap(),
            (
                "col_name_values",
                PyArray1::from_vec(py, self.col_name_values),
            )
                .into_py_any(py)
                .unwrap(),
            ("sem_types", PyArray1::from_vec(py, self.sem_types))
                .into_py_any(py)
                .unwrap(),
            ("number_values", PyArray1::from_vec(py, self.number_values))
                .into_py_any(py)
                .unwrap(),
            ("text_values", PyArray1::from_vec(py, self.text_values))
                .into_py_any(py)
                .unwrap(),
            (
                "datetime_values",
                PyArray1::from_vec(py, self.datetime_values),
            )
                .into_py_any(py)
                .unwrap(),
            (
                "boolean_values",
                PyArray1::from_vec(py, self.boolean_values),
            )
                .into_py_any(py)
                .unwrap(),
            ("scale_values", PyArray1::from_vec(py, self.scale_values))
                .into_py_any(py)
                .unwrap(),
            ("masks", PyArray1::from_vec(py, self.masks))
                .into_py_any(py)
                .unwrap(),
            ("is_targets", PyArray1::from_vec(py, self.is_targets))
                .into_py_any(py)
                .unwrap(),
            ("is_task_nodes", PyArray1::from_vec(py, self.is_task_nodes))
                .into_py_any(py)
                .unwrap(),
            ("is_padding", PyArray1::from_vec(py, self.is_padding))
                .into_py_any(py)
                .unwrap(),
            ("true_batch_size", self.true_batch_size)
                .into_py_any(py)
                .unwrap(),
        ])
    }
}

struct Dataset {
    mmap: Mmap,
    text_mmap: Mmap,
    p2f_adj_mmap: Mmap,
    offsets: Vec<i64>,
}

struct Item {
    dataset_idx: i32,
    node_idx: i32,
}

#[pyclass]
pub struct Sampler {
    batch_size: usize,
    seq_len: usize,
    rank: usize,
    world_size: usize,
    datasets: Vec<Dataset>,
    items: Vec<Item>,
    max_bfs_width: usize,
    epoch: u64,
    d_text: usize,
    seed: u64,
    target_columns: Vec<i32>,
    columns_to_drop: Vec<Vec<i32>>,
    // Pre-computed list of cells for each dataset, grouped by col_name_idx
    // Key: col_name_idx, Value: sorted list of (node_idx, cell_index_in_node, timestamp)
    // This allows direct lookup of cells with the same column without scanning the entire dataset
    dataset_cells_by_column: Vec<HashMap<i32, Vec<(i32, usize, Option<i32>)>>>,
}

#[pymethods]
impl Sampler {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dataset_tuples: Vec<(String, i32, i32)>,
        batch_size: usize,
        seq_len: usize,
        rank: usize,
        world_size: usize,
        max_bfs_width: usize,
        embedding_model: &str,
        d_text: usize,
        seed: u64,
        target_columns: Vec<i32>,
        columns_to_drop: Vec<Vec<i32>>,
        few_shot_limit: Option<usize>,
    ) -> Self {
        let mut datasets = Vec::new();
        let mut items = Vec::new();
        let mut dataset_cells_by_column = Vec::new();

        for (i, (db_name, node_idx_offset, num_nodes)) in dataset_tuples.into_iter().enumerate() {
            let pre_path = format!("{}/scratch/pre/{}", var("HOME").unwrap(), db_name);
            let nodes_path = format!("{}/nodes.rkyv", pre_path);
            let file = fs::File::open(&nodes_path).unwrap();
            let mmap = unsafe { Mmap::map(&file).unwrap() };

            let text_path = format!("{}/text_emb_{}.bin", pre_path, embedding_model);
            let text_file = fs::File::open(&text_path).unwrap();
            let text_mmap = unsafe { Mmap::map(&text_file).unwrap() };

            let offsets_path = format!("{}/offsets.rkyv", pre_path);
            let file = fs::File::open(&offsets_path).unwrap();
            let mut bytes = Vec::new();
            BufReader::new(file).read_to_end(&mut bytes).unwrap();
            let archived = rkyv::access::<ArchivedOffsets, Error>(&bytes).unwrap();
            let offsets = rkyv::deserialize::<Offsets, Error>(archived).unwrap();
            let offsets = offsets.offsets;

            let p2f_adj_path = format!("{}/p2f_adj.rkyv", pre_path);
            let p2f_adj_file = fs::File::open(&p2f_adj_path).unwrap();
            let p2f_adj_mmap = unsafe { Mmap::map(&p2f_adj_file).unwrap() };
            let target = target_columns[i];

            datasets.push(Dataset {
                mmap,
                text_mmap,
                p2f_adj_mmap,
                offsets,
            });

            // Pre-compute cells grouped by col_name_idx for efficient lookup
            // Key: col_name_idx, Value: sorted list of (node_idx, cell_index_in_node, timestamp)
            let mut cells_by_column: HashMap<i32, Vec<(i32, usize, Option<i32>)>> = HashMap::new();
            
            for j in node_idx_offset..node_idx_offset + num_nodes {
                let node = get_node(&datasets[i], j);
                let node_timestamp = node.timestamp.as_ref().map(|t| (*t).into());
                
                // Store all cells for efficient lookup by column
                for (cell_i, &col_idx) in node.col_name_idxs.iter().enumerate() {
                    let col_idx: i32 = col_idx.into();
                    cells_by_column
                        .entry(col_idx)
                        .or_insert_with(Vec::new)
                        .push((j, cell_i, node_timestamp));
                }
                
                // skip the node if target column was removed during preprocessing
                if node.col_name_idxs.iter().any(|&c| c == target) {
                    items.push(Item {
                        dataset_idx: i as i32,
                        node_idx: j,
                    });
                }
            }
            
            // Sort cells in each column by timestamp: None (no timestamp) comes first, then by timestamp value
            for cells in cells_by_column.values_mut() {
                cells.sort_by(|a, b| {
                    match (a.2, b.2) {
                        (None, None) => std::cmp::Ordering::Equal,
                        (None, Some(_)) => std::cmp::Ordering::Less,
                        (Some(_), None) => std::cmp::Ordering::Greater,
                        (Some(ts_a), Some(ts_b)) => ts_a.cmp(&ts_b),
                    }
                });
            }
            
            dataset_cells_by_column.push(cells_by_column);
        }

        let epoch = 0;
        Self {
            batch_size,
            seq_len,
            rank,
            world_size,
            datasets,
            items,
            max_bfs_width,
            epoch,
            d_text,
            seed,
            target_columns,
            columns_to_drop,
            dataset_cells_by_column,
        }
    }

    fn len_py(&self) -> PyResult<usize> {
        Ok(self.len())
    }

    fn batch_py<'a>(&self, py: Python<'a>, batch_idx: usize) -> PyResult<Vec<PyObject>> {
        self.batch(batch_idx).into_pyobject(py)
    }

    fn shuffle_py(&mut self, epoch: u64) {
        self.epoch = epoch;
        let mut rng = StdRng::seed_from_u64(epoch.wrapping_add(self.seed));
        self.items.shuffle(&mut rng);
    }
}

impl Sampler {
    fn len(&self) -> usize {
        self.items.len().div_ceil(self.batch_size * self.world_size)
    }

    fn batch(&self, batch_idx: usize) -> Vecs {
        let true_batch_size = self.batch_size.min(
            self.items.len()
                - self.rank * self.batch_size
                - batch_idx * self.batch_size * self.world_size,
        );

        let mut vecs = Vecs::new(self.batch_size, self.seq_len, true_batch_size, self.d_text);
        vecs.chunks_exact_mut(self.seq_len, self.d_text)
            .enumerate()
            .for_each(|(i, slices)| {
                let j =
                    batch_idx * self.batch_size * self.world_size + self.rank * self.batch_size + i;
                // when self.batch_size > true_batch_size, this will wrap around
                let j = j % self.items.len();
                let item = &self.items[j];
                self.seq(item, slices);
            });
        vecs
    }

    fn seq(&self, item: &Item, slices: Slices) {
        let dataset = &self.datasets[item.dataset_idx as usize];
        let target_column = self.target_columns[item.dataset_idx as usize];
        let columns_to_drop = &self.columns_to_drop[item.dataset_idx as usize];
        let seed_node_idx = item.node_idx;

        let seed_node = get_node(dataset, seed_node_idx);
        let seed_timestamp = seed_node.timestamp.as_ref().map(|t| (*t).into());
        
        let mut rng = StdRng::seed_from_u64(
            self.epoch
                .wrapping_add(seed_node_idx as u64)
                .wrapping_add(self.seed),
        );

        let mut collected: Vec<CellData> = Vec::new();

        // Step 1: Collect seq_len/8 cells from nodes with the same target_column
        // These cells satisfy: col_name_idx == target_column AND timestamp <= seed_timestamp
        let num_same_col_cells = self.seq_len / 8;
        let dataset_idx = item.dataset_idx as usize;
        
        // Get candidate cells for the same column (target_column)
        let candidate_cells = self.dataset_cells_by_column[dataset_idx]
            .get(&target_column)
            .map(|cells| cells.as_slice())
            .unwrap_or(&[]);
        
        // Filter valid cells: same column, timestamp <= seed_timestamp, not from seed node's target column cell
        // Since all cells in candidate_cells already have col_name_idx == target_column,
        // we just need to filter by timestamp and exclude seed node
        let valid_end_idx = if let Some(seed_ts) = seed_timestamp {
            candidate_cells.partition_point(|(node_idx, _, timestamp)| {
                // Skip seed node
                if *node_idx == seed_node_idx {
                    return false;
                }
                match timestamp {
                    None => true, // No timestamp: include
                    Some(ts) => *ts <= seed_ts, // Timestamp <= seed_timestamp: include
                }
            })
        } else {
            candidate_cells.partition_point(|(node_idx, _, timestamp)| {
                // Skip seed node
                if *node_idx == seed_node_idx {
                    return false;
                }
                timestamp.is_none() // Only nodes without timestamp
            })
        };
        
        // Collect and sample num_same_col_cells cells
        let max_collect = (num_same_col_cells * 10).min(valid_end_idx); // Collect 10x what we need for shuffling
        let mut same_col_cells: Vec<(i32, usize, Option<i32>)> = candidate_cells[..max_collect]
            .iter()
            .filter(|(node_idx, _, _)| *node_idx != seed_node_idx) // Skip seed node
            .copied()
            .collect();
        
        // Shuffle and sample num_same_col_cells cells
        same_col_cells.shuffle(&mut rng);
        let sampled_cells = same_col_cells.into_iter().take(num_same_col_cells);
        
        // Convert sampled cells to CellData and add to collected
        for (node_idx, cell_i, _) in sampled_cells {
            let node = get_node(dataset, node_idx);
            if cell_i >= node.col_name_idxs.len() {
                continue;
            }
            
            let col_idx: i32 = node.col_name_idxs[cell_i].into();
            // Skip if in columns_to_drop
            if columns_to_drop.contains(&col_idx) {
                continue;
            }
            
            let cell = self.create_cell_data(
                dataset,
                node,
                cell_i,
                false, // is_seed = false (these are supplementary cells)
                seed_node_idx,
                target_column,
            );
            collected.push(cell);
        }

        // Step 2: Perform BFS starting from seed node only
        let bfs_limit = self.seq_len.min(2048);
        let mut visited = vec![false; dataset.offsets.len() - 1];
        let mut f2p_ftr = vec![(0, seed_node_idx)];
        let mut p2f_ftr = Vec::<Vec<_>>::new();
        
        // Step 2: Perform BFS starting from seed node only
        'outer: loop {
            // Check if we've reached BFS capacity
            if collected.len() >= bfs_limit {
                break 'outer;
            }
            
            // select node
            let (depth, node_idx) = if !f2p_ftr.is_empty() {
                f2p_ftr.pop().unwrap()
            } else {
                let mut depth_choices = Vec::new();
                for (i, node) in p2f_ftr.iter().enumerate() {
                    if !node.is_empty() {
                        depth_choices.push(i);
                    }
                }
                if depth_choices.is_empty() {
                    break 'outer;
                } else {
                    let depth = depth_choices[0];
                    let r = rng.random_range(0..p2f_ftr[depth].len());
                    let l = p2f_ftr[depth].len();
                    p2f_ftr[depth].swap(r, l - 1);
                    let node_idx = p2f_ftr[depth].pop().unwrap();
                    (depth, node_idx)
                }
            };

            if visited[node_idx as usize] {
                continue;
            }
            visited[node_idx as usize] = true;

            let node = get_node(dataset, node_idx);
            let is_seed = node_idx == seed_node_idx;

            for edge in node.f2p_edges.iter() {
                f2p_ftr.push((depth + 1, edge.node_idx.into()));
            }

            let p2f_edges = get_p2f_edges(dataset, node_idx);

            // temporary storage for db edges to be subsampled
            let mut db_p2f_ftr: Vec<i32> = Vec::new();

            for edge in p2f_edges.iter() {
                // include edges to task table only if seed node belongs to the task table
                if edge.table_name_idx != seed_node.table_name_idx {
                    continue;
                }

                // temporal constraint
                if edge.timestamp.is_some() && seed_node.timestamp.is_some() && edge.timestamp > seed_node.timestamp {
                    continue;
                }

                if edge.table_type == ArchivedTableType::Db {
                    db_p2f_ftr.push(edge.node_idx.into());
                    continue;
                }

                if depth + 1 >= p2f_ftr.len() {
                    for _i in p2f_ftr.len()..=depth + 1 {
                        p2f_ftr.push(vec![]);
                    }
                }
                p2f_ftr[depth + 1].push(edge.node_idx.into());
            }

            let idxs = if db_p2f_ftr.len() > self.max_bfs_width {
                index::sample(&mut rng, db_p2f_ftr.len(), self.max_bfs_width).into_vec()
            } else {
                (0..db_p2f_ftr.len()).collect::<Vec<_>>()
            };

            for idx in idxs.iter() {
                if depth + 1 >= p2f_ftr.len() {
                    for _i in p2f_ftr.len()..=depth + 1 {
                        p2f_ftr.push(vec![]);
                    }
                }
                p2f_ftr[depth + 1].push(db_p2f_ftr[*idx]);
            }

            let num_cells = node.col_name_idxs.len();
            for cell_i in 0..num_cells {
                let col_idx: i32 = node.col_name_idxs[cell_i].into();
                if (node.node_idx == seed_node_idx && columns_to_drop.contains(&col_idx))
                    || (node.timestamp == seed_node.timestamp && columns_to_drop.contains(&col_idx))
                {
                    continue; // do not add this cell to the sequence
                }

                let cell = self.create_cell_data(
                    dataset,
                    node,
                    cell_i,
                    is_seed,
                    seed_node_idx,
                    target_column,
                );

                collected.push(cell);
                if collected.len() >= bfs_limit {
                    break 'outer;
                }
            }
        }

        // Step 3: If collected cells < seq_len - 64, fill with same-column cells
        let target_size = self.seq_len.saturating_sub(64);
        if collected.len() < target_size {
            let needed = target_size - collected.len();
            
            // Get candidate cells for the same column (target_column)
            // Reuse the same logic as Step 1, but exclude already collected nodes
            let mut collected_node_idxs: std::collections::HashSet<i32> = collected
                .iter()
                .map(|cell| cell.node_idx)
                .collect();
            
            let candidate_cells = self.dataset_cells_by_column[dataset_idx]
                .get(&target_column)
                .map(|cells| cells.as_slice())
                .unwrap_or(&[]);
            
            // Filter valid cells: same column, timestamp <= seed_timestamp, not already collected
            let valid_end_idx = if let Some(seed_ts) = seed_timestamp {
                candidate_cells.partition_point(|(node_idx, _, timestamp)| {
                    // Skip seed node and already collected nodes
                    if *node_idx == seed_node_idx || collected_node_idxs.contains(node_idx) {
                        return false;
                    }
                    match timestamp {
                        None => true, // No timestamp: include
                        Some(ts) => *ts <= seed_ts, // Timestamp <= seed_timestamp: include
                    }
                })
            } else {
                candidate_cells.partition_point(|(node_idx, _, timestamp)| {
                    // Skip seed node and already collected nodes
                    if *node_idx == seed_node_idx || collected_node_idxs.contains(node_idx) {
                        return false;
                    }
                    timestamp.is_none() // Only nodes without timestamp
                })
            };
            
            // Collect and sample needed cells
            let max_collect = (needed * 10).min(valid_end_idx); // Collect 10x what we need for shuffling
            let mut additional_cells: Vec<(i32, usize, Option<i32>)> = candidate_cells[..max_collect]
                .iter()
                .filter(|(node_idx, _, _)| {
                    *node_idx != seed_node_idx && !collected_node_idxs.contains(node_idx)
                })
                .copied()
                .collect();
            
            // Shuffle and sample needed cells
            additional_cells.shuffle(&mut rng);
            let sampled_additional = additional_cells.into_iter().take(needed);
            
            // Convert sampled cells to CellData and add to collected
            for (node_idx, cell_i, _) in sampled_additional {
                let node = get_node(dataset, node_idx);
                if cell_i >= node.col_name_idxs.len() {
                    continue;
                }
                
                let col_idx: i32 = node.col_name_idxs[cell_i].into();
                // Skip if in columns_to_drop
                if columns_to_drop.contains(&col_idx) {
                    continue;
                }
                
                let cell = self.create_cell_data(
                    dataset,
                    node,
                    cell_i,
                    false, // is_seed = false (these are supplementary cells)
                    seed_node_idx,
                    target_column,
                );
                collected.push(cell);
            }
        }

        if collected.is_empty() {
            return;
        }

        let mut groups: Vec<((i32, i32), Vec<CellData>)> = Vec::new();
        for cell in collected.into_iter() {
            let key = (cell.table_name_idx, cell.col_name_idx);
            if let Some((_, bucket)) = groups.iter_mut().find(|(existing_key, _)| *existing_key == key)
            {
                bucket.push(cell);
            } else {
                groups.push((key, vec![cell]));
            }
        }

        let mut final_cells: Vec<CellData> = Vec::new();
        let total_groups = groups.len();
        for (idx, (_key, group)) in groups.into_iter().enumerate() {
            final_cells.extend(group.into_iter());
            if idx + 1 < total_groups {
                final_cells.push(CellData::separator(self.d_text));
            }
            if final_cells.len() >= self.seq_len {
                break;
            }
        }

        if final_cells.len() > self.seq_len {
            final_cells.truncate(self.seq_len);
        }

        for (idx, cell) in final_cells.into_iter().enumerate() {
            slices.node_idxs[idx] = cell.node_idx;
            for (j, f2p) in cell.f2p_nbr_idxs.iter().enumerate() {
                slices.f2p_nbr_idxs[idx * MAX_F2P_NBRS + j] = *f2p;
            }
            slices.table_name_idxs[idx] = cell.table_name_idx;
            slices.col_name_idxs[idx] = cell.col_name_idx;
            slices.class_value_idxs[idx] = cell.class_value_idx;
            slices.col_name_values[idx * self.d_text..(idx + 1) * self.d_text]
                .copy_from_slice(&cell.col_name_values);
            slices.sem_types[idx] = cell.sem_type;
            slices.number_values[idx] = cell.number_value;
            slices.text_values[idx * self.d_text..(idx + 1) * self.d_text]
                .copy_from_slice(&cell.text_values);
            slices.datetime_values[idx] = cell.datetime_value;
            slices.boolean_values[idx] = cell.boolean_value;
            slices.scale_values[idx] = cell.scale_value;
            slices.is_targets[idx] = cell.is_target;
            slices.masks[idx] = cell.mask;
            slices.is_task_nodes[idx] = cell.is_task_node;
            slices.is_padding[idx] = cell.is_padding;
        }
    }

    fn create_cell_data(
        &self,
        dataset: &Dataset,
        node: &ArchivedNode,
        cell_i: usize,
        is_seed: bool,
        seed_node_idx: i32,
        target_column: i32,
    ) -> CellData {
        let mut cell = CellData::new(self.d_text);
        cell.node_idx = node.node_idx.into();
        assert!(node.f2p_nbr_idxs.len() <= MAX_F2P_NBRS);
        for (j, f2p_nbr_idx) in node.f2p_nbr_idxs.iter().enumerate() {
            cell.f2p_nbr_idxs[j] = (*f2p_nbr_idx).into();
        }
        cell.table_name_idx = node.table_name_idx.into();
        cell.col_name_idx = node.col_name_idxs[cell_i].into();
        cell.class_value_idx = node.class_value_idx[cell_i].into();
        cell.col_name_values
            .copy_from_slice(get_text_emb(dataset, cell.col_name_idx, self.d_text));
        let sem_type_arch = &node.sem_types[cell_i];
        cell.sem_type = match sem_type_arch {
            ArchivedSemType::Number => 0,
            ArchivedSemType::Text => 1,
            ArchivedSemType::DateTime => 2,
            ArchivedSemType::Boolean => 3,
        };
        cell.number_value = bf16::from_f32(node.number_values[cell_i].into());
        let text_idx: i32 = node.text_values[cell_i].into();
        cell.text_values
            .copy_from_slice(get_text_emb(dataset, text_idx, self.d_text));
        cell.datetime_value = bf16::from_f32(node.datetime_values[cell_i].into());
        cell.boolean_value = bf16::from_f32(node.boolean_values[cell_i].into());
        cell.scale_value = bf16::from_f32(node.scale_values[cell_i].into());
        
        // Only mask if this is the seed node and matches target column
        let is_target = is_seed && seed_node_idx == node.node_idx
            && node.col_name_idxs[cell_i] == target_column;
        cell.is_target = is_target;
        cell.mask = is_target;
        cell.is_task_node = is_seed && (
            node.is_task_node || (node.col_name_idxs[cell_i] == target_column)
        );
        cell.is_padding = false;
        cell
    }
}

fn get_node(dataset: &Dataset, idx: i32) -> &ArchivedNode {
    let l = dataset.offsets[idx as usize] as usize;
    let r = dataset.offsets[(idx + 1) as usize] as usize;
    let bytes = &dataset.mmap[l..r];
    // rkyv::access::<ArchivedNode, Error>(bytes).unwrap()
    unsafe { rkyv::access_unchecked::<ArchivedNode>(bytes) }
}

fn get_p2f_edges(dataset: &Dataset, idx: i32) -> &ArchivedVec<ArchivedEdge> {
    let bytes = &dataset.p2f_adj_mmap[..];
    let p2f_adj = unsafe { rkyv::access_unchecked::<ArchivedAdj>(bytes) };
    &p2f_adj.adj[idx as usize]
}

fn get_text_emb(dataset: &Dataset, idx: i32, d_text: usize) -> &[bf16] {
    let (pref, text_emb, suf) = unsafe { dataset.text_mmap.align_to::<bf16>() };
    assert!(pref.is_empty() && suf.is_empty());
    &text_emb[(idx as usize) * d_text..(idx as usize + 1) * d_text]
}

#[derive(Parser)]
pub struct Cli {
    #[arg(default_value = "rel-f1")]
    db_name: String,
    #[arg(default_value = "128")]
    batch_size: usize,
    #[arg(default_value = "1024")]
    seq_len: usize,
    #[arg(default_value = "1000")]
    num_trials: usize,
}

// pub fn main(cli: Cli) {
//     let tic = Instant::now();
//     let sampler = Sampler::new(
//         vec![(cli.db_name, 0, 10)], // dataset_tuples
//         cli.batch_size,             // batch_size
//         cli.seq_len,                // seq_len
//         0,                          // rank
//         1,                          // world_size
//         256,                        // max_bfs_width
//         "all-MiniLM-L12-v2",        // embedding_model
//         384,                        // d_text
//         0,                          // seed
//         vec![-1; 1],                // target_columns
//         vec![Vec::<i32>::new()],    // columns_to_drop
//     );
//     println!("Sampler loaded in {:?}", tic.elapsed());

//     let mut sum = 0;
//     let mut sum_sq = 0;
//     let mut rng = rand::rng();
//     for _ in 0..cli.num_trials {
//         let tic = Instant::now();
//         let batch_idx = rng.random_range(0..sampler.len());
//         let _batch = sampler.batch(batch_idx);
//         let elapsed = tic.elapsed().as_millis();
//         sum += elapsed;
//         sum_sq += elapsed * elapsed;
//     }
//     let mean = sum as f64 / cli.num_trials as f64;
//     let std = (sum_sq as f64 / cli.num_trials as f64 - mean * mean).sqrt();
//     println!("Mean: {} ms,\tStd: {} ms", mean, std);
// }