// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
use acl_interpreter::{AclInterpreter, AstNode, Value};
use quantumfs::{QuantumFS, QuantumState};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Nara Runtime - The ACL-native logic engine for cr8OS
/// Manages script execution, UOE optimization, and draw queue for the painter.
pub struct NaraRuntime {
    qfs: Arc<RwLock<QuantumFS>>,
    draw_queue: Arc<RwLock<Vec<DrawCommand>>>,
    interpreter: AclInterpreter,
    uoe: UniversalOptimizationEngine,
    execution_log: Vec<ExecutionRecord>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum DrawCommand {
    CreateCard {
        id: String,
        x: f32,
        y: f32,
        color: [f32; 3],
        resonance: f32,
    },
    UpdateCard {
        id: String,
        x: f32,
        y: f32,
        resonance: f32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionRecord {
    pub script_hash: u64,
    pub ops_count: usize,
    pub draw_commands_emitted: usize,
    pub states_persisted: usize,
    pub optimization_applied: bool,
    pub elapsed_ms: f64,
}

/// Universal Optimization Engine - MetaCognitive Orchestrator
/// Analyzes ACL scripts and predicts resource requirements.
pub struct UniversalOptimizationEngine {
    /// Cache of previously optimized AST trees keyed by script hash
    ast_cache: HashMap<u64, Vec<AstNode>>,
    /// Predicted resource needs per script pattern
    resource_predictions: HashMap<String, ResourcePrediction>,
    /// Total optimization passes performed
    passes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourcePrediction {
    pub estimated_qubits: u32,
    pub estimated_gates: u32,
    pub estimated_measurements: u32,
    pub neural_invocations: u32,
    pub estimated_draw_commands: u32,
    pub confidence: f64,
}

impl Default for UniversalOptimizationEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl UniversalOptimizationEngine {
    pub fn new() -> Self {
        Self {
            ast_cache: HashMap::new(),
            resource_predictions: HashMap::new(),
            passes: 0,
        }
    }

    /// Analyze an AST and predict resource requirements
    pub fn analyze(&mut self, ast: &[AstNode]) -> ResourcePrediction {
        let mut pred = ResourcePrediction {
            estimated_qubits: 0,
            estimated_gates: 0,
            estimated_measurements: 0,
            neural_invocations: 0,
            estimated_draw_commands: 0,
            confidence: 0.0,
        };

        self.count_ops(ast, &mut pred);

        // Confidence based on analysis depth
        pred.estimated_draw_commands = pred.estimated_qubits
            + pred.estimated_gates
            + pred.estimated_measurements
            + pred.neural_invocations;
        pred.confidence = if pred.estimated_draw_commands > 0 {
            0.85
        } else {
            0.5
        };

        pred
    }

    fn count_ops(&self, nodes: &[AstNode], pred: &mut ResourcePrediction) {
        for node in nodes {
            match node {
                AstNode::Superposition { qubits, .. } => {
                    pred.estimated_qubits += *qubits as u32;
                }
                AstNode::GateApply { .. } => {
                    pred.estimated_gates += 1;
                }
                AstNode::Measure { .. } => {
                    pred.estimated_measurements += 1;
                }
                AstNode::NeuralInvoke { .. } => {
                    pred.neural_invocations += 1;
                }
                AstNode::FnDef { body, .. } | AstNode::CircuitDef { body, .. } => {
                    self.count_ops(body, pred);
                }
                AstNode::IfExpr {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.count_ops(then_body, pred);
                    if let Some(eb) = else_body {
                        self.count_ops(eb, pred);
                    }
                }
                _ => {}
            }
        }
    }

    /// Optimize an AST - gate fusion, dead code elimination, and reordering
    pub fn optimize(&mut self, ast: Vec<AstNode>, script_hash: u64) -> Vec<AstNode> {
        self.passes += 1;

        // Check cache
        if let Some(cached) = self.ast_cache.get(&script_hash) {
            log::info!("[UOE] Cache hit for script {:016x}", script_hash);
            return cached.clone();
        }

        // Optimization pass 1: Gate fusion
        // Adjacent gates on the same target can be combined
        let optimized = self.fuse_gates(ast);

        // Optimization pass 2: Dead qudit elimination
        // Remove superpositions that are never measured
        let optimized = self.eliminate_dead_qudits(optimized);

        // Cache result
        self.ast_cache.insert(script_hash, optimized.clone());

        log::info!(
            "[UOE] Optimization pass #{} complete for {:016x}",
            self.passes,
            script_hash
        );
        optimized
    }

    fn fuse_gates(&self, nodes: Vec<AstNode>) -> Vec<AstNode> {
        let mut result = Vec::new();
        let mut i = 0;
        while i < nodes.len() {
            if i + 1 < nodes.len() {
                // Check for adjacent gates on same target
                if let (
                    AstNode::GateApply {
                        target: t1,
                        gate_name: g1,
                        param: p1,
                    },
                    AstNode::GateApply {
                        target: t2,
                        gate_name: g2,
                        param: p2,
                    },
                ) = (&nodes[i], &nodes[i + 1])
                {
                    if t1 == t2 && g1 == g2 {
                        // Fuse: combine parameters
                        let fused_param = match (p1, p2) {
                            (Some(a), Some(b)) => Some(a + b),
                            (Some(a), None) => Some(*a),
                            (None, Some(b)) => Some(*b),
                            _ => None,
                        };
                        result.push(AstNode::GateApply {
                            target: t1.clone(),
                            gate_name: format!("{}_FUSED", g1),
                            param: fused_param,
                        });
                        i += 2;
                        continue;
                    }
                }
            }
            result.push(nodes[i].clone());
            i += 1;
        }
        result
    }

    fn eliminate_dead_qudits(&self, nodes: Vec<AstNode>) -> Vec<AstNode> {
        // Collect all measured targets
        let mut measured: std::collections::HashSet<String> = std::collections::HashSet::new();
        for node in &nodes {
            if let AstNode::Measure { target } = node {
                measured.insert(target.clone());
            }
        }

        // Keep superpositions that are eventually measured, or keep all if no measurements
        if measured.is_empty() {
            return nodes;
        }

        nodes
            .into_iter()
            .filter(|node| {
                if let AstNode::Superposition { target, .. } = node {
                    measured.contains(target)
                } else {
                    true
                }
            })
            .collect()
    }

    /// Predict what the next ACL intent will be (strategic planning)
    pub fn predict_next(&self, current_ops: &[AstNode]) -> Vec<String> {
        let mut predictions = Vec::new();
        let mut has_superposition = false;
        let mut has_gate = false;

        for op in current_ops {
            match op {
                AstNode::Superposition { .. } => has_superposition = true,
                AstNode::GateApply { .. } => has_gate = true,
                _ => {}
            }
        }

        // Heuristic: if we have superpositions, gates likely follow
        if has_superposition && !has_gate {
            predictions.push("gate_application".to_string());
        }
        // If we have gates, measurement likely follows
        if has_gate {
            predictions.push("measurement".to_string());
        }
        // Neural invocations often follow measurements
        predictions.push("neural_invoke".to_string());

        predictions
    }

    pub fn get_stats(&self) -> UoeStats {
        UoeStats {
            total_passes: self.passes,
            cached_scripts: self.ast_cache.len(),
            prediction_count: self.resource_predictions.len(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UoeStats {
    pub total_passes: u64,
    pub cached_scripts: usize,
    pub prediction_count: usize,
}

// Simple hash function for script content
fn hash_script(script: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for byte in script.bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Every target a program declares a state on, in source order, descending into
/// function bodies, circuit bodies and both branches of an `if`.
fn collect_superpositions(program: &[AstNode], out: &mut Vec<(String, u8)>) {
    for node in program {
        match node {
            AstNode::Superposition { target, qubits } => out.push((target.clone(), *qubits)),
            AstNode::FnDef { body, .. } | AstNode::CircuitDef { body, .. } => {
                collect_superpositions(body, out)
            }
            AstNode::IfExpr {
                then_body,
                else_body,
                ..
            } => {
                collect_superpositions(then_body, out);
                if let Some(body) = else_body {
                    collect_superpositions(body, out);
                }
            }
            _ => {}
        }
    }
}

/// Turn an interpreter value into the record the chunk store takes. A live state
/// keeps its amplitudes; a measured target is stored as the basis vector it
/// collapsed onto with the outcome recorded, because that is the state it is in.
fn persistable_state(qubits: u8, value: &Value) -> Option<QuantumState> {
    match value {
        Value::QuditState { amplitudes, .. } => Some(QuantumState {
            qubit_count: u32::from(qubits),
            amplitudes: amplitudes.iter().map(|a| (*a, 0.0)).collect(),
            measurements: None,
            entanglement: HashMap::new(),
        }),
        Value::MeasureResult { collapsed, .. } => {
            let index = usize::try_from(*collapsed).ok()?;
            let width = 1usize << u32::from(qubits);
            if index >= width {
                return None;
            }
            let mut amplitudes = vec![(0.0, 0.0); width];
            amplitudes[index] = (1.0, 0.0);
            Some(QuantumState {
                qubit_count: u32::from(qubits),
                amplitudes,
                measurements: Some(vec![u8::try_from(*collapsed).ok()?]),
                entanglement: HashMap::new(),
            })
        }
        _ => None,
    }
}

impl NaraRuntime {
    pub fn new(qfs: Arc<RwLock<QuantumFS>>) -> Self {
        Self {
            qfs,
            draw_queue: Arc::new(RwLock::new(Vec::new())),
            interpreter: AclInterpreter::new(),
            uoe: UniversalOptimizationEngine::new(),
            execution_log: Vec::new(),
        }
    }

    pub fn get_draw_queue(&self) -> Arc<RwLock<Vec<DrawCommand>>> {
        self.draw_queue.clone()
    }

    /// Execute an ACL 3.0 script with full parse -> optimize -> evaluate pipeline
    pub async fn execute_acl(&mut self, script: &str) -> Result<String, String> {
        let start = std::time::Instant::now();
        log::info!("[Nara] Executing ACL script: {} bytes", script.len());

        let script_hash = hash_script(script);

        // 1. Parse via full grammar parser
        let ast = self
            .interpreter
            .try_parse(script)
            .map_err(|e| format!("ACL parse error: {e}"))?;
        if ast.is_empty() {
            return Ok("ACL: Empty program".to_string());
        }

        // 2. UOE: Analyze resource requirements
        let prediction = self.uoe.analyze(&ast);
        log::info!(
            "[UOE] Resource prediction: {} qubits, {} gates, {} measurements, {} neural (confidence: {:.0}%)",
            prediction.estimated_qubits,
            prediction.estimated_gates,
            prediction.estimated_measurements,
            prediction.neural_invocations,
            prediction.confidence * 100.0
        );

        // 3. UOE: Predict next intent for pre-warming
        let next_predictions = self.uoe.predict_next(&ast);
        if !next_predictions.is_empty() {
            log::info!(
                "[UOE] Strategic planning - predicted next: {:?}",
                next_predictions
            );
        }

        // 4. UOE: Optimize AST
        let optimized_ast = self.uoe.optimize(ast, script_hash);

        // 5. Execute via interpreter
        let _result = self
            .interpreter
            .execute(&optimized_ast)
            .map_err(|e| format!("ACL execution error: {}", e))?;

        // 6. Persist every state the program declared, before taking the storage
        //    lock. States with equal amplitudes hash to the same chunk, so the store
        //    can hold fewer chunks than the counter below reports.
        let mut declared: Vec<(String, u8)> = Vec::new();
        collect_superpositions(&optimized_ast, &mut declared);
        let variables = self.interpreter.get_variables();
        let states: Vec<QuantumState> = declared
            .iter()
            .filter_map(|(target, qubits)| {
                variables
                    .get(target)
                    .and_then(|value| persistable_state(*qubits, value))
            })
            .collect();
        let declared_count = states.len();
        let mut chunks_stored = 0usize;
        {
            let mut qfs = self.qfs.write().await;
            for state in &states {
                match qfs.store_state(state).await {
                    Ok(id) => {
                        chunks_stored += 1;
                        log::debug!("[Nara] persisted state as chunk {:x?}", &id[..8]);
                    }
                    Err(e) => {
                        return Err(format!(
                            "ACL state could not be stored: {e} ({chunks_stored} of {declared_count} written)"
                        ));
                    }
                }
            }
        }

        // 7. Convert interpreter draw commands to painter draw commands
        let draw_cmds = self.interpreter.take_draw_commands();
        let draw_count = draw_cmds.len();

        {
            let mut queue = self.draw_queue.write().await;
            for (i, cmd) in draw_cmds.iter().enumerate() {
                // Map interpreter draw ops to painter DrawCommands
                let card_cmd = match cmd.op.as_str() {
                    "superposition" => DrawCommand::CreateCard {
                        id: format!("acl-{}-{}", cmd.target, i),
                        x: -0.6 + (i as f32 * 0.35),
                        y: 0.3,
                        color: [0.0, 0.8, 1.0], // Cyan for superposition
                        resonance: 0.9,
                    },
                    "gate" => DrawCommand::CreateCard {
                        id: format!("acl-{}-{}", cmd.target, i),
                        x: -0.6 + (i as f32 * 0.35),
                        y: 0.0,
                        color: [0.8, 0.0, 1.0], // Purple for gates
                        resonance: 0.7,
                    },
                    "measure" => DrawCommand::CreateCard {
                        id: format!("acl-{}-{}", cmd.target, i),
                        x: -0.6 + (i as f32 * 0.35),
                        y: -0.3,
                        color: [1.0, 0.8, 0.0], // Gold for measurement
                        resonance: 1.0,
                    },
                    "neural" => DrawCommand::CreateCard {
                        id: format!("acl-{}-{}", cmd.target, i),
                        x: -0.6 + (i as f32 * 0.35),
                        y: -0.6,
                        color: [0.0, 1.0, 0.5], // Green for neural
                        resonance: 0.85,
                    },
                    "entangle" => DrawCommand::CreateCard {
                        id: format!("acl-{}-{}", cmd.target, i),
                        x: -0.6 + (i as f32 * 0.35),
                        y: 0.6,
                        color: [1.0, 0.0, 0.5], // Pink for entanglement
                        resonance: 0.95,
                    },
                    _ => continue,
                };
                queue.push(card_cmd);
            }
        }

        let elapsed = start.elapsed().as_secs_f64() * 1000.0;

        // 8. Log execution record
        self.execution_log.push(ExecutionRecord {
            script_hash,
            ops_count: optimized_ast.len(),
            draw_commands_emitted: draw_count,
            states_persisted: chunks_stored,
            optimization_applied: true,
            elapsed_ms: elapsed,
        });

        let result_str = format!(
            "ACL OK: {} ops, {} draw commands, {} states stored, {:.1}ms (UOE pass #{})",
            optimized_ast.len(),
            draw_count,
            chunks_stored,
            elapsed,
            self.uoe.get_stats().total_passes
        );

        log::info!("[Nara] {}", result_str);
        Ok(result_str)
    }

    /// Get UOE optimization statistics
    pub fn get_uoe_stats(&self) -> UoeStats {
        self.uoe.get_stats()
    }

    /// Get execution history
    pub fn get_execution_log(&self) -> &[ExecutionRecord] {
        &self.execution_log
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn gate(target: &str, name: &str, param: Option<f64>) -> AstNode {
        AstNode::GateApply {
            target: target.to_string(),
            gate_name: name.to_string(),
            param,
        }
    }

    fn sup(target: &str, qubits: u8) -> AstNode {
        AstNode::Superposition {
            qubits,
            target: target.to_string(),
        }
    }

    fn measure(target: &str) -> AstNode {
        AstNode::Measure {
            target: target.to_string(),
        }
    }

    /// A runtime over a QuantumFS rooted at a fresh scratch directory. The caller
    /// removes the directory when the row finishes.
    ///
    /// The name carries a process-local counter as well as the clock. Two rows in one
    /// process must not be handed the same directory, because a row that finishes
    /// removes it and a row still writing then reads ENOENT from a path its own store
    /// created. A clock reading was the only discriminator here, and its resolution is
    /// the platform's rather than this crate's; the counter is monotonic by
    /// construction, so distinctness no longer depends on it.
    fn runtime() -> (NaraRuntime, std::path::PathBuf) {
        static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nara-engine-{}-{seq}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let qfs = Arc::new(RwLock::new(QuantumFS::new(&dir).unwrap()));
        (NaraRuntime::new(qfs), dir)
    }

    #[test]
    fn the_script_hash_is_fnv1a_over_the_source_bytes() {
        assert_eq!(hash_script(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(hash_script("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(hash_script("foobar"), 0x8594_4171_f739_67e8);
        assert_ne!(hash_script("◬<2> a"), hash_script("◬<3> a"));
    }

    #[test]
    fn analysis_counts_operations_inside_nested_bodies() {
        let mut uoe = UniversalOptimizationEngine::new();
        let program = vec![
            sup("top", 2),
            AstNode::FnDef {
                name: "wrap".to_string(),
                params: vec![],
                body: vec![
                    sup("inner", 3),
                    gate("inner", "HADAMARD", None),
                    measure("inner"),
                ],
            },
            AstNode::IfExpr {
                condition: Box::new(AstNode::IntLit(1)),
                then_body: vec![AstNode::NeuralInvoke {
                    target: "brain".to_string(),
                    network_name: "NARA".to_string(),
                }],
                else_body: Some(vec![gate("top", "PHASE", Some(0.5))]),
            },
        ];
        let pred = uoe.analyze(&program);
        assert_eq!(
            pred.estimated_qubits, 5,
            "2 at top level plus 3 in the function body"
        );
        assert_eq!(pred.estimated_gates, 2);
        assert_eq!(pred.estimated_measurements, 1);
        assert_eq!(pred.neural_invocations, 1);
        assert_eq!(
            pred.estimated_draw_commands,
            pred.estimated_qubits
                + pred.estimated_gates
                + pred.estimated_measurements
                + pred.neural_invocations
        );
        assert_eq!(pred.confidence, 0.85);
    }

    #[test]
    fn analysis_of_an_empty_program_reports_zero_with_low_confidence() {
        let mut uoe = UniversalOptimizationEngine::new();
        let pred = uoe.analyze(&[]);
        assert_eq!(pred.estimated_draw_commands, 0);
        assert_eq!(pred.confidence, 0.5);
    }

    #[test]
    fn adjacent_identical_gates_on_one_target_fuse_and_add_their_params() {
        let mut uoe = UniversalOptimizationEngine::new();
        let out = uoe.optimize(
            vec![
                gate("q", "HADAMARD", Some(1.0)),
                gate("q", "HADAMARD", Some(2.0)),
            ],
            1,
        );
        assert_eq!(
            out,
            vec![gate("q", "HADAMARD_FUSED", Some(3.0))],
            "two identical adjacent gates become one fused gate"
        );
    }

    #[test]
    fn gates_that_differ_in_target_gate_or_position_do_not_fuse() {
        let mut uoe = UniversalOptimizationEngine::new();
        let out = uoe.optimize(
            vec![
                gate("q", "HADAMARD", None),
                gate("r", "HADAMARD", None),
                gate("q", "PHASE", None),
                gate("q", "HADAMARD", None),
                gate("q", "HADAMARD", None),
            ],
            2,
        );
        assert_eq!(out.len(), 4, "only the final adjacent pair merges");
        assert_eq!(out[3], gate("q", "HADAMARD_FUSED", None));
    }

    #[test]
    fn a_superposition_that_is_never_measured_is_dropped() {
        let mut uoe = UniversalOptimizationEngine::new();
        let out = uoe.optimize(vec![sup("orphan", 2), sup("live", 2), measure("live")], 3);
        let kept: Vec<&AstNode> = out.iter().collect();
        assert_eq!(
            kept,
            vec![&sup("live", 2), &measure("live")],
            "the unmeasured qudit leaves the program"
        );
    }

    #[test]
    fn without_any_measurement_no_superposition_is_removed() {
        let mut uoe = UniversalOptimizationEngine::new();
        let program = vec![sup("a", 1), sup("b", 1)];
        let out = uoe.optimize(program.clone(), 4);
        assert_eq!(
            out, program,
            "elimination would empty a program nothing reads"
        );
    }

    #[test]
    fn a_repeated_script_hash_is_served_from_the_cache() {
        let mut uoe = UniversalOptimizationEngine::new();
        let first = uoe.optimize(vec![sup("a", 1), measure("a")], 7);
        let second = uoe.optimize(vec![sup("totally", 8), measure("other")], 7);
        assert_eq!(second, first, "the hash, not the tree, keys the cache");
        let stats = uoe.get_stats();
        assert_eq!(stats.total_passes, 2);
        assert_eq!(stats.cached_scripts, 1);
    }

    #[test]
    fn predictions_follow_the_superposition_gate_measure_order() {
        let uoe = UniversalOptimizationEngine::new();
        assert_eq!(
            uoe.predict_next(&[sup("a", 1)]),
            vec!["gate_application".to_string(), "neural_invoke".to_string()]
        );
        assert_eq!(
            uoe.predict_next(&[gate("a", "HADAMARD", None)]),
            vec!["measurement".to_string(), "neural_invoke".to_string()]
        );
        assert_eq!(uoe.predict_next(&[]), vec!["neural_invoke".to_string()]);
    }

    #[tokio::test]
    async fn a_script_fills_the_draw_queue_and_logs_one_record() {
        let (mut nara, dir) = runtime();
        let queue = nara.get_draw_queue();
        let out = nara
            .execute_acl("◬<2> s\n⧈ s \"HADAMARD\"\n⟓ s")
            .await
            .unwrap();
        assert!(
            out.starts_with("ACL OK: 3 ops, 3 draw commands, 1 states stored"),
            "read: {out}"
        );
        let drawn = queue.read().await;
        assert_eq!(drawn.len(), 3);
        assert!(
            matches!(drawn[0], DrawCommand::CreateCard { ref id, .. } if id == "acl-s-0"),
            "cards are named after the target and their position: {drawn:?}"
        );
        drop(drawn);
        let log = nara.get_execution_log();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].ops_count, 3);
        assert_eq!(log[0].draw_commands_emitted, 3);
        assert_eq!(log[0].states_persisted, 1);
        assert!(log[0].optimization_applied);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn the_store_holds_the_amplitudes_the_program_produced() {
        let (mut nara, dir) = runtime();
        nara.execute_acl("◬<2> s").await.unwrap();
        let ids = nara.qfs.read().await.list_chunks().unwrap();
        assert_eq!(ids.len(), 1, "one 2-qubit state was created");
        let state = nara.qfs.read().await.retrieve_state(&ids[0]).await.unwrap();
        assert_eq!(state.qubit_count, 2);
        assert_eq!(
            state.amplitudes,
            vec![(0.5, 0.0), (0.5, 0.0), (0.5, 0.0), (0.5, 0.0)],
            "a ◬<2> state is 1/sqrt(4) on every basis value"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn two_equal_states_are_written_twice_into_one_chunk() {
        let (mut nara, dir) = runtime();
        let out = nara.execute_acl("◬<2> a\n◬<2> b").await.unwrap();
        assert!(out.contains("2 states stored"), "read: {out}");
        let ids = nara.qfs.read().await.list_chunks().unwrap();
        assert_eq!(
            ids.len(),
            1,
            "identical amplitudes hash to the same content address"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_program_without_states_writes_nothing() {
        let (mut nara, dir) = runtime();
        let out = nara
            .execute_acl("Ψ brain \"GLOBAL_AWARENESS\"")
            .await
            .unwrap();
        assert!(out.contains("0 states stored"), "read: {out}");
        assert!(nara.qfs.read().await.list_chunks().unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_measured_state_is_stored_as_the_basis_vector_it_collapsed_to() {
        let (mut nara, dir) = runtime();
        nara.execute_acl("◬<2> s\n⧈ s \"HADAMARD\"\n⟓ s")
            .await
            .unwrap();
        let outcome = match nara.interpreter.get_variables().get("s") {
            Some(Value::MeasureResult { collapsed, .. }) => *collapsed,
            other => panic!("expected a measurement result, got {other:?}"),
        };
        let qfs = nara.qfs.read().await;
        let ids = qfs.list_chunks().unwrap();
        assert_eq!(ids.len(), 1);
        let state = qfs.retrieve_state(&ids[0]).await.unwrap();
        let mut expected = vec![(0.0, 0.0); 4];
        expected[usize::try_from(outcome).unwrap()] = (1.0, 0.0);
        assert_eq!(
            state.amplitudes, expected,
            "the stored state is the collapsed one, not the superposition"
        );
        assert_eq!(
            state.measurements,
            Some(vec![u8::try_from(outcome).unwrap()])
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_state_declared_inside_a_function_is_persisted_when_called() {
        let (mut nara, dir) = runtime();
        let out = nara
            .execute_acl("fn build() {\n    ◬<3> inner\n}\nbuild()")
            .await
            .unwrap();
        assert!(out.contains("1 states stored"), "read: {out}");
        let qfs = nara.qfs.read().await;
        let ids = qfs.list_chunks().unwrap();
        assert_eq!(ids.len(), 1, "the collector descends into function bodies");
        let state = qfs.retrieve_state(&ids[0]).await.unwrap();
        assert_eq!(state.qubit_count, 3);
        assert_eq!(state.amplitudes.len(), 8);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_state_width_bound_matches_the_storage_bound() {
        assert_eq!(
            u32::from(acl_interpreter::MAX_QUBITS),
            quantumfs::MAX_QUBITS,
            "the grammar must not accept a state the store would refuse"
        );
    }

    #[tokio::test]
    async fn optimization_changes_what_the_painter_receives() {
        let (mut nara, dir) = runtime();
        let queue = nara.get_draw_queue();
        // The superposition is dead: nothing measures `orphan`, so the UOE pass
        // removes it and the only remaining statement draws nothing.
        let out = nara.execute_acl("◬<2> orphan\n⟓ other").await.unwrap();
        assert!(
            out.starts_with("ACL OK: 1 ops, 0 draw commands, 0 states stored"),
            "read: {out}"
        );
        assert!(queue.read().await.is_empty());
        assert!(
            nara.qfs.read().await.list_chunks().unwrap().is_empty(),
            "a dropped state is not stored"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn an_empty_script_reports_without_a_log_record() {
        let (mut nara, dir) = runtime();
        assert_eq!(nara.execute_acl("").await.unwrap(), "ACL: Empty program");
        assert!(nara.get_execution_log().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_syntax_error_is_an_error_not_an_empty_program() {
        let (mut nara, dir) = runtime();
        let err = nara.execute_acl("let flag 5").await.unwrap_err();
        assert!(err.contains("parse"), "read: {err}");
        assert!(nara.get_execution_log().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_store_failure_surfaces_instead_of_drawing_anything() {
        let (mut nara, dir) = runtime();
        // A regular file where the chunk directory belongs: the write fails on the
        // ring path too, since creating that parent path cannot succeed.
        std::fs::remove_dir_all(dir.join("chunks")).unwrap();
        std::fs::write(dir.join("chunks"), b"not a directory").unwrap();
        let err = nara.execute_acl("◬<2> s").await.unwrap_err();
        assert!(err.contains("could not be stored"), "read: {err}");
        assert!(
            nara.get_draw_queue().read().await.is_empty(),
            "the queue is untouched when storage fails"
        );
        assert!(nara.get_execution_log().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}
