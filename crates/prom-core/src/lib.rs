pub mod bg_tasks;
pub mod consolidate;
pub mod conv_vars;
pub mod docs;
pub mod eval_models;
pub mod gguf;
pub mod kg;
pub mod links;
pub mod macros;
pub mod memory;
pub mod models;
pub mod remote_catalog;
pub mod remote_guard;
pub mod repomap;
pub mod router;
pub mod sessions;
pub mod stone;
pub mod system;
pub mod tts;
pub mod vault;

pub use bg_tasks::{BackgroundTaskManager, TaskSnapshot, TaskStatus};
pub use consolidate::{
    ConsolidationLessonCandidate, ConsolidationMergeProposal, ConsolidationPlan,
    ConsolidationReport, DEFAULT_CONSOLIDATION_LIMIT, MAX_LESSON_CHARS,
    apply_consolidation_plan, build_consolidation_prompt, collect_consolidation_inputs,
    deterministic_duplicate_merges, is_local_endpoint_url, parse_consolidation_plan,
    rollback_lessons_to_anchor, snapshot_lessons_anchor, validate_local_consolidation_url,
};
pub use conv_vars::{ConvVars, MAX_CONV_VARS, MAX_CONV_VAR_VALUE_CHARS};
pub use docs::extract_document_text;
pub use eval_models::{
    EvalMode, ExternalBaseline, ModelEvalRunRecord, ModelEvalTaskOutcome, canonical_model_family,
    default_external_baselines_path, default_model_evals_path, format_eval_comparison_table,
    load_external_baselines, load_model_evals, match_external_baselines, record_model_eval,
    save_external_baselines, upsert_external_baseline,
};
pub use gguf::{
    GgufLayout, LlamaServerProps, LocalBackendInfo, ManagedLlamaServer, MoEOffloadPrefer,
    compute_n_cpu_moe, parse_llama_server_props, read_gguf_layout, resolve_gguf_shards,
};
pub use kg::{
    KgConcept, KgProbeReport, KgProposition, KgStats, default_knowledge_graph_db_path, kg_add_edge,
    kg_add_proposition, kg_due_reviews, kg_plan_path, kg_probe_topic, kg_record_review, kg_stats,
    kg_upsert_concept,
};
pub use links::{linkify_paths, path_to_file_url, supports_osc8, term_link};
pub use macros::{MacroSpec, MacroStep, builtin_macros, default_macros_dir, load_macros, save_macro};
pub use memory::{
    InventoryEntry, MemoryEntry, NoteEntry, ToolPatternEntry, ToolUsageSummary, TrajectoryEntry,
    default_data_dir, default_inventory_db_path, default_memory_db_path, default_notes_db_path,
    default_traces_db_path, delete_note, find_notes, forget_memory, get_pattern_warnings,
    get_tool_analytics, inventory_count, inventory_find, inventory_get, inventory_put,
    inventory_rm, list_recent_memories, load_phase_prompt_override, load_project_instructions,
    load_unconsolidated_trajectories, mark_trajectory_consolidated, memory_count, notes_count,
    open_inventory_db, open_memory_db, open_notes_db, prune_stale_memories, read_note, recall,
    record_project_lesson, record_verified_trajectory, remember, sha256_hex, track_tool_outcome,
    upsert_note, validate_note_slug, verify_and_rebuild_fts,
};
pub use models::{
    ModelInventory, default_model_roots, organize_model_symlinks, scan_local_models,
};
pub use remote_catalog::{
    DEFAULT_NANOGPT_URL, RemoteCapabilities, RemoteModelEntry, default_remote_cache_path,
    default_settings_path, find_remote_model, load_preferred_remote_model,
    load_ranked_remote_models, lookup_remote_model_price_per_m, lookup_remote_model_split_price,
    parse_nanogpt_models_payload, pick_best_remote_model, resolve_env_or_dotenv,
    resolve_remote_api_key, resolve_remote_base_url, save_ranked_remote_models,
    sort_models_by_price,
};
pub use remote_guard::{
    NANOGPT_SUBSCRIPTION_USAGE_URL, NANOGPT_TOR_BASE, VpnMode, check_android_vpn_interface,
    check_mullvad_status, check_tor_socks, parse_tor_proxy_host_port, persist_vpn_mode,
    resolve_vpn_aware_base_url, resolve_vpn_mode, rotate_mullvad_relay, scrub_url_credentials,
    verify_vpn_guard,
};
pub use repomap::{
    CallEdgeHit, RankedSymbolFile, SymbolRef, SymbolSpan, build_pagerank_repomap, find_call_edges,
    find_symbol_refs, find_symbol_span,
};
pub use router::{
    GpuBackend, Lane, ModelSpec, OnlineMode, QuantFitMode, QuantFitRecommendation, RouteDecision,
    SwarmPlan, SwarmWorkerSpec, Tier, build_llama_server_launch, build_prom_infer_launch,
    catalog_for, compute_llama_parallel_slots, default_kv_cache_dir, default_llama_server_binary,
    detect_gpu_backend, detect_system_ram_mb, detect_vram_mb, plan_swarm_mix,
    prefer_prom_infer_engine, recommend_gguf_fit, route_request, scan_remote_cache,
};
pub use sessions::{
    PlanStatus, PlanStep, SessionRecord, SessionSummary, default_sessions_dir, expand_at_files,
    extract_img_refs, legacy_sessions_dir, list_sessions, load_session, new_session_id,
    read_file_slice, save_session, unix_now_secs, write_state_md,
};
pub use stone::{
    AltarLedger, AltarSacrifice, AltarStatus, EvolveReviewReport, FailureClass, SeesawRegistry,
    StoneCommitHit, StoneCorpusInfo, StoneGapCandidate, StoneStats, TokenGainStats, VerdictEntry,
    VerdictStats, add_altar_sacrifice, check_and_update_seesaw, classify_failure,
    default_altar_path, default_gain_path, default_seesaw_path, default_verdicts_path,
    evolve_review_and_gate, invalidate_stale_verdicts, load_altar, load_seesaw, load_token_gain,
    load_verdict_stats, rank_stone_gaps, rank_stone_gaps_in_corpora, record_cache_telemetry,
    record_remote_spend, record_token_saving, record_verdict, sacrifice_on_altar, save_altar,
    stone_roots, stone_search, stone_status,
};
pub use system::{
    AutonomyMode, FgLockGuard, FileCheckpoint, HooksConfig, PowerSnapshot, PromSettings,
    ReasoningEffort, SECRET_ENV_KEYS, SandboxMode, ShellRisk, TestGuardFileDelta, TestGuardReport,
    ToolboxKit, UndoStack, apply_power_profile, atomic_write_bytes, atomic_write_bytes_with_mode,
    audit_test_weakening, build_bwrap_args, build_container_args, classify_shell_command, cleanup_stale_tmp_files,
    default_undo_journal_path, find_bin, generate_power_persist_unit, install_power_persist_unit,
    is_bwrap_available, is_container_available, is_sensitive_credential_path, load_hooks_config,
    load_prom_settings, prom_fg_lock_path, prom_settings_path, prom_temp_path, prometheus_config_dir,
    read_power_snapshot, read_power_snapshot_from, release_fg_lock, resolve_toolbox_auto,
    run_lifecycle_hook, safe_clamp, save_prom_settings, truncate_utf8, try_acquire_fg_lock,
};
pub use tts::{
    MAX_SPEAK_CHARS, SpeakReport, active_tts_text, detect_speech_lang, is_speaking_now,
    parse_speak_input, sanitize_tts_text, speak_text, stop_speaking, warmup_tts,
};
pub use vault::{
    SCRYPT_N, SCRYPT_P, SCRYPT_R, VAULT_MAGIC, VaultMemoryRow, VaultMergeStats, VaultNoteRow,
    VaultPayload, VaultRemote, VaultSyncResult, VaultToolPatternRow, apply_vault_payload,
    cache_vault_passphrase, clear_cached_passphrase, decrypt_vault_bytes,
    default_vault_status_summary, encrypt_vault_bytes, encrypt_vault_bytes_with_params,
    export_vault_payload, keyctl_desc, load_cached_passphrase, merge_vault_payloads,
    parse_vault_remote, resolve_key_cache_mode, resolve_vault_remote, scrypt_derive,
    seal_local_vault, sync_remote_vault, unlock_local_vault, vault_scope_id,
};
