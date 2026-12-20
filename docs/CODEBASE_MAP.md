## cli.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | ReplSession | `-` | 131-1675 |
| method | __init__ | `self, *, state: AgentState \| None=None, router: ModelRouter \| None=None, server_manager: LlamaServerManager \| None=None, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] \| None=None, tool_fn: Callable[[str, AgentState], Any] \| None=None, plan_path: str \| os.PathLike[str]=PLAN_PATH, state_path: str \| os.PathLike[str]=DEFAULT_STATE_PATH, allow_path: str \| os.PathLike[str]=DEFAULT_ALLOW_PATH, overnight_summary_path: str \| os.PathLike[str]=DEFAULT_OVERNIGHT_SUMMARY_PATH, events_path: str \| os.PathLike[str] \| None=None, heartbeat_path: str \| os.PathLike[str] \| None=None, heartbeat_md_path: str \| os.PathLike[str] \| None=None, control_path: str \| os.PathLike[str] \| None=None, settings_path: str \| os.PathLike[str] \| None=None, sessions_dir: str \| os.PathLike[str] \| None=None, session_id: str \| None=None, persist_settings: bool \| None=None, preview_mode: str='auto', show_thoughts: bool=False, verbose: bool=False, loop_backoff_seconds: float \| None=None, max_subturns: int \| None=None, max_chat_subturns: int \| None=None, config: GinConfig \| None=None, out: Any=None, confirm_fn: Callable[[str], str] \| None=None, ui: RichUI \| None=None, async_term: AsyncTerminal \| None=None, approval_queue: ApprovalQueue \| None=None, worker: TaskWorker \| None=None, headless: bool=False` | 134-429 |
| method | _flush_chat_stream | `self` | 431-435 |
| method | _is_sandbox_on | `self` | 437-438 |
| method | _format_active_job | `self` | 440-448 |
| method | build_prompt | `self` | 450-476 |
| method | _on_stream_tps | `self, tps: float, tokens: int, active: bool` | 478-487 |
| method | _on_term_resize | `self, cols: int, _rows: int` | 489-500 |
| method | _refresh_remote_balance_async | `self, *, force: bool=False` | 502-531 |
| method | _on_chat_route | `self, is_remote: bool, model_id: str, tier: str` | 533-541 |
| method | build_header_status | `self, max_cols: int \| None=None` | 543-582 |
| method | build_dock_status | `self, max_cols: int \| None=None` | 584-663 |
| method | _println | `self, text: str=''` | 665-671 |
| method | _print_renderable | `self, item: Any` | 673-678 |
| method | _on_event | `self, ev: Event` | 680-731 |
| method | _on_exec_tool | `self, out: str, failed: bool` | 733-740 |
| method | _replan_from_blocker | `self, plan: dict[str, Any], blocked_step: dict[str, Any], state: AgentState` | 742-760 |
| method | print_status_banner | `self` | 762-822 |
| method | current_settings_dict | `self` | 824-864 |
| method | apply_settings_dict | `self, data: dict[str, Any]` | 866-926 |
| method | save_runtime_settings | `self, *, force: bool=False` | 928-932 |
| method | save_session_state | `self, *, force: bool=False` | 934-944 |
| method | compact_history | `self, *, use_llm: bool=True` | 946-974 |
| method | reset | `self` | 976-987 |
| method | start_new_turn | `self` | 989-991 |
| method | _handle_cwd_cmd | `self, arg: str` | 993-994 |
| method | _handle_undo_cmd | `self, arg: str` | 996-997 |
| method | enable_worktree | `self` | 999-1000 |
| method | _handle_worktree_cmd | `self, arg: str` | 1002-1003 |
| method | _handle_autonomy_cmd | `self, arg: str` | 1005-1006 |
| method | _handle_sandbox_cmd | `self, arg: str` | 1008-1009 |
| method | _handle_prefer_cmd | `self, arg: str` | 1011-1012 |
| method | _handle_spec_cmd | `self, arg: str` | 1014-1015 |
| method | _handle_auto_test_cmd | `self, arg: str` | 1017-1018 |
| method | _handle_route_cmd | `self, op: str, arg: str` | 1020-1021 |
| method | _handle_heartbeat_cmd | `self, arg: str` | 1023-1024 |
| method | _handle_bg_cmd | `self, arg: str` | 1026-1027 |
| method | run_plan_execution | `self, *, max_steps: int \| None=None, until_done: bool=False, max_cycles: int=50, deadline_ts: float \| None=None` | 1029-1143 |
| method | _align_cwd_to_goal | `self, goal: str` | 1145-1149 |
| method | create_plan | `self, goal: str, *, steps: list[str] \| None=None, contract: str=''` | 1151-1185 |
| method | _run_chat_turn | `self, user_text: str` | 1187-1199 |
| method | _expand_short_alias | `self, first_line: str` | 1204-1205 |
| method | _toggle_bool_flag | `self, attr: str, label: str, arg: str` | 1207-1219 |
| method | _immediate_cmd_table | `self` | 1221-1257 |
| method | _is_immediate_async_cmd | `self, low: str` | 1259-1260 |
| method | handle_line | `self, raw_line: str` | 1262-1446 |
| method | dispatch_async | `self, raw_line: str` | 1448-1621 |
| method | shutdown | `self` | 1623-1675 |
| function | _resolve_launch_cwd | `arg_cwd: str` | 1678-1689 |
| function | _build_initial_state | `args: argparse.Namespace` | 1692-1704 |
| function | _run_headless_mode | `args: argparse.Namespace` | 1707-1730 |
| function | _build_arg_parser | `cfg: GinConfig \| None=None` | 1733-1785 |
| function | _maybe_first_run_setup | `-` | 1788-1847 |
| function | _apply_saved_settings_to_args | `args: argparse.Namespace, raw_argv: list[str], saved: dict[str, Any]` | 1850-1868 |
| function | _build_main_session | `st: AgentState, saved: dict[str, Any], *, async_term: AsyncTerminal \| None=None` | 1871-1897 |
| function | _maybe_unlock_vault_on_startup | `saved_cfg: dict[str, Any], *, allow_prompt: bool=True` | 1900-1946 |
| function | main | `argv: list[str] \| None=None` | 1949-2161 |

## core/config.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_CONFIG_PATH | `-` | 13-13 |
| function | _clean_str | `val: Any, default: str` | 16-18 |
| function | get_env_first | `*keys: str, default: str=''` | 21-27 |
| function | _parse_int | `val: Any, default: int, *, minimum: int=0` | 30-36 |
| function | _parse_float | `val: Any, default: float, *, minimum: float=0.0` | 39-45 |
| function | _parse_bool | `val: Any, default: bool=False` | 48-58 |
| function | _load_toml_table | `path: str \| os.PathLike[str] \| None=None` | 61-72 |
| class | GinConfig | `-` | 76-98 |
| function | load_runtime_config | `config_path: str \| os.PathLike[str] \| None=None` | 101-198 |

## core/policy.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_AUTONOMY | `-` | 11-11 |
| const | _ENV_ASSIGN_RE | `-` | 17-17 |
| const | _TRANSPARENT_WRAPPERS | `-` | 18-20 |
| const | _SHELL_BINARIES | `-` | 21-21 |
| const | _PRIVILEGED_VERBS | `-` | 23-23 |
| const | _POWER_VERBS | `-` | 24-24 |
| const | _DESTRUCTIVE_SYSTEMCTL_ACTIONS | `-` | 25-57 |
| const | _AUTONOMOUS_SAFE_VERBS | `-` | 59-94 |
| const | _SED_SAFE_PRINT_EXPR_RE | `-` | 95-95 |
| const | _AUTONOMOUS_SAFE_GIT_SUBCOMMANDS | `-` | 96-115 |
| const | _AUTONOMOUS_SAFE_SYSTEMCTL | `-` | 116-116 |
| const | _AUTONOMOUS_SAFE_PIP | `-` | 117-117 |
| const | _SAFE_TMP_TARGET_RE | `-` | 118-118 |
| const | _FIND_UNSAFE_FLAGS | `-` | 119-119 |
| const | _GIT_BRANCH_MUTATING_FLAGS | `-` | 120-122 |
| function | normalize_autonomy | `mode: str \| None` | 125-130 |
| function | _scan_unquoted | `cmd: str` | 133-179 |
| function | _has_unsafe_tokens | `cmd: str` | 182-183 |
| function | _is_safe_tmp_target | `rest: str` | 186-191 |
| function | _has_unsafe_redirection | `cmd: str, *, allow_tmp_writes: bool=False` | 194-214 |
| function | _split_segments | `cmd: str` | 217-234 |
| function | _extract_subshell_bodies | `cmd: str` | 237-288 |
| function | _tokenize_segment | `segment: str` | 291-295 |
| function | _unwrap_command_tokens | `tokens: list[str]` | 298-325 |
| function | _is_rm_rf | `args: list[str]` | 328-346 |
| function | _git_subcommand_and_rest | `args: list[str]` | 349-361 |
| function | _is_high_risk_segment | `segment: str, depth: int=0` | 364-405 |
| function | is_high_risk_command | `cmd: str, _depth: int=0` | 408-423 |
| function | _normalize_prefixes | `allow_prefixes: Iterable[str] \| None` | 426-436 |
| function | _matches_prefix | `norm_segment: str, prefixes: list[str]` | 439-440 |
| function | _strip_verified_dollar_subshells | `cmd: str, allow_prefixes: Iterable[str] \| None, depth: int` | 443-507 |
| function | _is_autonomous_safe_segment | `segment: str, allow_prefixes: Iterable[str] \| None=None, _depth: int=0` | 510-590 |
| function | should_auto_approve_shell | `cmd: str, autonomy: str, allow_prefixes: Iterable[str] \| None=None, *, _depth: int=0` | 593-641 |

## core/sessions.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_SESSIONS_DIR | `-` | 16-16 |
| const | _SAFE_ID_RE | `-` | 17-17 |
| function | make_session_id | `now: datetime \| None=None` | 20-23 |
| function | _sanitize_id | `session_id: str` | 26-28 |
| function | derive_session_title | `msgs: list[dict[str, Any]] \| None` | 31-43 |
| function | save_chat_session | `session_id: str, msgs: list[dict[str, Any]], *, cwd: str='', route_mode: str='auto', sessions_dir: str \| os.PathLike[str]=DEFAULT_SESSIONS_DIR, max_keep: int=30` | 46-79 |
| function | prune_old_sessions | `sessions_dir: Path, *, max_keep: int=30` | 82-90 |
| function | list_chat_sessions | `sessions_dir: str \| os.PathLike[str]=DEFAULT_SESSIONS_DIR, *, limit: int=15` | 93-122 |
| function | load_chat_session | `target: str='latest', *, sessions_dir: str \| os.PathLike[str]=DEFAULT_SESSIONS_DIR` | 125-167 |
| function | _extractive_recap | `old_msgs: list[dict[str, Any]]` | 170-201 |
| function | compact_conversation_messages | `msgs: list[dict[str, Any]], *, keep_recent_msgs: int=8, summarize_fn: Callable[[list[dict[str, Any]]], str] \| None=None` | 204-252 |

## core/settings.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_SETTINGS_PATH | `-` | 25-25 |
| const | VALID_PREVIEW_MODES | `-` | 26-26 |
| const | VALID_KEYMAPS | `-` | 27-27 |
| const | VALID_TTS_VOICES | `-` | 28-28 |
| const | _BOOL_TRUE | `-` | 30-30 |
| const | _BOOL_FALSE | `-` | 31-31 |
| function | normalize_preview_mode | `value: str \| None` | 133-137 |
| function | normalize_keymap | `value: str \| None` | 140-146 |
| function | normalize_tts_voice | `value: str \| None` | 149-151 |
| function | resolve_setting_key | `raw_key: str` | 154-161 |
| function | default_settings | `cfg: GinConfig \| None=None` | 164-205 |
| function | _coerce_bool | `val: Any, fallback: bool` | 208-216 |
| function | _coerce_int | `val: Any, fallback: int, *, low: int, high: int` | 219-224 |
| function | _coerce_float | `val: Any, fallback: float, *, low: float, high: float` | 227-232 |
| function | sanitize_settings | `raw: dict[str, Any] \| None` | 235-312 |
| function | load_settings | `path: str \| os.PathLike[str]=DEFAULT_SETTINGS_PATH` | 315-324 |
| function | save_settings | `path: str \| os.PathLike[str], data: dict[str, Any]` | 327-335 |

## core/state.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BASE_DIR | `-` | 13-13 |
| const | DATA_DIR | `-` | 14-14 |
| const | PLAN_PATH | `-` | 15-15 |
| function | _now_iso | `-` | 18-19 |
| function | default_cwd | `-` | 22-27 |
| class | AgentState | `-` | 31-65 |
| method | __post_init__ | `self` | 53-55 |
| method | reset_session_flags | `self` | 57-65 |
| function | atomic_write_text | `path: str \| os.PathLike[str], content: str, encoding: str='utf-8'` | 68-96 |
| function | default_plan | `goal: str='', steps: list[str] \| None=None` | 99-122 |
| function | load_plan | `path: str \| os.PathLike[str]=PLAN_PATH` | 125-137 |
| function | save_plan | `plan: dict[str, Any], path: str \| os.PathLike[str]=PLAN_PATH` | 140-144 |
| class | SessionPaths | `-` | 148-161 |
| function | resolve_session_paths | `*, plan_path: str \| os.PathLike[str]=PLAN_PATH, state_path: str \| os.PathLike[str], allow_path: str \| os.PathLike[str], overnight_summary_path: str \| os.PathLike[str], events_path: str \| os.PathLike[str] \| None=None, heartbeat_path: str \| os.PathLike[str] \| None=None, heartbeat_md_path: str \| os.PathLike[str] \| None=None, control_path: str \| os.PathLike[str] \| None=None, settings_path: str \| os.PathLike[str] \| None=None, sessions_dir: str \| os.PathLike[str] \| None=None, default_events_path: Path, default_heartbeat_path: Path, default_heartbeat_md_path: Path, default_control_path: Path, default_undo_path: Path, default_settings_path: Path, default_sessions_dir: Path` | 164-199 |

## engine/adapters.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_ALLOW_PATH | `-` | 73-73 |
| function | load_allow_prefixes | `allow_path: str \| os.PathLike[str]=DEFAULT_ALLOW_PATH` | 76-95 |
| function | save_allow_prefix | `cmd: str, allow_path: str \| os.PathLike[str]=DEFAULT_ALLOW_PATH` | 98-121 |
| function | _default_confirm_gate | `prompt: str` | 124-125 |
| function | _default_sudo_password | `prompt: str='  sudo password: '` | 128-129 |
| const | _STDLIB_SUBPROCESS_RUN | `-` | 132-132 |
| function | _run_subprocess_bounded | `cmd_or_argv: str \| list[str], *, shell: bool=False, input_text: str \| None=None, cwd: str \| None=None, timeout: int=60` | 135-217 |
| function | _exec_shell_cmd | `cmd_or_argv: str \| list[str], *, shell: bool=False, input_text: str \| None=None, cwd: str \| None=None, timeout: int=60` | 220-249 |
| function | _run_shell_native | `cmd: str, *, cwd: str \| None=None, sudo_pw: str \| None=None, timeout: int=60, sandbox: str='off'` | 252-364 |
| function | change_directory | `path_arg: str, state: AgentState` | 367-387 |
| function | _pushd | `target_cwd: str \| None` | 391-407 |
| function | _fn_accepts_cwd | `fn: Any` | 410-415 |
| function | _run_tool_in_cwd | `tools_module: Any, cmd: str, state: AgentState, *, sudo_pw: str \| None=None` | 418-441 |
| function | execute_shell_with_policy | `cmd: str, state: AgentState, *, tools_module: Any=None, allow_path: str \| os.PathLike[str]=DEFAULT_ALLOW_PATH, confirm_fn: Callable[[str], str] \| None=None, sudo_password_fn: Callable[[], str] \| None=None, log_fn: Callable[[str], None] \| None=None` | 444-502 |
| function | _track_outcome_safe | `tool_name: str, result: str` | 505-511 |
| const | _INSPECTION_SHELL_RE | `-` | 514-517 |
| function | _is_inspection_shell_cmd | `cmd: str` | 520-525 |
| function | _normalize_ls_line | `line: str` | 528-538 |
| function | make_tool_fn | `*, tools_module: Any=None, allow_path: str \| os.PathLike[str]=DEFAULT_ALLOW_PATH, confirm_fn: Callable[[str], str] \| None=None, sudo_password_fn: Callable[[], str] \| None=None, log_fn: Callable[[str], None] \| None=None, server_manager: Any=None, mcp_manager: Any=None, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] \| None=None, router: Any=None` | 541-902 |
| function | is_temp_path | `path: str` | 905-915 |
| function | filter_durable_paths | `paths: Iterable[str]` | 918-927 |
| class | DurableStepExecutor | `-` | 930-935 |
| method | _persist | `self, plan: dict[str, Any], verified_paths: Sequence[str]=()` | 933-935 |
| class | V2Runtime | `-` | 939-946 |

## engine/asset_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _notify | `on_progress: Callable[[str], None] \| None, stage: str` | 28-34 |
| function | yield_server_vram | `server_manager: Any, state: Any, *, enabled: bool=True, on_progress: Callable[[str], None] \| None=None` | 38-81 |
| function | _parse_asset_spec | `arg: str, *, default_ext: str, default_prefix: str, cwd: str \| None` | 84-162 |
| function | _render_cmd_argv | `template: str, *, prompt: str, out_path: Path, width: int=1024, height: int=1024, image: str=''` | 165-191 |
| function | _comfy_generate_image | `base_url: str, *, prompt: str, out_path: Path, width: int, height: int, timeout: float=120.0` | 194-284 |
| function | _run_2d_generation | `*, prompt: str, out_path: Path, width: int, height: int, online_mode: str \| None=None, require_vpn: str \| None=None` | 287-364 |
| function | _format_2d_prompt | `prompt: str, mode: str` | 367-392 |
| function | native_gen_img | `arg: str, *, cwd: str \| None=None, server_manager: Any=None, state: Any=None, on_progress: Callable[[str], None] \| None=None, online_mode: str \| None=None, require_vpn: str \| None=None` | 395-442 |
| const | _BLENDER_PROCEDURAL_SCRIPT | `-` | 445-583 |
| const | _BLENDER_ANIM_GLB_SCRIPT | `-` | 586-716 |
| function | _apply_glb_animation | `blender_bin: str \| None, in_path: Path, out_path: Path, preset: str='bob'` | 719-755 |
| function | native_anim_glb | `arg: str, *, cwd: str \| None=None, on_progress: Callable[[str], None] \| None=None` | 758-776 |
| const | _BLENDER_PREVIEW_SCRIPT | `-` | 779-890 |
| const | _BLENDER_ANIM_GLB_SCRIPT | `-` | 893-1023 |
| function | _apply_glb_animation | `blender_bin: str \| None, in_path: Path, out_path: Path, preset: str='bob'` | 1026-1062 |
| function | native_anim_glb | `arg: str, *, cwd: str \| None=None, on_progress: Callable[[str], None] \| None=None` | 1065-1083 |
| function | _render_mesh_preview | `blender_bin: str \| None, mesh_path: Path, preview_path: Path` | 1086-1111 |
| function | _format_concept_prompt | `prompt: str` | 1114-1148 |
| function | native_gen_3d | `arg: str, *, cwd: str \| None=None, server_manager: Any=None, state: Any=None, on_progress: Callable[[str], None] \| None=None, online_mode: str \| None=None, require_vpn: str \| None=None` | 1151-1326 |
| function | native_preview | `arg: str='', *, cwd: str \| None=None` | 1329-1338 |
| function | native_snap | `arg: str, *, cwd: str \| None=None, on_progress: Callable[[str], None] \| None=None` | 1341-1421 |
| function | dispatch_native_asset | `text: str, *, cwd: str \| None=None, server_manager: Any=None, state: Any=None, on_progress: Callable[[str], None] \| None=None` | 1424-1467 |

## engine/chat_client.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_GRAMMAR_PATH | `-` | 31-31 |
| const | GINTOOLS_GBNF | `-` | 33-43 |
| class | LlamaChatError | `-` | 46-51 |
| method | __init__ | `self, message: str, *, status_code: int \| None=None` | 49-51 |
| class | ContextOverflowError | `-` | 54-55 |
| class | ChatInterrupted | `-` | 58-59 |
| const | _THREAD_TPS_LOCAL | `-` | 62-62 |
| function | thread_tps_observer | `cb: Callable[[float, int, bool], None] \| None` | 66-73 |
| function | load_dotenv | `paths: Sequence[str \| os.PathLike[str]] \| None=None` | 76-106 |
| function | get_llama_ctx | `-` | 109-116 |
| function | get_gbnf_grammar | `grammar_path: str \| os.PathLike[str]=DEFAULT_GRAMMAR_PATH` | 119-133 |
| function | _fit_messages_for_ctx | `msgs: Sequence[dict[str, Any]], ctx_limit: int, max_tokens: int, margin: int=1024` | 136-172 |
| function | format_openai_tool_calls | `tool_calls: Sequence[dict[str, Any]], *, truncated: bool=False` | 184-217 |
| function | stream_llama_chat | `base_url: str, model_id: str, messages: Sequence[dict[str, Any]], *, max_tokens: int=1024, grammar: str='', tools: Sequence[dict[str, Any]] \| None=None, tool_choice: str \| dict[str, Any] \| None=None, temperature: float \| None=None, show_thoughts: bool=True, suppress_stream: bool=False, timeout: float=45.0, on_first_token: Callable[[], None] \| None=None, on_token: Callable[[str], None] \| None=None, on_tps: Callable[[float, int, bool], None] \| None=None, on_tool_calls: Callable[[int], None] \| None=None, cancel_event: threading.Event \| None=None, stream_out: Any=None, api_key: str='', require_vpn: str='off'` | 220-449 |
| function | make_chat_fn | `state: AgentState, server_manager: LlamaServerManager, *, show_thoughts: bool \| Callable[[], bool]=True, use_heartbeat: bool \| Callable[[], bool]=True, suppress_stream: bool \| Callable[[], bool]=False, on_token: Callable[[str], None] \| None=None, on_tps: Callable[[float, int, bool], None] \| None=None, on_tool_mode: Callable[[str], None] \| None=None, on_route: Callable[[bool, str, str], None] \| None=None, cancel_event: threading.Event \| None=None, timeout: float \| Callable[[], float]=45.0, stream_out: Any=None, mcp_manager: Any=None, include_extra_tools: bool \| Callable[[], bool]=True, online_mode: str \| Callable[[], str]='offline', require_vpn: str \| Callable[[], str]='mullvad', remote_provider: str \| Callable[[], str]='nanogpt', remote_lane: str \| Callable[[], str]='coding', remote_memory: str \| Callable[[], str]='tee', remote_model: str \| Callable[[], str]='', vpn_autorotate: bool \| Callable[[], bool]=False, vpn_rotate_minutes: int \| Callable[[], int]=0` | 452-668 |

## engine/cli_commands.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _cli_fn | `name: str, fallback: Any` | 27-30 |
| function | handle_cwd_cmd | `session: ReplSession, arg: str` | 33-45 |
| function | handle_undo_cmd | `session: ReplSession, arg: str` | 48-73 |
| function | enable_worktree | `session: ReplSession` | 76-84 |
| function | handle_worktree_cmd | `session: ReplSession, arg: str` | 87-121 |
| function | handle_autonomy_cmd | `session: ReplSession, arg: str` | 124-134 |
| function | handle_sandbox_cmd | `session: ReplSession, arg: str` | 137-153 |
| function | _has_managed_llm_cmd | `session: ReplSession` | 156-173 |
| function | handle_prefer_cmd | `session: ReplSession, arg: str` | 176-202 |
| function | handle_spec_cmd | `session: ReplSession, arg: str` | 205-233 |
| function | handle_auto_test_cmd | `session: ReplSession, arg: str` | 236-255 |
| function | _parse_route_ttl | `arg: str, session: ReplSession` | 258-265 |
| function | handle_route_cmd | `session: ReplSession, op: str, arg: str` | 268-358 |
| function | handle_heartbeat_cmd | `session: ReplSession, arg: str` | 361-455 |
| function | handle_bg_cmd | `session: ReplSession, arg: str` | 458-517 |
| function | handle_doctor_cmd | `session: ReplSession` | 520-524 |
| function | handle_setup_cmd | `session: ReplSession, arg: str=''` | 527-548 |
| function | handle_settings_cmd | `session: ReplSession, arg: str=''` | 572-657 |
| function | handle_keymap_cmd | `session: ReplSession, arg: str='', *, toggle_vim: bool=False` | 660-692 |
| function | handle_swarm_cmd | `session: ReplSession, arg: str=''` | 695-868 |
| function | handle_online_cmd | `session: ReplSession, arg: str=''` | 871-1072 |
| function | _prompt_vault_secret | `session: ReplSession, prompt_text: str` | 1075-1093 |
| function | handle_vault_cmd | `session: ReplSession, arg: str=''` | 1096-1249 |

## engine/cli_helpers.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | CHAT_SYSTEM_PROMPT | `-` | 25-38 |
| const | PLANNER_SYSTEM_PROMPT | `-` | 40-51 |
| const | REPLANNER_SYSTEM_PROMPT | `-` | 53-62 |
| function | extract_plan_contract | `raw_text: str` | 78-85 |
| function | parse_plan_steps | `raw_text: str` | 88-105 |
| const | _FILLER_STEP_RE | `-` | 108-112 |
| function | prune_filler_plan_steps | `steps: list[str], *, has_existing_code: bool=False` | 115-120 |
| function | parse_plan_response | `raw_text: str` | 123-125 |
| function | get_chat_system_prompt | `-` | 128-135 |
| function | get_planner_system_prompt | `-` | 138-145 |
| function | get_replanner_system_prompt | `-` | 148-155 |
| function | build_chat_system_prompt | `query: str='', cwd: str=''` | 158-165 |
| function | reset_web_budget_safe | `-` | 168-173 |
| const | _PLAN_EXECUTING | `-` | 176-176 |
| function | set_plan_executing_safe | `active: bool` | 179-181 |
| function | close_gate_io_safe | `-` | 184-185 |
| function | status_marker | `status: str` | 188-190 |
| function | format_step_status_line | `step_res: StepResult, total_steps: int, *, verbose: bool=False` | 193-210 |
| function | format_tool_preview | `out: str, max_chars: int=300, max_lines: int=6` | 213-226 |
| function | parse_deadline_spec | `raw: str, *, now_ts: float \| None=None` | 229-257 |
| function | parse_exec_options | `arg: str, *, now_ts: float \| None=None` | 260-326 |
| function | parse_exec_args | `arg: str` | 329-332 |
| function | format_plan_summary | `plan: dict[str, Any]` | 335-350 |
| function | drain_pasted_stdin_lines | `stream: Any=None, timeout: float=0.04` | 353-376 |
| function | launch_headless_daemon | `*, autonomy: str='autonomous', cwd: str \| None=None, interval_s: float \| None=None, heartbeat_path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_PATH, log_path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_LOG_PATH, script_path: str \| os.PathLike[str] \| None=None` | 379-410 |

## engine/cmd_git_session.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | handle_history_cmd | `session: ReplSession, arg: str=''` | 13-35 |
| function | handle_resume_cmd | `session: ReplSession, arg: str=''` | 38-60 |
| function | handle_compact_cmd | `session: ReplSession, arg: str=''` | 63-69 |
| function | handle_diff_cmd | `session: ReplSession, arg: str=''` | 72-109 |
| function | handle_commit_cmd | `session: ReplSession, arg: str=''` | 112-168 |
| function | handle_mcp_cmd | `session: ReplSession, arg: str=''` | 171-193 |
| function | collect_context_breakdown | `session: ReplSession` | 196-259 |
| function | handle_context_cmd | `session: ReplSession, arg: str=''` | 262-317 |
| function | handle_pin_cmd | `session: ReplSession, arg: str='', *, action: str='pin'` | 320-395 |

## engine/cmd_media.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _HASH_LINES_RE | `-` | 17-17 |
| const | _COLON_LINES_RE | `-` | 18-18 |
| function | parse_path_and_lines | `raw: str` | 21-57 |
| function | handle_open_cmd | `session: ReplSession, arg: str=''` | 60-97 |
| function | handle_view_cmd | `session: ReplSession, arg: str=''` | 100-133 |
| function | emit_inline_preview | `session: ReplSession, target: str \| Any, *, force: bool=False` | 136-171 |
| function | emit_inline_preview_for_tool_output | `session: ReplSession, output: str` | 174-193 |
| const | _IMAGE_SUFFIXES | `-` | 196-196 |
| function | handle_preview_cmd | `session: ReplSession, arg: str=''` | 199-238 |
| function | handle_voice_cmd | `session: ReplSession, arg: str=''` | 241-310 |
| function | handle_asset_cmd | `session: ReplSession, kind: str, arg: str` | 313-385 |

## engine/cmd_registry.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | SlashCmdSpec | `-` | 12-23 |
| function | expand_short_alias | `first_line: str` | 532-541 |
| function | is_immediate_command | `low: str, immediate_table_keys: Sequence[str] \| set[str] \| dict[str, object]` | 544-552 |
| function | build_help_sections | `-` | 555-561 |
| function | _get_setting_values | `raw_key: str` | 571-586 |
| function | _get_recent_session_ids | `-` | 589-596 |
| const | _PATH_SKIP_DIRS | `-` | 599-599 |
| const | _PATH_ARG_COMMANDS | `-` | 600-600 |
| function | complete_path_token | `raw_prefix: str, *, cwd: str \| None=None, dirs_only: bool=False, at_prefix: bool=False, limit: int=30` | 603-664 |
| function | complete_slash_line | `line_before_cursor: str, *, resume_ids: Sequence[str] \| None=None, cwd: str \| None=None` | 667-788 |

## engine/context.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_STATE_PATH | `-` | 18-18 |
| const | DEFAULT_STATE_CARD_TOKENS | `-` | 19-19 |
| const | DEFAULT_RAW_OUTPUT_CHARS | `-` | 20-20 |
| const | _PATH_LINE_RE | `-` | 22-29 |
| const | _EXIT_CODE_RE | `-` | 31-34 |
| const | _ERROR_LINE_RE | `-` | 36-43 |
| const | _DIAG_HIGHLIGHT_RE | `-` | 45-50 |
| const | _SNAPSHOT_SKIP_DIRS | `-` | 52-54 |
| const | _JS_TS_EXTS | `-` | 55-55 |
| const | _JS_TS_SYM_RE | `-` | 56-58 |
| const | _RS_SYM_RE | `-` | 59-61 |
| const | _GO_SYM_RE | `-` | 62-64 |
| const | _SH_SYM_RE | `-` | 65-65 |
| const | _SUPPORTED_SYMBOL_EXTS | `-` | 66-66 |
| function | _collapse_ws | `text: str` | 69-70 |
| function | extract_paths_and_lines | `text: str, limit: int=8` | 73-84 |
| function | extract_status_and_errors | `text: str, max_error_lines: int=3` | 87-116 |
| function | summarize_outcome | `text: str, max_part_chars: int=90` | 119-129 |
| function | compact_subturn_entry | `raw_output: str, tool_label: str=''` | 132-156 |
| function | compact_subturns | `messages: Sequence[dict[str, Any]], keep_latest_results: int=1` | 159-186 |
| function | _parse_markdown_sections | `state_md: str` | 189-200 |
| function | extract_state_slice | `state_md: str, query_text: str='', max_chars: int=700` | 203-254 |
| function | _bound_raw_output | `raw_output: str, max_chars: int` | 257-313 |
| function | build_workspace_snapshot | `cwd: str, max_chars: int=360` | 316-383 |
| function | _format_return_ann | `node: ast.FunctionDef \| ast.AsyncFunctionDef` | 386-395 |
| function | _line_span | `node: ast.AST` | 398-403 |
| function | _summarize_class_symbol | `node: ast.ClassDef` | 406-436 |
| function | _git_changed_files | `cwd: str \| Path, limit: int=12` | 439-474 |
| function | _git_diff_stat | `cwd: str \| Path, max_lines: int=6` | 477-499 |
| function | _extract_python_symbols_and_imports | `fpath: Path` | 502-537 |
| function | _extract_python_symbols | `fpath: Path` | 540-542 |
| function | _extract_regex_imports | `lines: list[str], ext: str` | 545-582 |
| function | _extract_regex_symbols_and_imports | `fpath: Path, pattern: re.Pattern[str], ext: str` | 585-615 |
| function | _extract_regex_symbols | `fpath: Path, pattern: re.Pattern[str]` | 618-620 |
| const | _SYMBOL_CACHE_MAX | `-` | 624-624 |
| function | _cached_extract_symbols_and_imports | `fpath: Path, ext: str` | 627-660 |
| function | build_workspace_symbol_map | `cwd: str \| os.PathLike[str], max_chars: int=750, query_text: str=''` | 663-763 |
| const | _REPO_MAP_MAX_FILES | `-` | 766-766 |
| const | _REPO_MAP_PR_ITERATIONS | `-` | 767-767 |
| const | _REPO_MAP_PR_DAMPING | `-` | 768-768 |
| function | _repo_map_candidate_files | `root: Path, query_tokens: set[str], want_tests: bool` | 771-801 |
| function | build_repo_map | `cwd: str \| os.PathLike[str], max_tokens: int=800, query_text: str=''` | 804-898 |
| const | _TEST_FILE_NAME_RE | `-` | 901-901 |
| const | _POLYGLOT_TEST_FILE_RE | `-` | 902-905 |
| function | _is_test_rel_path | `rel: str, fname: str` | 908-912 |
| function | discover_related_tests | `edited_paths: Sequence[str], cwd: str \| os.PathLike[str] \| None=None, *, limit: int=8` | 915-1011 |
| function | _is_within_dir | `target: str, parent: Path` | 1014-1018 |
| function | _read_optional_state | `state_path: str \| os.PathLike[str]` | 1021-1028 |
| function | build_state_card | `plan: dict[str, Any], step: dict[str, Any] \| None=None, *, state_md: str \| None=None, state_path: str \| os.PathLike[str]=DEFAULT_STATE_PATH, scratchpad: Sequence[str] \| None=None, latest_tool_output: str='', decision: RouteDecision \| None=None, wrap_up: bool \| None=None, prior_summaries: Sequence[str] \| None=None, cwd: str \| None=None, target_tokens: int=DEFAULT_STATE_CARD_TOKENS, max_tool_output_chars: int=DEFAULT_RAW_OUTPUT_CHARS` | 1031-1344 |
| function | build_step_messages | `system_prompt: str, state_card: str, subturn_history: Sequence[dict[str, Any]] \| None=None, *, keep_latest_results: int=1, ctx_limit: int=32768, reserve_tokens: int=2048` | 1347-1370 |

## engine/events.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_EVENTS_PATH | `-` | 17-17 |
| const | DEFAULT_MAX_LOG_BYTES | `-` | 18-18 |
| function | _now_iso | `-` | 21-22 |
| class | Event | `-` | 26-52 |
| method | to_dict | `self` | 34-40 |
| method | to_json | `self` | 42-43 |
| method | from_dict | `cls, raw: dict[str, Any]` | 46-52 |
| function | read_recent_events | `path: str \| os.PathLike[str]=DEFAULT_EVENTS_PATH, limit: int=30` | 55-78 |
| function | tail_events | `path: str \| os.PathLike[str]=DEFAULT_EVENTS_PATH, offset: int=0` | 81-108 |
| class | EventBus | `-` | 111-185 |
| method | __init__ | `self, log_path: str \| os.PathLike[str] \| None=DEFAULT_EVENTS_PATH, *, max_log_bytes: int=DEFAULT_MAX_LOG_BYTES, buffer_size: int=100` | 114-125 |
| method | subscribe | `self, fn: Callable[[Event], None]` | 127-137 |
| method | recent | `self, limit: int=30` | 139-146 |
| method | _rotate_if_needed | `self` | 148-163 |
| method | emit | `self, kind: str, message: str, **data: Any` | 165-185 |

## engine/executor.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _STEP_NEEDS_CHAT_TOOLS_RE | `-` | 70-74 |
| const | _TEST_CMD_RE | `-` | 77-80 |
| const | _VERIFY_CMD_RE | `-` | 81-84 |
| const | _SNAP_CMD_RE | `-` | 85-88 |
| const | _CODE_SOURCE_EXTS | `-` | 89-89 |
| class | StepExecutor | `-` | 92-1529 |
| method | __init__ | `self, chat_fn: ChatFn, tool_fn: ToolFn, *, router: ModelRouter \| None=None, server_manager: LlamaServerManager \| None=None, verify_fn: VerifyFn \| None=None, auto_verify_py: bool=True, auto_test_affected: bool=False, enable_static_lint: bool=True, enable_diff_critic: bool=True, plan_path: str \| os.PathLike[str]=PLAN_PATH, state_path: str \| os.PathLike[str]=DEFAULT_STATE_PATH, update_state_md: bool=True, max_subturns: int=14, max_step_attempts: int=2, app_mode: str='executor', route_mode: str='auto', ctx_limit: int=32768, system_prompt: str \| None=None, on_tool: Callable[[str, bool], None] \| None=None, replan_fn: Callable[[dict[str, Any], dict[str, Any], AgentState], Sequence[str] \| None] \| None=None, decompose_fn: Callable[[dict[str, Any], dict[str, Any], AgentState], Sequence[str] \| None] \| None=None, max_replans: int=6, max_depth: int=2, max_total_steps: int=32, cancel_event: threading.Event \| None=None, undo_store: UndoStore \| None=None, scout_fn: Callable[[dict[str, Any], dict[str, Any], AgentState], str \| None] \| None=None, auto_record_lessons: bool=False, enable_auto_swarm_rescue: bool=False, online_mode_fn: Callable[[], str] \| None=None` | 95-158 |
| method | _persist | `self, plan: dict[str, Any], verified_paths: Sequence[str]=()` | 160-163 |
| method | _resolve_and_ensure_tier | `self, state: AgentState, step_text: str, attempt: int, subturn: int, is_final_step: bool` | 165-218 |
| method | _run_verification | `self, step: dict[str, Any], edited_paths: Sequence[str], state: AgentState, *, ran_tests: bool=False` | 220-259 |
| method | _check_web_visual_gate | `self, step: dict[str, Any], plan: dict[str, Any], state: AgentState, *, is_final_step: bool, any_snap_done: bool` | 261-290 |
| method | _normalize_tool_result | `self, raw: str \| ToolExecution \| None, reply: str` | 292-316 |
| method | _checkpoint_step_artifacts | `self, plan: dict[str, Any], step: dict[str, Any], edited_paths: Sequence[str]` | 318-335 |
| method | _checkpoint_on_server_error | `self, plan: dict[str, Any], step: dict[str, Any], attempt: int, subturns_used: int, wrap_up_triggered: bool, edited_paths: list[str], tier_used: str, err_msg: str` | 337-366 |
| method | _fail_subturn_or_retry | `self, *, state: AgentState, plan: dict[str, Any], step: dict[str, Any], reply: str, err_msg: str, subturn: int, attempt: int, subturn_history: list[dict[str, Any]], wrap_up_triggered: bool, edited_paths: list[str], tier_used: str` | 368-416 |
| method | run_step | `self, state: AgentState, plan: dict[str, Any], step: dict[str, Any], *, is_final_step: bool=False` | 418-435 |
| method | _run_step_impl | `self, state: AgentState, plan: dict[str, Any], step: dict[str, Any], *, is_final_step: bool=False` | 437-1206 |
| method | run_plan | `self, state: AgentState, plan: dict[str, Any] \| None=None, *, max_steps: int \| None=None, on_step: Callable[[StepResult, int, int, dict[str, Any]], None] \| None=None` | 1208-1270 |
| method | _try_auto_split_blocked | `self, plan: dict[str, Any], step: dict[str, Any], state: AgentState` | 1272-1296 |
| method | _try_proactive_decompose | `self, plan: dict[str, Any], step: dict[str, Any], state: AgentState` | 1298-1324 |
| method | run_until_done | `self, state: AgentState, plan: dict[str, Any] \| None=None, *, max_cycles: int=50, max_same_step_failures: int=3, backoff_seconds: float=1.0, summary_path: str \| os.PathLike[str] \| None=DEFAULT_OVERNIGHT_SUMMARY_PATH, on_step: Callable[[StepResult, int, int, dict[str, Any]], None] \| None=None` | 1326-1529 |

## engine/fs_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | before_write_hook | `cb: Callable[[Path, str], None] \| None` | 28-34 |
| function | _write_with_hook | `target: Path, text: str, op: str` | 37-44 |
| const | _SKIP_DIRS | `-` | 46-46 |
| const | _SKIP_EXTS | `-` | 47-53 |
| function | resolve_cwd_path | `raw_path: str, cwd: str \| None=None` | 56-64 |
| function | _parse_read_arg | `arg: str, cwd: str \| None` | 67-118 |
| function | native_read | `arg: str, *, cwd: str \| None=None, max_lines_per_call: int=300` | 121-185 |
| function | _parse_read_sym_arg | `arg: str, cwd: str \| None` | 188-202 |
| function | _locate_python_symbol | `src: str, symbol: str, filename: str` | 205-252 |
| function | native_read_symbol | `arg: str, *, cwd: str \| None=None, context_lines: int=3, max_lines_per_call: int=220` | 255-312 |
| function | native_ls | `arg: str='.', *, cwd: str \| None=None` | 315-343 |
| function | native_grep | `arg: str, *, cwd: str \| None=None, max_matches: int=50` | 346-438 |
| function | _collect_py_refs | `fpath: Path, want_cls: str, want_name: str, src: str` | 441-488 |
| function | native_find_symbol_refs | `arg: str, *, cwd: str \| None=None, max_hits: int=24` | 491-566 |
| const | _COMMON_STDLIB_MODULES | `-` | 569-595 |
| function | _find_missing_stdlib_imports | `tree: ast.AST` | 598-640 |
| function | _find_duplicate_defs | `tree: ast.Module` | 643-658 |
| function | _check_py_syntax | `target: Path, source_text: str` | 661-706 |
| function | native_write | `path: str, body: str, *, cwd: str \| None=None` | 709-715 |
| function | native_append | `path: str, body: str, *, cwd: str \| None=None` | 718-740 |
| function | _leading_spaces | `line: str` | 743-744 |
| function | _shift_indent | `text: str, delta: int` | 747-759 |
| function | closest_file_snippet | `file_lines: list[str], find_lines: list[str], path_str: str` | 762-794 |
| function | _apply_edit_hunk | `content: str, find_text: str, replace_text: str, path: str` | 797-876 |
| function | native_edit | `path: str, find_text: str, replace_text: str, *, cwd: str \| None=None` | 879-893 |
| function | native_edit_hunks | `path: str, hunks: Sequence[tuple[str, str]], *, cwd: str \| None=None` | 896-918 |
| function | _clean_block_path | `raw: str` | 921-925 |
| function | parse_edit_hunks | `block: str` | 928-948 |
| function | parse_edit_block_parts | `block: str` | 951-957 |
| function | parse_write_or_append_block | `block: str` | 960-974 |
| function | dispatch_native_block_or_line | `text: str, *, cwd: str \| None=None` | 977-1021 |

## engine/hardware.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _SPLIT_GGUF_RE | `-` | 16-16 |
| class | VramInfo | `-` | 35-43 |
| class | DynamicResourcePlan | `-` | 47-58 |
| class | AutoModelProfile | `-` | 62-73 |
| function | _read_int_file | `path: Path` | 76-80 |
| function | detect_vram | `-` | 83-151 |
| function | _resolve_gguf_shards | `model_path: Path` | 154-164 |
| function | _read_gguf_str | `f: Any` | 167-171 |
| function | _skip_gguf_val | `f: Any, vtype: int` | 174-192 |
| function | _read_gguf_block_count | `model_path: Path, default_layers: int=40` | 195-219 |
| function | read_gguf_layout | `model_path: str \| Path` | 222-233 |
| function | _inspect_gguf_tensor_bytes | `model_path: str \| Path` | 236-285 |
| function | _flag_value | `argv: Sequence[str], names: tuple[str, ...]` | 288-292 |
| function | estimate_kv_cache_bytes | `argv: Sequence[str], *, n_layers: int=40` | 295-313 |
| function | compute_n_cpu_moe | `model_path: str \| Path, argv: Sequence[str], *, prefer: str='balanced', vram_info: VramInfo \| None=None` | 324-374 |
| function | _strip_flags | `argv: Sequence[str], value_flags: tuple[str, ...], prefix_flags: tuple[str, ...]` | 377-395 |
| function | detect_physical_cores | `-` | 398-412 |
| function | apply_moe_offload_flag | `argv: Sequence[str], n_cpu_moe: int \| None` | 415-422 |
| function | apply_cpu_only_flags | `argv: Sequence[str], *, cpu_threads: int \| None=None` | 425-440 |
| const | VALID_SPEC_MODES | `-` | 443-443 |
| const | _SPEC_STRIP_VALUE_FLAGS | `-` | 457-465 |
| const | _SPEC_STRIP_PREFIX_FLAGS | `-` | 466-466 |
| function | normalize_spec_mode | `value: str \| None` | 469-475 |
| function | apply_spec_mode_flags | `argv: Sequence[str], spec_mode: str='default'` | 478-487 |
| function | detect_available_ram_bytes | `-` | 490-499 |
| function | recommend_parallel_slots | `max_slots: int=4` | 502-513 |
| function | apply_parallel_flags | `argv: Sequence[str], parallel_slots: int=1` | 516-525 |
| function | detect_cpu_load_1m | `-` | 528-533 |
| function | apply_cpu_threads_flag | `argv: Sequence[str], cpu_threads: int \| None` | 536-542 |
| function | allocate_dynamic_resources | `*, desired_workers: int=1, model_path: str \| Path='', argv: Sequence[str]=(), prefer: str='default', max_slots: int=4, vram_info: VramInfo \| None=None, ram_bytes: int \| None=None, load_1m: float \| None=None, physical_cores: int \| None=None` | 545-637 |
| function | select_auto_model_profile | `need: str='coding', *, vram_info: VramInfo \| None=_UNSET_VRAM, ram_bytes: int \| None=None, physical_cores: int \| None=None` | 643-810 |
| function | recommend_models_for_hardware | `*, need: str='coding', vram_info: VramInfo \| None=_UNSET_VRAM, ram_bytes: int \| None=None, physical_cores: int \| None=None` | 813-850 |

## engine/heartbeat.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_HEARTBEAT_PATH | `-` | 40-40 |
| const | DEFAULT_HEARTBEAT_MD_PATH | `-` | 41-41 |
| const | DEFAULT_CONTROL_PATH | `-` | 42-42 |
| const | DEFAULT_HEARTBEAT_LOG_PATH | `-` | 43-43 |
| const | _UNCHECKED_TASK_RE | `-` | 45-45 |
| function | _now_utc | `-` | 50-51 |
| function | _iso | `dt: datetime` | 54-55 |
| function | _is_pid_running | `pid: int \| None` | 58-73 |
| class | HeartbeatConfig | `-` | 77-98 |
| method | resolved_slot_lock_path | `self` | 95-98 |
| function | acquire_foreground_slot | `lock_path: str \| os.PathLike[str]` | 102-132 |
| function | is_foreground_slot_busy | `lock_path: str \| os.PathLike[str]` | 135-156 |
| class | HeartbeatSnapshot | `-` | 160-208 |
| method | to_dict | `self` | 185-208 |
| function | load_heartbeat_status | `path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_PATH` | 211-227 |
| function | write_heartbeat_status | `snapshot: HeartbeatSnapshot, path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_PATH` | 230-235 |
| function | send_control_command | `action: str, *, control_path: str \| os.PathLike[str]=DEFAULT_CONTROL_PATH, extra: dict[str, Any] \| None=None` | 238-251 |
| function | consume_control_command | `control_path: str \| os.PathLike[str]=DEFAULT_CONTROL_PATH` | 254-269 |
| function | parse_heartbeat_tasks | `path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_MD_PATH` | 272-288 |
| function | mark_heartbeat_tasks_done | `tasks: Sequence[str], path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_MD_PATH` | 291-316 |
| function | find_independent_pending_step | `plan: dict[str, Any], blocked_step_id: int \| None=None` | 319-339 |
| function | apply_replan | `plan: dict[str, Any], blocked_step: dict[str, Any], new_instructions: Sequence[str]` | 342-379 |
| function | recover_from_blocker | `plan: dict[str, Any], blocked_step: dict[str, Any], state: AgentState, *, replan_fn: ReplanFn \| None=None, max_replans: int=1` | 382-409 |
| function | compute_next_interval | `plan: dict[str, Any], *, server_online: bool, cooldown_level: int, has_checklist_tasks: bool, paused: bool, config: HeartbeatConfig` | 412-443 |
| class | HeartbeatRunner | `-` | 446-854 |
| method | __init__ | `self, state: AgentState, executor: StepExecutor, *, server_manager: LlamaServerManager \| None=None, event_bus: EventBus \| None=None, replan_fn: ReplanFn \| None=None, busy_fn: Callable[[], bool] \| None=None, config: HeartbeatConfig \| None=None, headless: bool=False` | 449-482 |
| method | is_running | `self` | 485-486 |
| method | is_paused | `self` | 489-490 |
| method | set_fixed_interval | `self, seconds: float \| None` | 492-494 |
| method | pause | `self` | 496-499 |
| method | resume | `self` | 501-504 |
| method | wake | `self` | 506-507 |
| method | _check_and_recover_server | `self` | 509-537 |
| method | _process_control | `self` | 539-558 |
| method | _maybe_load_heartbeat_md | `self, plan: dict[str, Any]` | 560-579 |
| method | _emit_snapshot | `self, plan: dict[str, Any], *, running: bool, mode: str, interval_s: float, reason: str, server_online: bool` | 581-619 |
| method | tick | `self` | 621-794 |
| method | run_forever | `self, *, max_ticks: int \| None=None` | 796-836 |
| method | start_in_thread | `self` | 838-847 |
| method | stop | `self, timeout: float=3.0` | 849-854 |

## engine/hooks.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_HOOKS_PATH | `-` | 14-14 |
| const | _INSTRUCTION_FILENAMES | `-` | 15-15 |
| function | load_project_instructions | `cwd: str \| os.PathLike[str] \| None, *, max_chars: int=1500` | 18-69 |
| function | record_project_lesson | `cwd: str \| os.PathLike[str] \| None, lesson: str, *, max_entries: int=12` | 72-110 |
| function | _normalize_hook_entries | `raw: Any` | 113-133 |
| function | load_lifecycle_hooks | `cwd: str \| os.PathLike[str] \| None=None, *, global_hooks_path: str \| os.PathLike[str] \| None=DEFAULT_HOOKS_PATH` | 136-166 |
| function | run_hooks | `event: str, *, verb: str, action: str, cwd: str \| None=None, output: str='', global_hooks_path: str \| os.PathLike[str] \| None=DEFAULT_HOOKS_PATH` | 169-223 |

## engine/lsp_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _SKIP_DIRS | `-` | 19-30 |
| const | _HTML_EXTS | `-` | 32-32 |
| const | _JS_TS_EXTS | `-` | 33-33 |
| const | _HTML_ID_RE | `-` | 35-35 |
| const | _HTML_SCRIPT_SRC_RE | `-` | 36-36 |
| const | _IMPORTMAP_RE | `-` | 37-40 |
| const | _JS_GET_BY_ID_RE | `-` | 41-41 |
| const | _JS_QUERY_ID_RE | `-` | 42-44 |
| const | _JS_DYNAMIC_ID_RE | `-` | 45-47 |
| const | _JS_IMPORT_FROM_RE | `-` | 48-51 |
| const | _JS_DYNAMIC_IMPORT_RE | `-` | 52-52 |
| const | _JS_EXPORT_DECL_RE | `-` | 54-57 |
| const | _JS_EXPORT_BRACE_RE | `-` | 58-58 |
| const | _JS_EXPORT_DEFAULT_RE | `-` | 59-59 |
| const | _JS_EXPORT_STAR_RE | `-` | 60-60 |
| const | _LANG_IDS | `-` | 77-87 |
| function | _find_project_root | `paths: Iterable[Path], cwd: str \| None=None` | 90-105 |
| function | _collect_project_web_files | `root: Path, *, max_files: int=120` | 108-122 |
| function | _extract_js_exports | `text: str` | 125-150 |
| function | _resolve_relative_module | `importer: Path, spec: str` | 153-170 |
| function | _parse_import_clause | `clause: str \| None` | 173-198 |
| function | check_web_crossfile_semantics | `paths: Iterable[str \| os.PathLike[str]], *, cwd: str \| None=None` | 201-362 |
| function | encode_lsp_message | `payload: dict[str, Any]` | 365-369 |
| function | parse_lsp_frames | `raw: bytes` | 372-401 |
| class | LspError | `-` | 404-405 |
| class | LspClient | `-` | 408-732 |
| method | __init__ | `self, workspace_root: str \| os.PathLike[str], language: str, command: list[str], *, timeout: float=15.0` | 411-428 |
| method | key | `self` | 432-433 |
| method | proc | `self` | 436-438 |
| method | last_used | `self` | 441-442 |
| method | _pump_stderr | `self, proc: subprocess.Popen[bytes] \| None=None` | 444-452 |
| method | is_alive | `self` | 454-456 |
| method | start | `self` | 458-505 |
| method | close | `self` | 507-538 |
| method | _write | `self, payload: dict[str, Any]` | 541-549 |
| method | _notify | `self, method: str, params: dict[str, Any] \| None=None` | 551-555 |
| method | _rpc | `self, method: str, params: dict[str, Any] \| None=None` | 557-580 |
| method | _handle_unsolicited | `self, msg: dict[str, Any]` | 582-608 |
| method | open_document | `self, fpath: str \| os.PathLike[str], text: str \| None=None` | 611-638 |
| method | sync_document | `self, fpath: str \| os.PathLike[str], text: str \| None=None` | 640-664 |
| method | request | `self, method: str, params: dict[str, Any] \| None=None` | 666-670 |
| method | notify | `self, method: str, params: dict[str, Any] \| None=None` | 672-676 |
| method | document_symbols | `self, fpath: str \| os.PathLike[str]` | 678-683 |
| method | references | `self, fpath: str \| os.PathLike[str], line: int, character: int, *, include_declaration: bool=True` | 685-704 |
| method | diagnostics_for | `self, fpath: str \| os.PathLike[str], *, timeout_s: float=4.0` | 706-732 |
| function | _alive | `fn: Any` | 735-739 |
| function | _read_frame | `stream: Any, timeout_s: float, alive: Any=None` | 742-774 |
| function | _read_chunk | `stream: Any, size: int, timeout_s: float, alive: Any=None` | 777-805 |
| function | _format_diagnostics | `diags: Iterable[dict[str, Any]], root: str \| os.PathLike[str], *, default_uri: str=''` | 808-834 |
| class | LspClientPool | `-` | 837-899 |
| method | __init__ | `self, *, timeout: float=15.0, idle_timeout_s: float=300.0` | 840-844 |
| method | evict_idle | `self, *, now: float \| None=None` | 846-859 |
| method | get | `self, workspace_root: str \| os.PathLike[str], language: str` | 861-884 |
| method | release | `self, client: LspClient \| None` | 886-888 |
| method | keys | `self` | 890-892 |
| method | close_all | `self` | 894-899 |
| const | _LSP_POOL | `-` | 902-902 |
| function | shutdown_all_lsp_clients | `-` | 905-907 |
| function | _find_lsp_command_for_language | `language: str` | 913-925 |
| function | _find_lsp_command | `ext: str` | 928-933 |
| function | _run_lsp_diagnostics_with_server | `files: list[Path], root: Path, cmd: list[str], *, timeout_s: float=4.0` | 936-1025 |
| function | _run_cli_typecheck_fallback | `files: list[Path], root: Path` | 1028-1066 |
| function | diagnose_workspace_targets | `paths: Iterable[str \| os.PathLike[str]], *, cwd: str \| None=None, use_lsp: bool=True` | 1069-1128 |
| function | dispatch_native_lsp | `line: str, cwd: str \| None=None` | 1131-1145 |

## engine/mcp_client.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _SAFE_NAME_RE | `-` | 15-15 |
| function | _safe_ident | `raw: str` | 18-19 |
| function | load_mcp_server_configs | `config_path: str \| os.PathLike[str] \| None=None` | 22-46 |
| class | McpError | `-` | 49-50 |
| class | StdioMcpClient | `-` | 53-202 |
| method | __init__ | `self, name: str, command: str, args: list[str] \| None=None, *, env: dict[str, str] \| None=None, cwd: str \| None=None, timeout: float=15.0` | 56-75 |
| method | _ensure_started | `self` | 77-109 |
| method | _notify | `self, method: str, params: dict[str, Any] \| None=None` | 111-121 |
| method | _rpc | `self, method: str, params: dict[str, Any] \| None=None` | 123-148 |
| method | list_tools | `self, *, refresh: bool=False` | 150-160 |
| method | call_tool | `self, tool_name: str, arguments: dict[str, Any] \| None=None` | 162-177 |
| method | close | `self` | 179-202 |
| function | _parse_mcp_arg | `raw_arg: str` | 205-224 |
| class | McpManager | `-` | 227-310 |
| method | __init__ | `self, configs: dict[str, dict[str, Any]] \| None=None` | 230-233 |
| method | _get_client | `self, server_name: str` | 235-245 |
| method | discover_tools | `self, *, refresh: bool=False` | 247-264 |
| method | openai_tool_schemas | `self` | 266-285 |
| method | dispatch_tool | `self, line: str` | 287-305 |
| method | close_all | `self` | 307-310 |

## engine/media_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | IMAGE_EXTS | `-` | 41-41 |
| const | DEFAULT_VISION_PROMPT | `-` | 42-42 |
| const | DEFAULT_LLAMA_URL | `-` | 43-43 |
| const | MAX_SPEAK_CHARS | `-` | 45-45 |
| const | VOICES_DIR | `-` | 46-46 |
| const | FR_MODEL | `-` | 47-47 |
| const | EN_MODEL | `-` | 48-48 |
| const | VOICE_PROFILE_PATH | `-` | 49-49 |
| const | KOKORO_DIR | `-` | 50-50 |
| const | KOKORO_MODEL | `-` | 51-51 |
| const | KOKORO_VOICES | `-` | 52-52 |
| const | KOKORO_PRESETS | `-` | 54-65 |
| const | _FR_STOPWORDS | `-` | 67-75 |
| const | _EN_STOPWORDS | `-` | 77-84 |
| class | _EpubTextParser | `-` | 87-105 |
| method | __init__ | `self` | 88-90 |
| method | handle_data | `self, data: str` | 92-95 |
| method | handle_endtag | `self, tag: str` | 97-99 |
| method | text | `self` | 101-105 |
| function | read_pdf_lines | `path: str \| os.PathLike[str]` | 108-122 |
| function | read_epub_lines | `path: str \| os.PathLike[str]` | 125-163 |
| function | _parse_see_arg | `arg: str` | 166-177 |
| function | _vision_max_side | `-` | 180-184 |
| function | _prepare_image_bytes | `img_path: Path` | 187-229 |
| function | native_see | `arg: str, *, cwd: str \| None=None, base_url: str \| None=None, model: str \| None=None, online_mode: str \| None=None, require_vpn: str \| None=None` | 232-369 |
| function | get_voice_mode | `-` | 372-390 |
| function | _select_voice_model | `text: str` | 393-419 |
| function | native_speak | `arg: str, *, cwd: str \| None=None` | 422-541 |
| function | _find_whisper_model | `-` | 544-559 |
| function | _pcm_rms | `chunk: bytes` | 562-572 |
| function | _whisper_env | `-` | 575-585 |
| function | list_audio_sources | `-` | 588-623 |
| function | set_default_audio_source | `query: str` | 626-661 |
| const | _PW_LOCK | `-` | 664-664 |
| const | _WHISPER_TAG_RE | `-` | 666-666 |
| function | _clean_transcript_text | `raw: str` | 669-672 |
| function | _is_mostly_non_latin_boxes | `text: str` | 675-680 |
| function | _suppress_c_stderr | `-` | 684-711 |
| function | _transcribe_with_python_whisper | `w_model: str, wav_p: Path` | 714-762 |
| function | _preflight_whisper_backend | `wh_bin: str \| None, w_model: str` | 765-790 |
| function | _can_import_python_whisper | `-` | 793-800 |
| function | _transcribe_wav_file | `wh_bin: str \| None, w_model: str, wav_p: Path, *, timeout: float=60.0` | 803-838 |
| function | _write_pcm_wav | `wav_out: Path, pcm_data: bytes` | 841-846 |
| function | _record_raw_pcm_vad | `rec_bin: str, wav_out: Path, *, max_seconds: int=25, silence_seconds: float=1.2, no_speech_seconds: float=8.0, cwd: str \| None=None, on_partial_pcm: Callable[[bytes], None] \| None=None` | 849-964 |
| function | native_listen | `seconds: int \| None=None, *, model_path: str='', cwd: str \| None=None, silence_seconds: float=1.2, use_vad: bool \| None=None, on_partial: Callable[[str], None] \| None=None` | 967-1076 |
| function | dispatch_native_media | `stripped_line: str, *, cwd: str \| None=None` | 1079-1093 |

## engine/memory_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | MEM_PATH | `-` | 15-15 |
| const | STATE_PATH | `-` | 16-16 |
| const | MEMORY_DB_PATH | `-` | 17-17 |
| const | MAX_STATE_CHARS | `-` | 19-19 |
| const | MAX_MEM_EXCERPT_CHARS | `-` | 20-20 |
| const | MAX_RECALL_ITEMS | `-` | 21-21 |
| const | _CACHE_LOCK | `-` | 23-23 |
| function | _open_memory_db | `db_path: str \| os.PathLike[str] \| None=None` | 27-89 |
| function | _build_fts_query | `terms: list[str]` | 92-102 |
| function | native_remember | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None` | 105-152 |
| function | native_forget | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None` | 155-180 |
| function | _normalize_signature | `text: str` | 183-190 |
| function | track_tool_outcome | `tool: str, outcome: str, signature: str='', *, db_path: str \| os.PathLike[str] \| None=None` | 193-225 |
| function | _relative_time | `iso_str: str` | 228-240 |
| function | _apply_decay | `count: int, created_at: str, half_life_days: float=7.0` | 243-252 |
| function | get_pattern_warnings | `limit: int=5, *, db_path: str \| os.PathLike[str] \| None=None` | 255-283 |
| function | suggest_fixes | `limit: int=3, *, db_path: str \| os.PathLike[str] \| None=None` | 286-324 |
| function | get_tool_analytics | `*, db_path: str \| os.PathLike[str] \| None=None` | 327-350 |
| function | native_recall | `arg: str, *, limit: int=8, db_path: str \| os.PathLike[str] \| None=None` | 353-390 |
| function | recall_prompt_memories | `prompt_text: str, *, limit: int=MAX_RECALL_ITEMS, db_path: str \| os.PathLike[str] \| None=None` | 393-451 |
| function | _read_optional_cached | `path: Path, fallback: str, max_chars: int \| None=None` | 454-474 |
| function | build_memory_system_prompt | `system_base: str, active_query: str='', *, mem_path: str \| os.PathLike[str] \| None=None, state_path: str \| os.PathLike[str] \| None=None, db_path: str \| os.PathLike[str] \| None=None` | 477-511 |
| function | dispatch_native_memory | `stripped_line: str` | 514-530 |

## engine/plan_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_OVERNIGHT_SUMMARY_PATH | `-` | 28-28 |
| const | _EDIT_HEADER_RE | `-` | 30-33 |
| const | _EDIT_RESULT_RE | `-` | 34-37 |
| const | _LOOKUP_HINT_RE | `-` | 38-45 |
| const | _LOOKUP_TOOL_RE | `-` | 46-49 |
| const | _UNEXECUTED_TOOL_RE | `-` | 50-55 |
| const | _STEP_FILE_TARGET_RE | `-` | 56-58 |
| const | _TRIVIAL_FILENAME_RE | `-` | 59-59 |
| const | _NON_FILE_LIB_NAMES | `-` | 60-60 |
| const | _MULTI_TARGET_FILE_RE | `-` | 61-63 |
| function | extract_non_trivial_targets | `instr: str` | 66-77 |
| const | _COMPOUND_IMPLEMENT_RE | `-` | 78-78 |
| const | _CODE_STEP_RE | `-` | 79-84 |
| const | _CONDITIONAL_OR_REPORT_RE | `-` | 85-88 |
| const | _DIAGNOSTIC_FAILURE_STEP_RE | `-` | 89-92 |
| const | _MUTATING_OR_PASS_STEP_RE | `-` | 93-96 |
| const | _NONZERO_EXIT_LINE_RE | `-` | 97-99 |
| const | _STUB_EXEMPT_FILENAMES | `-` | 100-100 |
| const | _IMPLEMENT_STEP_RE | `-` | 101-104 |
| const | _EXPLICIT_STUB_STEP_RE | `-` | 105-108 |
| class | ToolExecution | `-` | 112-118 |
| class | StepResult | `-` | 122-133 |
| class | RunResult | `-` | 137-144 |
| function | evaluate_shell_policy | `cmd: str, state: AgentState, allow_prefixes: Iterable[str] \| None=None` | 152-161 |
| function | has_tool_failure | `out: str \| None, *, inspection_only: bool=False` | 164-179 |
| function | _extract_edited_paths | `reply: str, out: str` | 182-191 |
| function | _extract_lookup_notes | `step_id: int, reply: str, out: str` | 194-224 |
| function | _append_scratchpad | `plan: dict[str, Any], entries: Sequence[str], max_items: int=12` | 227-238 |
| function | next_actionable_step | `plan: dict[str, Any]` | 241-249 |
| function | _finalize_step_done | `plan: dict[str, Any], step: dict[str, Any], summary: str, edited_paths: Sequence[str]` | 252-278 |
| function | _record_step_failure | `plan: dict[str, Any], step: dict[str, Any], err_msg: str, block_step: bool=False` | 281-292 |
| function | has_unexecuted_tool_call | `reply: str` | 295-297 |
| function | step_requires_tool_action | `step: dict[str, Any], plan: dict[str, Any] \| None=None` | 300-315 |
| function | is_diagnostic_only_step | `step: dict[str, Any]` | 318-323 |
| function | is_stub_only_py_file | `path: Path` | 326-346 |
| function | default_verify_paths | `edited_paths: Sequence[str], cwd: str \| None=None, *, step_text: str=''` | 349-419 |
| function | _should_use_pytest | `root: Path, targets: Sequence[str]` | 422-449 |
| function | _build_targeted_test_commands | `root: Path, targets: Sequence[str]` | 452-489 |
| function | run_targeted_tests | `test_paths: Sequence[str], cwd: str \| None=None, *, timeout: float=20.0` | 492-528 |
| function | sync_state_md | `plan: dict[str, Any], state_path: str \| os.PathLike[str]=DEFAULT_STATE_PATH, verified_paths: Sequence[str]=()` | 531-605 |
| function | write_overnight_summary | `plan: dict[str, Any], result: RunResult, path: str \| os.PathLike[str]=DEFAULT_OVERNIGHT_SUMMARY_PATH, *, cycles: int \| None=None` | 608-642 |
| function | _step_deliverables_present | `step_text: str, cwd: str \| None` | 645-656 |
| function | step_needs_decomposition | `step: dict[str, Any]` | 659-689 |
| function | extract_goal_workspace_dir | `goal: str, current_cwd: str \| None=None` | 692-716 |
| function | _ensure_step_uid | `step: dict[str, Any], seed: int=0` | 719-724 |
| function | rollup_completed_parents | `plan: dict[str, Any]` | 727-748 |
| function | expand_step_children | `plan: dict[str, Any], parent_step: dict[str, Any], child_instructions: Sequence[str], *, reason: str='decomposed'` | 751-806 |
| function | split_blocked_step | `plan: dict[str, Any], blocked_step: dict[str, Any], new_instructions: Sequence[str]` | 809-858 |

## engine/remote.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | REMOTE_MODELS_CACHE_PATH | `-` | 25-25 |
| const | DEFAULT_NANOGPT_URL | `-` | 33-33 |
| const | DEFAULT_NANOGPT_BALANCE_URL | `-` | 34-34 |
| const | DEFAULT_REMOTE_VISION_MODEL | `-` | 35-35 |
| const | DEFAULT_REMOTE_IMAGE_MODEL | `-` | 36-36 |
| const | _MEMORY_SECTION_RE | `-` | 81-89 |
| function | normalize_remote_memory | `value: str \| None` | 92-100 |
| function | should_strip_remote_memories | `remote_memory: str \| None, model_id: str \| None` | 103-110 |
| function | normalize_online_mode | `value: str \| None` | 113-119 |
| function | normalize_require_vpn | `value: str \| None` | 122-128 |
| function | normalize_remote_provider | `value: str \| None` | 131-133 |
| function | normalize_remote_lane | `value: str \| None` | 136-142 |
| class | RemoteTarget | `-` | 146-155 |
| function | _parse_tor_proxy_host_port | `-` | 158-167 |
| function | is_termux | `-` | 170-172 |
| function | check_android_vpn_interface | `-` | 175-196 |
| function | check_mullvad_status | `*, timeout: float=3.0` | 199-222 |
| function | get_mullvad_relay_country | `*, timeout: float=3.0` | 225-238 |
| function | rotate_mullvad_relay | `countries: list[str] \| tuple[str, ...] \| None=None, *, timeout: float=15.0` | 241-285 |
| function | maybe_autorotate_vpn | `require_vpn: str, *, autorotate: bool=False, interval_minutes: int=0, on_stall: bool=False` | 288-309 |
| function | check_tor_socks | `host: str \| None=None, port: int \| None=None, *, timeout: float=2.0` | 312-326 |
| function | verify_vpn_guard | `require_vpn: str` | 329-338 |
| function | _socks5_connect | `target_host: str, target_port: int, socks_host: str, socks_port: int, timeout: float` | 341-372 |
| class | _Socks5HTTPSConnection | `-` | 375-392 |
| method | __init__ | `self, host: str, port: int \| None=None, *, socks_host: str, socks_port: int, **kwargs: Any` | 378-381 |
| method | connect | `self` | 383-392 |
| class | _Socks5HTTPSHandler | `-` | 395-410 |
| method | __init__ | `self, socks_host: str, socks_port: int` | 396-399 |
| method | https_open | `self, req: urllib.request.Request` | 401-410 |
| function | open_remote_request | `req: urllib.request.Request, *, timeout: float=45.0, require_vpn: str='off'` | 413-428 |
| function | _scrub_remote_text | `text: str, *, strip_memories: bool` | 431-442 |
| function | sanitize_messages_for_remote | `messages: list[dict[str, Any]], *, strip_memories: bool=True` | 445-476 |
| function | resolve_remote_base_url | `provider: str='nanogpt'` | 479-485 |
| function | resolve_remote_api_key | `-` | 488-489 |
| function | resolve_remote_model_id | `tier: str, *, lane: str='coding', model_override: str=''` | 492-514 |
| function | resolve_remote_target | `tier: str, *, online_mode: str='offline', require_vpn: str='mullvad', provider: str='nanogpt', lane: str='coding', remote_model_override: str='', force_remote: bool=False` | 517-549 |
| function | parse_balance_usd | `data: dict[str, Any] \| None` | 563-574 |
| function | recommend_remote_swarm_workers | `balance_usd: float \| None, *, pending_steps: int=1, max_wave_width: int=1` | 577-604 |
| function | save_cached_remote_models | `items: list[dict[str, Any]], *, cache_path: Path=REMOTE_MODELS_CACHE_PATH` | 607-619 |
| function | list_known_remote_models | `*, cache_path: Path=REMOTE_MODELS_CACHE_PATH` | 622-632 |
| function | fetch_remote_models | `*, base_url: str=DEFAULT_NANOGPT_URL, api_key: str='', require_vpn: str='mullvad', lane: str='all', tools_only: bool=False, limit: int=20, timeout: float=12.0` | 635-703 |
| function | fetch_nanogpt_balance | `*, api_key: str='', require_vpn: str='mullvad', timeout: float=10.0` | 706-729 |
| function | _v1_endpoint | `base_url: str, path_suffix: str` | 732-735 |
| function | remote_chat_vision | `*, prompt: str, image_bytes: bytes, mime: str='image/jpeg', base_url: str='', api_key: str='', require_vpn: str='mullvad', model_override: str='', timeout: float=90.0` | 738-796 |
| function | remote_generate_image | `*, prompt: str, out_path: Path, width: int=1024, height: int=1024, base_url: str='', api_key: str='', require_vpn: str='mullvad', model_override: str='', timeout: float=120.0` | 799-868 |

## engine/repl_turns.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _STREAM_XML_START_RE | `-` | 33-33 |
| const | _STREAM_XML_CLOSE_RE | `-` | 34-34 |
| const | _STREAM_XML_JUNK_RE | `-` | 35-35 |
| const | _STREAM_TOOL_LINE_RE | `-` | 36-40 |
| const | _STREAM_INLINE_TOOL_RE | `-` | 41-41 |
| const | _STREAM_BLOCK_START_RE | `-` | 42-42 |
| class | ChatStreamFilter | `-` | 45-141 |
| method | __init__ | `self, emit_fn: Callable[[str], None], *, verbose_fn: Callable[[], bool] \| None=None, flush_fn: Callable[[], None] \| None=None` | 48-60 |
| method | _filter_line | `self, line: str` | 62-112 |
| method | feed | `self, delta: str` | 114-129 |
| method | flush | `self` | 131-141 |
| function | _flush_session_stream | `session: Any` | 144-150 |
| const | _WEB_VISUAL_GOAL_RE | `-` | 153-156 |
| function | _ensure_web_snap_step | `steps: list[str], clean_goal: str` | 159-174 |
| function | generate_plan_spec | `session: Any, clean_goal: str` | 177-238 |
| function | generate_plan_steps | `session: Any, clean_goal: str` | 241-244 |
| function | replan_from_blocker | `session: Any, plan: dict[str, Any], blocked_step: dict[str, Any], state: AgentState` | 247-306 |
| const | _POLISH_REVIEW_SYSTEM_PROMPT | `-` | 309-316 |
| function | generate_polish_steps | `session: Any, plan: dict[str, Any], state: AgentState, *, round_idx: int=1` | 319-377 |
| function | run_polish_loop | `session: Any, *, deadline_ts: float, max_rounds: int=6, on_step: Callable[..., Any] \| None=None` | 380-442 |
| function | run_chat_turn_loop | `session: Any, user_text: str` | 445-456 |
| const | _AT_REF_RE | `-` | 459-459 |
| const | _IMAGE_OR_3D_EXTS | `-` | 460-460 |
| function | _parse_at_ref_range | `raw_ref: str` | 463-477 |
| function | render_at_text_ref | `raw_ref: str, *, cwd: str='', label: str='Attached file', max_lines: int=140, max_chars: int=6000` | 480-519 |
| function | build_pinned_files_context | `pinned_refs: list[str], *, cwd: str='', exclude_refs: set[str] \| None=None, max_total_chars: int=12000` | 522-545 |
| function | expand_inline_attachments | `session: Any, user_text: str` | 548-603 |
| function | _run_chat_turn_impl | `session: Any, user_text: str` | 606-766 |

## engine/router.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | TIER_XS | `-` | 13-13 |
| const | TIER_CAVEMAN | `-` | 14-14 |
| const | TIER_XL | `-` | 15-15 |
| const | MODEL_XS | `-` | 18-23 |
| const | MODEL_XL | `-` | 24-29 |
| const | MODEL_CAVEMAN | `-` | 30-35 |
| function | get_tier_models | `overrides: dict[str, str] \| None=None` | 50-64 |
| const | _ESCALATE_PATTERNS | `-` | 72-82 |
| class | RouteDecision | `-` | 86-95 |
| function | estimate_tokens | `msgs: list[dict[str, Any]] \| None` | 98-103 |
| function | resolve_tier_name | `model_or_tier: str \| None, tier_models: dict[str, str] \| None=None` | 106-128 |
| function | normalize_route_mode | `value: str \| None` | 131-137 |
| function | _pick_available_tier | `preferred: str, failed_tiers: set[str], tier_models: dict[str, str], reason: str` | 140-152 |
| function | _is_risky_step | `step_text: str` | 155-161 |
| function | route_step | `state: AgentState, step_text: str='', attempt: int=1, subturn: int=1, max_subturns: int=6, is_final_step: bool=False, route_mode: str='auto', app_mode: str='normal', ctx_limit: int=32768, stream_error: bool=False, tier_models: dict[str, str] \| None=None` | 164-237 |
| class | ModelRouter | `-` | 240-276 |
| method | __init__ | `self, tier_models: dict[str, str] \| None=None, ctx_limit: int=32768` | 243-249 |
| method | route | `self, state: AgentState, step_text: str='', attempt: int=1, subturn: int=1, max_subturns: int=6, is_final_step: bool=False, route_mode: str='auto', app_mode: str='normal', ctx_limit: int \| None=None, stream_error: bool=False` | 251-276 |

## engine/sandbox.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | is_bwrap_available | `-` | 11-13 |
| function | build_bwrap_argv | `inner_argv: Sequence[str], *, cwd: str \| Path \| None=None, hide_sensitive: bool=True` | 16-44 |

## engine/scout.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _READONLY_SCOUT_VERBS | `-` | 18-18 |
| const | SCOUT_SYSTEM_PROMPT | `-` | 20-31 |
| const | _QUERY_WORD_RE | `-` | 33-33 |
| const | _QUERY_STOPWORDS | `-` | 34-58 |
| function | execute_readonly_scout_tools | `reply: str, *, cwd: str \| None=None` | 61-94 |
| function | _deterministic_local_scout | `query: str, *, cwd: str \| None=None, max_chars: int=900` | 97-129 |
| function | run_read_only_scout | `query: str, *, cwd: str \| None=None, state: AgentState \| None=None, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] \| None=None, router: Any=None, max_turns: int=3, max_chars: int=900` | 132-200 |
| function | make_step_scout_fn | `*, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]], router: Any=None, min_existing_files: int=4, max_turns: int=3, max_chars: int=900, online_mode_fn: Callable[[], str] \| None=None` | 203-260 |
| function | dispatch_native_scout | `line: str, *, cwd: str \| None=None, state: AgentState \| None=None, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] \| None=None, router: Any=None` | 263-276 |

## engine/server.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | VALID_PREFER_DEVICES | `-` | 35-35 |
| function | normalize_prefer_device | `value: str \| None` | 38-44 |
| function | _extract_model_path | `argv: list[str]` | 47-54 |
| const | DEFAULT_LLAMA_URL | `-` | 56-56 |
| const | DEFAULT_LOG_PATH | `-` | 57-57 |
| class | ServerError | `-` | 60-61 |
| function | check_health | `base_url: str, timeout: float=2.0` | 64-84 |
| function | fetch_server_model | `base_url: str, timeout: float=1.5` | 87-99 |
| function | _is_pid_alive | `pid: int \| None` | 102-111 |
| function | stop_process | `proc: subprocess.Popen[Any] \| None=None, pid: int \| None=None, timeout: float=5.0` | 114-171 |
| function | _local_host_port | `base_url: str` | 174-183 |
| function | _is_local_port_open | `host: str, port: int, timeout: float=0.08` | 186-191 |
| function | _find_llama_pids_on_port | `port: int` | 194-241 |
| function | _stop_local_llama_on_port | `host: str, port: int, timeout: float=5.0` | 244-254 |
| class | LlamaServerManager | `-` | 257-585 |
| method | __init__ | `self, base_url: str \| None=None, start_timeout: float \| None=None, stop_timeout: float=5.0, poll_interval: float=0.25, log_path: str \| os.PathLike[str] \| None=None, tier_models: dict[str, str] \| None=None, tier_cmds: dict[str, str \| list[str]] \| None=None` | 260-299 |
| method | parallel_slots | `self` | 302-303 |
| method | set_parallel_slots | `self, slots: int` | 305-309 |
| method | allocate_for_workload | `self, state: AgentState, tier: str, *, desired_workers: int=1` | 311-342 |
| method | active_pid | `self` | 345-348 |
| method | check_health | `self, timeout: float=2.0` | 350-351 |
| method | build_tier_command | `self, tier: str, prefer: str='default', spec_mode: str='default', parallel_slots: int \| None=None` | 353-430 |
| method | stop | `self, state: AgentState \| None=None, timeout: float \| None=None` | 432-454 |
| method | _is_active_healthy | `self, state: AgentState, tier: str, target_model: str` | 456-473 |
| method | ensure_tier | `self, state: AgentState, tier: str` | 475-585 |

## engine/snapshots.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_UNDO_PATH | `-` | 19-19 |
| const | DEFAULT_MAX_UNDO_BATCHES | `-` | 20-20 |
| const | DEFAULT_MAX_SNAPSHOT_BYTES | `-` | 21-21 |
| class | _ActiveBatch | `-` | 25-27 |
| class | UndoStore | `-` | 33-190 |
| method | __init__ | `self, path: str \| os.PathLike[str]=DEFAULT_UNDO_PATH, *, max_batches: int=DEFAULT_MAX_UNDO_BATCHES, max_file_bytes: int=DEFAULT_MAX_SNAPSHOT_BYTES` | 36-46 |
| method | _load_unlocked | `self` | 48-58 |
| method | _save_unlocked | `self, batches: list[dict[str, Any]]` | 60-66 |
| method | _capture_state | `self, target: Path` | 68-85 |
| method | record_before_write | `self, target: Path, label: str='edit'` | 87-102 |
| method | _append_batch | `self, label: str, files: list[dict[str, Any]]` | 104-115 |
| method | batch | `self, label: str='turn'` | 118-131 |
| method | list_batches | `self, limit: int=8` | 133-149 |
| method | undo | `self, count: int=1` | 151-190 |

## engine/step_diag.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | TOOL_SYNTAX_HELP | `-` | 15-32 |
| const | DEFAULT_EXECUTOR_SYSTEM | `-` | 34-49 |
| const | _READ_ONLY_SHELL_INSPECT_RE | `-` | 51-54 |
| const | _PY_TB_LINE_RE | `-` | 55-55 |
| const | _FILE_COLON_LINE_RE | `-` | 56-58 |
| function | get_executor_system_prompt | `-` | 61-66 |
| function | _has_truncated_block | `reply: str` | 69-83 |
| function | _diagnose_unparsed_reply | `reply: str` | 86-102 |
| function | _is_read_only_reply | `reply: str` | 105-145 |
| const | _TEST_FAIL_MARKER_RE | `-` | 148-151 |
| const | _UNITTEST_PASS_RE | `-` | 152-152 |
| const | _PYTEST_PASS_RE | `-` | 153-153 |
| function | output_shows_test_failure | `out: str` | 156-166 |
| function | extract_traceback_snippets | `output: str, cwd: str \| None=None, *, radius: int=3, max_hits: int=2, max_total_chars: int=900` | 169-249 |
| function | build_failure_hints | `out: str, *, repeated_same: bool=False` | 252-272 |
| function | run_static_lint_checks | `paths: Sequence[str \| os.PathLike[str]], *, cwd: str \| None=None` | 275-341 |
| const | _STUB_PLACEHOLDER_RE | `-` | 344-347 |
| function | audit_edited_files_critic | `paths: Sequence[str \| os.PathLike[str]], *, step_text: str=''` | 350-377 |

## engine/store_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | NOTES_DIR | `-` | 14-14 |
| const | NOTES_DB_PATH | `-` | 15-15 |
| const | INV_DB_PATH | `-` | 16-16 |
| function | _slugify | `title: str` | 19-23 |
| function | _open_notes_db | `db_path: str \| os.PathLike[str] \| None=None` | 26-74 |
| function | _note_add | `arg: str, *, notes_dir: str \| os.PathLike[str] \| None=None, db_path: str \| os.PathLike[str] \| None=None` | 77-125 |
| function | _note_find | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None, limit: int=8` | 128-187 |
| function | _note_read | `arg: str, *, notes_dir: str \| os.PathLike[str] \| None=None, db_path: str \| os.PathLike[str] \| None=None` | 190-228 |
| function | _note_delete | `identifier: str, *, notes_dir: str \| os.PathLike[str] \| None=None, db_path: str \| os.PathLike[str] \| None=None` | 231-264 |
| function | native_note | `arg: str, *, notes_dir: str \| os.PathLike[str] \| None=None, db_path: str \| os.PathLike[str] \| None=None` | 267-288 |
| function | _open_inv_db | `db_path: str \| os.PathLike[str] \| None=None` | 291-344 |
| function | _fmt_qty | `val: float` | 347-350 |
| function | _parse_qty_unit | `raw_qty: str, default_qty: float=1.0, default_unit: str='pcs'` | 353-360 |
| function | _fmt_item | `row: tuple` | 363-367 |
| function | _inv_add | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None` | 370-417 |
| function | _inv_use | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None` | 420-458 |
| function | _inv_find | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None, limit: int=12` | 461-509 |
| function | _inv_list | `arg: str='', *, db_path: str \| os.PathLike[str] \| None=None, limit: int=25` | 512-536 |
| function | _inv_delete | `identifier: str, *, db_path: str \| os.PathLike[str] \| None=None` | 539-559 |
| function | native_inv | `arg: str, *, db_path: str \| os.PathLike[str] \| None=None` | 562-580 |
| function | dispatch_native_store | `stripped_line: str` | 583-595 |

## engine/swarm.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _BROAD_BARRIER_RE | `-` | 41-44 |
| const | _SWARM_INTERNAL_FILES | `-` | 46-46 |
| const | _SWARM_TLS | `-` | 47-47 |
| function | _is_inside_swarm_soldier | `-` | 50-51 |
| class | CandidateOutcome | `-` | 55-72 |
| class | SwarmSummary | `-` | 76-87 |
| class | _SwarmTelemetry | `-` | 90-184 |
| method | __init__ | `self, total_workers: int, *, on_status: Callable[[int, int, float], None] \| None=None` | 93-105 |
| method | _compute_mean_locked | `self` | 107-121 |
| method | _emit | `self, *, force: bool=False` | 123-135 |
| method | mark_start | `self, worker_id: int` | 137-140 |
| method | mark_tps | `self, worker_id: int, rate: float, tokens: int, active: bool` | 142-150 |
| method | mark_done | `self, worker_id: int` | 152-166 |
| method | summary_stats | `self` | 168-184 |
| function | is_git_workspace | `cwd: str \| Path \| None` | 187-196 |
| function | can_isolate_swarm | `cwd: str \| Path \| None, *, max_files: int=250, max_bytes: int=30 * 1024 * 1024` | 199-226 |
| function | _create_temp_mirror_sandbox | `target_cwd: str \| Path` | 229-257 |
| function | _create_soldier_sandbox | `target_cwd: str \| Path` | 260-264 |
| function | _cleanup_soldier_sandbox | `wt: WorktreeSession \| None` | 267-274 |
| function | plan_step_waves | `steps: Sequence[dict[str, Any]], *, max_parallel: int=4` | 277-347 |
| function | _clone_worker_state | `base: AgentState, worker_cwd: str` | 350-361 |
| function | _sync_dirty_and_commit_baseline | `wt: WorktreeSession` | 364-399 |
| function | _collect_soldier_delta | `wt: WorktreeSession, baseline_sha: str` | 402-430 |
| function | _apply_soldier_delta_to_origin | `wt: WorktreeSession, patch_bytes: bytes, new_files: Sequence[str]` | 433-480 |
| class | _TemperatureRouter | `-` | 483-502 |
| method | __init__ | `self, base_router: ModelRouter, temperature: float \| None=None` | 486-488 |
| method | route | `self, state: AgentState, **kwargs: Any` | 490-502 |
| function | _run_worktree_soldier | `worker_id: int, *, base_state: AgentState, plan_snapshot: dict[str, Any], step_template: dict[str, Any], chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]], tool_fn: ToolFn, router: ModelRouter, server_manager: Any=None, verify_fn: VerifyFn \| None=None, temperature: float \| None=None, strategy_hint: str='', max_subturns: int=12, auto_test_affected: bool=False, enable_static_lint: bool=True, enable_diff_critic: bool=True, telemetry: _SwarmTelemetry \| None=None, on_log: Callable[[str], None] \| None=None` | 505-633 |
| function | _select_winning_candidate | `candidates: Sequence[CandidateOutcome], *, step_text: str, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] \| None=None, router: ModelRouter \| None=None, use_officer_judge: bool=True` | 636-692 |
| function | race_best_of_n_step | `state: AgentState, plan: dict[str, Any], step: dict[str, Any], *, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]], tool_fn: ToolFn, router: ModelRouter \| None=None, server_manager: Any=None, verify_fn: VerifyFn \| None=None, n_candidates: int=3, max_subturns: int=12, auto_test_affected: bool=False, enable_static_lint: bool=True, enable_diff_critic: bool=True, use_officer_judge: bool=True, remote_concurrent: bool=False, on_status: Callable[[int, int, float], None] \| None=None, on_log: Callable[[str], None] \| None=None` | 695-881 |
| function | run_swarm_waves | `state: AgentState, plan: dict[str, Any], *, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]], tool_fn: ToolFn, router: ModelRouter \| None=None, server_manager: Any=None, verify_fn: VerifyFn \| None=None, max_parallel: int=4, max_subturns: int=12, auto_test_affected: bool=False, enable_static_lint: bool=True, enable_diff_critic: bool=True, remote_concurrent: bool=False, on_status: Callable[[int, int, float], None] \| None=None, on_log: Callable[[str], None] \| None=None` | 884-1085 |
| function | dispatch_native_swarm | `line: str, *, cwd: str \| None=None, state: AgentState \| None=None, chat_fn: Callable[[list[dict[str, Any]], RouteDecision], tuple[str, str]] \| None=None, tool_fn: ToolFn \| None=None, router: Any=None, server_manager: Any=None` | 1088-1173 |

## engine/tool_norm.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _TOOL_VERBS | `-` | 13-13 |
| const | _FUNC_ALIASES | `-` | 14-14 |
| const | _ANSI_ESCAPE_RE | `-` | 16-16 |
| const | _TOOL_CALL_TAG_RE | `-` | 17-17 |
| const | _TOOL_CALL_BLOCK_RE | `-` | 18-18 |
| const | _BARE_FUNC_BLOCK_RE | `-` | 19-19 |
| const | _BARE_INVOKE_BLOCK_RE | `-` | 20-20 |
| const | _FUNC_RE | `-` | 21-21 |
| const | _PARAM_RE | `-` | 22-25 |
| const | _NAMED_PARAM_RE | `-` | 26-29 |
| const | _PRESERVE_INDENT_PARAMS | `-` | 30-52 |
| const | _XML_JUNK_TAG_RE | `-` | 53-56 |
| const | _TOOL_CALL_ID_RE | `-` | 57-57 |
| const | _BROKEN_XML_TAIL_RE | `-` | 58-61 |
| function | _strip_inline_tag_tails | `text: str` | 64-68 |
| const | _SHORTHAND_TOOL_RE | `-` | 69-72 |
| const | _INLINE_BACKTICK_DIRECTIVE_RE | `-` | 73-76 |
| const | _INLINE_BACKTICK_TOOL_LINE_RE | `-` | 77-80 |
| const | _VERB_TRAILING_TICK_RE | `-` | 81-84 |
| const | _TOOL_CAT_RE | `-` | 85-88 |
| const | _TOP_LEVEL_DIRECTIVE_RE | `-` | 89-89 |
| const | _SHELL_ALIAS_BRACKET_RE | `-` | 90-93 |
| const | _TOOL_SHELL_ALIAS_RE | `-` | 94-97 |
| const | _HEREDOC_START_RE | `-` | 98-100 |
| function | strip_duplicate_run_prefix | `cmd: str` | 103-113 |
| function | _find_unquoted_heredocs | `line: str` | 116-155 |
| function | find_unclosed_heredoc | `cmd: str` | 158-170 |
| function | _clean_xml_param | `key: str, raw_val: str` | 173-182 |
| const | _CLOSING_SINGLE_TAG_RE | `-` | 183-186 |
| const | _CLOSING_BLOCK_TAG_RE | `-` | 187-187 |
| const | _BLOCK_OPENERS | `-` | 188-188 |
| const | _EDIT_HEADER_RE | `-` | 189-189 |
| const | _EDIT_RESULT_RE | `-` | 190-190 |
| function | strip_control_chars | `text: str` | 193-194 |
| function | _format_parsed_call | `fn_name: str, params: dict[str, Any]` | 197-345 |
| function | _xml_tool_call_to_bracket | `match: re.Match[str]` | 348-444 |
| function | _rescue_malformed_tool_call | `match: re.Match[str]` | 447-473 |
| function | normalize_tool_syntax | `reply: str` | 476-656 |
| function | normalize_block_lines | `lines: list[str]` | 659-682 |
| function | find_end_idx | `lines: list[str], start: int` | 685-692 |

## engine/tool_registry.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | ToolSpec | `-` | 10-23 |
| function | build_openai_tool_schemas | `*, scope: str \| None=None, include_extras: bool=True` | 298-326 |
| function | gbnf_tool_verb_rule | `-` | 329-331 |
| function | unknown_tool_hint | `-` | 334-339 |

## engine/vault.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | VAULT_MAGIC | `-` | 27-27 |
| const | VAULT_FILENAME | `-` | 28-28 |
| const | _SCRYPT_N | `-` | 29-29 |
| const | _SCRYPT_R | `-` | 30-30 |
| const | _SCRYPT_P | `-` | 31-31 |
| function | normalize_vault_key_cache | `value: str \| None` | 36-44 |
| function | _vault_scope_id | `data_dir: Path` | 47-48 |
| function | _keyctl_desc | `data_dir: Path` | 51-52 |
| function | _derive_keys | `passphrase: str, salt: bytes, *, n: int=_SCRYPT_N, r: int=_SCRYPT_R, p: int=_SCRYPT_P` | 55-60 |
| function | _has_cryptography_aesgcm | `-` | 63-68 |
| function | encrypt_vault_bytes | `plaintext: bytes, passphrase: str` | 71-123 |
| function | decrypt_vault_bytes | `blob: bytes, passphrase: str` | 126-181 |
| function | cache_vault_passphrase | `passphrase: str, *, data_dir: Path=DATA_DIR, mode: str='boot'` | 184-207 |
| function | load_cached_passphrase | `*, data_dir: Path=DATA_DIR, mode: str='boot'` | 210-242 |
| function | clear_cached_passphrase | `*, data_dir: Path=DATA_DIR` | 245-262 |
| function | _open_notes_db | `notes_db_path: Path` | 265-308 |
| function | export_vault_payload | `data_dir: Path=DATA_DIR` | 311-415 |
| function | _short_hash | `text: str` | 418-419 |
| function | _merge_text_lines | `local_txt: str, remote_txt: str` | 422-434 |
| function | merge_vault_payloads | `local_p: dict[str, Any], remote_p: dict[str, Any]` | 437-539 |
| function | _write_rolling_backup | `data_dir: Path` | 542-560 |
| function | apply_vault_payload | `payload: dict[str, Any], data_dir: Path=DATA_DIR, *, make_backup: bool=True` | 563-671 |
| function | _secure_unlink | `path: Path` | 674-686 |
| function | wipe_plaintext_vault_files | `data_dir: Path=DATA_DIR` | 689-704 |
| function | seal_local_vault | `passphrase: str, *, data_dir: Path=DATA_DIR, wipe_plaintext: bool=False` | 707-726 |
| function | unlock_local_vault | `passphrase: str, *, data_dir: Path=DATA_DIR, merge_existing: bool=True` | 729-747 |
| class | RemoteSyncTarget | `-` | 751-753 |
| function | parse_vault_remote | `remote_spec: str` | 756-773 |
| function | sync_remote_vault | `remote_spec: str, passphrase: str, *, data_dir: Path=DATA_DIR, require_vpn: str='mullvad'` | 776-919 |

## engine/web_ops.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DOWNLOADS_DIR | `-` | 34-34 |
| const | MAX_JSON_BYTES | `-` | 35-35 |
| const | MAX_HTML_BYTES | `-` | 36-36 |
| const | MAX_FETCH_BYTES | `-` | 37-37 |
| const | MAX_WEB_CALLS_PER_TURN | `-` | 38-38 |
| const | DEFAULT_TOR_PROXY | `-` | 40-40 |
| const | _PRISTINE_URLOPEN | `-` | 41-41 |
| function | _pristine_socks_factory | `-` | 44-46 |
| const | BANNED_QUERY_TERMS | `-` | 48-55 |
| const | _UNIX_SE_HINTS | `-` | 81-84 |
| const | _TECH_QUERY_HINTS | `-` | 86-96 |
| function | is_technical_query | `query: str` | 99-101 |
| const | _WEB_LOCK | `-` | 103-103 |
| const | _WEB_CALLS_THIS_TURN | `-` | 104-104 |
| function | reset_web_budget | `-` | 107-111 |
| function | consume_web_budget | `-` | 114-119 |
| function | classify_privacy_route | `query: str` | 122-137 |
| class | _ReadableHTMLParser | `-` | 140-189 |
| method | __init__ | `self` | 146-151 |
| method | handle_starttag | `self, tag: str, attrs: Any` | 153-160 |
| method | handle_endtag | `self, tag: str` | 162-169 |
| method | handle_data | `self, data: str` | 171-181 |
| method | extract | `self, max_chars: int=2000` | 183-189 |
| function | extract_readable_html | `html: str, max_chars: int=2000` | 192-197 |
| function | _check_query_safety | `q: str` | 200-212 |
| function | _is_forbidden_ip | `ip_str: str` | 215-231 |
| function | parse_socks_proxy | `proxy_url: str \| None=None` | 234-258 |
| function | is_tor_proxy_reachable | `proxy_cfg: tuple[str, int, bool] \| None=None, timeout: float=0.25` | 261-271 |
| function | _tor_policy_mode | `-` | 274-281 |
| function | validate_public_url | `raw_url: str, *, resolve_dns: bool \| None=None, prefer_tor: bool=True` | 284-330 |
| function | _make_socks_handlers | `proxy_host: str, proxy_port: int, rdns: bool, extra_handlers: tuple[Any, ...]=()` | 333-361 |
| const | _PRISTINE_SOCKS_FACTORY | `-` | 366-366 |
| function | _open_http | `req: urllib.request.Request, *, timeout: float=12.0, allow_tor: bool=True, extra_handlers: tuple[Any, ...]=()` | 369-412 |
| function | _read_resp_bytes | `resp: Any, limit: int` | 415-429 |
| function | _http_get_json | `url: str, *, headers: dict[str, str] \| None=None, timeout: float=10.0, allow_tor: bool=True, charge_budget: bool=True` | 432-453 |
| function | _http_get_text | `url: str, *, headers: dict[str, str] \| None=None, timeout: float=10.0, allow_tor: bool=True, charge_budget: bool=True` | 456-473 |
| function | _brave_search | `query: str, *, lang: str \| None=None, max_results: int=5, allow_tor: bool=False, charge_budget: bool=True` | 476-508 |
| function | _searxng_search | `query: str, *, max_results: int=6, allow_tor: bool=True, charge_budget: bool=True` | 511-530 |
| function | _ddg_instant_search | `query: str, *, max_results: int=5, allow_tor: bool=True, charge_budget: bool=True` | 533-571 |
| function | _wiki_search_api | `query: str, *, lang: str='en', max_results: int=4, allow_tor: bool=True, charge_budget: bool=True` | 574-611 |
| function | _wiki_lookup | `topic: str, *, lang: str='en', allow_tor: bool=True, charge_budget: bool=True` | 614-641 |
| function | _pick_se_site | `query: str, explicit_site: str \| None=None` | 644-647 |
| function | _stackexchange_search | `query: str, *, site: str \| None=None, max_results: int=5, allow_tor: bool=True, charge_budget: bool=True` | 650-688 |
| function | _hn_algolia_search | `query: str, *, max_results: int=4, allow_tor: bool=True, charge_budget: bool=True` | 691-713 |
| function | _arxiv_search | `query: str, *, max_results: int=4, allow_tor: bool=True, charge_budget: bool=True` | 716-739 |
| function | _pypi_lookup | `pkg: str, *, allow_tor: bool=True, charge_budget: bool=True` | 742-762 |
| function | _npm_search | `query: str, *, max_results: int=4, allow_tor: bool=True, charge_budget: bool=True` | 765-787 |
| function | _mdn_search | `query: str, *, max_results: int=4, allow_tor: bool=True, charge_budget: bool=True` | 790-813 |
| function | _wiki_summary_lead | `topic: str, *, lang: str='en', allow_tor: bool=True` | 816-825 |
| function | _github_lookup | `query: str, *, allow_tor: bool=True, charge_budget: bool=True` | 828-874 |
| function | _format_results | `query: str, results: list[dict[str, str]], *, label: str='search', route_tag: str=''` | 877-892 |
| function | web_status | `-` | 895-910 |
| function | web_search | `arg: str` | 913-1090 |
| function | lookup_book | `arg: str` | 1093-1125 |
| function | _detect_doc_kind | `url_path: str, content_type: str` | 1128-1145 |
| function | _resolve_fetch_dest | `raw_dest: str, url_path: str, kind: str, *, cwd: str \| None=None` | 1148-1161 |
| function | fetch_url | `arg: str, *, cwd: str \| None=None` | 1164-1229 |
| function | _parse_book_filename | `path_or_name: str` | 1232-1256 |
| function | match_book | `arg: str, *, cwd: str \| None=None` | 1259-1308 |
| function | _openverse_image_search | `query: str, *, max_results: int=5, allow_tor: bool=True` | 1311-1332 |
| function | search_commons_images | `arg: str` | 1335-1376 |
| function | dispatch_native_web | `stripped_line: str, *, cwd: str \| None=None` | 1379-1411 |

## engine/worker.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | ApprovalRequest | `-` | 17-25 |
| class | ApprovalQueue | `-` | 28-129 |
| method | __init__ | `self, event_bus: EventBus \| None=None, *, default_timeout_s: float \| None=120.0` | 31-41 |
| method | has_pending | `self` | 43-45 |
| method | current_prompt | `self` | 47-49 |
| method | request_approval | `self, cmd: str, prompt: str, *, timeout: float \| None=None, cancel_event: threading.Event \| None=None` | 51-97 |
| method | resolve | `self, answer: str, *, request_id: int \| None=None` | 99-118 |
| method | cancel_all | `self` | 120-129 |
| class | _WorkerJob | `-` | 133-140 |
| class | TaskWorker | `-` | 143-288 |
| method | __init__ | `self, event_bus: EventBus \| None=None, approval_queue: ApprovalQueue \| None=None` | 146-159 |
| method | is_busy | `self` | 162-164 |
| method | current_label | `self` | 167-169 |
| method | queue_size | `self` | 172-173 |
| method | set_stage | `self, stage: str` | 175-179 |
| method | status_snapshot | `self` | 181-189 |
| method | cancel_event | `self` | 192-193 |
| method | start | `self` | 195-201 |
| method | submit | `self, label: str, fn: Callable[[threading.Event], Any]` | 203-217 |
| method | cancel_current | `self` | 219-228 |
| method | wait_idle | `self, timeout: float \| None=None` | 230-236 |
| method | stop | `self, timeout: float=3.0` | 238-254 |
| method | _run_loop | `self` | 256-288 |

## engine/worktree.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | WorktreeSession | `-` | 14-21 |
| const | _CACHE_DIR_NAMES | `-` | 24-24 |
| const | _CACHE_SUFFIXES | `-` | 25-25 |
| const | _SCRATCH_SCRIPT_PREFIXES | `-` | 26-26 |
| function | _is_ignored_cache_path | `rel_path: str` | 29-33 |
| function | _is_scratch_smoke_file | `rel_path: str` | 36-38 |
| function | _list_worktree_untracked | `wt_root: Path` | 41-45 |
| function | _run_git | `cwd: Path, *args: str, input_bytes: bytes \| None=None, text: bool=True` | 48-55 |
| function | create_worktree_sandbox | `target_cwd: str \| Path` | 58-88 |
| function | worktree_has_changes | `wt: WorktreeSession` | 91-98 |
| function | worktree_diff_summary | `wt: WorktreeSession` | 101-118 |
| function | apply_worktree_changes | `wt: WorktreeSession` | 121-165 |
| function | remove_worktree_sandbox | `wt: WorktreeSession, *, force: bool=True` | 168-181 |

## gintools/audio.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | MAX_SPEAK_CHARS | `-` | 9-9 |
| const | VOICES_DIR | `-` | 10-10 |
| const | FR_MODEL | `-` | 11-11 |
| const | EN_MODEL | `-` | 12-12 |
| const | VOICE_PROFILE_PATH | `-` | 13-13 |
| const | KOKORO_PRESETS | `-` | 15-22 |
| const | _FR_STOPWORDS | `-` | 24-32 |
| const | _EN_STOPWORDS | `-` | 34-41 |
| function | get_voice_mode | `-` | 44-55 |
| function | set_voice_mode | `mode` | 58-69 |
| function | _select_voice_model | `text, voice_model=None` | 72-111 |
| function | _extract_inline_voice_hint | `text` | 114-119 |
| function | _resolve_speak_input | `arg` | 122-144 |
| const | _AUDIO_BINS_CACHE | `-` | 147-147 |
| function | _get_audio_bins | `-` | 150-156 |
| const | KOKORO_DIR | `-` | 159-159 |
| const | KOKORO_MODEL | `-` | 160-160 |
| const | KOKORO_VOICES | `-` | 161-161 |
| function | _try_kokoro | `text, voice_id, player_bin` | 164-198 |
| function | _synthesize_and_play | `text, voice_model=None, voice_hint=None` | 200-251 |
| function | t_speak | `arg` | 254-272 |

## gintools/files.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _x | `p` | 11-12 |
| class | _EpubTextParser | `-` | 15-33 |
| method | __init__ | `self` | 16-18 |
| method | handle_data | `self, data` | 20-23 |
| method | handle_endtag | `self, tag` | 25-27 |
| method | text | `self` | 29-33 |
| function | _read_pdf_lines | `path` | 36-41 |
| function | _read_epub_lines | `path` | 44-81 |
| function | _parse_read_arg | `arg` | 84-104 |
| function | t_read | `arg, default_limit=150, max_lines_per_call=300` | 107-155 |
| function | t_grep | `arg, max_matches=50` | 158-218 |
| function | t_append | `path, body` | 221-231 |
| function | t_edit | `path, find, replace` | 234-250 |
| function | t_ls | `path='.'` | 253-270 |
| function | t_write | `path, content` | 273-283 |

## gintools/inventory.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BASE_DIR | `-` | 5-5 |
| const | DATA_DIR | `-` | 6-6 |
| const | INV_DB_PATH | `-` | 7-7 |
| function | open_inv_db | `db_path=None` | 10-66 |
| function | _fmt_qty | `val` | 69-72 |
| function | _parse_qty_unit | `raw_qty, default_qty=1.0, default_unit='pcs'` | 75-84 |
| function | _status_tag | `qty, min_qty` | 87-92 |
| function | _fmt_item | `row` | 95-100 |
| function | _inv_add | `arg, db_path=None` | 103-157 |
| function | _inv_use | `arg, db_path=None` | 160-208 |
| function | _inv_find | `arg, db_path=None, limit=12` | 211-267 |
| function | _inv_list | `arg='', db_path=None, limit=25` | 270-299 |
| function | t_inv | `arg, db_path=None` | 301-319 |
| function | delete_item | `identifier, db_path=None` | 322-353 |

## gintools/memory.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BASE_DIR | `-` | 7-7 |
| const | DATA_DIR | `-` | 8-8 |
| const | MEM | `-` | 9-9 |
| const | STATE | `-` | 10-10 |
| const | DB_PATH | `-` | 11-11 |
| const | MAX_STATE_CHARS | `-` | 13-13 |
| const | MAX_MEM_EXCERPT_CHARS | `-` | 14-14 |
| const | MAX_RECALL_ITEMS | `-` | 15-15 |
| function | open_db | `-` | 18-76 |
| function | _build_fts_query | `terms` | 78-87 |
| function | t_remember | `arg` | 89-130 |
| function | t_forget | `arg` | 133-157 |
| function | t_recall | `arg, limit=8` | 159-192 |
| function | _read_optional | `path, fallback, max_chars=None` | 195-205 |
| function | recall_prompt_memories | `prompt_text, limit=MAX_RECALL_ITEMS` | 208-263 |
| const | _FILE_CACHE | `-` | 267-267 |
| function | _read_optional_cached | `path, fallback, max_chars=None` | 270-281 |
| function | build_system_prompt | `system_base, active_query=''` | 284-311 |
| function | _normalize_signature | `text` | 314-323 |
| function | track_tool_outcome | `tool, outcome, signature=''` | 326-346 |
| function | suggest_fixes | `limit=3` | 349-375 |
| function | _relative_time | `iso_str` | 378-394 |
| function | _apply_decay | `count, created_at, half_life_days=7` | 397-408 |
| function | get_tool_analytics | `-` | 411-426 |
| function | get_pattern_warnings | `limit=5` | 429-445 |

## gintools/notes.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BASE_DIR | `-` | 8-8 |
| const | DATA_DIR | `-` | 9-9 |
| const | NOTES_DIR | `-` | 10-10 |
| const | NOTES_DB_PATH | `-` | 11-11 |
| function | _slugify | `title` | 14-18 |
| function | open_notes_db | `db_path=None` | 21-72 |
| function | _sync_note_index | `conn, slug, title, path, body` | 75-88 |
| function | _note_add | `arg, notes_dir=None, db_path=None` | 91-127 |
| function | _note_find | `arg, db_path=None, limit=8` | 130-188 |
| function | _note_read | `arg, notes_dir=None, db_path=None` | 191-226 |
| function | t_note | `arg, notes_dir=None, db_path=None` | 229-245 |
| function | delete_note | `identifier, notes_dir=None, db_path=None` | 248-278 |

## gintools/plan_state.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BASE_DIR | `-` | 6-6 |
| const | DATA_DIR | `-` | 7-7 |
| const | PLAN_PATH | `-` | 8-8 |
| function | _now_iso | `-` | 11-12 |
| function | default_plan | `goal: str='', steps: list[str] \| None=None` | 15-35 |
| function | load_plan | `path: str=PLAN_PATH` | 38-48 |
| function | save_plan | `plan: dict, path: str=PLAN_PATH` | 51-65 |
| function | next_pending_step | `plan: dict` | 68-74 |
| function | mark_step_done | `plan: dict, step_id: int, summary: str` | 77-90 |
| function | record_step_error | `plan: dict, step_id: int, err_msg: str, block_step: bool=False` | 93-104 |
| function | format_prior_summaries | `plan: dict` | 107-113 |

## gintools/routing.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | MODEL_XS | `-` | 5-10 |
| const | MODEL_XL | `-` | 11-16 |
| const | MODEL_CAVEMAN | `-` | 17-22 |
| const | IQ3_MODEL | `-` | 24-24 |
| const | Q4_MODEL | `-` | 25-25 |
| const | Q8_MODEL | `-` | 26-26 |
| const | QWEN4_MODEL | `-` | 28-28 |
| const | QWEN4_LOCAL_ID | `-` | 29-29 |
| const | TIER_PATHS | `-` | 31-35 |
| const | APP_MODES | `-` | 37-37 |
| const | CASUAL_CTX | `-` | 38-38 |
| const | EXECUTOR_CTX | `-` | 39-39 |
| const | GEARS | `-` | 41-41 |
| const | AUTO_FLOOR_Q3 | `-` | 42-42 |
| const | AUTO_FLOOR_Q4 | `-` | 43-43 |
| const | ESCALATE_PATTERNS | `-` | 45-55 |
| const | _CASUAL_RE | `-` | 57-60 |
| function | classify_app_mode | `user_text: str, active_plan_status: str='idle', forced_mode: str \| None=None` | 63-74 |
| function | should_auto_caveman | `msgs: list[dict] \| None=None, ctx_limit: int=32768, tool_fail_streak: int=0, step_subturns: int=0, latched: bool=False` | 75-92 |
| function | resolve_step_model | `step_text: str, step_attempts: int, default_model: str, route_mode: str='auto', auto_floor: int=AUTO_FLOOR_Q3, step_subturns: int=1, tool_fail_streak: int=0, latched_caveman: bool=False` | 95-135 |
| function | resolve_model | `user_text: str, route_mode: str, last_tool_error: bool=False, stream_error: bool=False, auto_floor: int=AUTO_FLOOR_Q3, app_mode: str='normal', msgs: list[dict] \| None=None, ctx_limit: int=32768, tool_fail_streak: int=0, latched_caveman: bool=False` | 138-188 |
| function | handle_model_command | `cmd: str, route_mode: str, ttl: int=0` | 191-224 |
| function | count_tokens | `msgs: list[dict]` | 227-229 |
| function | clamp_gears | `max_ctx: int \| None=None` | 232-236 |
| function | pick_gear | `msgs: list[dict], app_mode: str='normal', max_ctx: int \| None=None` | 239-250 |
| function | fit_messages_to_budget | `msgs: list[dict], ctx_limit: int, max_tokens: int, margin: int=512` | 253-293 |
| function | trim_history | `msgs: list[dict], keep_recent: int=8, max_old_chars: int=40000` | 296-304 |

## gintools/tool_index.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | SKIP_DIRS | `-` | 7-7 |
| class | Symbol | `-` | 12-23 |
| method | line | `self` | 22-23 |
| function | _sig | `node` | 26-30 |
| function | _doc | `node` | 33-35 |
| function | _decos | `node` | 38-45 |
| function | _walk_file | `path, rel` | 48-66 |
| function | scan | `root` | 69-82 |
| const | ENTRY_NAMES | `-` | 85-85 |
| function | _entrypoints | `syms: dict` | 88-97 |
| function | _is_main_argv | `syms: dict` | 100-101 |
| function | render | `syms` | 104-134 |
| function | index_codebase | `root, out` | 137-143 |

## gintools/tools.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ALLOW | `-` | 19-19 |
| const | _CHAIN_OPS | `-` | 21-21 |
| const | _UNSAFE_SHELL_TOKENS | `-` | 22-22 |
| const | _SUBSHELL_TOKENS | `-` | 23-23 |
| const | _TOOL_LINE_VERB_RE | `-` | 24-24 |
| const | _TTY_STREAM | `-` | 26-26 |
| const | _TTY_OPEN_ATTEMPTED | `-` | 27-27 |
| function | _scan_unquoted | `cmd` | 29-56 |
| function | _has_chain_tokens | `cmd` | 59-63 |
| function | _has_subshell_tokens | `cmd` | 66-67 |
| function | _split_chain_segments | `cmd` | 70-85 |
| function | _normalize_rule | `cmd` | 88-92 |
| function | _load_allow_rules | `-` | 95-109 |
| function | _single_cmd_allowed | `cmd, rules` | 111-115 |
| function | _allowed | `cmd` | 118-128 |
| function | _get_gate_streams | `-` | 131-144 |
| function | close_gate_io | `-` | 147-155 |
| function | _read_gate_line | `prompt` | 158-170 |
| function | t_run_sudo | `cmd, password` | 172-188 |
| function | _run_gated | `cmd` | 191-237 |
| function | _is_multiline_or_heredoc | `cmd: str` | 239-241 |
| function | _run_multiline_script | `cmd: str, timeout: int=60` | 244-292 |
| function | t_run | `cmd` | 295-312 |
| function | _collect_until_end | `lines, start_idx` | 315-321 |
| const | _BLOCK_OPENERS | `-` | 324-324 |
| function | _normalize_lines | `lines` | 326-350 |
| function | _end_index | `lines, start` | 352-356 |
| const | PLAN_EXECUTING | `-` | 359-359 |
| const | PLAN_HANDLER | `-` | 360-360 |
| function | set_plan_executing | `active: bool` | 362-364 |
| function | set_plan_handler | `fn` | 366-368 |
| function | _t_plan | `goal: str` | 370-378 |
| function | _clean_single_tool_arg | `arg: str` | 380-384 |
| function | t_caveman | `arg` | 387-400 |
| function | _run_tool_line | `l` | 403-449 |
| function | dispatch | `reply` | 451-516 |

## gintools/vision.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | IMAGE_EXTS | `-` | 25-25 |
| const | DEFAULT_PROMPT | `-` | 26-26 |
| const | DEFAULT_LLAMA_URL | `-` | 27-27 |
| const | _VISION_MODEL_CACHE | `-` | 29-29 |
| function | _resolve_image_path | `raw_path` | 32-42 |
| function | _parse_see_arg | `arg` | 45-64 |
| function | _llama_server_ready_for_vision | `base_url: str` | 67-81 |
| function | _vision_max_side | `-` | 84-91 |
| function | _prepare_image_for_vision | `img_path: str` | 94-125 |
| function | _prepare_image_cli_fallback | `img_path: str` | 128-169 |
| function | _prepare_bytes_or_path | `img_path: str` | 172-182 |
| function | _cleanup_temp_image | `temp_img_path` | 185-190 |
| function | _see_via_llama_server | `img_path: str, prompt: str, base_url: str, model_id: str` | 193-233 |
| function | _pick_vision_model | `explicit_model=None` | 236-259 |
| function | t_see | `arg, model=None` | 262-316 |

## gintools/web.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BANNED_QUERY_TERMS | `-` | 13-18 |
| const | _WEB_CALLS_THIS_TURN | `-` | 20-20 |
| const | MAX_WEB_CALLS_PER_TURN | `-` | 21-21 |
| const | TOR_UA | `-` | 22-22 |
| const | Q | `-` | 24-24 |
| function | reset_web_budget | `-` | 27-29 |
| function | _check_query_safety | `q` | 32-42 |
| function | _classify_risk | `query` | 45-57 |
| function | _consume_web_budget | `-` | 60-64 |
| const | MAX_JSON_BYTES | `-` | 67-67 |
| function | _http_get_json | `url, headers=None, timeout=8` | 70-80 |
| function | _brave_search | `query, lang=None, max_results=5` | 83-111 |
| function | _format_search_results | `query, results` | 114-122 |
| function | _tor_opener | `-` | 125-138 |
| function | _dechunk | `body` | 141-158 |
| function | _rotate_tor_circuit | `-` | 160-177 |
| function | _ddg_search_tor | `query, max_results=5, rotate=False` | 180-306 |
| function | _format_tor_results | `query, results` | 307-315 |
| function | t_lookup | `arg` | 317-348 |
| function | t_web | `arg` | 351-401 |
| function | _resolve_book_file | `raw_path` | 404-416 |
| function | parse_book_filename | `path_or_name` | 419-451 |
| function | t_match_book | `arg` | 454-515 |
| const | DOWNLOADS_DIR | `-` | 518-518 |
| const | MAX_FETCH_BYTES | `-` | 519-519 |
| function | _validate_fetch_url | `raw_url` | 522-544 |
| function | _detect_doc_kind | `url_path, content_type` | 546-559 |
| function | _resolve_fetch_dest | `raw_dest, url_path, kind` | 562-576 |
| function | t_img | `arg` | 579-667 |
| function | t_fetch | `arg` | 670-738 |

## loop.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | StepInterrupted | `-` | 16-17 |
| const | KEEP_ALIVE | `-` | 64-64 |
| const | DEFAULT_LLAMA_URL | `-` | 65-65 |
| const | GINTOOLS_GBNF | `-` | 67-77 |
| function | _get_gbnf_grammar | `-` | 79-91 |
| function | _load_dotenv_file | `path: Path` | 93-121 |
| function | _load_env | `-` | 124-128 |
| function | _llama_server_online | `base_url: str` | 131-141 |
| function | _maybe_start_llama_server | `llama_url: str` | 144-190 |
| function | _switch_llama_tier_model | `llama_url: str, target_model: str, current_model_id: str` | 193-233 |
| function | _choose_backend | `llama_url: str` | 236-257 |
| function | _extract_thought | `part` | 260-268 |
| function | _stream_llama_server | `base_url: str, model_id: str, msgs: list[dict], max_tokens: int, show_thoughts: bool, on_first_token` | 271-335 |
| function | stream_reply | `model, msgs, gear, backend='ollama', llama_url=DEFAULT_LLAMA_URL, llama_model_id=QWEN4_LOCAL_ID, keep_alive=KEEP_ALIVE, show_thoughts=True` | 338-436 |
| const | _ANSI_ESCAPE_RE | `-` | 439-439 |
| const | _TOOL_CALL_TAG_RE | `-` | 440-440 |
| const | _TOOL_CALL_BLOCK_RE | `-` | 441-441 |
| const | _FUNC_RE | `-` | 442-442 |
| const | _PARAM_RE | `-` | 443-446 |
| const | _SHORTHAND_TOOL_RE | `-` | 447-450 |
| const | _TOOL_VERBS | `-` | 452-455 |
| function | _strip_control_chars | `text: str` | 458-459 |
| function | _sanitize_reply_for_dispatch | `reply: str` | 462-464 |
| function | _xml_tool_call_to_bracket | `match: re.Match` | 466-528 |
| const | _XML_JUNK_TAG_RE | `-` | 532-532 |
| function | _rescue_malformed_tool_call | `match: re.Match` | 535-557 |
| const | _BARE_FUNC_BLOCK_RE | `-` | 560-560 |
| function | _normalize_tool_syntax | `reply: str` | 563-592 |
| function | _has_tool_failure | `out: str \| None` | 594-601 |
| function | _parse_plan_steps | `raw_text: str` | 603-614 |
| function | _select_initial_model | `backend: str, llama_model_id: str` | 617-644 |
| const | SYSTEM | `-` | 647-689 |
| const | CASUAL_SYSTEM | `-` | 691-692 |
| const | EXECUTOR_SYSTEM | `-` | 694-709 |
| function | _extract_step_artifacts | `text: str` | 712-720 |
| function | _update_step_scratchpad | `plan: dict, step_id: int, summary_text: str` | 723-731 |
| function | _build_step_messages | `plan: dict, step: dict, error_hint: str=''` | 734-752 |
| function | _compact_step_subturns | `step_msgs: list[dict], keep_latest_results: int=1` | 755-771 |
| function | _wipe_and_reload_context | `query: str=''` | 774-777 |
| function | _run_write_memory_phase | `plan: dict, default_model: str, route_mode: str, auto_floor: int, backend: str, llama_url: str, llama_model_id: str` | 780-850 |
| function | _run_executor_loop | `plan: dict, default_model: str, route_mode: str, auto_floor: int, backend: str, llama_url: str, llama_model_id: str, show_thoughts: bool` | 853-1020 |
| const | MODEL | `-` | 1025-1025 |
| const | SYSTEM_BASE | `-` | 1027-1027 |
| const | GEAR_STEP_CAPS | `-` | 1032-1036 |
| const | _PREPLAN_MAX_CHARS | `-` | 1050-1050 |
| const | _PREPLAN_FILE_MAX_CHARS | `-` | 1051-1051 |
| const | _TEXT_EXTS | `-` | 1052-1055 |
| function | _build_preplan_context | `goal: str` | 1058-1119 |
| function | _tool_plan_handler | `goal: str` | 1122-1164 |
| function | _parse_socks_host_port | `raw_val: str` | 1175-1192 |
| function | _startup_health_check | `-` | 1194-1219 |

## scripts/bench_agent.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _REPO_ROOT | `-` | 18-18 |
| class | TaskResult | `-` | 32-42 |
| class | BenchTask | `-` | 46-51 |
| function | _run_py_check | `root: Path, code: str` | 54-65 |
| function | _setup_bugfix_refactor | `root: Path` | 69-107 |
| function | _grade_bugfix_refactor | `root: Path` | 110-123 |
| function | _setup_new_module | `root: Path` | 127-134 |
| function | _grade_new_module | `root: Path` | 137-154 |
| function | _setup_kv_feature | `root: Path` | 158-201 |
| function | _grade_kv_feature | `root: Path` | 204-224 |
| function | _setup_debug_ini | `root: Path` | 228-271 |
| function | _grade_debug_ini | `root: Path` | 274-286 |
| function | _setup_plan_and_build | `root: Path` | 290-291 |
| function | _grade_plan_and_build | `root: Path` | 294-301 |
| function | _detect_live_model | `base_url: str` | 319-329 |
| function | run_benchmark | `tasks: list[BenchTask], *, verbose: bool=False` | 332-434 |
| function | verify_fixtures_dry_run | `tasks: list[BenchTask]` | 437-451 |
| function | main | `argv: list[str] \| None=None` | 454-485 |

## scripts/bench_power.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | REPO_ROOT | `-` | 22-22 |
| const | _PROMPT_EVAL_RE | `-` | 32-34 |
| const | _EVAL_RE | `-` | 35-37 |
| const | _DRAFT_RE | `-` | 38-38 |
| const | _GINTOOLS_RE | `-` | 39-39 |
| class | PowerSensors | `-` | 52-55 |
| class | PowerSummary | `-` | 59-66 |
| class | BenchRecord | `-` | 70-93 |
| function | find_power_sensors | `-` | 96-122 |
| function | _read_gpu_watts | `sensors: PowerSensors` | 125-145 |
| function | _read_rapl_uj | `sensors: PowerSensors` | 148-154 |
| class | PowerSampler | `-` | 157-218 |
| method | __init__ | `self, sensors: PowerSensors \| None=None, interval_s: float=0.1` | 160-169 |
| method | start | `self` | 171-180 |
| method | _loop | `self` | 182-186 |
| method | stop | `self` | 188-218 |
| function | parse_llama_log_timings | `log_slice: str` | 221-247 |
| function | _read_tail_from | `path: Path, offset: int` | 250-257 |
| function | _dry_run_chat | `_msgs: list[dict[str, Any]], _decision: Any` | 260-262 |
| function | run_power_benchmark | `*, modes: list[str], workloads: list[str], tier_cmd: str='/caveman', spec_mode: str='ngram', interval_s: float=0.1, dry_run: bool=False, sensors: PowerSensors \| None=None, on_record: Callable[[BenchRecord], None] \| None=None, on_status: Callable[[str], None] \| None=None` | 273-389 |
| function | format_row | `r: BenchRecord` | 392-403 |
| function | format_header | `-` | 406-411 |
| function | format_report | `records: list[BenchRecord]` | 414-418 |
| function | main | `argv: list[str] \| None=None` | 421-458 |

## scripts/doctor.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ROOT_DIR | `-` | 15-15 |
| function | _extract_model_path | `argv: list[str]` | 25-31 |
| function | _check_http_health | `url: str, timeout: float=1.5` | 34-49 |
| function | collect_doctor_checks | `cfg: GinConfig \| None=None, *, check_server: bool=True` | 52-228 |
| function | format_doctor_report | `core_ok: bool, items: list[tuple[str, str, str]]` | 231-237 |
| function | main | `argv: list[str] \| None=None` | 240-247 |

## scripts/hunyuan3d_cli.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _resolve_repo_dir | `explicit: str=''` | 22-29 |
| function | _install_runtime_shims | `-` | 32-126 |
| function | _decimate_mesh_obj | `mesh_path: str, remesh_path: str, target_count: int=40000` | 129-156 |
| function | _offload_unused_paint_models | `paint_pipe` | 159-183 |
| function | _wrap_module_offload | `mod, target_device` | 186-200 |
| const | _BLENDER_CONVERT_EXPR | `-` | 203-238 |
| function | _export_textured_obj_to_target | `obj_path: Path, out_path: Path, blender_bin: str \| None` | 241-275 |
| function | main | `argv: list[str] \| None=None` | 278-388 |

## scripts/init_env.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ROOT_DIR | `-` | 13-13 |
| function | parse_env_values | `raw_text: str` | 20-29 |
| function | upsert_env_text | `raw_text: str, updates: dict[str, str]` | 32-59 |
| function | _probe_http | `url: str, timeout: float=0.35` | 62-77 |
| function | _find_binary | `name: str, extra_paths: tuple[Path, ...]` | 80-87 |
| function | _scan_ggufs | `search_roots: tuple[Path, ...]` | 90-114 |
| function | _find_first_file | `search_roots: tuple[Path, ...], filename: str` | 117-127 |
| function | discover_local_stack | `*, home_dir: Path \| None=None, root_dir: Path \| None=None, probe_network: bool=True` | 130-281 |
| function | run_auto_setup | `env_path: Path, example_path: Path, *, refresh: bool=False, probe_network: bool=True` | 284-322 |
| function | _ask | `label: str, default: str` | 325-328 |
| function | run_wizard | `env_path: Path, example_path: Path, *, configure: bool=False, defaults: bool=False, auto: bool=False, refresh: bool=False` | 331-444 |
| function | main | `argv: list[str] \| None=None` | 447-464 |

## scripts/migrate_memory.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | BASE_DIR | `-` | 6-6 |
| const | MEM_PATH | `-` | 7-7 |
| const | STATE_PATH | `-` | 8-8 |
| const | DB_PATH | `-` | 9-9 |
| function | init_db | `conn` | 12-55 |
| function | add_memory | `conn, kind, scope, key_text, content` | 58-70 |
| function | parse_markdown_lines | `path` | 73-90 |
| function | migrate | `-` | 93-142 |

## scripts/model_setup.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ROOT | `-` | 17-17 |
| const | _SPLIT_RE | `-` | 25-25 |
| function | _match_quant_group | `gguf_paths: list[str], preferred_quants: tuple[str, ...]` | 28-48 |
| function | resolve_hf_gguf_files | `repo_id: str, preferred_quants: tuple[str, ...]=('Q4_K_M', 'IQ4_XS'), *, timeout: float=15.0` | 51-74 |
| function | _is_valid_gguf | `path: Path` | 77-84 |
| function | download_hf_files | `repo_id: str, rel_paths: list[str], dest_dir: Path, *, log_fn=print` | 87-129 |
| function | build_env_updates_for_model | `model_path: Path, profile: AutoModelProfile` | 132-176 |
| function | run_auto_model_setup | `*, need: str='coding', env_path: Path \| None=None, models_dir: Path \| None=None, dry_run: bool=False, log_fn=print` | 179-220 |
| function | main | `argv: list[str] \| None=None` | 223-230 |

## scripts/privacy_wizard.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ROOT | `-` | 16-16 |
| const | WHISPER_BASE_URL | `-` | 37-37 |
| function | _prompt | `text: str, default: str=''` | 40-46 |
| function | _check_monero_sync_line | `-` | 49-60 |
| function | _download_whisper_base | `dest: Path, *, require_vpn: str='off'` | 63-100 |
| function | _ensure_python_whisper_fallback | `wh_bin: str \| None, model_path: str` | 103-117 |
| function | main | `argv: list[str] \| None=None` | 120-233 |

## scripts/vault_wizard.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ROOT | `-` | 15-15 |
| function | _prompt | `text: str, default: str=''` | 32-38 |
| function | _prompt_secret | `text: str` | 41-48 |
| function | _gh_authenticated_user | `-` | 51-64 |
| function | ensure_vault_ssh_key | `*, ssh_dir: Path \| None=None, git_host: str='github.com', alias: str='gin-vault'` | 67-120 |
| function | _setup_git_remote_interactive | `-` | 123-174 |
| function | main | `argv: list[str] \| None=None` | 177-263 |

## tests/_test_escalate.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | P | `-` | 7-7 |
| function | hit | `t` | 10-11 |

## tests/_test_modules.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | test_routing | `-` | 7-30 |
| function | test_memory_and_tools | `-` | 33-55 |
| function | test_fetch_validation | `-` | 58-99 |
| function | test_speak_validation | `-` | 109-113 |
| function | test_select_voice_model_auto | `-` | 116-136 |
| function | test_inventory_and_notes | `-` | 139-166 |
| function | test_vision_validation | `-` | 169-189 |

## tests/test_gintools_unit.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestRouting | `-` | 9-28 |
| method | test_ttl_clamping_and_command | `self` | 10-19 |
| method | test_escalation_and_gear_selection | `self` | 21-28 |
| class | TestWebSafetyAndParsing | `-` | 31-52 |
| method | test_query_safety_word_boundaries | `self` | 32-47 |
| method | test_parse_book_filename | `self` | 49-52 |
| class | TestFilesAndStores | `-` | 55-81 |
| method | test_write_edit_append_read_utf8 | `self` | 56-65 |
| method | test_notes_and_inventory_isolated_db | `self` | 67-81 |
| class | TestVisionAndAudioHelpers | `-` | 84-103 |
| method | test_see_arg_unclosed_quote | `self` | 85-88 |
| method | test_audio_env_override_and_speak_text | `self` | 90-103 |

## tests/test_v2_async_io.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestApprovalQueueAndWorker | `-` | 26-107 |
| method | test_approval_queue_resolve_timeout_and_cancel | `self` | 27-69 |
| method | test_task_worker_serializes_jobs_and_cancels | `self` | 71-107 |
| class | TestAsyncTerminal | `-` | 110-211 |
| method | test_feed_text_editing_history_completion_and_pasted_plan | `self` | 111-166 |
| method | test_pinned_bottom_dock_scroll_region_and_clipping | `self` | 168-211 |
| class | TestPolicyAdaptersAndWake | `-` | 214-283 |
| method | test_autonomous_bash_c_allows_safe_chains_and_rejects_risky | `self` | 215-239 |
| method | test_make_tool_fn_uses_log_fn_without_raw_stdout | `self` | 241-251 |
| method | test_wake_control_interrupts_sleeping_heartbeat_immediately | `self` | 253-283 |
| class | TestReplAsyncDispatch | `-` | 286-571 |
| method | test_nonblocking_status_cancel_and_approval_during_background_exec | `self` | 287-364 |
| method | test_heartbeat_start_uses_isolated_daemon_when_async_term_active | `self` | 366-397 |
| method | test_chat_stream_filter_suppresses_xml_and_tool_blocks_unless_verbose | `self` | 399-467 |
| method | test_resize_clears_screen_rewraps_feed_and_handles_viewer_and_tiny_panes | `self` | 469-571 |

## tests/test_v2_brownfield.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestUndoSnapshotsAndJsonSyntax | `-` | 26-99 |
| method | test_undo_batch_restores_modified_and_deletes_created_files | `self` | 27-57 |
| method | test_cli_undo_command_and_json_syntax_feedback | `self` | 59-99 |
| class | TestGitAwareMultiLangRepoMap | `-` | 102-140 |
| method | test_multi_language_and_git_query_ranking_in_state_card | `self` | 103-140 |
| class | TestWorktreeSandbox | `-` | 143-197 |
| method | test_worktree_isolates_edits_until_apply_and_auto_cleans_on_drop | `self` | 144-197 |
| class | TestBwrapSandboxAndRuffLint | `-` | 200-265 |
| method | test_build_bwrap_argv_and_sandbox_cli_toggle | `self` | 201-252 |
| method | test_optional_ruff_lint_warning_on_py_write | `self` | 254-265 |
| class | TestRuntimeConfigAndWizard | `-` | 268-345 |
| method | test_runtime_config_precedence_defaults_and_custom_prompts | `self` | 269-322 |
| method | test_init_env_upsert_preserves_secrets_and_comments | `self` | 324-345 |
| class | TestPortabilityAndServerAdoption | `-` | 348-361 |
| method | test_default_model_paths_expand_user_home_and_adopt_running_server | `self` | 349-361 |
| class | TestDynamicMoeOffload | `-` | 364-729 |
| method | _write_minimal_gguf | `path: Path, block_count: int=40` | 366-372 |
| method | test_gguf_header_and_split_shard_sum | `self` | 374-385 |
| method | test_compute_n_cpu_moe_modes_and_flag_rewriting | `self` | 387-476 |
| method | test_server_manager_applies_prefer_after_stop_and_cli_prefer_command | `self` | 478-572 |
| method | test_spec_mode_flags_server_reload_and_cli_command | `self` | 574-650 |
| method | test_port_conflict_clears_orphan_or_adopts_same_default | `self` | 652-692 |
| method | test_chat_client_reloads_server_when_prefer_or_spec_changes_on_same_tier | `self` | 694-729 |
| class | TestPowerBenchmark | `-` | 732-795 |
| method | test_power_sampler_and_log_timing_parser | `self` | 733-769 |
| method | test_bench_power_dry_run_and_report_formatting | `self` | 771-795 |
| class | TestContextGraphAndTargetedTests | `-` | 798-1953 |
| method | test_symbol_map_content_and_import_graph_ranking | `self` | 799-821 |
| method | test_discover_related_tests_and_state_card_affected_tests | `self` | 823-856 |
| method | test_executor_affected_test_hints_and_auto_test_verification | `self` | 858-928 |
| method | test_symbol_line_ranges_and_read_sym_tool | `self` | 930-985 |
| method | test_run_targeted_tests_pytest_detection_and_fallback | `self` | 987-1013 |
| method | test_traceback_auto_snippets_and_executor_injection | `self` | 1015-1093 |
| method | test_cli_auto_test_command_and_help_listing | `self` | 1095-1118 |
| method | test_multi_hunk_atomic_edit | `self` | 1120-1153 |
| method | test_prune_filler_plan_steps_on_brownfield | `self` | 1155-1176 |
| method | test_output_shows_test_failure_and_chained_smoke_recovery | `self` | 1178-1219 |
| method | test_worktree_apply_skips_scratch_smoke_files | `self` | 1221-1247 |
| method | test_find_symbol_refs_and_duplicate_def_guard | `self` | 1249-1298 |
| method | test_polyglot_import_graph_and_related_test_discovery | `self` | 1300-1345 |
| method | test_polyglot_compiler_error_snippets | `self` | 1347-1364 |
| method | test_doctor_preflight_checks_and_formatting | `self` | 1366-1376 |
| method | test_asset_vram_yield_and_restore | `self` | 1378-1383 |
| method | _asset_vram_yield_and_restore | `self, yield_server_vram` | 1385-1403 |
| method | test_gen_img_templated_cmd_and_vram_yield | `self` | 1405-1438 |
| method | test_gen_3d_blender_cli_argv_and_xml_dispatch | `self` | 1440-1473 |
| method | test_gen_3d_text_to_image_to_hunyuan_and_explicit_blender_bypass | `self` | 1475-1560 |
| method | test_harmonized_env_aliases_and_auto_discovery_onboarding | `self` | 1562-1628 |
| method | test_lazy_slash_shortcuts_img_3d_open_doctor | `self` | 1630-1670 |
| method | test_permanent_settings_persistence_and_session_roundtrip | `self` | 1672-1740 |
| method | test_yazi_style_image_preview_protocols_and_slash_cmd | `self` | 1742-1814 |
| method | test_agent_native_preview_tool_and_intuitive_model_commands | `self` | 1816-1887 |
| method | test_v5_tool_registry_palette_png_clamping_and_external_ux | `self` | 1889-1953 |

## tests/test_v2_eval.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _REPO_ROOT | `-` | 19-19 |
| class | TestNativeThreadSafeFsOps | `-` | 31-93 |
| method | test_concurrent_fs_ops_across_cwds_preserve_process_cwd | `self` | 32-59 |
| method | test_native_edit_indent_rescue_ambiguity_and_line_hints | `self` | 61-93 |
| class | TestRealisticMultiTurnEval | `-` | 96-261 |
| method | test_end_to_end_bugfix_workflow_with_edit_recovery_and_verification | `self` | 97-186 |
| method | test_planner_prompt_receives_workspace_snapshot | `self` | 188-218 |
| method | test_workspace_symbol_map_injected_in_state_card | `self` | 220-261 |
| class | TestNativeStructuredToolCalling | `-` | 264-482 |
| method | test_stream_delta_tool_calls_assembly_and_execution | `self` | 265-364 |
| method | test_executor_passes_use_tools_until_wrap_up | `self` | 366-388 |
| method | test_chat_tool_profile_and_web_note_tool_calls | `self` | 390-482 |
| function | _run_live_eval | `-` | 485-543 |

## tests/test_v2_fixes.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestCwdAndCd | `-` | 19-104 |
| method | test_default_cwd_and_state_card | `self` | 20-30 |
| method | test_cd_tool_and_shell_cwd_execution | `self` | 32-71 |
| method | test_cli_cwd_command | `self` | 73-104 |
| class | TestXmlNormalization | `-` | 107-149 |
| method | test_function_parameter_variants | `self` | 108-149 |
| class | TestExecutorStrictCompletion | `-` | 152-949 |
| method | test_unexecuted_tool_call_retries_and_does_not_mark_done | `self` | 153-184 |
| method | test_code_step_cannot_complete_on_prose_alone_then_succeeds_with_tool | `self` | 186-241 |
| method | test_inline_backticks_web_aliases_and_unclosed_write_boundary | `self` | 243-949 |

## tests/test_v2_harness_v6.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestAgentsMdAndHooks | `-` | 29-128 |
| method | test_project_instructions_discovery_walks_to_git_root_and_injects_state_card | `self` | 30-52 |
| method | test_generate_plan_spec_includes_project_instructions | `self` | 54-72 |
| method | test_pre_and_post_tool_use_hooks_enforced_in_make_tool_fn | `self` | 74-128 |
| class | TestLspAndWebSemantics | `-` | 131-234 |
| method | test_web_crossfile_semantics_catches_dom_id_and_export_mismatch | `self` | 132-185 |
| method | test_lsp_stdio_framing_and_publish_diagnostics | `self` | 187-234 |
| class | TestXsScout | `-` | 237-318 |
| method | test_execute_readonly_scout_tools_blocks_writes_and_runs | `self` | 238-250 |
| method | test_run_read_only_scout_llm_and_deterministic_and_executor_injection | `self` | 252-318 |

## tests/test_v2_heartbeat_ui.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestEventBus | `-` | 20-41 |
| method | test_emit_tail_and_rotation | `self` | 21-41 |
| class | TestDynamicHeartbeat | `-` | 44-212 |
| method | test_dynamic_interval_modes | `self` | 45-72 |
| method | test_auto_replan_once_then_skip_independent_step | `self` | 74-143 |
| method | test_heartbeat_md_checklist_promotion_and_checkoff | `self` | 145-173 |
| method | test_server_cooldown_and_control_stop | `self` | 175-212 |
| class | TestRichTUIAndCliCommands | `-` | 215-313 |
| method | test_rich_dashboard_renders_cleanly_and_cli_heartbeat_commands | `self` | 216-265 |
| method | test_big_plan_windowing_activity_history_and_watch_navigation | `self` | 267-313 |

## tests/test_v2_leverage.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestDiagnosticAndWorkspaceBootstrap | `-` | 22-78 |
| method | test_middle_traceback_preserved_in_bounded_raw_output | `self` | 23-47 |
| method | test_workspace_snapshot_populated_until_real_state_map_exists | `self` | 49-78 |
| class | TestPolicyAndAdapterErgonomics | `-` | 81-114 |
| method | test_autonomous_sed_readonly_and_tee_tmp_policy | `self` | 82-92 |
| method | test_tool_fn_deduplicates_and_caps_runaway_burst | `self` | 94-114 |
| class | TestExecutorLoopGuard | `-` | 117-157 |
| method | test_executor_repeat_failure_hint_and_escalation | `self` | 118-157 |
| class | TestEnvModelsSmartEditAndSlotLock | `-` | 160-259 |
| method | test_env_tier_model_overrides_and_resolve | `self` | 161-179 |
| method | test_smart_edit_whitespace_rescue_and_nearest_lines_hint | `self` | 181-229 |
| method | test_foreground_slot_lock_defers_headless_heartbeat_tick | `self` | 231-259 |

## tests/test_v2_lsp_client.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | FAKE_SERVER | `-` | 20-96 |
| function | _wait_dead | `client: LspClient, limit: float=5.0` | 99-102 |
| class | LspClientTests | `-` | 105-275 |
| method | setUp | `self` | 106-115 |
| method | tearDown | `self` | 117-119 |
| method | _client | `self, **kwargs` | 121-122 |
| method | test_client_start_is_idempotent_and_warm | `self` | 124-137 |
| method | test_request_and_notify_roundtrip | `self` | 139-149 |
| method | test_open_sync_symbols_references_and_diagnostics | `self` | 151-179 |
| method | test_request_timeout_and_restart_after_close | `self` | 181-202 |
| method | test_key_normalization_and_missing_binary | `self` | 204-215 |
| method | test_pool_reuse_concurrency_idle_eviction_and_shutdown | `self` | 217-257 |
| method | test_pool_missing_or_failing_server_returns_none_and_diagnose_uses_pool | `self` | 259-275 |

## tests/test_v2_native_standalone.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | ROOT | `-` | 15-15 |
| class | _FakeHttpResponse | `-` | 23-35 |
| method | __init__ | `self, data: bytes, headers: dict[str, str] \| None=None` | 24-26 |
| method | read | `self, n: int=-1` | 28-29 |
| method | __enter__ | `self` | 31-32 |
| method | __exit__ | `self, *args: object` | 34-35 |
| class | TestNativeStandaloneModules | `-` | 38-189 |
| method | test_memory_ops_remember_recall_forget_and_patterns | `self` | 39-77 |
| method | test_store_ops_notes_and_inventory_crud | `self` | 79-102 |
| method | test_native_shell_and_epub_reader_without_legacy_gintools | `self` | 104-140 |
| method | test_media_vision_and_web_enrichment_mdn_and_wiki_summary | `self` | 142-189 |

## tests/test_v2_online_swarm_ux.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | OnlineAndPrivacyTests | `-` | 39-199 |
| method | test_resolve_remote_target_offline_hybrid_online | `self` | 40-51 |
| method | test_sanitize_messages_redacts_secrets_and_strips_long_term_memories | `self` | 53-79 |
| method | test_should_strip_remote_memories_allows_tee_by_default | `self` | 81-85 |
| method | test_native_remember_never_stores_raw_api_keys | `self` | 87-96 |
| method | test_verify_vpn_guard_mullvad_fail_closed | `self` | 98-107 |
| method | test_verify_vpn_guard_tor_socks5_handshake | `self` | 109-130 |
| method | test_make_chat_fn_hybrid_routes_xl_remote_without_touching_local_server | `self` | 132-184 |
| method | test_sanitize_settings_persists_online_keys | `self` | 186-199 |
| class | SwarmTelemetryAndUiTests | `-` | 202-275 |
| method | test_swarm_telemetry_tracks_per_agent_mean_tps | `self` | 203-217 |
| method | test_status_bars_replace_hourglass_and_show_swarm_counts | `self` | 219-249 |
| method | test_race_remote_concurrent_skips_local_vram_throttle | `self` | 251-275 |
| class | PathLinesAndVoiceTests | `-` | 278-730 |
| method | test_parse_path_and_lines_variants | `self` | 279-283 |
| method | test_preview_and_view_accept_at_file_and_line_slice | `self` | 285-310 |
| method | test_async_term_set_prompt_buffer_and_voice_streaming | `self` | 312-350 |
| method | test_whisper_cli_flags_and_lib_fallback | `self` | 352-370 |
| method | test_privacy_wizard_imports_cleanly | `self` | 372-376 |
| method | test_remote_model_autocomplete_and_budget_sizing | `self` | 378-396 |
| method | test_online_mode_hud_hides_gpu_and_shows_budget | `self` | 398-422 |
| method | test_async_term_preserves_image_previews_in_replay | `self` | 424-432 |
| method | test_unknown_slash_typo_does_not_call_llm_and_hw_suggest | `self` | 434-470 |
| method | test_global_setup_flags_and_in_chat_online_key_and_voice_setup | `self` | 472-500 |
| method | test_auto_model_profile_selection_across_hardware | `self` | 502-522 |
| method | test_model_setup_resolves_quant_and_writes_env | `self` | 524-584 |
| method | test_setup_models_cli_flag_parses | `self` | 586-609 |
| method | test_soft_nighttime_vad_and_voice_mic_selection | `self` | 611-673 |
| method | test_remote_see_and_remote_gen_img_vpn_guarded | `self` | 675-730 |
| class | VaultE2EESyncTests | `-` | 733-1270 |
| method | test_vault_crypto_seal_unlock_and_tamper_rejection | `self` | 734-768 |
| method | test_vault_additive_merge_and_git_sync | `self` | 770-844 |
| method | test_vault_settings_and_slash_commands | `self` | 846-881 |
| method | test_vault_wizard_ssh_key_and_non_interactive_setup | `self` | 883-915 |
| method | test_online_token_savers_prefix_cache_zero_token_scout_and_no_cascade | `self` | 917-990 |
| method | test_mullvad_relay_rotation_and_stall_recovery | `self` | 992-1071 |
| method | test_termux_phone_vpn_clipboard_voice_and_tts | `self` | 1073-1101 |
| method | test_audit_fixes_kokoro_auto_fr_openverse_fallback_and_snap_retry | `self` | 1103-1170 |
| method | test_context_cost_and_pin_add_drop_commands | `self` | 1172-1244 |
| method | test_online_models_handles_timeout_gracefully | `self` | 1246-1270 |

## tests/test_v2_overnight.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestUnattendedExecLoop | `-` | 18-139 |
| method | _make_session | `self, tmp_dir: Path, chat_fn, tool_fn=None, *, max_step_attempts: int=2, max_subturns: int=4` | 19-40 |
| method | test_exec_loop_completes_plan_and_writes_summary | `self` | 42-63 |
| method | test_circuit_breaker_stops_after_consecutive_failures_on_same_step | `self` | 65-90 |
| method | test_exec_loop_respects_max_cycles_cap | `self` | 92-111 |
| method | test_exec_loop_handles_keyboard_interrupt_cleanly | `self` | 113-139 |
| class | TestCleanCliFormatting | `-` | 142-414 |
| method | test_thoughts_and_routing_suppressed_by_default_and_togglable | `self` | 143-194 |
| method | test_status_markers_and_bounded_preview | `self` | 196-206 |
| method | test_granular_plan_parsing_and_exec_loop_auto_splits_blocked_step | `self` | 208-256 |
| method | test_recursive_proactive_decomposition_tree_rollup_and_depth_cap | `self` | 258-414 |

## tests/test_v2_repomap.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _write | `root: Path, rel: str, body: str` | 13-17 |
| class | RepoMapTempDir | `-` | 20-30 |
| method | setUp | `self` | 21-26 |
| method | _teardown | `self` | 28-30 |
| class | TestBuildRepoMapBasics | `-` | 33-54 |
| method | test_empty_and_invalid_inputs_return_empty_string | `self` | 34-38 |
| method | test_empty_workspace_returns_empty | `self` | 40-41 |
| method | test_lists_python_files_without_tests_noise | `self` | 43-49 |
| method | test_accepts_pathlib_and_relative_paths | `self` | 51-54 |
| class | TestImportGraphRanking | `-` | 57-94 |
| method | test_imported_module_outranks_leaf_consumer | `self` | 58-68 |
| method | test_git_changed_file_gets_ranking_bonus | `self` | 70-78 |
| method | test_query_terms_promote_matching_paths | `self` | 80-86 |
| method | test_token_budget_truncates_output | `self` | 88-94 |
| class | TestScoutRepoMapWiring | `-` | 97-103 |
| method | test_scout_imports_build_repo_map | `self` | 98-99 |
| method | test_scout_system_prompt_mentions_repo_map | `self` | 101-103 |

## tests/test_v2_smoke_fixes.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | TestAutonomousPolicyEnhancements | `-` | 19-60 |
| method | test_fd_redirection_and_dev_checks_in_autonomous | `self` | 20-60 |
| class | TestAdaptersSanitizationAndLs | `-` | 63-119 |
| method | test_stray_tool_tag_stripped_and_ls_flags_normalized | `self` | 64-84 |
| method | test_suppress_stream_silences_tokens | `self` | 86-119 |
| class | TestExecutorWrapUpAndConditionalSteps | `-` | 122-196 |
| method | test_conditional_step_does_not_force_redundant_tool_call | `self` | 123-137 |
| method | test_has_tool_failure_handles_exit_code_zero_accurately | `self` | 139-145 |
| method | test_state_card_retains_richer_prior_step_summary | `self` | 147-153 |
| method | test_wrap_up_synthesis_completes_after_last_subturn_tool_and_edit_hint | `self` | 155-196 |
| class | TestCliPastedPlanAndExecQuietOutput | `-` | 199-357 |
| method | test_pasted_multiline_plan_saves_steps_directly_and_exec_shows_tool_previews | `self` | 200-249 |
| method | test_final_step_active_subturns_allow_tools_and_checkpoint_tracks_artifacts | `self` | 251-357 |

## tests/test_v2_swarm_v7.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _init_git_repo | `root: Path` | 25-31 |
| class | TestParallelSlotsAndReflexion | `-` | 34-108 |
| method | test_parallel_flags_server_command_and_temperature_forwarding | `self` | 35-73 |
| method | test_reflexion_lesson_recording_and_auto_load | `self` | 75-108 |
| class | TestSwarmWavesAndBestOfN | `-` | 111-322 |
| method | test_plan_step_waves_groups_disjoint_files_and_keeps_barriers | `self` | 112-120 |
| method | test_run_swarm_waves_executes_disjoint_soldiers_and_merges_cleanly | `self` | 122-166 |
| method | test_best_of_n_race_picks_verified_winner_and_discards_failing_soldier | `self` | 168-221 |
| method | test_cli_swarm_commands_status_and_waves | `self` | 223-252 |
| method | test_lazy_ux_non_git_swarm_and_do_go_w_shortcuts | `self` | 254-322 |
| class | TestDynamicResourcesAndAutonomousSwarmTool | `-` | 325-475 |
| method | test_dynamic_resource_allocator_scales_with_live_pressure | `self` | 326-377 |
| method | test_native_swarm_tool_dispatch_and_recursion_guard | `self` | 379-432 |
| method | test_auto_swarm_rescue_recovers_blocked_linear_step | `self` | 434-475 |

## tests/test_v2_ui_web.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| class | _FakeHttpResponse | `-` | 32-44 |
| method | __init__ | `self, body: bytes, *, content_type: str='application/json'` | 33-35 |
| method | read | `self, n: int=-1` | 37-38 |
| method | __enter__ | `self` | 40-41 |
| method | __exit__ | `self, *args` | 43-44 |
| class | TestV2WebOps | `-` | 47-346 |
| method | setUp | `self` | 48-49 |
| method | test_extract_readable_html_skips_long_head_scripts_and_keeps_article | `self` | 51-64 |
| method | test_validate_public_url_blocks_private_and_dns_rebound_ips | `self` | 66-85 |
| method | test_web_pypi_wiki_gh_and_antibot_status_handling | `self` | 87-142 |
| method | test_fetch_tool_saves_relative_to_cwd_with_clean_html_preview | `self` | 144-167 |
| method | test_tor_socks5_routing_strict_mode_and_no_local_dns_leak | `self` | 169-209 |
| method | test_free_keyless_search_ddg_so_arxiv_and_combined_pipeline | `self` | 211-300 |
| method | test_privacy_tiered_routing_pii_direct_vs_general_tor | `self` | 302-346 |
| class | TestV2UIPolish | `-` | 349-590 |
| method | test_status_divider_and_ansi_prompt_cursor_column | `self` | 350-369 |
| method | test_cancel_tab_completion_and_grouped_help_panel | `self` | 371-403 |
| method | test_write_above_prompt_preserves_brackets_and_dock_disables_wrap | `self` | 405-424 |
| method | test_general_query_skips_stackoverflow_and_cascade_uses_one_budget | `self` | 426-451 |
| method | test_tab_completer_handles_trailing_spaces_without_unpack_error | `self` | 453-473 |
| method | test_live_tps_streaming_and_responsive_terminal_scaling | `self` | 475-590 |

## tests/test_v2_v5_features.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| function | _write_test_png | `path: Path, w: int=4, h: int=4` | 26-32 |
| class | TestSessionsCompactionAndAttachments | `-` | 35-105 |
| method | test_session_store_compact_history_and_resume | `self` | 36-77 |
| method | test_inline_at_file_and_image_attachments | `self` | 79-105 |
| class | TestDiffCommitCacheAndCritic | `-` | 108-169 |
| method | test_diff_and_commit_commands_in_git_repo | `self` | 109-137 |
| method | test_symbol_cache_reuse_static_lint_and_diff_critic | `self` | 139-169 |
| class | TestMcpStdioBridgeAndVoiceStt | `-` | 172-268 |
| method | test_stdio_mcp_client_live_echo_and_tool_dispatch | `self` | 173-214 |
| method | test_voice_slash_command_transcribes_and_routes | `self` | 216-234 |
| method | test_voice_vad_auto_stops_on_trailing_silence | `self` | 236-268 |
| class | TestVimShortcutsAndGranularSettings | `-` | 271-1117 |
| method | test_vim_modal_editing_leader_shortcuts_and_bracketed_paste | `self` | 272-315 |
| method | test_granular_settings_shortcuts_and_live_propagation | `self` | 317-375 |
| method | test_config_precedence_extra_tools_split_and_ux_cleanups | `self` | 377-416 |
| method | test_command_registry_help_brackets_tab_completion_and_resume_help | `self` | 418-468 |
| method | test_static_ui_indicators_and_live_asset_stage_progress | `self` | 470-570 |
| method | test_space_leader_alt_v_path_completion_pinned_header_and_visual_at_quote | `self` | 572-665 |
| method | test_3d_hq_flags_and_auto_critique | `self` | 667-709 |
| method | test_planner_bold_and_heading_step_parsing | `self` | 711-723 |
| method | test_3d_subcommands_and_concept_prompt_pbr | `self` | 725-738 |
| method | test_run_shell_native_does_not_hang_on_background_child | `self` | 740-748 |
| method | test_planner_prompt_has_webgl_visual_defaults | `self` | 750-756 |
| method | test_grep_bre_alternation_and_read_start_end_forms | `self` | 758-775 |
| method | test_cli_prompt_flag_and_native_snap_dispatch | `self` | 777-811 |
| method | test_deadline_polish_loop_and_exec_options | `self` | 813-888 |
| method | test_anim_glb_dispatch_gen3d_anim_option_and_autocomplete | `self` | 890-933 |
| method | test_web_visual_gate_enforces_snap_on_final_step_and_plan_helper | `self` | 935-996 |
| method | test_single_file_comma_rich_step_stays_atomic_and_replan_caps_two | `self` | 998-1117 |

## ui/async_term.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _ANSI_SGR_RE | `-` | 34-34 |
| const | _ANSI_ALL_RE | `-` | 35-35 |
| function | _copy_to_system_clipboard | `text: str, raw_write: Callable[[str], None] \| None=None` | 38-66 |
| function | _visible_len | `text: str` | 69-70 |
| function | _clip_plain_text | `text: str, max_cols: int` | 73-81 |
| function | default_slash_completer | `line_before_cursor: str, *, cwd: str \| None=None` | 84-86 |
| class | AsyncTerminal | `-` | 105-1375 |
| method | __init__ | `self, *, in_stream: Any=None, out_stream: Any=None, console: Console \| None=None, prompt_fn: Callable[[], str] \| None=None, status_line_fn: Callable[[], str] \| None=None, header_line_fn: Callable[[], str] \| None=None, completer_fn: Callable[[str], list[str]] \| None=None, cwd_fn: Callable[[], str] \| None=None, history_path: str \| os.PathLike[str]=DEFAULT_HISTORY_PATH, max_history: int=500, keymap: str='standard', on_resize_fn: Callable[[int, int], None] \| None=None` | 108-180 |
| method | is_tty | `self` | 183-193 |
| method | current_buffer | `self` | 196-198 |
| method | cursor_pos | `self` | 201-203 |
| method | _load_history | `self` | 205-213 |
| method | save_history | `self` | 215-223 |
| method | _get_term_size | `self` | 225-233 |
| method | _handle_sigwinch | `self, _signum: int, _frame: Any` | 235-236 |
| method | scrollback_lines | `self` | 239-241 |
| method | get_feed_slice | `self, start: int \| None=None, end: int \| None=None` | 243-251 |
| method | _active_view_lines_locked | `self` | 253-254 |
| method | _active_view_source_locked | `self` | 256-257 |
| method | _record_feed_item_locked | `self, item: Any, *, style: str \| None=None` | 259-269 |
| method | _render_replay_lines_locked | `self, cols: int` | 271-304 |
| method | _replay_feed_locked | `self` | 306-328 |
| method | clear_feed | `self` | 330-338 |
| method | _setup_dock_locked | `self, *, clear_screen: bool` | 340-384 |
| method | _sync_resize_locked | `self` | 386-392 |
| method | enter | `self` | 394-418 |
| method | restore | `self` | 420-446 |
| method | __enter__ | `self` | 448-450 |
| method | __exit__ | `self, *args: Any` | 452-457 |
| method | _raw_write | `self, data: str` | 459-461 |
| method | _draw_dock_locked | `self` | 463-552 |
| method | refresh_dock | `self` | 554-560 |
| method | _redraw_prompt_locked | `self` | 562-564 |
| method | redraw_prompt | `self` | 566-568 |
| method | write_above_prompt | `self, item: Any, *, style: str \| None=None` | 570-596 |
| method | write_raw_above_prompt | `self, payload: str` | 598-619 |
| method | write_stream_delta | `self, delta: str` | 621-636 |
| method | flush_stream | `self` | 638-644 |
| method | _record_history | `self, line: str` | 646-654 |
| method | set_keymap | `self, mode: str` | 656-665 |
| method | _snapshot_undo_locked | `self` | 667-669 |
| method | _word_left | `self, pos: int` | 671-677 |
| method | _word_right | `self, pos: int` | 679-686 |
| method | _word_end | `self, pos: int` | 688-697 |
| method | _submit_line_locked | `self, submitted: list[str]` | 699-721 |
| method | _apply_alt_key | `self, ch: str, submitted: list[str] \| None=None` | 723-736 |
| method | _clamp_viewer_cursor_locked | `self` | 738-754 |
| method | _selected_span_locked | `self` | 756-759 |
| method | _extract_selected_text_locked | `self` | 761-777 |
| method | _render_viewer_locked | `self` | 779-815 |
| method | _exit_viewer_locked | `self, *, next_state: str='normal', close_file: bool=True` | 817-830 |
| method | open_file_viewer | `self, path_label: str, text_lines: list[str], *, start_line: int=1` | 832-847 |
| method | _ensure_buffer_cursor_locked | `self, *, page_up: bool=False` | 849-863 |
| method | _enter_viewer_locked | `self, mode: str='normal', *, page_up: bool=False` | 865-874 |
| method | _move_buffer_cursor_locked | `self, key: str` | 876-920 |
| method | _apply_escape_seq | `self, seq: str` | 922-987 |
| method | _attach_selection_to_prompt_locked | `self` | 989-1000 |
| method | _enter_vim_normal_locked | `self` | 1002-1021 |
| method | _handle_vim_normal_char | `self, ch: str, submitted: list[str]` | 1023-1130 |
| method | _handle_tab_locked | `self` | 1132-1161 |
| method | feed_text | `self, chunk: str` | 1163-1288 |
| method | poll_lines | `self, timeout: float=0.1` | 1290-1322 |
| method | clear_buffer | `self` | 1324-1328 |
| method | set_prompt_buffer | `self, text: str, *, cursor_at_end: bool=True, enter_insert: bool=False` | 1330-1342 |
| method | prompt_secret | `self, label: str='  sudo password: '` | 1344-1375 |

## ui/img_preview.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | _PNG_SIG | `-` | 16-16 |
| function | detect_image_protocol | `mode: str='auto'` | 19-35 |
| function | _read_png_dimensions | `raw: bytes` | 38-44 |
| function | _fit_cells | `width_px: int, height_px: int, *, max_cols: int=52, max_rows: int=18` | 47-55 |
| function | _paeth | `a: int, b: int, c: int` | 58-63 |
| function | _decode_png_rgb | `raw: bytes` | 66-194 |
| function | _render_halfblocks | `w: int, h: int, rgb: bytes, cols: int, rows: int` | 197-214 |
| function | _encode_kitty_png | `raw: bytes, cols: int, rows: int` | 217-229 |
| function | _encode_iterm2 | `raw: bytes, cols: int, rows: int` | 232-234 |
| function | _run_chafa | `path: Path, fmt: str, cols: int, rows: int` | 237-252 |
| function | resolve_preview_target | `raw_arg: str='', cwd: str \| None=None, base_dir: Path \| None=None` | 255-285 |
| function | render_image_preview | `path: str \| os.PathLike[str], *, mode: str='auto', max_cols: int=52, max_rows: int=18` | 288-337 |

## ui/tui.py

| kind | name | signature | lines |
| --- | --- | --- | --- |
| const | DEFAULT_HISTORY_PATH | `-` | 42-42 |
| function | build_help_panel | `*, max_width: int \| None=None` | 74-99 |
| function | build_settings_panel | `settings_data: dict[str, Any], settings_path: Path, *, effective_proto: str='blocks', group: str='all', max_width: int \| None=None` | 102-180 |
| function | format_elapsed | `seconds: float` | 183-192 |
| function | _detect_static_capabilities | `-` | 195-205 |
| function | build_welcome_panel | `state: AgentState, cfg: GinConfig, *, server_online: bool \| None=None, preview_proto: str='blocks', sandbox_on: bool=False, auto_test: bool=False, keymap: str='standard', mcp_count: int=0, max_width: int \| None=None` | 208-268 |
| function | format_plain_help | `-` | 271-277 |
| function | setup_readline | `history_path: str \| os.PathLike[str]=DEFAULT_HISTORY_PATH, *, cwd_fn: Callable[[], str] \| None=None` | 280-329 |
| function | _autonomy_color | `autonomy: str` | 332-337 |
| function | build_status_text | `state: AgentState, plan: dict[str, Any], hb_status: dict[str, Any], *, server_online: bool \| None=None, tps: float=0.0, tps_active: bool=False, active_task: str='', queued_jobs: int=0, sandbox_on: bool=False, auto_test: bool=False, max_width: int \| None=None` | 340-423 |
| function | build_plan_table | `plan: dict[str, Any], *, max_width: int \| None=None, max_rows: int \| None=None, offset: int \| None=None` | 426-498 |
| function | build_events_panel | `events: Sequence[Event], max_items: int=8, *, max_width: int \| None=None, offset: int \| None=None` | 501-531 |
| function | build_dashboard | `state: AgentState, plan: dict[str, Any], hb_status: dict[str, Any], events: Sequence[Event], *, server_online: bool \| None=None, tps: float=0.0, tps_active: bool=False, active_task: str='', queued_jobs: int=0, sandbox_on: bool=False, auto_test: bool=False, max_width: int \| None=None, plan_max_rows: int \| None=None, plan_offset: int \| None=None, events_max_items: int=8, events_offset: int \| None=None, footer_hint: str \| None=None` | 534-587 |
| class | _WatchViewState | `-` | 591-598 |
| function | apply_watch_key | `view: _WatchViewState, key: str, *, plan_total: int, events_total: int, plan_win: int, events_win: int` | 601-657 |
| class | RichUI | `-` | 660-882 |
| method | __init__ | `self, out: Any=None, *, force_rich_live: bool \| None=None` | 663-672 |
| method | is_interactive | `self` | 675-676 |
| method | print_line | `self, text: str='', style: str \| None=None` | 678-681 |
| method | print_status_bar | `self, state: AgentState, plan: dict[str, Any], hb_status: dict[str, Any], *, server_online: bool \| None=None, tps: float=0.0, tps_active: bool=False` | 683-703 |
| method | print_plan | `self, plan: dict[str, Any]` | 705-711 |
| method | print_event | `self, ev: Event` | 713-720 |
| method | suspend_live | `self` | 723-732 |
| method | live_exec_view | `self, render_fn: Callable[[], Group]` | 735-750 |
| method | watch_detached | `self, *, state: AgentState, plan_path: str \| os.PathLike[str], heartbeat_path: str \| os.PathLike[str]=DEFAULT_HEARTBEAT_PATH, events_path: str \| os.PathLike[str]=DEFAULT_EVENTS_PATH, poll_seconds: float=1.0, max_polls: int \| None=None` | 752-882 |

## entrypoints

| module | entrypoint | signature | lines |
| --- | --- | --- | --- |
| cli.py | main | `argv: list[str] \| None=None` | 1949-2161 |
| scripts/bench_agent.py | main | `argv: list[str] \| None=None` | 454-485 |
| scripts/bench_power.py | main | `argv: list[str] \| None=None` | 421-458 |
| scripts/doctor.py | main | `argv: list[str] \| None=None` | 240-247 |
| scripts/hunyuan3d_cli.py | main | `argv: list[str] \| None=None` | 278-388 |
| scripts/init_env.py | main | `argv: list[str] \| None=None` | 447-464 |
| scripts/model_setup.py | main | `argv: list[str] \| None=None` | 223-230 |
| scripts/privacy_wizard.py | main | `argv: list[str] \| None=None` | 120-233 |
| scripts/vault_wizard.py | main | `argv: list[str] \| None=None` | 177-263 |

---

## Module Classification & Size Inventory (Step 2)

Root `/home/ginarks/.gintools` — 7 enumerated areas, 155 non-cache files.

### core/ (5 files, 152K) — runtime configuration & state primitives
| bytes | file | role |
|---|---|---|
| 7138 | core/config.py | env/config loading (`.env`, `.env.example`) |
| 12074 | core/settings.py | user settings schema + `data/settings.json` IO |
| 18214 | core/policy.py | permission/policy gates for tool execution (allow-list `data/allow.txt`) |
| 8814 | core/sessions.py | session record model + `data/sessions/*.json` persistence |
| 7065 | core/state.py | global mutable state singleton / `data/state.md` snapshot |

### engine/ (36 files, 2.5M) — execution backend, largest area
Core loop & orchestration:
| bytes | file | role |
|---|---|---|
| 67728 | engine/executor.py | tool-call executor, biggest engine module |
| 6050 | engine/events.py | event bus / event types |
| 32946 | engine/plan_ops.py | plan create/update/step ops |
| 46138 | engine/swarm.py | multi-agent swarm races/waves |
| 10209 | engine/worker.py | worker process runner |
| 9386 | engine/router.py | model/tool routing |
| 1426 | engine/sandbox.py | sandbox shell wrapper (smallest module) |
| 6873 | engine/worktree.py | git worktree isolation |
| 7180 | engine/snapshots.py | snapshot/restore points |
| 31516 | engine/heartbeat.py | heartbeat loop + `data/heartbeat.json/.log` |
| 15917 | engine/step_diag.py | per-step diagnostics |
| 7381 | engine/hooks.py | lifecycle hooks |

IO & ops:
| bytes | file | role |
|---|---|---|
| 40529 | engine/fs_ops.py | file read/write/edit ops |
| 58325 | engine/web_ops.py | web fetch/search ops |
| 61398 | engine/asset_ops.py | asset generation (concept png / glb / preview) |
| 45605 | engine/media_ops.py | audio/image/video ops |
| 16103 | engine/cmd_media.py | media CLI command surface |
| 43734 | engine/lsp_ops.py | LSP client + semantic diagnostics |
| 10647 | engine/scout.py | read-only codebase scout subagent |
| 22010 | engine/store_ops.py | key/value store ops |
| 18874 | engine/memory_ops.py | memory recall/write ops |
| 50804 | engine/context.py | context assembly / prompt building |
| 11445 | engine/mcp_client.py | MCP client bridge |
| 39360 | engine/vault.py | encrypted credential vault |
| 32765 | engine/remote.py | remote model/API client |
| 32739 | engine/hardware.py | hardware/GPU probing |
| 23047 | engine/server.py | HTTP/socket server |

CLI surface & adapters:
| bytes | file | role |
|---|---|---|
| 52532 | engine/cli_commands.py | command implementations |
| 25950 | engine/cmd_registry.py | command registration table |
| 18103 | engine/cmd_git_session.py | git session commands |
| 17640 | engine/cli_helpers.py | CLI shared helpers |
| 35352 | engine/adapters.py | provider adapters |
| 27801 | engine/chat_client.py | chat completion client |
| 28419 | engine/tool_norm.py | tool call normalization |
| 12239 | engine/tool_registry.py | tool metadata registry |
| 31231 | engine/repl_turns.py | REPL turn loop |

### gintools/ (14 files + 1 backup, 488K) — public tool package (API contract area)
| bytes | file | role |
|---|---|---|
| 0 | gintools/__init__.py | empty package marker |
| 13234 | gintools/mapgen.py | **this step's contract**: `scan_modules`, `render_markdown`, `main` → writes `docs/CODEMAP.md` |
| 4878 | gintools/tool_index.py | tool index for agents |
| 16278 | gintools/tools.py | tool implementations facade |
| 10354 | gintools/routing.py | tool→model routing |
| 27066 | gintools/web.py | SearXNG/Brave/DDG-tor search, risk classify, wiki |
| 14411 | gintools/web.py.torpre | stale pre-edit backup of web.py (dead) |
| 15189 | gintools/memory.py | memory read/write |
| 12021 | gintools/inventory.py | inventory scan |
| 9173 | gintools/notes.py | notes CRUD |
| 9869 | gintools/audio.py | TTS/STT |
| 10739 | gintools/vision.py | image vision |
| 9854 | gintools/files.py | file helpers |
| 3710 | gintools/plan_state.py | plan state shim |

### data/ (58 files, 26M) — runtime state, not source
- DBs: `memory.db` 6270976 (live), `inventory.db` 32768, `notes.db` 49152
- Logs (bloat): `llama-server.log` 17879542, `server-prep.log` 2053, `heartbeat.log` 0
- JSON state: `events.jsonl` 439269, `undo_history.json` 189148, `plan.json` 4493, `settings.json` 970, `control.json` 60, `heartbeat.json` 760, `remote_models_cache.json` 435
- Markdown: `state.md` 5339 (+ `.bak` 8810, `.bak-1217` 3597), `memory.md` 7073, `last_overnight_run.md` 187
- `sessions/` 16 JSON transcripts, 19K–90K each (~740K total)
- `notes/` 11 small md notes (168–759 B)
- `downloads/` 4 fetched files incl. `List_of_cat_breeds` 411144, `TRELLIS` 386666, `TripoSR` 250968
- Stray one-off patch scripts (dead weight): `fix_dechunk.py`, `fix_indent.py`, `fix_searchq.py`, `fix_tail.py`, `fix_web.py`, `fix_web_tor.py`, `patch_loop.py`, `debug_ddg.py`
- Locks: `fg_slot.lock` (0 B)

### docs/ (2 files, 160K)
| bytes | file | role |
|---|---|---|
| 151434 | docs/CODEBASE_MAP.md | hand-written map (this file), oversized vs. generated CODEMAP.md |
| 9901 | docs/PRIVACY_AND_ONLINE_GUIDE.md | online/privacy policy doc |

### assets/ (26 files, 33M) — generated media artifacts
- Models: `chest3.glb` 7526492, `model_20261219_045230.glb` 3572624, `model_20261219_044045.glb` 3058092, `chest2.glb` 1980788, `compass.glb` 1975488, `chest.glb` 1796164, `tower.glb` 27284
- Concepts (png, 1.1M–1.7M each): chest, chest2, compass, model_20261219_043945, model_20261219_044045, model_20261219_045230
- Previews (png, 194K–377K): chest, chest2, chest3, compass, tower, model_20261219_044045, model_20261219_045230
- Misc: `crystal.png` 1405332, `img_20261220_024229.png` 1956293
- `cats/` 4 jpgs (14K–184K)

### downloads/ (14 files, 2.5M) — scratch download cache
- Books/docs: `pride-and-prejudice.epub` 609131, `sample.pdf` 13264
- Images: `cat-2db709f37f.jpg` 1067165, `cat-06d2d355ba.jpg` 67356, `sample.jpg` 18268, `-320` thumbnails 13838/21460
- `cats/` scrape bundle: `preview.png` 421172, `cat2.png` 134358, `cat1.jpg` 124909, `cat3.jpg` 39616, `index.html` 2436, `list.json` 265
- `example.html` 577

### Untouched top-level (read inline, not modified)
`cli.py` 97059 (CLI entry), `loop.py` 60734 (agent loop), `pyproject.toml` 681, `README.md` 9893, `install.sh` 1056, `test_tor.py` 2035 (stray root test), `LICENSE` 1064; empty stubs `memory.db`, `notes.db` (0 B); `tests/` 20 test_v2_* files; `scripts/` 10 scripts + setup.sh/ps1; `ui/` tui.py, async_term.py, img_preview.py; `build/bdist.linux-x86_64`, `build/lib`, `gintools.egg-info/` (build artifacts).
