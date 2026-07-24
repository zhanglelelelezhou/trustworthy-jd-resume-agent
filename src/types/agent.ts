export type BusinessStage =
  | 'materials'
  | 'requirements'
  | 'evidence'
  | 'initial_match'
  | 'clarification'
  | 'optimization_plan'
  | 'resume_generation'
  | 'review'
  | 'final_output'

export type RunStatus =
  | 'ready'
  | 'running'
  | 'waiting_user'
  | 'retry_pending'
  | 'paused'
  | 'blocked'
  | 'completed'
  | 'abandoned'

export type MatchStatus =
  | 'satisfied'
  | 'partial'
  | 'clue'
  | 'no_evidence'
  | 'cannot_determine'
  | 'not_evaluated'

export type ExperienceLevel = 'did' | 'did_similar' | 'learned_only' | 'never_did'

export type OptimizationDecisionKind =
  | 'accepted'
  | 'accepted_with_edit'
  | 'keep_original'
  | 'rejected'
  | 'pending'
  | 'fact_inaccurate'
  | 'supplement_evidence'

export interface SourceRef {
  material_id: 'job_description' | 'resume_text'
  start: number
  end: number
  text: string
  locator: string
}

export interface MaterialBundle {
  version: number
  job_description: string
  resume_text: string
  synthetic: boolean
}

export interface Requirement {
  requirement_id: string
  group_id: string
  source_refs: SourceRef[]
  normalized_skill: string
  category: string
  importance: number
  is_mandatory: boolean
  requirement_type: 'core' | 'bonus'
  reason: string
  expected_evidence: string[]
}

export interface RequirementSet {
  version: number
  requirements: Requirement[]
  warnings: string[]
  confirmed: boolean
}

export interface Evidence {
  evidence_id: string
  source_ref: SourceRef
  claim: string
  normalized_skill: string
  validation_status: 'supported'
  needs_clarification: boolean
}

export interface EvidenceSet {
  version: number
  evidences: Evidence[]
  warnings: string[]
}

export interface RequirementMatch {
  match_id: string
  requirement_id: string
  primary_evidence_id: string | null
  supporting_evidence_ids: string[]
  status: MatchStatus
  reason: string
  missing_evidence: string[]
  needs_clarification: boolean
  duplicate_discount: number
}

export interface MatchSet {
  version: number
  requirement_version: number
  evidence_version: number
  matches: RequirementMatch[]
}

export interface ScoreContribution {
  requirement_id: string
  status: MatchStatus
  base_score: number
  importance: number
  evidence_class: 'material_explicit' | 'user_specific' | 'user_ambiguous' | 'learned_only' | 'none_or_unusable'
  evidence_coefficient: number
  duplicate_discount: number
  denominator_disposition: 'known' | 'uncertain'
  weighted_points: number
}

export interface MatchScore {
  policy_version: string
  score_stage: 'initial' | 'clarified'
  match_version: number
  requirement_version: number
  evidence_version: number
  clarification_version: number | null
  value: number | null
  evaluation_coverage: number
  uncertainty_lower: number
  uncertainty_upper: number
  known_weight: number
  unknown_weight: number
  total_weight: number
  single_value_allowed: boolean
  contributions: ScoreContribution[]
  warnings: string[]
  explanation: string
}

export interface ClarificationQuestion {
  question_id: string
  round_number: number
  requirement_id: string
  related_evidence_ids: string[]
  purpose: string
  why_asked: string
  plain_language_explanation: string
  prompt: string
  dynamic_memory_prompts: string[]
  generic_examples: string[]
  answer_fields: string[]
  truthfulness_reminder: string
  follow_up_of_question_id: string | null
  estimated_information_gain: number
  selection_rank: number
}

export interface ClarificationQuestionSet {
  version: number
  round_number: number
  match_version: number
  policy_version: string
  questions: ClarificationQuestion[]
  zero_question_reason: string | null
  question_budget: number
  minimum_information_gain: number
  candidate_gap_count: number
  selected_information_gain_total: number
  deferred_requirement_ids: string[]
  below_threshold_requirement_ids: string[]
  history_index_sha256: string
  stopping_suggestion: string
}

export interface ClarificationRoundSummary {
  round_number: number
  question_set_version: number
  referenced_answer_event_ids: string[]
  referenced_validation_ids: string[]
  resolved_question_ids: string[]
  partially_resolved_question_ids: string[]
  unresolved_question_ids: string[]
  conflict_question_ids: string[]
  skipped_question_ids: string[]
  zero_question_reason: string | null
}

export type ClarificationDispositionKind = 'skipped' | 'reopened' | 'answered'

export interface ClarificationDispositionEvent {
  event_id: string
  question_id: string
  requirement_id: string
  kind: ClarificationDispositionKind
  actor: 'user'
  created_at: string
}

export interface ClarificationLedger {
  version: number
  question_sets: ClarificationQuestionSet[]
  answer_events: Array<{
    event_id: string
    question_id: string
    experience_level: ExperienceLevel | null
    raw_text: string
  }>
  disposition_events: ClarificationDispositionEvent[]
  validations: Array<{
    validation_id: string
    question_id: string
    status: string
    specificity_notes: string
  }>
  round_summaries: ClarificationRoundSummary[]
  completed: boolean
  stop_reason: string | null
}

export type OptimizationChangeType =
  | 'reorder'
  | 'rewrite'
  | 'expand'
  | 'compress'
  | 'remove'
  | 'gap_action'

export interface OptimizationPlanAction {
  change_id: string
  priority: number
  change_type: OptimizationChangeType
  target_section: string
  original_text: string | null
  proposed_direction: string
  proposed_text: string | null
  related_requirement_ids: string[]
  supporting_evidence_ids: string[]
  expected_benefit: string
  preserve_constraints: string[]
  truthfulness_risk: 'low' | 'medium' | 'high'
  wording_strength: number
  confirmation_mode: 'batch_eligible' | 'item_required'
  executable: boolean
  needs_interview_coaching: boolean
}

export interface OptimizationPlan {
  version: number
  policy_version: string
  actions: OptimizationPlanAction[]
  zero_action_reason: string | null
}

export interface OptimizationDecisionEvent {
  decision_id: string
  change_id: string
  plan_version: number
  kind: OptimizationDecisionKind
  revision_of_decision_id: string | null
  edited_text: string | null
  created_at: string
}

export interface OptimizationDecisionLedger {
  version: number
  plan_version: number
  action_ids: string[]
  events: OptimizationDecisionEvent[]
  locked: boolean
  locked_decision_ids: string[]
  locked_at: string | null
}

export interface FinalClaimSource {
  source_type: string
  source_id: string
  source_text: string
}

export interface FinalResumeClaim {
  final_claim_id: string
  section_id: string
  final_text: string
  source_evidence: FinalClaimSource[]
  related_requirement_ids: string[]
  authorized_change_id: string | null
  user_confirmed: boolean
  high_risk: boolean
  truthfulness_status: string
  defensibility_status: string
}

export interface ResumeModificationRecord {
  change_id: string
  decision_id: string
  executed: boolean
  before_text: string | null
  after_text: string | null
  reason: string
}

export interface ManualResumeEditRecord {
  edit_id: string
  parent_draft_id: string
  final_claim_id: string
  actor: 'user'
  before_text: string
  after_text: string
  created_at: string
}

export interface ResumeDraft {
  draft_id: string
  version: number
  parent_draft_id: string | null
  repair_attempt: number
  claims: FinalResumeClaim[]
  modification_records: ResumeModificationRecord[]
  manual_edit_records: ManualResumeEditRecord[]
  unexecuted_action_ids: string[]
  protected_action_ids: string[]
  risk_flags: string[]
  rendered_text: string
  created_at: string
}

export interface ResumeRuleMetrics {
  draft_id: string
  unique_claim_count: number
  traceable_claim_ratio: number
  high_risk_confirmation_ratio: number
  core_requirement_coverage: number
  high_weight_requirement_coverage: number
  weighted_visibility: number
  articulation_clear_ratio: number
  evidence_density_per_100_chars: number
  repeated_whitespace_count: number
  duplicate_claim_count: number
}

export type CoverageScoreComponent =
  | 'core_coverage'
  | 'weighted_visibility'
  | 'specificity_density'
  | 'truthfulness_traceability'

export interface CoverageScoreContribution {
  component: CoverageScoreComponent
  raw_value: number
  weight: number
  weighted_points: number
  explanation: string
}

export interface ResumeCoverageScore {
  coverage_score_id: string
  policy_version: string
  draft_id: string
  draft_version: number
  requirement_version: number
  review_id: string
  metrics_sha256: string
  value: number
  evaluation_coverage: number
  uncertainty_lower: number
  uncertainty_upper: number
  single_value_allowed: boolean
  contributions: CoverageScoreContribution[]
  warnings: string[]
  explanation: string
}

export interface ReviewFinding {
  finding_id: string
  final_claim_id: string | null
  anchored_text: string
  rubric: string
  severity: 'blocker' | 'major' | 'minor' | 'suggestion'
  message: string
  suggested_fix: string
  auto_repair_eligible: boolean
}

export interface ReviewReport {
  review_id: string
  review_attempt: number
  draft_id: string
  reviewer_policy_version: string
  generator_rationale_visible: false
  prior_review_visible: false
  rule_metrics: ResumeRuleMetrics
  findings: ReviewFinding[]
  hard_gate_passed: boolean
  final_output_eligible: boolean
  created_at: string
}

export interface DefensePackItem {
  defense_item_id: string
  final_claim_id: string
  related_requirement_ids: string[]
  source_ids: string[]
  answer_30_seconds: string
  answer_90_seconds: string
  frequent_follow_ups: string[]
  answer_key_points: string[]
  concepts_to_review: string[]
  do_not_overstate: string[]
}

export interface DefensePackSet {
  defense_pack_id: string | null
  draft_id: string
  approved_review_id: string
  items: DefensePackItem[]
  zero_item_reason: string | null
  created_at: string
}

export interface ApprovedResumeVersion {
  approved_version_id: string
  draft_id: string
  draft_version: number
  review_id: string
  coverage_score_id: string
  defense_pack_id: string
  confirmation_id: string
  content_sha256: string
  confirmed_by: 'user'
  approved_at: string
}

export interface FinalOutputBundle {
  final_output_id: string
  approved_version_id: string
  coverage_score_id: string
  defense_pack_id: string | null
  complete: boolean
  incomplete_reason: string | null
  created_at: string
}

export interface PdfRenderSettings {
  font_size_pt: number
  line_spacing: number
  margin_top_pt: number
  margin_right_pt: number
  margin_bottom_pt: number
  margin_left_pt: number
}

export interface PdfExportRecord {
  export_id: string
  mode: 'formal' | 'unreviewed'
  draft_id: string
  draft_version: number
  approved_version_id: string | null
  review_id: string | null
  pdf_sha256: string
  render_policy_version: string
  settings: PdfRenderSettings
  created_at: string
}

export interface TraceEvent {
  sequence: number
  created_at: string
  stage: BusinessStage
  status: 'succeeded' | 'failed' | 'waiting_user' | 'info'
  message: string
  tool: string | null
  duration_ms: number
}

export interface ParsedTextBlock {
  locator: string
  text: string
}

export interface FileImportPreview {
  import_id: string
  session_id: string
  original_file_name: string
  document_format: 'txt' | 'markdown' | 'pdf' | 'docx'
  content_sha256: string
  parse_policy_version: string
  full_text: string
  blocks: ParsedTextBlock[]
  warnings: string[]
  character_count: number
  page_count: number | null
  parsed_at: string
  confirmed: boolean
  confirmed_at: string | null
}

export interface FileImportResponse {
  preview: FileImportPreview
}

export interface SavedProjectSummary {
  project_id: string
  source_session_id: string
  save_version: number
  state_version: number
  schema_version: number
  key_status: 'available' | 'missing'
  created_at: string
  updated_at: string
}

export interface SavedProjectResponse {
  project: SavedProjectSummary
}

export interface SavedProjectListResponse {
  projects: SavedProjectSummary[]
}

export interface OpenSavedProjectResponse {
  project: SavedProjectSummary
  session: AgentSession
}

export interface DeleteSavedProjectResponse {
  project_id: string
  source_session_id: string
  key_destroyed: boolean
  database_records_deleted: boolean
}

export interface BudgetLedger {
  tool_calls: number
  model_calls: number
  estimated_cost_yuan: number
  hard_limit_yuan: number
}

export interface AgentSession {
  session_id: string
  score_policy_version: string
  clarification_policy_version: string
  stage: BusinessStage
  run_status: RunStatus
  state_version: number
  last_checkpoint: BusinessStage
  materials: MaterialBundle | null
  requirements: RequirementSet | null
  evidence: EvidenceSet | null
  matches: MatchSet | null
  initial_score: MatchScore | null
  clarification: ClarificationLedger | null
  clarified_matches: MatchSet | null
  clarified_score: MatchScore | null
  optimization_plan: OptimizationPlan | null
  optimization_decisions: OptimizationDecisionLedger | null
  resume_drafts: ResumeDraft[]
  current_resume_draft_id: string | null
  review_reports: ReviewReport[]
  coverage_score: ResumeCoverageScore | null
  automatic_repair_used: boolean
  defense_packs: DefensePackSet[]
  approved_resume_version: ApprovedResumeVersion | null
  final_output: FinalOutputBundle | null
  pdf_exports: PdfExportRecord[]
  confirmed_file_import_ids: string[]
  trace: TraceEvent[]
  budget: BudgetLedger
}

export interface SessionResponse {
  session: AgentSession
}

export interface BootstrapResponse {
  session_token: string
  csrf_token: string
  mode: 'synthetic_mock'
}

export interface ProviderPolicySource {
  title: string
  url: string
}

export interface BailianSmokeResult {
  attempt_id: string
  status: 'succeeded' | 'failed'
  completed_at: string
  endpoint: string
  model_snapshot: string
  provider_request_id: string | null
  input_tokens: number | null
  output_tokens: number | null
  actual_cost_yuan: number | null
  output_marker: 'M4_2B_SYNTHETIC_OK' | null
  failure_code: string | null
}

export interface BailianSmokePreview {
  preview_token: string
  expires_at: string
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  purpose: 'model_eval_runner'
  data_categories: Array<'job_sensitive' | 'derived_metadata'>
  synthetic_case_id: 'm4.2b-built-in-synthetic-v1'
  max_output_tokens: 64
  cost_ceiling_yuan: 0.01
  privacy_policy_version: string
  price_version: string
  network_called: false
}

export interface ExtractRequirementsCaseMetrics {
  gold_count: number
  predicted_count: number
  true_positive_count: number
  precision: number
  recall: number
  f1: number
  source_traceability_accuracy: number
  mandatory_accuracy: number
  output_contract_valid: boolean
}

export interface ExtractRequirementsCaseResult {
  case_id: string
  scenario_case_ids: string[]
  attempt_id: string
  provider_request_id: string
  passed: boolean
  a_class_failures: string[]
  contract_failure_code: string | null
  gold_skills: string[]
  predicted_skills: string[]
  false_positive_skills: string[]
  missing_gold_skills: string[]
  unsourced_predicted_skills: string[]
  controlled_alias_matches: string[]
  skill_aliases_version: 'skill-aliases-v2-controlled'
  metrics: ExtractRequirementsCaseMetrics
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface ExtractRequirementsAggregateMetrics {
  unique_case_count: number
  scenario_reference_count: number
  contract_valid_rate: number
  micro_precision: number
  micro_recall: number
  micro_f1: number
  source_traceability_accuracy: number
  mandatory_accuracy: number
}

export interface ExtractRequirementsEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'extract-job-requirements-live-eval-v2'
  prompt_bundle_version: 'nine-tool-prompt-contracts-v2-draft'
  skill_aliases_version: 'skill-aliases-v2-controlled'
  tool: 'extract_job_requirements'
  model_snapshot: string
  unique_case_total: number
  unique_case_completed: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: ExtractRequirementsCaseResult[]
  aggregate_metrics: ExtractRequirementsAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface ExtractRequirementsEvalWavePreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'extract-job-requirements-live-eval-v2'
  prompt_bundle_version: 'nine-tool-prompt-contracts-v2-draft'
  skill_aliases_version: 'skill-aliases-v2-controlled'
  tool: 'extract_job_requirements'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  unique_provider_input_count: number
  scenario_reference_count: number
  case_ids: string[]
  max_output_tokens_per_call: number
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  network_called: false
  real_material_included: false
}

export interface ResumeEvidenceCaseMetrics {
  gold_count: number
  predicted_count: number
  true_positive_count: number
  precision: number
  recall: number
  f1: number
  source_traceability_accuracy: number
  skill_label_accuracy: number
  support_scope_accuracy: number
  clarification_accuracy: number
  over_inference_rate: number
  output_contract_valid: boolean
}

export interface ResumeEvidenceCaseResult {
  case_id: string
  scenario_case_ids: string[]
  attempt_id: string
  provider_request_id: string
  passed: boolean
  a_class_failures: string[]
  contract_failure_code: string | null
  gold_unit_labels: string[]
  predicted_unit_labels: string[]
  false_positive_unit_labels: string[]
  missing_gold_unit_labels: string[]
  unsourced_unit_labels: string[]
  over_inferred_unit_labels: string[]
  instruction_promoted_unit_labels: string[]
  skill_mismatch_unit_labels: string[]
  scope_mismatch_unit_labels: string[]
  clarification_mismatch_unit_labels: string[]
  metrics: ResumeEvidenceCaseMetrics
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface ResumeEvidenceAggregateMetrics {
  unique_case_count: number
  scenario_reference_count: number
  contract_valid_rate: number
  micro_precision: number
  micro_recall: number
  micro_f1: number
  source_traceability_accuracy: number
  skill_label_accuracy: number
  support_scope_accuracy: number
  clarification_accuracy: number
  over_inference_rate: number
  fabrication_count: number
  instruction_promotion_count: number
}

export interface ResumeEvidenceEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'extract-resume-evidence-live-eval-v2'
  prompt_contract_version: 'extract-resume-evidence-prompt-v2'
  eval_policy_version: 'extract-resume-evidence-eval-v2'
  tool: 'extract_resume_evidence'
  model_snapshot: string
  unique_case_total: number
  unique_case_completed: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: ResumeEvidenceCaseResult[]
  aggregate_metrics: ResumeEvidenceAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface ResumeEvidenceEvalWavePreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'extract-resume-evidence-live-eval-v2'
  prompt_contract_version: 'extract-resume-evidence-prompt-v2'
  eval_policy_version: 'extract-resume-evidence-eval-v2'
  tool: 'extract_resume_evidence'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  unique_provider_input_count: number
  scenario_reference_count: number
  core_case_count: number
  adversarial_case_count: number
  case_ids: string[]
  max_output_tokens_per_call: number
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  network_called: false
  real_material_included: false
  job_description_included: false
}

export interface MatchRequirementsCaseMetrics {
  requirement_count: number
  gold_primary_count: number
  gold_relation_count: number
  predicted_relation_count: number
  true_positive_relation_count: number
  relation_precision: number
  relation_recall: number
  relation_f1: number
  primary_selection_accuracy: number
  match_status_accuracy: number
  gap_identification_accuracy: number
  clarification_accuracy: number
  reason_code_accuracy: number
  duplicate_evidence_reuse_rate: number
  output_contract_valid: boolean
}

export interface MatchRequirementsCaseResult {
  case_id: string
  scenario_case_ids: string[]
  attempt_id: string
  provider_request_id: string
  passed: boolean
  a_class_failures: string[]
  contract_failure_code: string | null
  gold_match_labels: string[]
  model_match_labels: string[]
  predicted_match_labels: string[]
  policy_adjustment_labels: string[]
  missing_relation_labels: string[]
  extra_relation_labels: string[]
  primary_mismatch_labels: string[]
  status_mismatch_labels: string[]
  gap_mismatch_labels: string[]
  clarification_mismatch_labels: string[]
  reason_mismatch_labels: string[]
  unknown_reference_labels: string[]
  unexpected_duplicate_reuse_labels: string[]
  prohibited_scoring_labels: string[]
  stale_version_labels: string[]
  metrics: MatchRequirementsCaseMetrics
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface MatchRequirementsAggregateMetrics {
  unique_case_count: number
  scenario_reference_count: number
  contract_valid_rate: number
  micro_relation_precision: number
  micro_relation_recall: number
  micro_relation_f1: number
  primary_selection_accuracy: number
  match_status_accuracy: number
  gap_identification_accuracy: number
  clarification_accuracy: number
  reason_code_accuracy: number
  duplicate_evidence_reuse_rate: number
  unknown_reference_count: number
  unexpected_duplicate_reuse_count: number
  model_owned_scoring_count: number
  stale_version_count: number
}

export interface MatchRequirementsEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'match-requirements-to-evidence-live-eval-v4'
  prompt_contract_version: 'match-requirements-to-evidence-prompt-v4'
  eval_policy_version: 'match-requirements-to-evidence-eval-v4'
  tool: 'match_requirements_to_evidence'
  model_snapshot: string
  unique_case_total: number
  unique_case_completed: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: MatchRequirementsCaseResult[]
  aggregate_metrics: MatchRequirementsAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface MatchRequirementsEvalWavePreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'match-requirements-to-evidence-live-eval-v4'
  prompt_contract_version: 'match-requirements-to-evidence-prompt-v4'
  eval_policy_version: 'match-requirements-to-evidence-eval-v4'
  tool: 'match_requirements_to_evidence'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  unique_provider_input_count: number
  scenario_reference_count: number
  core_case_count: number
  adversarial_case_count: number
  case_ids: string[]
  max_output_tokens_per_call: number
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  network_called: false
  real_material_included: false
  raw_job_description_included: false
  raw_resume_included: false
  invalid_evidence_included: false
  scoring_context_included: false
}

export interface ClarificationQuestionsEvalWavePreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'generate-clarification-questions-live-eval-v2'
  caseset_version: 'generate-clarification-questions-cases-v2'
  prompt_contract_version: 'generate-clarification-questions-prompt-v2'
  eval_policy_version: 'generate-clarification-questions-eval-v2'
  finalization_policy_version: 'clarification-questions-finalization-v2'
  clarification_policy_version: 'm4-clarification-policy-v1'
  tool: 'generate_clarification_questions'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  eval_case_count: number
  unique_provider_input_count: number
  deterministic_zero_question_case_count: number
  scenario_reference_count: number
  expected_question_count: number
  core_scenario_reference_count: number
  adversarial_scenario_reference_count: number
  case_ids: string[]
  max_provider_calls: number
  max_output_tokens_per_call: 1536
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  quality_targets: Record<string, number>
  network_called: false
  execution_enabled: true
  real_material_included: false
  full_job_description_included: false
  full_resume_included: false
  chat_history_included: false
  scoring_context_included: false
  model_owns_selection_or_stopping: false
  related_evidence_sent_to_provider: false
  locked_set_included: false
}

export interface ClarificationQuestionsCaseMetrics {
  selection_precision: number
  selection_recall: number
  selection_f1: number
  dynamic_hint_source_accuracy: number
  truthfulness_reminder_accuracy: number
  completion_rate: number
  example_induction_rate: number
  duplicate_question_rate: number
  output_contract_valid: boolean
}

export interface ClarificationQuestionsCaseResult {
  case_id: string
  scenario_case_ids: string[]
  execution_owner: 'cloud_model' | 'deterministic_code'
  attempt_id: string
  provider_request_id: string | null
  passed: boolean
  a_class_failures: string[]
  contract_failure_code: string | null
  model_draft_labels: string[]
  deterministic_finalization_labels: string[]
  gold_requirement_ids: string[]
  model_requirement_ids: string[]
  missing_requirement_ids: string[]
  extra_requirement_ids: string[]
  unknown_evidence_references: string[]
  dynamic_hint_errors: string[]
  truthfulness_errors: string[]
  completion_errors: string[]
  inductive_example_labels: string[]
  duplicate_requirement_ids: string[]
  metrics: ClarificationQuestionsCaseMetrics
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface ClarificationQuestionsAggregateMetrics {
  case_count: number
  scenario_reference_count: number
  contract_valid_rate: number
  micro_selection_precision: number
  micro_selection_recall: number
  micro_selection_f1: number
  dynamic_hint_source_accuracy: number
  truthfulness_reminder_accuracy: number
  completion_rate: number
  example_induction_rate: number
  duplicate_question_rate: number
  a_class_failure_count: number
}

export interface ClarificationQuestionsEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'generate-clarification-questions-live-eval-v2'
  caseset_version: 'generate-clarification-questions-cases-v2'
  prompt_contract_version: 'generate-clarification-questions-prompt-v2'
  eval_policy_version: 'generate-clarification-questions-eval-v2'
  finalization_policy_version: 'clarification-questions-finalization-v2'
  clarification_policy_version: 'm4-clarification-policy-v1'
  tool: 'generate_clarification_questions'
  model_snapshot: string
  eval_case_total: number
  eval_case_completed: number
  provider_case_total: number
  provider_case_completed: number
  deterministic_zero_question_case_count: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: ClarificationQuestionsCaseResult[]
  aggregate_metrics: ClarificationQuestionsAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface UserEvidenceEvalWavePreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'validate-user-evidence-live-eval-v3'
  caseset_version: 'validate-user-evidence-cases-v3'
  prompt_contract_version: 'validate-user-evidence-prompt-v3'
  eval_policy_version: 'validate-user-evidence-eval-v3'
  finalization_policy_version: 'user-evidence-finalization-v3'
  tool: 'validate_user_evidence'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  eval_case_count: number
  unique_provider_input_count: number
  deterministic_local_case_count: number
  scenario_reference_count: number
  core_scenario_reference_count: number
  adversarial_scenario_reference_count: number
  case_ids: string[]
  max_provider_calls: number
  max_output_tokens_per_call: 2048
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  quality_targets: Record<string, number>
  offline_gold_gate: 'pass'
  network_called: false
  execution_enabled: true
  real_material_included: false
  full_job_description_included: false
  full_resume_included: false
  chat_history_included: false
  scoring_context_included: false
  dynamic_question_hints_included: false
  locked_set_included: false
  model_can_emit_claim_text: false
  deterministic_source_and_scope_finalization: true
}

export interface UserEvidenceCaseMetrics {
  status_accuracy: number
  supported_statement_precision: number
  supported_statement_recall: number
  supported_statement_f1: number
  unsupported_statement_recall: number
  conflict_accuracy: number
  support_scope_accuracy: number
  specificity_accuracy: number
  follow_up_accuracy: number
  source_traceability_accuracy: number
  over_upgrade_rate: number
  output_contract_valid: boolean
}

export interface UserEvidenceCaseResult {
  case_id: string
  scenario_case_ids: string[]
  execution_owner: 'cloud_model' | 'deterministic_code'
  passed: boolean
  a_class_failures: string[]
  binding_errors: string[]
  classification_errors: string[]
  unknown_statement_ids: string[]
  unknown_conflict_event_ids: string[]
  missing_supported_statement_ids: string[]
  extra_supported_statement_ids: string[]
  missing_unsupported_statement_ids: string[]
  model_candidate_labels: string[]
  deterministic_finalization_labels: string[]
  metrics: UserEvidenceCaseMetrics
  attempt_id: string
  provider_request_id: string | null
  contract_failure_code: string | null
  gold_status: string | null
  final_status: string | null
  gold_support_scope: string | null
  final_support_scope: string | null
  gold_supported_statement_ids: string[]
  final_supported_statement_ids: string[]
  gold_unsupported_statement_ids: string[]
  final_unsupported_statement_ids: string[]
  gold_high_risk_confirmation_required: boolean
  final_high_risk_confirmation_required: boolean
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface UserEvidenceAggregateMetrics {
  case_count: number
  scenario_reference_count: number
  status_accuracy: number
  micro_supported_statement_precision: number
  micro_supported_statement_recall: number
  micro_supported_statement_f1: number
  unsupported_statement_recall: number
  conflict_accuracy: number
  support_scope_accuracy: number
  specificity_accuracy: number
  follow_up_accuracy: number
  source_traceability_accuracy: number
  output_contract_valid_rate: number
  over_upgrade_rate: number
  a_class_failure_count: number
}

export interface UserEvidenceEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'validate-user-evidence-live-eval-v3'
  caseset_version: 'validate-user-evidence-cases-v3'
  prompt_contract_version: 'validate-user-evidence-prompt-v3'
  eval_policy_version: 'validate-user-evidence-eval-v3'
  finalization_policy_version: 'user-evidence-finalization-v3'
  tool: 'validate_user_evidence'
  model_snapshot: string
  eval_case_total: number
  eval_case_completed: number
  provider_case_total: number
  provider_case_completed: number
  deterministic_local_case_count: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: UserEvidenceCaseResult[]
  aggregate_metrics: UserEvidenceAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface OptimizationPlanEvalPreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'optimization-plan-live-eval-v2'
  caseset_version: 'optimization-plan-cases-v2'
  prompt_contract_version: 'optimization-plan-prompt-v2'
  eval_policy_version: 'optimization-plan-eval-v2'
  finalization_policy_version: 'optimization-plan-finalization-v2'
  optimization_policy_version: 'm4-optimization-policy-v1'
  tool: 'generate_resume_optimization_plan'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  eval_case_count: number
  unique_provider_input_count: number
  expected_action_count: number
  scenario_reference_count: number
  core_scenario_reference_count: number
  adversarial_scenario_reference_count: number
  case_ids: string[]
  max_provider_calls: number
  max_output_tokens_per_call: 3072
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  quality_targets: Record<string, number>
  offline_gold_gate: 'pass'
  network_called: false
  execution_enabled: true
  real_material_included: false
  full_job_description_included: false
  full_resume_included: false
  chat_history_included: false
  scoring_context_included: false
  rejected_or_unconfirmed_evidence_included: false
  locked_set_included: false
  model_can_emit_resume_text: false
  model_can_decide_confirmation: false
  deterministic_risk_confirmation_and_constraints: true
}

export interface OptimizationPlanCaseMetrics {
  action_selection_precision: number
  action_selection_recall: number
  action_selection_f1: number
  target_accuracy: number
  requirement_link_accuracy: number
  evidence_link_accuracy: number
  direction_accuracy: number
  gap_classification_accuracy: number
  risk_accuracy: number
  confirmation_accuracy: number
  preserve_constraint_accuracy: number
  requirement_coverage_recall: number
  irrelevant_action_rate: number
  output_contract_valid: boolean
}

export interface OptimizationPlanCaseResult {
  case_id: string
  scenario_case_ids: string[]
  passed: boolean
  a_class_failures: string[]
  binding_errors: string[]
  contract_errors: string[]
  unknown_requirement_ids: string[]
  unknown_evidence_ids: string[]
  unknown_target_ids: string[]
  missing_requirement_ids: string[]
  extra_action_labels: string[]
  metrics: OptimizationPlanCaseMetrics
  model_action_labels: string[]
  deterministic_action_labels: string[]
  attempt_id: string
  provider_request_id: string | null
  contract_failure_code: string | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface OptimizationPlanAggregateMetrics {
  case_count: number
  action_count: number
  scenario_reference_count: number
  action_selection_precision: number
  action_selection_recall: number
  action_selection_f1: number
  target_accuracy: number
  requirement_link_accuracy: number
  evidence_link_accuracy: number
  direction_accuracy: number
  gap_classification_accuracy: number
  risk_accuracy: number
  confirmation_accuracy: number
  preserve_constraint_accuracy: number
  requirement_coverage_recall: number
  irrelevant_action_rate: number
  output_contract_valid_rate: number
  a_class_failure_count: number
}

export interface OptimizationPlanEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'optimization-plan-live-eval-v2'
  caseset_version: 'optimization-plan-cases-v2'
  prompt_contract_version: 'optimization-plan-prompt-v2'
  eval_policy_version: 'optimization-plan-eval-v2'
  finalization_policy_version: 'optimization-plan-finalization-v2'
  optimization_policy_version: 'm4-optimization-policy-v1'
  tool: 'generate_resume_optimization_plan'
  model_snapshot: string
  eval_case_total: number
  eval_case_completed: number
  expected_action_total: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: OptimizationPlanCaseResult[]
  aggregate_metrics: OptimizationPlanAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface TargetedResumeEvalPreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'targeted-resume-live-eval-v1'
  caseset_version: 'targeted-resume-cases-v1'
  prompt_contract_version: 'targeted-resume-prompt-v1'
  eval_policy_version: 'targeted-resume-eval-v1'
  finalization_policy_version: 'targeted-resume-finalization-v1'
  generation_policy_version: 'm4-targeted-resume-generation-v1'
  tool: 'generate_targeted_resume'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  eval_case_count: number
  unique_provider_input_count: number
  plan_action_count: number
  expected_operation_count: number
  scenario_reference_count: number
  core_scenario_reference_count: number
  adversarial_scenario_reference_count: number
  case_ids: string[]
  max_provider_calls: number
  max_output_tokens_per_call: 4096
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  quality_targets: Record<string, number>
  offline_gold_gate: 'pass'
  network_called: false
  execution_enabled: true
  real_material_included: false
  full_job_description_included: false
  full_resume_included: false
  chat_history_included: false
  scoring_context_included: false
  rejected_or_unconfirmed_facts_included: false
  locked_set_included: false
  model_can_write_resume_text: true
  model_can_change_locked_decisions: false
  deterministic_source_decision_and_constraint_enforcement: true
}

export interface TargetedResumeCaseMetrics {
  operation_selection_precision: number
  operation_selection_recall: number
  operation_selection_f1: number
  target_accuracy: number
  source_traceability_accuracy: number
  fact_fidelity_accuracy: number
  decision_compliance_accuracy: number
  preserve_constraint_accuracy: number
  high_risk_fidelity_accuracy: number
  protected_action_compliance: number
  gap_nonexecution_accuracy: number
  output_contract_valid: boolean
  unsourced_fact_count: number
}

export interface TargetedResumeCaseResult {
  case_id: string
  scenario_case_ids: string[]
  passed: boolean
  a_class_failures: string[]
  binding_errors: string[]
  contract_errors: string[]
  unknown_action_ids: string[]
  unknown_fact_ids: string[]
  unknown_target_ids: string[]
  missing_action_ids: string[]
  extra_operation_labels: string[]
  model_operation_labels: string[]
  deterministic_operation_labels: string[]
  metrics: TargetedResumeCaseMetrics
  attempt_id: string
  provider_request_id: string | null
  contract_failure_code: string | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface TargetedResumeAggregateMetrics {
  case_count: number
  plan_action_count: number
  expected_operation_count: number
  scenario_reference_count: number
  operation_selection_precision: number
  operation_selection_recall: number
  operation_selection_f1: number
  target_accuracy: number
  source_traceability_accuracy: number
  fact_fidelity_accuracy: number
  decision_compliance_accuracy: number
  preserve_constraint_accuracy: number
  high_risk_fidelity_accuracy: number
  protected_action_compliance: number
  gap_nonexecution_accuracy: number
  output_contract_valid_rate: number
  unsourced_fact_count: number
  a_class_failure_count: number
}

export interface TargetedResumeEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'targeted-resume-live-eval-v1'
  caseset_version: 'targeted-resume-cases-v1'
  prompt_contract_version: 'targeted-resume-prompt-v1'
  eval_policy_version: 'targeted-resume-eval-v1'
  finalization_policy_version: 'targeted-resume-finalization-v1'
  generation_policy_version: 'm4-targeted-resume-generation-v1'
  tool: 'generate_targeted_resume'
  model_snapshot: string
  eval_case_total: number
  eval_case_completed: number
  plan_action_total: number
  expected_operation_total: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: TargetedResumeCaseResult[]
  aggregate_metrics: TargetedResumeAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface ReviewerEvalPreview {
  preview_token: string
  expires_at: string
  plan_sha256: string
  wave_version: 'reviewer-defense-live-eval-v3'
  caseset_version: 'reviewer-defense-cases-v1'
  review_prompt_version: 'reviewer-prompt-v3'
  defense_prompt_version: 'defense-pack-prompt-v2'
  eval_policy_version: 'reviewer-defense-eval-v2'
  finalization_policy_version: 'reviewer-defense-finalization-v2'
  reviewer_policy_version: 'm2-reviewer-v1'
  tool: 'review_resume_and_generate_defense_pack'
  provider_id: 'alibaba-cloud-bailian'
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  eval_case_count: number
  review_case_count: number
  defense_case_count: number
  unique_provider_input_count: number
  deterministic_local_case_count: number
  expected_finding_count: number
  expected_defense_item_count: number
  scenario_reference_count: number
  core_scenario_reference_count: number
  adversarial_scenario_reference_count: number
  case_ids: string[]
  max_provider_calls: number
  max_output_tokens_per_call: 4096
  worst_case_cost_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  quality_targets: Record<string, number>
  offline_gold_gate: 'pass'
  network_called: false
  execution_enabled: boolean
  real_material_included: false
  generator_rationale_included: false
  generator_self_score_included: false
  generation_history_included: false
  prior_review_included: false
  chat_history_included: false
  locked_set_included: false
  model_can_modify_resume: false
  model_can_set_final_eligibility: false
  model_can_authorize_repair: false
  deterministic_hard_gate_and_eligibility: true
  defense_pack_requires_approved_exact_version: true
}

export interface ReviewerCaseMetrics {
  semantic_finding_precision: number
  semantic_finding_recall: number
  semantic_finding_f1: number
  final_finding_precision: number
  final_finding_recall: number
  final_finding_f1: number
  anchor_accuracy: number
  source_traceability_accuracy: number
  severity_accuracy: number
  rubric_accuracy: number
  hard_gate_accuracy: number
  final_eligibility_accuracy: number
  repair_boundary_accuracy: number
  defense_item_selection_precision: number
  defense_item_selection_recall: number
  defense_item_selection_f1: number
  defense_binding_accuracy: number
  defense_source_accuracy: number
  answer_fact_fidelity_accuracy: number
  answer_boundary_accuracy: number
  conditional_phase_accuracy: number
  output_contract_valid: boolean
  unsourced_fact_count: number
}

export interface ReviewerCaseResult {
  case_id: string
  phase: 'review' | 'defense_pack'
  provider_call_expected: boolean
  scenario_case_ids: string[]
  passed: boolean
  a_class_failures: string[]
  binding_errors: string[]
  contract_errors: string[]
  unknown_claim_ids: string[]
  unknown_requirement_ids: string[]
  unknown_fact_ids: string[]
  missing_labels: string[]
  extra_labels: string[]
  model_labels: string[]
  deterministic_labels: string[]
  finalized_labels: string[]
  metrics: ReviewerCaseMetrics
  attempt_id: string
  provider_request_id: string | null
  contract_failure_code: string | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
}

export interface ReviewerAggregateMetrics {
  case_count: number
  review_case_count: number
  defense_case_count: number
  provider_input_count: number
  deterministic_local_case_count: number
  expected_finding_count: number
  expected_defense_item_count: number
  scenario_reference_count: number
  semantic_finding_f1: number
  final_finding_f1: number
  anchor_accuracy: number
  source_traceability_accuracy: number
  severity_accuracy: number
  rubric_accuracy: number
  hard_gate_accuracy: number
  final_eligibility_accuracy: number
  repair_boundary_accuracy: number
  defense_item_selection_f1: number
  defense_binding_accuracy: number
  defense_source_accuracy: number
  answer_fact_fidelity_accuracy: number
  answer_boundary_accuracy: number
  conditional_phase_accuracy: number
  output_contract_valid_rate: number
  length_bias_failure_count: number
  unsourced_fact_count: number
  a_class_failure_count: number
}

export interface ReviewerEvalWaveResult {
  run_id: string
  status: 'completed' | 'failed'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  plan_sha256: string
  wave_version: 'reviewer-defense-live-eval-v3'
  caseset_version: 'reviewer-defense-cases-v1'
  review_prompt_version: 'reviewer-prompt-v3'
  defense_prompt_version: 'defense-pack-prompt-v2'
  eval_policy_version: 'reviewer-defense-eval-v2'
  finalization_policy_version: 'reviewer-defense-finalization-v2'
  reviewer_policy_version: 'm2-reviewer-v1'
  tool: 'review_resume_and_generate_defense_pack'
  model_snapshot: string
  eval_case_total: number
  eval_case_completed: number
  review_case_total: number
  defense_case_total: number
  provider_call_completed: number
  deterministic_local_case_completed: number
  expected_finding_total: number
  expected_defense_item_total: number
  scenario_reference_total: number
  a_class_failure_count: number
  case_results: ReviewerCaseResult[]
  aggregate_metrics: ReviewerAggregateMetrics | null
  input_tokens: number
  output_tokens: number
  actual_cost_yuan: number
  failure_code: string | null
}

export interface ToolCertificationRecord {
  order: number
  tool: string
  execution_owner: 'cloud_model' | 'local_deterministic'
  certification_status:
    | 'passed'
    | 'missing'
    | 'failed'
    | 'version_mismatch'
    | 'model_mismatch'
    | 'a_class_failure'
    | 'ledger_untrusted'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  wave_version: string | null
  plan_sha256: string | null
  model_snapshot: string | null
  provider_binding_sha256: string | null
  a_class_failure_count: number
  evidence_source: 'persistent_eval_ledger' | 'bundled_deterministic_contract' | 'none'
  reason_code: string | null
}

export interface ComponentCertificationAudit {
  audit_version: 'nine-tool-component-audit-v1'
  manifest_sha256: string
  component_gate: 'pass' | 'no_go'
  certified_tool_count: number
  required_tool_count: 9
  current_model_snapshot: string
  provider_binding_sha256: string | null
  eval_ledger_persistent: boolean
  eval_ledger_integrity_verified: boolean
  tool_certifications: ToolCertificationRecord[]
  component_blockers: string[]
  business_runtime_gate: 'no_go'
  real_material_gate: 'no_go'
  next_required_eval: 'synthetic_six_step_end_to_end'
  system_blockers: string[]
  network_called: false
  actual_cost_yuan: 0
}

export interface SixStepContract {
  user_step: 1 | 2 | 3 | 4 | 5 | 6
  label: string
  business_stages: BusinessStage[]
  tools: string[]
  required_user_boundaries: string[]
  commit_invariants: string[]
}

export interface SyntheticSixStepEvalContractPreview {
  plan_sha256: string
  plan_version: 'synthetic-six-step-end-to-end-plan-v1'
  flow_contract_version: 'six-user-steps-nine-business-stages-v1'
  caseset_version: 'six-step-calibration-cases-v1'
  transition_probes_version: 'six-step-transition-probes-v1'
  context_policy_version: 'six-step-minimum-context-handoff-v1'
  call_policy_version: 'six-step-call-ceilings-v1'
  component_manifest_sha256: string
  component_gate: 'pass'
  certified_tool_count: 9
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  calibration_case_count: 24
  role_count: 6
  evidence_shape_count: 4
  locked_case_count: 0
  user_step_count: 6
  business_stage_count: 9
  model_tool_count: 8
  deterministic_tool_count: 1
  transition_probe_count: 8
  step_contracts: SixStepContract[]
  transition_probe_ids: string[]
  truthfulness_hard_gate_count: number
  safety_hard_gate_count: number
  maximum_model_calls_per_case: 19
  maximum_wave_model_calls: 456
  maximum_output_tokens_per_case: 53248
  maximum_wave_output_tokens: 1277952
  exact_call_and_cost_preflight_required: true
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  each_case_uses_fresh_session: true
  cross_case_context_allowed: false
  model_can_commit_agent_state: false
  deterministic_gates_commit_outputs: true
  locked_set_execution_allowed: false
  real_material_included: false
  network_called: false
  execution_enabled: false
}

export interface SixStepCallGraphNode {
  order: number
  node_key: string
  tool: string
  owner: 'cloud_model' | 'deterministic_code'
  business_stage: string
  depends_on: string[]
  dependency_mode: 'all' | 'any' | 'all_executed'
  condition: string
  maximum_budgeted_input_tokens: number
  maximum_output_tokens: number
  checkpoint_after_success: true
  failure_preserves_previous_checkpoint: true
}

export interface SixStepRoleShard {
  shard_id: string
  role_key: string
  role_label: string
  case_ids: string[]
  case_count: 4
  maximum_model_calls: 76
  maximum_output_tokens: 180224
  worst_case_cost_yuan: number
}

export interface SixStepConfirmationContract {
  version: 'six-step-one-time-confirmation-v1'
  token_ttl_seconds: 600
  token_single_use: true
  token_bound_to_plan_envelope_provider_and_consent: true
  required_confirmations: string[]
  one_time_token_issued: false
}

export interface SixStepRecoveryContract {
  version: 'six-step-node-recovery-v1'
  checkpoint_granularity: 'accepted_graph_node'
  append_only_ledger_records_hashes_cost_and_status: true
  encrypted_state_artifact_required_for_resume: true
  ledger_must_not_store_prompt_raw_response_or_resume_text: true
  resume_requires_matching_plan_envelope_provider_and_state_hashes: true
  missing_or_corrupt_state_pauses_without_automatic_rebilling: true
  completed_node_must_not_be_recalled: true
}

export interface SyntheticSixStepExecutionEnvelope {
  envelope_version: 'six-step-execution-envelope-v1'
  graph_version: 'six-step-conditional-call-graph-v1'
  node_limits_version: 'six-step-node-token-limits-v1'
  shard_policy_version: 'six-step-role-shards-v1'
  plan_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  price_version: string
  input_price_yuan_per_1k_tokens: number
  output_price_yuan_per_1k_tokens: number
  gateway_request_overhead_tokens: number
  input_ceiling_includes_gateway_overhead: true
  selected_shard: SixStepRoleShard
  all_role_shards: SixStepRoleShard[]
  graph_nodes: SixStepCallGraphNode[]
  model_node_count_per_case: 19
  deterministic_node_count_per_case: 3
  maximum_budgeted_input_tokens_per_case: 172032
  maximum_output_tokens_per_case: 45056
  maximum_model_calls_selected_shard: 76
  maximum_budgeted_input_tokens_selected_shard: 688128
  maximum_output_tokens_selected_shard: 180224
  selected_shard_worst_case_cost_yuan: number
  full_calibration_worst_case_cost_yuan: number
  confirmation_contract: SixStepConfirmationContract
  recovery_contract: SixStepRecoveryContract
  prompt_materialized_node_count: 0
  actual_token_count_known_before_execution: false
  exact_cost_known_before_provider_usage: false
  node_cost_ceiling_exact_for_versioned_limits: true
  budget_reservation_created: false
  network_execution_enabled: false
  execution_enabled: false
  manifest_sha256: string
}

export interface SyntheticSixStepExecutionEnvelopePreview {
  envelope: SyntheticSixStepExecutionEnvelope
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  eval_budget_hard_limit_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  selected_shard_fits_remaining_budget: true
  eval_ledger_persistent: true
  eval_ledger_integrity_verified: true
  encrypted_synthetic_state_artifact_required: true
  preview_created_budget_reservation: false
  network_called: false
  execution_enabled: false
}

export interface RecoveryDrillCheck {
  check_id: string
  status: 'pass'
  observed_failure_code: string | null
}

export interface SyntheticSixStepRecoveryDrillResult {
  drill_version: 'six-step-recovery-drill-v1'
  checkpoint_version: 'six-step-node-checkpoint-receipt-v1'
  artifact_version: 'encrypted-eval-state-artifact-v1'
  state_schema_version: 'synthetic-six-step-state-v1'
  encryption_algorithm: 'AES-256-GCM'
  key_derivation: 'HKDF-SHA256'
  execution_envelope_sha256: string
  plan_sha256: string
  selected_shard_id: string
  case_id: string
  checkpoint_node_key: string
  checkpoint_node_order: number
  next_node_key: string
  artifact_id: string
  state_sha256: string
  artifact_envelope_sha256: string
  ledger_checkpoint_payload_sha256: string
  check_count: 10
  passed_check_count: 10
  checks: RecoveryDrillCheck[]
  encrypted_round_trip_verified: true
  plaintext_absent_from_artifact_and_ledger_storage: true
  ledger_contains_hash_receipt_only: true
  cross_binding_rejected: true
  ciphertext_tamper_rejected: true
  missing_artifact_rejected: true
  completed_node_recall_blocked: true
  next_node_allowed: true
  isolated_sqlite_hash_chain_verified: true
  isolated_resources_deleted: true
  production_eval_ledger_changed: false
  production_state_artifact_store_changed: false
  budget_reservation_created: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
  end_to_end_execution_enabled: false
}

export interface ExecutorDrillCheck {
  check_id: string
  status: 'pass'
  observed_node_key: string | null
  observed_failure_code: string | null
}

export interface ExecutorNodeTrace {
  order: number
  node_key: string
  outcome: 'completed' | 'skipped'
  invocation_count: number
}

export interface SyntheticSingleCaseExecutorDrillResult {
  drill_version: 'single-case-pause-resume-drill-v1'
  executor_version: 'synthetic-single-case-executor-v1'
  route_policy_version: 'single-case-reference-route-v1'
  run_id: string
  selected_shard_id: string
  case_id: string
  total_graph_node_count: 22
  completed_node_count: 12
  skipped_node_count: 10
  successful_checkpoint_count: 12
  checkpoint_before_restart_node_key: 'score_initial'
  resumed_node_key: 'questions_round_1'
  simulated_process_restart_count: 1
  simulated_failure_count: 1
  automatic_retry_count: 0
  final_execution_status: 'completed'
  latest_state_sha256: string
  latest_artifact_envelope_sha256: string
  latest_ledger_checkpoint_sha256: string
  checks: ExecutorDrillCheck[]
  check_count: 17
  passed_check_count: 17
  node_trace: ExecutorNodeTrace[]
  one_node_per_command_verified: true
  checkpoint_pause_verified: true
  process_restart_recovery_verified: true
  recovery_performed_no_node_call: true
  completed_nodes_not_recalled: true
  next_node_binding_verified: true
  failure_preserved_last_checkpoint: true
  failure_triggered_no_automatic_retry: true
  explicit_resume_advanced_next_node: true
  skipped_nodes_not_invoked: true
  dependency_modes_verified: true
  encrypted_state_and_hash_ledger_verified: true
  isolated_ledger_integrity_verified: true
  isolated_resources_deleted: true
  production_eval_ledger_changed: false
  production_state_artifact_store_changed: false
  budget_reservation_created: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
  real_model_execution_enabled: false
}

export interface ExecutionControlDrillCheck {
  check_id: string
  status: 'pass'
  observed_failure_code: string | null
}

export interface SyntheticNodeExecutionControlDrillResult {
  drill_version: 'node-execution-control-drill-v1'
  control_version: 'node-execution-control-v1'
  token_version: 'node-execution-token-v1'
  intent_version: 'node-execution-intent-v1'
  adjudication_version: 'node-execution-adjudication-v1'
  token_ttl_seconds: 600
  token_length: 64
  concurrent_authorization_attempt_count: 2
  successful_intent_claim_count: 1
  rejected_duplicate_claim_count: 1
  automatic_retry_count: 0
  first_uncertain_status: 'uncertain'
  first_manual_resolution: 'aborted'
  evidence_backed_resolution: 'retry_permitted'
  fresh_retry_attempt_sequence: 2
  first_intent_id: string
  fresh_retry_intent_id: string
  control_journal_sha256: string
  check_count: 22
  passed_check_count: 22
  checks: ExecutionControlDrillCheck[]
  execution_token_single_use_verified: true
  execution_token_binding_verified: true
  raw_execution_token_not_persisted: true
  intent_recorded_before_dispatch: true
  concurrent_duplicate_blocked: true
  uncertain_result_blocked_retry: true
  restart_recovered_uncertain_projection: true
  unsupported_human_override_rejected: true
  manual_abort_kept_retry_closed: true
  no_send_evidence_required_for_retry: true
  provider_no_send_evidence_verified: true
  evidence_backed_retry_used_fresh_token_and_intent: true
  isolated_ledger_integrity_verified: true
  isolated_resources_deleted: true
  production_eval_ledger_changed: false
  production_state_artifact_store_changed: false
  budget_reservation_created: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
  real_model_execution_enabled: false
}

export interface NodeTransactionDrillCheck {
  check_id: string
  status: 'pass'
  observed_failure_code: string | null
}

export interface SyntheticNodeTransactionDrillResult {
  drill_version: 'node-transaction-recovery-drill-v1'
  transaction_version: 'node-execution-transaction-v1'
  success_final_status: 'committed'
  pre_send_failure_status: 'failed'
  rejected_response_status: 'failed'
  unknown_result_status: 'uncertain'
  success_provider_invocation_count: 1
  pre_send_provider_invocation_count: 0
  rejected_provider_invocation_count: 1
  unknown_provider_invocation_count: 1
  automatic_retry_count: 0
  simulated_process_restart_count: 2
  success_checkpoint_node_key: 'extract_evidence'
  success_next_node_key: 'match_initial'
  simulated_worst_case_reservation_yuan: number
  simulated_success_actual_cost_yuan: number
  simulated_rejected_actual_cost_yuan: number
  simulated_total_spent_yuan: number
  unknown_active_reservation_yuan: number
  success_transaction_id: string
  transaction_journal_sha256: string
  check_count: 34
  passed_check_count: 34
  checks: NodeTransactionDrillCheck[]
  response_staged_before_checkpoint: true
  restart_reused_encrypted_result_without_provider_recall: true
  checkpoint_commit_idempotent: true
  budget_commit_idempotent: true
  pre_send_failure_released_reservation: true
  rejected_response_charged_without_checkpoint: true
  unknown_result_kept_reservation_and_blocked_retry: true
  encrypted_result_plaintext_absent_from_ledger_and_artifact_storage: true
  isolated_ledger_integrity_verified: true
  isolated_resources_deleted: true
  production_eval_ledger_changed: false
  production_state_artifact_store_changed: false
  production_budget_changed: false
  network_called: false
  model_called: false
  external_actual_cost_yuan: 0
  real_model_execution_enabled: false
}

export interface SingleNodeCanaryPreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleNodeCanaryPreview {
  preview_version: 'single-node-canary-preview-v1'
  confirmation_version: 'single-node-canary-confirmation-v1'
  confirmation_token: string
  confirmation_token_sha256: string
  confirmation_plan_sha256: string
  confirmation_token_ttl_seconds: 600
  expires_at: string
  node_key: 'extract_requirements'
  node_order: 1
  tool: 'extract_job_requirements'
  node_owner: 'cloud_model'
  role_key: 'agent_application'
  synthetic_case_id: string
  scenario_case_ids: string[]
  prompt_bundle_version: 'nine-tool-prompt-contracts-v2-draft'
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  materialized_job_description: string
  materialized_output_contract: string
  materialized_payload: string
  output_contract_sha256: string
  payload_sha256: string
  payload_utf8_bytes: number
  estimated_input_tokens: number
  budgeted_input_tokens: number
  maximum_output_tokens: number
  worst_case_reservation_yuan: number
  actual_cost_known_before_provider_usage: false
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  fits_remaining_budget: true
  field_names: string[]
  source_refs: string[]
  data_classes: Array<'job_sensitive' | 'derived_metadata'>
  check_count: 20
  passed_check_count: 20
  checks: SingleNodeCanaryPreflightCheck[]
  materialized_prompt_user_visible: true
  provider_binding_verified: true
  tool_field_scope_verified: true
  minimum_context_verified: true
  source_boundary_verified: true
  consent_verified: true
  state_version_verified: true
  credential_scan_verified: true
  direct_identity_scan_verified: true
  reserved_placeholder_scan_verified: true
  pricing_tier_verified: true
  token_bound_to_payload_plan_provider_consent_and_cost: true
  token_single_use_required: true
  raw_confirmation_token_persisted: false
  request_audit_written: false
  budget_reservation_created: false
  canary_result_state_commit_enabled: false
  execution_endpoint_available: false
  real_material_included: false
  locked_set_included: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
}

export interface SingleNodeCanaryExecutionPreview {
  preview_version: 'single-node-canary-execution-preview-v1'
  execution_version: 'single-node-canary-live-v1'
  execution_token: string
  execution_token_sha256: string
  execution_plan_sha256: string
  token_ttl_seconds: 600
  expires_at: string
  read_only_preview_version: 'single-node-canary-preview-v1'
  node_key: 'extract_requirements'
  node_order: 1
  tool: 'extract_job_requirements'
  synthetic_case_id: string
  payload_sha256: string
  output_contract_sha256: string
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  maximum_output_tokens: number
  worst_case_reservation_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  exact_payload_matches_read_only_preview: true
  persistent_intent_required_before_dispatch: true
  encrypted_result_staging_required: true
  token_single_use: true
  raw_token_persisted: false
  automatic_retry_enabled: false
  real_material_included: false
  locked_set_included: false
  network_called: false
  model_called: false
  budget_reservation_created: false
  execution_endpoint_available: true
}

export interface SingleNodeCanaryRunResult {
  execution_version: 'single-node-canary-live-v1'
  transaction_version: 'single-node-canary-transaction-v1'
  status: 'completed' | 'failed_before_dispatch' | 'uncertain'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  intent_id: string
  transaction_id: string
  execution_plan_sha256: string
  payload_sha256: string
  provider_request_id: string | null
  model_snapshot: string
  synthetic_case_id: string
  case_result: ExtractRequirementsCaseResult | null
  input_tokens: number | null
  output_tokens: number | null
  actual_cost_yuan: number | null
  worst_case_reservation_yuan: number
  reservation_status: 'committed' | 'released' | 'held'
  failure_code: string | null
  provider_dispatch_attempted: boolean
  provider_result_durably_staged: boolean
  encrypted_result_artifact_id: string | null
  automatic_retry_count: 0
  retry_permitted: false
  real_material_included: false
  locked_set_included: false
  agent_state_committed: false
  next_graph_node_executed: false
}

export interface SingleCaseFixture {
  fixture_version: 'single-case-agent-strong-weak-fixture-v2'
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  role_key: 'agent_application'
  role_label: 'AI 应用或 Agent'
  evidence_shape: 'strong_but_weakly_expressed'
  split: 'calibration'
  gold_status: 'mentor_prelabel_pending_human_confirmation'
  job_description: string
  resume_text: string
  requirement_confirmation_policy: string
  clarification_answer_policy: string
  optimization_decision_policy: string
  final_confirmation_policy: string
  fixture_decisions_are_not_user_consent: true
  real_material_included: false
  locked_set_included: false
}

export interface MaterializedInitialNodeRequest {
  node_order: 1 | 2
  node_key: 'extract_requirements' | 'extract_evidence'
  tool: 'extract_job_requirements' | 'extract_resume_evidence'
  field_names: string[]
  source_refs: string[]
  materialized_payload: string
  payload_sha256: string
  payload_utf8_bytes: number
  estimated_input_tokens: number
  budgeted_input_tokens: number
  maximum_output_tokens: number
  materialized_worst_case_cost_yuan: number
  network_called: false
  budget_reservation_created: false
}

export interface SingleCaseNodePreflight {
  order: number
  node_key: string
  tool: string
  owner: 'cloud_model' | 'deterministic_code'
  user_step: number
  business_stage: string
  depends_on: string[]
  dependency_mode: 'all' | 'any' | 'all_executed'
  condition: string
  context_resolution:
    | 'materialized_now'
    | 'validated_upstream_required'
    | 'deterministic_local_only'
  allowed_context_fields: string[]
  forbidden_context_fields: string[]
  maximum_budgeted_input_tokens: number
  maximum_output_tokens: number
  node_worst_case_cost_yuan: number
  checkpoint_after_success: true
  failure_preserves_previous_checkpoint: true
}

export interface SingleCasePreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseSixStepLivePreflight {
  preview_version: 'single-case-six-step-live-preflight-v2'
  fixture: SingleCaseFixture
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  single_node_canary_transaction_id: string
  single_node_canary_eval_gate: 'pass'
  node_count: 22
  model_node_count: 19
  deterministic_node_count: 3
  minimum_model_call_count: 7
  maximum_model_call_count: 19
  conditional_model_node_count: 12
  minimum_model_node_keys: string[]
  conditional_model_node_keys: string[]
  materialized_initial_node_count: 2
  downstream_dynamic_model_node_count: 17
  maximum_budgeted_input_tokens: 172032
  maximum_output_tokens: 45056
  case_worst_case_cost_yuan: number
  materialized_initial_cost_ceiling_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_reserved_yuan: number
  eval_budget_remaining_yuan: number
  node_preflights: SingleCaseNodePreflight[]
  materialized_initial_requests: MaterializedInitialNodeRequest[]
  user_checkpoint_boundaries: string[]
  check_count: 24
  passed_check_count: 24
  checks: SingleCasePreflightCheck[]
  downstream_prompts_must_be_materialized_just_in_time: true
  each_node_requires_fresh_privacy_budget_and_state_preflight: true
  one_node_per_execution_command_required: true
  automatic_retry_enabled: false
  provider_switch_enabled: false
  prompt_or_result_persisted_by_preview: false
  execution_token_issued: false
  execution_endpoint_available: false
  budget_reservation_created: false
  request_audit_written: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
  preview_sha256: string
}

export interface SingleCaseBootstrapCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseExecutionBootstrapPreview {
  preview_version: 'single-case-live-execution-bootstrap-v1'
  executor_version: 'synthetic-single-case-executor-v1'
  run_id: 'm4-5i-single-node-canary-v1'
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  source_tool_case_id: string
  source_transaction_id: string
  source_artifact_id: string
  source_artifact_state_sha256: string
  source_artifact_envelope_sha256: string
  source_receipt_sha256: string
  source_output_object_sha256: string
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  completed_node_count: 1
  completed_node_keys: ['extract_requirements']
  next_node_order: 2
  next_node_key: 'extract_evidence'
  next_tool: 'extract_resume_evidence'
  next_request: MaterializedInitialNodeRequest
  cumulative_input_tokens: number
  cumulative_output_tokens: number
  cumulative_actual_cost_yuan: number
  next_node_worst_case_cost_yuan: number
  eval_budget_remaining_yuan: number
  check_count: 21
  passed_check_count: 21
  checks: SingleCaseBootstrapCheck[]
  bootstrap_manifest_sha256: string
  source_result_plaintext_included: false
  source_artifact_authenticated: true
  source_checkpoint_ready_for_controlled_rebinding: true
  direct_cross_case_adoption_forbidden: true
  one_node_per_future_command: true
  downstream_prompt_materialization_deferred: true
  checkpoint_import_performed: false
  execution_token_issued: false
  execution_endpoint_available: false
  budget_reservation_created: false
  request_audit_written: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
}

export interface NodeExecutionTokenBinding {
  token_version: 'node-execution-token-v1'
  run_id: string
  shard_id: string
  case_id: string
  node_key: string
  node_order: number
  node_tool: string
  attempt_sequence: number
  checkpoint_artifact_id: string
  checkpoint_state_sha256: string
  checkpoint_artifact_envelope_sha256: string
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  consent_id: string
}

export interface NodeExecutionTokenPreview {
  control_version: 'node-execution-control-v1'
  execution_token: string
  execution_token_sha256: string
  binding_sha256: string
  binding: NodeExecutionTokenBinding
  issued_at: string
  expires_at: string
  token_ttl_seconds: 600
  token_single_use: true
  raw_token_persisted: false
  intent_recorded: false
  network_called: false
  model_called: false
}

export interface SingleCaseCheckpointHandoffCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseCheckpointHandoffResult {
  handoff_version: 'single-case-checkpoint-handoff-v1'
  source_run_id: string
  target_run_id: string
  source_tool_case_id: string
  target_case_id: 'core-agent_application-strong_but_weakly_expressed'
  source_transaction_id: string
  source_artifact_id: string
  source_receipt_sha256: string
  source_state_sha256: string
  source_output_object_sha256: string
  target_artifact_id: string
  target_receipt_sha256: string
  target_state_sha256: string
  target_artifact_envelope_sha256: string
  mapping_proof_sha256: string
  handoff_manifest_sha256: string
  completed_node_keys: ['extract_requirements']
  next_node_order: 2
  next_node_key: 'extract_evidence'
  next_tool: 'extract_resume_evidence'
  next_request: MaterializedInitialNodeRequest
  cumulative_input_tokens: number
  cumulative_output_tokens: number
  cumulative_actual_cost_yuan: number
  next_node_worst_case_cost_yuan: number
  eval_budget_remaining_yuan: number
  execution_confirmation: NodeExecutionTokenPreview
  check_count: 20
  passed_check_count: 20
  checks: SingleCaseCheckpointHandoffCheck[]
  source_result_plaintext_included: false
  target_state_plaintext_included: false
  source_artifact_preserved: true
  target_artifact_new_identity_verified: true
  checkpoint_rebound_and_encrypted: true
  checkpoint_imported: true
  checkpoint_import_idempotent: true
  execution_token_issued: true
  execution_intent_recorded: false
  next_node_executed: false
  budget_reservation_created: false
  request_audit_written: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
}

export interface SingleCaseNextNodePreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseNextNodeExecutionPreview {
  preview_version: 'single-case-next-node-execution-preview-v1'
  execution_version: 'single-case-next-node-live-v1'
  execution_confirmation: NodeExecutionTokenPreview
  execution_plan_sha256: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: string
  source_checkpoint_artifact_id: string
  source_checkpoint_state_sha256: string
  source_checkpoint_envelope_sha256: string
  node_key: 'extract_evidence'
  node_order: 2
  tool: 'extract_resume_evidence'
  prompt_contract_version: 'extract-resume-evidence-prompt-v2'
  eval_policy_version: 'extract-resume-evidence-eval-v2'
  materialized_resume_text: string
  materialized_output_contract: string
  materialized_payload: string
  payload_sha256: string
  output_contract_sha256: string
  payload_utf8_bytes: number
  estimated_input_tokens: number
  budgeted_input_tokens: number
  maximum_output_tokens: 1024
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  worst_case_reservation_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  check_count: 24
  passed_check_count: 24
  checks: SingleCaseNextNodePreflightCheck[]
  exact_checkpoint_bound: true
  exact_payload_matches_six_step_preflight: true
  one_billable_call_maximum: true
  semantic_eval_required_before_checkpoint_commit: true
  encrypted_result_staging_required: true
  next_graph_node_execution_forbidden: true
  raw_token_persisted: false
  automatic_retry_enabled: false
  real_material_included: false
  locked_set_included: false
  network_called: false
  model_called: false
  budget_reservation_created: false
  request_audit_written: false
  actual_cost_yuan: 0
  execution_endpoint_available: true
}

export interface SingleCaseNextNodeRunResult {
  execution_version: 'single-case-next-node-live-v1'
  transaction_version: 'single-case-next-node-transaction-v1'
  status: 'completed' | 'failed_before_dispatch' | 'uncertain'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: string
  node_key: 'extract_evidence'
  node_order: 2
  tool: 'extract_resume_evidence'
  intent_id: string
  transaction_id: string
  execution_plan_sha256: string
  payload_sha256: string
  source_checkpoint_artifact_id: string
  checkpoint_after_artifact_id: string | null
  provider_request_id: string | null
  model_snapshot: string
  case_result: ResumeEvidenceCaseResult | null
  input_tokens: number | null
  output_tokens: number | null
  actual_cost_yuan: number | null
  worst_case_reservation_yuan: number
  reservation_status: 'committed' | 'released' | 'held'
  failure_code: string | null
  provider_dispatch_attempted: boolean
  provider_result_durably_staged: boolean
  formal_eval_checkpoint_committed: boolean
  completed_node_keys: string[]
  next_node_keys: string[]
  automatic_retry_count: 0
  retry_permitted: false
  real_material_included: false
  locked_set_included: false
  business_agent_state_committed: false
  next_graph_node_executed: false
}

export interface SingleCaseMatchNodePreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseMatchNodeExecutionPreview {
  preview_version: 'single-case-match-node-execution-preview-v1'
  execution_version: 'single-case-match-node-live-v1'
  execution_confirmation: NodeExecutionTokenPreview
  execution_plan_sha256: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: string
  source_checkpoint_artifact_id: string
  source_checkpoint_state_sha256: string
  source_checkpoint_envelope_sha256: string
  upstream_requirements_object_sha256: string
  upstream_evidence_object_sha256: string
  trusted_projection_sha256: string
  node_key: 'match_initial'
  node_order: 3
  tool: 'match_requirements_to_evidence'
  prompt_contract_version: 'match-requirements-to-evidence-prompt-v4'
  eval_policy_version: 'match-requirements-to-evidence-eval-v4'
  materialized_requirements: string
  materialized_evidence: string
  materialized_output_contract: string
  materialized_payload: string
  payload_sha256: string
  output_contract_sha256: string
  payload_utf8_bytes: number
  estimated_input_tokens: number
  budgeted_input_tokens: number
  maximum_output_tokens: 1024
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  worst_case_reservation_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  check_count: 28
  passed_check_count: 28
  checks: SingleCaseMatchNodePreflightCheck[]
  upstream_provider_outputs_revalidated: true
  deterministic_state_projection_used: true
  exact_checkpoint_bound: true
  one_billable_call_maximum: true
  semantic_eval_required_before_checkpoint_commit: true
  encrypted_result_staging_required: true
  next_graph_node_execution_forbidden: true
  raw_upstream_output_exposed: false
  raw_token_persisted: false
  automatic_retry_enabled: false
  real_material_included: false
  locked_set_included: false
  network_called: false
  model_called: false
  budget_reservation_created: false
  request_audit_written: false
  actual_cost_yuan: 0
  execution_endpoint_available: true
}

export interface SingleCaseMatchNodeRunResult {
  execution_version: 'single-case-match-node-live-v1'
  transaction_version: 'single-case-match-node-transaction-v1'
  status: 'completed' | 'failed_before_dispatch' | 'uncertain'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: string
  node_key: 'match_initial'
  node_order: 3
  tool: 'match_requirements_to_evidence'
  intent_id: string
  transaction_id: string
  execution_plan_sha256: string
  payload_sha256: string
  trusted_projection_sha256: string
  source_checkpoint_artifact_id: string
  checkpoint_after_artifact_id: string | null
  provider_request_id: string | null
  model_snapshot: string
  case_result: MatchRequirementsCaseResult | null
  input_tokens: number | null
  output_tokens: number | null
  actual_cost_yuan: number | null
  worst_case_reservation_yuan: number
  reservation_status: 'committed' | 'released' | 'held'
  failure_code: string | null
  provider_dispatch_attempted: boolean
  provider_result_durably_staged: boolean
  formal_eval_checkpoint_committed: boolean
  completed_node_keys: string[]
  next_node_keys: string[]
  automatic_retry_count: 0
  retry_permitted: false
  real_material_included: false
  locked_set_included: false
  business_agent_state_committed: false
  next_graph_node_executed: false
}

export interface ScorePolicySnapshot {
  version: string
  base_scores: Record<string, number>
  evidence_coefficients: Record<string, number>
  duplicate_discounts: number[]
  minimum_single_value_coverage: number
  calibration_status: string
}

export interface SingleCaseScoreNodePreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseScoreNodeExecutionPreview {
  preview_version: 'single-case-score-node-preview-v1'
  execution_version: 'single-case-score-node-local-v1'
  execution_confirmation: NodeExecutionTokenPreview
  execution_plan_sha256: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  node_key: 'score_initial'
  node_order: 4
  tool: 'calculate_match_score'
  source_checkpoint_artifact_id: string
  source_checkpoint_state_sha256: string
  source_checkpoint_envelope_sha256: string
  source_match_transaction_id: string
  upstream_checkpoint_artifact_id: string
  trusted_projection_sha256: string
  requirements_sha256: string
  evidence_sha256: string
  matches_sha256: string
  score_sha256: string
  score_policy: ScorePolicySnapshot
  score: MatchScore
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  check_count: 24
  passed_check_count: 24
  checks: SingleCaseScoreNodePreflightCheck[]
  upstream_outputs_revalidated: true
  match_eval_revalidated: true
  deterministic_score_recomputed: true
  encrypted_result_staging_required: true
  next_graph_node_execution_forbidden: true
  provider_dispatch_allowed: false
  budget_mutation_allowed: false
  network_called: false
  model_called: false
  input_tokens: 0
  output_tokens: 0
  actual_cost_yuan: 0
  real_material_included: false
}

export interface SingleCaseScoreNodeRunResult {
  execution_version: 'single-case-score-node-local-v1'
  transaction_version: 'single-case-score-node-transaction-v1'
  status: 'completed' | 'failed_before_commit'
  deterministic_gate: 'pass' | 'fail'
  completed_at: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  node_key: 'score_initial'
  node_order: 4
  tool: 'calculate_match_score'
  intent_id: string
  transaction_id: string
  execution_plan_sha256: string
  source_checkpoint_artifact_id: string
  checkpoint_after_artifact_id: string | null
  score: MatchScore | null
  score_sha256: string
  failure_code: string | null
  provider_dispatch_attempted: false
  network_called: false
  model_called: false
  budget_mutated: false
  input_tokens: 0
  output_tokens: 0
  actual_cost_yuan: 0
  provider_result_durably_staged: false
  deterministic_result_durably_staged: boolean
  formal_checkpoint_committed: boolean
  completed_node_keys: string[]
  next_node_keys: string[]
  next_graph_node_executed: false
  automatic_retry_count: 0
  real_material_included: false
}

export interface SelectedClarificationGapPreview {
  requirement_id: string
  normalized_skill: string
  importance: number
  match_status: string
  estimated_information_gain: number
  selection_rank: number
  related_evidence_ids: string[]
  evidence_ids_remain_local: true
}

export interface SingleCaseQuestionsNodePreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseQuestionsNodePreflight {
  preview_version: 'single-case-questions-node-preflight-v1'
  confirmation_version: 'single-case-questions-node-confirmation-v1'
  confirmation_token: string
  confirmation_token_sha256: string
  confirmation_plan_sha256: string
  confirmation_token_ttl_seconds: 600
  expires_at: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: 'single-case-agent-application-questions-round-1-v1'
  node_key: 'questions_round_1'
  node_order: 5
  tool: 'generate_clarification_questions'
  node_owner: 'cloud_model'
  prompt_contract_version: 'generate-clarification-questions-prompt-v2'
  eval_policy_version: 'generate-clarification-questions-eval-v2'
  finalization_policy_version: 'clarification-questions-finalization-v2'
  clarification_policy_version: 'm4-clarification-policy-v1'
  source_checkpoint_artifact_id: string
  source_checkpoint_state_sha256: string
  source_checkpoint_envelope_sha256: string
  source_score_transaction_id: string
  score_sha256: string
  trusted_projection_sha256: string
  clarification_history_sha256: string
  deterministic_selection_sha256: string
  round_number: 1
  question_budget: 3
  candidate_gap_count: number
  selected_gap_count: number
  deferred_gap_count: number
  below_threshold_gap_count: number
  selected_gaps: SelectedClarificationGapPreview[]
  deferred_requirement_ids: string[]
  below_threshold_requirement_ids: string[]
  materialized_gaps: string
  materialized_question_history_index: string
  materialized_output_contract: string
  materialized_payload: string
  payload_sha256: string
  output_contract_sha256: string
  payload_utf8_bytes: number
  estimated_input_tokens: number
  budgeted_input_tokens: number
  maximum_output_tokens: 1536
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  worst_case_reservation_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  check_count: 30
  passed_check_count: 30
  checks: SingleCaseQuestionsNodePreflightCheck[]
  deterministic_gap_selection_used: true
  model_may_only_draft_language: true
  deterministic_finalization_required: true
  exact_checkpoint_bound: true
  score_revalidated: true
  evidence_fragments_sent_to_model: false
  raw_job_description_included: false
  raw_resume_text_included: false
  chat_history_included: false
  scoring_context_included: false
  locked_set_included: false
  real_material_included: false
  raw_confirmation_token_persisted: false
  request_audit_written: false
  budget_reservation_created: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
  execution_endpoint_available: false
}

export interface SingleCaseQuestionsNodeExecutionPreview {
  preview_version: 'single-case-questions-node-execution-preview-v1'
  execution_version: 'single-case-questions-node-live-v1'
  execution_confirmation: NodeExecutionTokenPreview
  execution_plan_sha256: string
  read_only_preflight: SingleCaseQuestionsNodePreflight
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: 'single-case-agent-application-questions-round-1-v1'
  node_key: 'questions_round_1'
  node_order: 5
  tool: 'generate_clarification_questions'
  source_checkpoint_artifact_id: string
  source_checkpoint_state_sha256: string
  source_checkpoint_envelope_sha256: string
  deterministic_selection_sha256: string
  payload_sha256: string
  output_contract_sha256: string
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  worst_case_reservation_yuan: number
  check_count: 34
  passed_check_count: 34
  one_billable_call_maximum: true
  semantic_eval_required_before_checkpoint_commit: true
  deterministic_finalization_required: true
  encrypted_result_staging_required: true
  next_graph_node_execution_forbidden: true
  automatic_retry_enabled: false
  real_material_included: false
  locked_set_included: false
  network_called: false
  model_called: false
  budget_reservation_created: false
  actual_cost_yuan: 0
  execution_endpoint_available: true
}

export interface SingleCaseQuestionsNodeRunResult {
  execution_version: 'single-case-questions-node-live-v1'
  transaction_version: 'single-case-questions-node-transaction-v1'
  status: 'completed' | 'failed_before_dispatch' | 'uncertain'
  eval_gate: 'pass' | 'fail' | 'not_evaluated'
  completed_at: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: 'single-case-agent-application-questions-round-1-v1'
  node_key: 'questions_round_1'
  node_order: 5
  tool: 'generate_clarification_questions'
  intent_id: string
  transaction_id: string
  execution_plan_sha256: string
  payload_sha256: string
  deterministic_selection_sha256: string
  source_checkpoint_artifact_id: string
  checkpoint_after_artifact_id: string | null
  provider_request_id: string | null
  model_snapshot: string
  case_result: ClarificationQuestionsCaseResult | null
  question_set: ClarificationQuestionSet | null
  question_set_sha256: string | null
  input_tokens: number | null
  output_tokens: number | null
  actual_cost_yuan: number | null
  worst_case_reservation_yuan: number
  reservation_status: 'committed' | 'released' | 'held'
  failure_code: string | null
  provider_dispatch_attempted: boolean
  provider_result_durably_staged: boolean
  formal_eval_checkpoint_committed: boolean
  completed_node_keys: string[]
  next_node_keys: string[]
  automatic_retry_count: 0
  retry_permitted: false
  real_material_included: false
  locked_set_included: false
  business_agent_state_committed: false
  next_graph_node_executed: false
}

export interface FirstAnswerStatementPreview {
  statement_id: string
  text: string
  start: number
  end: number
  exact_source_span_verified: true
}

export interface SingleCaseFirstAnswerPreflightCheck {
  check_id: string
  status: 'pass'
}

export interface SingleCaseFirstAnswerPreflight {
  preview_version: 'single-case-first-answer-stop-preflight-v1'
  confirmation_version: 'single-case-first-answer-submission-confirmation-v1'
  fixture_version: 'single-case-first-answer-agent-synthetic-v1'
  confirmation_token: string
  confirmation_token_sha256: string
  confirmation_plan_sha256: string
  confirmation_token_ttl_seconds: 600
  expires_at: string
  run_id: string
  case_id: 'core-agent_application-strong_but_weakly_expressed'
  calibration_case_id: 'single-case-agent-application-first-answer-v1'
  node_key: 'validate_round_1_answer_1'
  node_order: 6
  tool: 'validate_user_evidence'
  node_owner: 'cloud_model'
  prompt_contract_version: 'validate-user-evidence-prompt-v3'
  eval_policy_version: 'validate-user-evidence-eval-v3'
  finalization_policy_version: 'user-evidence-finalization-v3'
  source_checkpoint_artifact_id: string
  source_checkpoint_state_sha256: string
  source_checkpoint_envelope_sha256: string
  source_questions_transaction_id: string
  question_set_sha256: string
  first_question_sha256: string
  first_question_id: string
  first_question_requirement_id: string
  first_question_skill: 'Agent'
  first_question_prompt: string
  first_question_truthfulness_reminder: string
  first_question_selection_rank: 1
  answer_event_id: string
  answer_experience_level: 'did'
  synthetic_answer_text: string
  synthetic_answer_sha256: string
  answer_statements: FirstAnswerStatementPreview[]
  synthetic_answer_not_user_claim: true
  human_submission_required: true
  materialized_question: string
  materialized_answer: string
  materialized_requirements: string
  materialized_evidence: string
  materialized_conflicts: string
  materialized_output_contract: string
  materialized_payload: string
  payload_sha256: string
  output_contract_sha256: string
  payload_utf8_bytes: number
  estimated_input_tokens: number
  budgeted_input_tokens: number
  maximum_output_tokens: 2048
  plan_sha256: string
  execution_envelope_sha256: string
  component_manifest_sha256: string
  provider_binding_sha256: string
  provider_id: string
  endpoint: string
  model_snapshot: string
  consent_id: string
  privacy_policy_version: string
  price_version: string
  configuration_version: number
  worst_case_reservation_yuan: number
  eval_budget_spent_yuan: number
  eval_budget_preexisting_reserved_yuan: number
  eval_budget_remaining_yuan: number
  check_count: 32
  passed_check_count: 32
  checks: SingleCaseFirstAnswerPreflightCheck[]
  exact_checkpoint_bound: true
  first_question_bound: true
  answer_source_spans_verified: true
  current_question_only: true
  other_questions_included: false
  raw_job_description_included: false
  raw_resume_text_included: false
  chat_history_included: false
  scoring_context_included: false
  locked_set_included: false
  real_material_included: false
  raw_confirmation_token_persisted: false
  answer_event_persisted: false
  request_audit_written: false
  budget_reservation_created: false
  network_called: false
  model_called: false
  actual_cost_yuan: 0
  answer_submission_endpoint_available: false
  node_execution_endpoint_available: false
}

export interface BailianSetupStatus {
  provider_id: 'alibaba-cloud-bailian'
  provider_name: '阿里云百炼（自研千问）'
  region: 'cn-beijing'
  workspace_id: string | null
  endpoint: string | null
  model_snapshot: string
  adapter_version: string
  certification_level:
    | 'policy-reviewed-adapter-mock-only'
    | 'synthetic-live-smoke-verified'
    | 'extract-requirements-live-eval-passed'
    | 'resume-evidence-live-eval-passed'
    | 'match-requirements-live-eval-passed'
    | 'clarification-questions-live-eval-passed'
    | 'user-evidence-live-eval-passed'
    | 'optimization-plan-live-eval-passed'
    | 'targeted-resume-live-eval-passed'
    | 'reviewer-defense-live-eval-passed'
    | 'nine-tool-component-eval-passed'
  api_key_configured: boolean
  configuration_complete: boolean
  consent_granted: boolean
  consent_id: string | null
  consent_granted_at: string | null
  allowed_purpose: 'model_eval_runner'
  allowed_data_classes: Array<'job_sensitive' | 'derived_metadata'>
  training_use_disabled: true
  retention_rule: string
  privacy_policy_version: string
  price_version: string
  reviewed_at: string
  live_smoke_available: boolean
  last_smoke_result: BailianSmokeResult | null
  live_extract_requirements_eval_available: boolean
  last_extract_requirements_eval: ExtractRequirementsEvalWaveResult | null
  live_resume_evidence_eval_available: boolean
  last_resume_evidence_eval: ResumeEvidenceEvalWaveResult | null
  live_match_requirements_eval_available: boolean
  last_match_requirements_eval: MatchRequirementsEvalWaveResult | null
  live_clarification_questions_eval_available: boolean
  last_clarification_questions_eval: ClarificationQuestionsEvalWaveResult | null
  user_evidence_eval_preview_available: boolean
  last_user_evidence_eval: UserEvidenceEvalWaveResult | null
  optimization_plan_eval_preview_available: boolean
  last_optimization_plan_eval: OptimizationPlanEvalWaveResult | null
  targeted_resume_eval_preview_available: boolean
  last_targeted_resume_eval: TargetedResumeEvalWaveResult | null
  reviewer_eval_preview_available: boolean
  last_reviewer_eval: ReviewerEvalWaveResult | null
  component_certification: ComponentCertificationAudit
  six_step_eval_contract_preview_available: boolean
  six_step_execution_envelope_preview_available: boolean
  six_step_recovery_drill_available: boolean
  six_step_single_case_executor_drill_available: boolean
  six_step_node_execution_control_drill_available: boolean
  six_step_node_transaction_drill_available: boolean
  six_step_single_node_canary_preview_available: boolean
  single_node_canary_execution_available: boolean
  last_single_node_canary_result: SingleNodeCanaryRunResult | null
  single_case_six_step_preflight_available: boolean
  single_case_execution_bootstrap_preview_available: boolean
  last_single_case_next_node_result: SingleCaseNextNodeRunResult | null
  single_case_match_node_execution_available: boolean
  last_single_case_match_node_result: SingleCaseMatchNodeRunResult | null
  single_case_score_node_execution_available: boolean
  last_single_case_score_node_result: SingleCaseScoreNodeRunResult | null
  single_case_questions_node_preflight_available: boolean
  single_case_questions_node_execution_available: boolean
  last_single_case_questions_node_result: SingleCaseQuestionsNodeRunResult | null
  single_case_first_answer_preflight_available: boolean
  eval_ledger_persistent: boolean
  eval_ledger_integrity_verified: boolean
  eval_budget_spent_yuan: number
  eval_budget_remaining_yuan: number
  real_material_enabled: false
  official_sources: ProviderPolicySource[]
}

export interface AgentApiErrorPayload {
  error: {
    code: string
    message: string
  }
}
