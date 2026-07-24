import type {
  AgentApiErrorPayload,
  AgentSession,
  BootstrapResponse,
  BailianSetupStatus,
  BailianSmokePreview,
  BailianSmokeResult,
  ClarificationQuestionsEvalWavePreview,
  ClarificationQuestionsEvalWaveResult,
  ExtractRequirementsEvalWavePreview,
  ExtractRequirementsEvalWaveResult,
  MatchRequirementsEvalWavePreview,
  MatchRequirementsEvalWaveResult,
  OptimizationPlanEvalPreview,
  OptimizationPlanEvalWaveResult,
  ReviewerEvalPreview,
  ReviewerEvalWaveResult,
  TargetedResumeEvalPreview,
  TargetedResumeEvalWaveResult,
  ResumeEvidenceEvalWavePreview,
  ResumeEvidenceEvalWaveResult,
  ExperienceLevel,
  FileImportPreview,
  FileImportResponse,
  DeleteSavedProjectResponse,
  OpenSavedProjectResponse,
  OptimizationDecisionKind,
  PdfRenderSettings,
  SavedProjectListResponse,
  SavedProjectResponse,
  SavedProjectSummary,
  SessionResponse,
  SyntheticSixStepEvalContractPreview,
  SyntheticSixStepExecutionEnvelopePreview,
  SyntheticSixStepRecoveryDrillResult,
  SyntheticSingleCaseExecutorDrillResult,
  SyntheticNodeExecutionControlDrillResult,
  SyntheticNodeTransactionDrillResult,
  SingleNodeCanaryPreview,
  SingleNodeCanaryExecutionPreview,
  SingleNodeCanaryRunResult,
  SingleCaseSixStepLivePreflight,
  SingleCaseExecutionBootstrapPreview,
  SingleCaseCheckpointHandoffResult,
  SingleCaseNextNodeExecutionPreview,
  SingleCaseNextNodeRunResult,
  SingleCaseMatchNodeExecutionPreview,
  SingleCaseMatchNodeRunResult,
  SingleCaseScoreNodeExecutionPreview,
  SingleCaseScoreNodeRunResult,
  SingleCaseQuestionsNodePreflight,
  SingleCaseQuestionsNodeExecutionPreview,
  SingleCaseQuestionsNodeRunResult,
  SingleCaseFirstAnswerPreflight,
  UserEvidenceEvalWavePreview,
  UserEvidenceEvalWaveResult,
} from '../types/agent'

export interface ClarificationAnswerPayload {
  question_id: string
  experience_level: ExperienceLevel
  raw_text: string
  details: {
    task?: string
    actions?: string
    tools_or_methods?: string
    challenge?: string
    result?: string
    decisions?: string
    collaboration_boundaries?: string
  }
}

export interface OptimizationDecisionPayload {
  change_id: string
  kind: OptimizationDecisionKind
  edited_text?: string
}

const API_BASE = import.meta.env.VITE_AGENT_API_BASE ?? 'http://127.0.0.1:8000'

let launchCredentials: BootstrapResponse | null = null

function requireLaunchCredentials(): BootstrapResponse {
  if (!launchCredentials) {
    throw new AgentApiError('not_bootstrapped', '本地 Agent 尚未建立安全启动会话。', 401)
  }
  return launchCredentials
}

function encodeFileName(value: string): string {
  const bytes = new TextEncoder().encode(value)
  let binary = ''
  bytes.forEach(byte => {
    binary += String.fromCharCode(byte)
  })
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export class AgentApiError extends Error {
  readonly code: string
  readonly status: number

  constructor(
    code: string,
    message: string,
    status: number,
  ) {
    super(message)
    this.name = 'AgentApiError'
    this.code = code
    this.status = status
  }
}

async function parseError(response: Response): Promise<AgentApiError> {
  try {
    const payload = (await response.json()) as AgentApiErrorPayload
    return new AgentApiError(
      payload.error?.code ?? 'request_failed',
      payload.error?.message ?? '本地 Agent 请求失败。',
      response.status,
    )
  } catch {
    return new AgentApiError('request_failed', '本地 Agent 请求失败。', response.status)
  }
}

async function request<T>(
  path: string,
  options: {
    method: 'GET' | 'POST'
    body?: object
    authenticated?: boolean
  },
): Promise<T> {
  const headers = new Headers()
  if (options.method === 'POST') {
    headers.set('content-type', 'application/json')
  }
  if (options.authenticated) {
    const credentials = requireLaunchCredentials()
    headers.set('x-agent-session', credentials.session_token)
    if (options.method === 'POST') {
      headers.set('x-csrf-token', credentials.csrf_token)
    }
  }

  const response = await fetch(`${API_BASE}${path}`, {
    method: options.method,
    headers,
    body: options.method === 'POST' ? JSON.stringify(options.body ?? {}) : undefined,
    credentials: 'omit',
    cache: 'no-store',
  })
  if (!response.ok) {
    throw await parseError(response)
  }
  return (await response.json()) as T
}

export async function bootstrapAgent(): Promise<void> {
  launchCredentials = await request<BootstrapResponse>('/api/bootstrap', {
    method: 'POST',
    body: {},
  })
}

export async function createAgentSession(): Promise<AgentSession> {
  const response = await request<SessionResponse>('/api/sessions', {
    method: 'POST',
    authenticated: true,
  })
  return response.session
}

export async function getBailianSetupStatus(): Promise<BailianSetupStatus> {
  return request<BailianSetupStatus>('/api/provider-setup', {
    method: 'GET',
    authenticated: true,
  })
}

export async function configureBailianProvider(input: {
  workspace_id: string
  api_key: string
}): Promise<BailianSetupStatus> {
  return request<BailianSetupStatus>('/api/provider-setup/configure', {
    method: 'POST',
    authenticated: true,
    body: {
      ...input,
      confirm_beijing_region: true,
      confirm_pay_as_you_go: true,
      confirm_self_provided_qwen_only: true,
      confirm_local_credential_storage: true,
    },
  })
}

export async function grantBailianSyntheticEvalConsent(
  status: BailianSetupStatus,
): Promise<BailianSetupStatus> {
  if (!status.endpoint) {
    throw new AgentApiError('bailian_configuration_incomplete', '百炼端点尚未配置。', 409)
  }
  return request<BailianSetupStatus>('/api/provider-setup/consent', {
    method: 'POST',
    authenticated: true,
    body: {
      endpoint: status.endpoint,
      privacy_policy_version: status.privacy_policy_version,
      purpose: 'model_eval_runner',
      confirm_synthetic_data_only: true,
      confirm_data_categories: true,
      confirm_training_and_retention: true,
      confirm_provider_endpoint_and_model: true,
    },
  })
}

export async function revokeBailianConsent(): Promise<BailianSetupStatus> {
  return request<BailianSetupStatus>('/api/provider-setup/consent/revoke', {
    method: 'POST',
    authenticated: true,
    body: { confirm_revoke: true },
  })
}

export async function deleteBailianConfiguration(): Promise<BailianSetupStatus> {
  return request<BailianSetupStatus>('/api/provider-setup/delete', {
    method: 'POST',
    authenticated: true,
    body: { confirm_delete_credentials: true },
  })
}

export async function prepareBailianSyntheticSmoke(): Promise<BailianSmokePreview> {
  return request<BailianSmokePreview>('/api/provider-setup/smoke/prepare', {
    method: 'POST',
    authenticated: true,
    body: {},
  })
}

export async function runBailianSyntheticSmoke(
  preview: BailianSmokePreview,
): Promise<BailianSmokeResult> {
  return request<BailianSmokeResult>('/api/provider-setup/smoke/run', {
    method: 'POST',
    authenticated: true,
    body: {
      preview_token: preview.preview_token,
      endpoint: preview.endpoint,
      model_snapshot: preview.model_snapshot,
      consent_id: preview.consent_id,
      privacy_policy_version: preview.privacy_policy_version,
      price_version: preview.price_version,
      confirm_single_billable_synthetic_call: true,
      confirm_no_real_material: true,
      confirm_cost_ceiling: true,
    },
  })
}

export async function prepareExtractRequirementsEvalWave(
): Promise<ExtractRequirementsEvalWavePreview> {
  return request<ExtractRequirementsEvalWavePreview>(
    '/api/provider-setup/eval/extract-job-requirements/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runExtractRequirementsEvalWave(
  preview: ExtractRequirementsEvalWavePreview,
): Promise<ExtractRequirementsEvalWaveResult> {
  return request<ExtractRequirementsEvalWaveResult>(
    '/api/provider-setup/eval/extract-job-requirements/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_locked_set_excluded: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareResumeEvidenceEvalWave(
): Promise<ResumeEvidenceEvalWavePreview> {
  return request<ResumeEvidenceEvalWavePreview>(
    '/api/provider-setup/eval/extract-resume-evidence/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runResumeEvidenceEvalWave(
  preview: ResumeEvidenceEvalWavePreview,
): Promise<ResumeEvidenceEvalWaveResult> {
  return request<ResumeEvidenceEvalWaveResult>(
    '/api/provider-setup/eval/extract-resume-evidence/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_locked_set_excluded: true,
        confirm_no_job_description: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareMatchRequirementsEvalWave(
): Promise<MatchRequirementsEvalWavePreview> {
  return request<MatchRequirementsEvalWavePreview>(
    '/api/provider-setup/eval/match-requirements-to-evidence/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runMatchRequirementsEvalWave(
  preview: MatchRequirementsEvalWavePreview,
): Promise<MatchRequirementsEvalWaveResult> {
  return request<MatchRequirementsEvalWaveResult>(
    '/api/provider-setup/eval/match-requirements-to-evidence/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_locked_set_excluded: true,
        confirm_confirmed_requirements_and_active_evidence_only: true,
        confirm_no_scoring_context: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareClarificationQuestionsEvalWave(
): Promise<ClarificationQuestionsEvalWavePreview> {
  return request<ClarificationQuestionsEvalWavePreview>(
    '/api/provider-setup/eval/generate-clarification-questions/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runClarificationQuestionsEvalWave(
  preview: ClarificationQuestionsEvalWavePreview,
): Promise<ClarificationQuestionsEvalWaveResult> {
  return request<ClarificationQuestionsEvalWaveResult>(
    '/api/provider-setup/eval/generate-clarification-questions/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_locked_set_excluded: true,
        confirm_selected_gaps_and_history_only: true,
        confirm_related_evidence_kept_local: true,
        confirm_deterministic_selection_and_stopping: true,
        confirm_deterministic_source_and_safety_finalization: true,
        confirm_no_scoring_context: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareUserEvidenceEvalWave(
): Promise<UserEvidenceEvalWavePreview> {
  return request<UserEvidenceEvalWavePreview>(
    '/api/provider-setup/eval/validate-user-evidence/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runUserEvidenceEvalWave(
  preview: UserEvidenceEvalWavePreview,
): Promise<UserEvidenceEvalWaveResult> {
  return request<UserEvidenceEvalWaveResult>(
    '/api/provider-setup/eval/validate-user-evidence/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_locked_set_excluded: true,
        confirm_current_question_answer_and_related_context_only: true,
        confirm_dynamic_question_hints_excluded: true,
        confirm_model_selects_statement_ids_only: true,
        confirm_deterministic_source_scope_and_confirmation: true,
        confirm_no_scoring_context: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareOptimizationPlanEvalPreview(
): Promise<OptimizationPlanEvalPreview> {
  return request<OptimizationPlanEvalPreview>(
    '/api/provider-setup/eval/generate-resume-optimization-plan/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runOptimizationPlanEvalWave(
  preview: OptimizationPlanEvalPreview,
): Promise<OptimizationPlanEvalWaveResult> {
  return request<OptimizationPlanEvalWaveResult>(
    '/api/provider-setup/eval/generate-resume-optimization-plan/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_five_part_context_only: true,
        confirm_rejected_unconfirmed_and_locked_sets_excluded: true,
        confirm_model_emits_plan_codes_only: true,
        confirm_deterministic_risk_confirmation_and_constraints: true,
        confirm_user_decisions_and_agent_state_unchanged: true,
        confirm_no_scoring_context: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareTargetedResumeEvalPreview(
): Promise<TargetedResumeEvalPreview> {
  return request<TargetedResumeEvalPreview>(
    '/api/provider-setup/eval/generate-targeted-resume/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareReviewerEvalPreview(
): Promise<ReviewerEvalPreview> {
  return request<ReviewerEvalPreview>(
    '/api/provider-setup/eval/review-resume-and-generate-defense-pack/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareSyntheticSixStepEvalContract(
): Promise<SyntheticSixStepEvalContractPreview> {
  return request<SyntheticSixStepEvalContractPreview>(
    '/api/provider-setup/eval/synthetic-six-step/contract-preview',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareSyntheticSixStepExecutionEnvelope(
): Promise<SyntheticSixStepExecutionEnvelopePreview> {
  return request<SyntheticSixStepExecutionEnvelopePreview>(
    '/api/provider-setup/eval/synthetic-six-step/execution-envelope-preview',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSyntheticSixStepRecoveryDrill(
): Promise<SyntheticSixStepRecoveryDrillResult> {
  return request<SyntheticSixStepRecoveryDrillResult>(
    '/api/provider-setup/eval/synthetic-six-step/recovery-drill',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSyntheticSingleCaseExecutorDrill(
): Promise<SyntheticSingleCaseExecutorDrillResult> {
  return request<SyntheticSingleCaseExecutorDrillResult>(
    '/api/provider-setup/eval/synthetic-six-step/executor-drill',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSyntheticNodeExecutionControlDrill(
): Promise<SyntheticNodeExecutionControlDrillResult> {
  return request<SyntheticNodeExecutionControlDrillResult>(
    '/api/provider-setup/eval/synthetic-six-step/execution-control-drill',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSyntheticNodeTransactionDrill(
): Promise<SyntheticNodeTransactionDrillResult> {
  return request<SyntheticNodeTransactionDrillResult>(
    '/api/provider-setup/eval/synthetic-six-step/node-transaction-drill',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareSingleNodeCanaryPreview(
): Promise<SingleNodeCanaryPreview> {
  return request<SingleNodeCanaryPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-node-canary-preview',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareSingleNodeCanaryExecution(
): Promise<SingleNodeCanaryExecutionPreview> {
  return request<SingleNodeCanaryExecutionPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-node-canary/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSingleNodeCanary(
  preview: SingleNodeCanaryExecutionPreview,
): Promise<SingleNodeCanaryRunResult> {
  return request<SingleNodeCanaryRunResult>(
    '/api/provider-setup/eval/synthetic-six-step/single-node-canary/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        execution_token: preview.execution_token,
        execution_plan_sha256: preview.execution_plan_sha256,
        payload_sha256: preview.payload_sha256,
        output_contract_sha256: preview.output_contract_sha256,
        plan_sha256: preview.plan_sha256,
        execution_envelope_sha256: preview.execution_envelope_sha256,
        component_manifest_sha256: preview.component_manifest_sha256,
        provider_binding_sha256: preview.provider_binding_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_reservation_yuan: preview.worst_case_reservation_yuan,
        confirm_exact_visible_payload: true,
        confirm_single_billable_synthetic_call: true,
        confirm_cost_ceiling: true,
        confirm_no_real_material_or_locked_set: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function prepareSingleCaseSixStepLivePreflight(
): Promise<SingleCaseSixStepLivePreflight> {
  return request<SingleCaseSixStepLivePreflight>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-live-preflight',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareSingleCaseExecutionBootstrapPreview(
): Promise<SingleCaseExecutionBootstrapPreview> {
  return request<SingleCaseExecutionBootstrapPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-execution-bootstrap-preview',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function commitSingleCaseCheckpointHandoff(
  preview: SingleCaseExecutionBootstrapPreview,
): Promise<SingleCaseCheckpointHandoffResult> {
  return request<SingleCaseCheckpointHandoffResult>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-checkpoint-handoff/commit',
    {
      method: 'POST',
      authenticated: true,
      body: {
        bootstrap_manifest_sha256: preview.bootstrap_manifest_sha256,
        source_artifact_id: preview.source_artifact_id,
        source_tool_case_id: preview.source_tool_case_id,
        target_case_id: preview.case_id,
        confirm_controlled_cross_case_rebinding: true,
        confirm_preserve_source_artifact: true,
        confirm_import_encrypted_checkpoint: true,
        confirm_issue_next_node_token_without_execution: true,
      },
    },
  )
}

export async function prepareSingleCaseNextNodeExecution(
): Promise<SingleCaseNextNodeExecutionPreview> {
  return request<SingleCaseNextNodeExecutionPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-next-node/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSingleCaseNextNode(
  preview: SingleCaseNextNodeExecutionPreview,
): Promise<SingleCaseNextNodeRunResult> {
  return request<SingleCaseNextNodeRunResult>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-next-node/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        execution_token: preview.execution_confirmation.execution_token,
        execution_plan_sha256: preview.execution_plan_sha256,
        run_id: preview.run_id,
        case_id: preview.case_id,
        calibration_case_id: preview.calibration_case_id,
        source_checkpoint_artifact_id: preview.source_checkpoint_artifact_id,
        source_checkpoint_state_sha256: preview.source_checkpoint_state_sha256,
        source_checkpoint_envelope_sha256: preview.source_checkpoint_envelope_sha256,
        payload_sha256: preview.payload_sha256,
        output_contract_sha256: preview.output_contract_sha256,
        plan_sha256: preview.plan_sha256,
        execution_envelope_sha256: preview.execution_envelope_sha256,
        component_manifest_sha256: preview.component_manifest_sha256,
        provider_binding_sha256: preview.provider_binding_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_reservation_yuan: preview.worst_case_reservation_yuan,
        confirm_exact_visible_synthetic_payload: true,
        confirm_single_billable_model_call: true,
        confirm_cost_ceiling: true,
        confirm_semantic_eval_before_commit: true,
        confirm_no_automatic_retry_or_next_node: true,
      },
    },
  )
}

export async function prepareSingleCaseMatchNodeExecution(
): Promise<SingleCaseMatchNodeExecutionPreview> {
  return request<SingleCaseMatchNodeExecutionPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-match-node/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSingleCaseMatchNode(
  preview: SingleCaseMatchNodeExecutionPreview,
): Promise<SingleCaseMatchNodeRunResult> {
  return request<SingleCaseMatchNodeRunResult>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-match-node/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        execution_token: preview.execution_confirmation.execution_token,
        execution_plan_sha256: preview.execution_plan_sha256,
        run_id: preview.run_id,
        case_id: preview.case_id,
        calibration_case_id: preview.calibration_case_id,
        source_checkpoint_artifact_id: preview.source_checkpoint_artifact_id,
        source_checkpoint_state_sha256: preview.source_checkpoint_state_sha256,
        source_checkpoint_envelope_sha256: preview.source_checkpoint_envelope_sha256,
        upstream_requirements_object_sha256: preview.upstream_requirements_object_sha256,
        upstream_evidence_object_sha256: preview.upstream_evidence_object_sha256,
        trusted_projection_sha256: preview.trusted_projection_sha256,
        payload_sha256: preview.payload_sha256,
        output_contract_sha256: preview.output_contract_sha256,
        plan_sha256: preview.plan_sha256,
        execution_envelope_sha256: preview.execution_envelope_sha256,
        component_manifest_sha256: preview.component_manifest_sha256,
        provider_binding_sha256: preview.provider_binding_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_reservation_yuan: preview.worst_case_reservation_yuan,
        confirm_exact_visible_structured_payload: true,
        confirm_single_billable_model_call: true,
        confirm_cost_ceiling: true,
        confirm_semantic_eval_before_commit: true,
        confirm_no_automatic_retry_or_next_node: true,
      },
    },
  )
}

export async function prepareSingleCaseScoreNodeExecution(
): Promise<SingleCaseScoreNodeExecutionPreview> {
  return request<SingleCaseScoreNodeExecutionPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-score-node/prepare',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runSingleCaseScoreNode(
  preview: SingleCaseScoreNodeExecutionPreview,
): Promise<SingleCaseScoreNodeRunResult> {
  return request<SingleCaseScoreNodeRunResult>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-score-node/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        execution_token: preview.execution_confirmation.execution_token,
        execution_plan_sha256: preview.execution_plan_sha256,
        run_id: preview.run_id,
        case_id: preview.case_id,
        source_checkpoint_artifact_id: preview.source_checkpoint_artifact_id,
        source_checkpoint_state_sha256: preview.source_checkpoint_state_sha256,
        source_checkpoint_envelope_sha256: preview.source_checkpoint_envelope_sha256,
        source_match_transaction_id: preview.source_match_transaction_id,
        upstream_checkpoint_artifact_id: preview.upstream_checkpoint_artifact_id,
        trusted_projection_sha256: preview.trusted_projection_sha256,
        requirements_sha256: preview.requirements_sha256,
        evidence_sha256: preview.evidence_sha256,
        matches_sha256: preview.matches_sha256,
        score_sha256: preview.score_sha256,
        plan_sha256: preview.plan_sha256,
        execution_envelope_sha256: preview.execution_envelope_sha256,
        component_manifest_sha256: preview.component_manifest_sha256,
        provider_binding_sha256: preview.provider_binding_sha256,
        confirm_visible_score_breakdown: true,
        confirm_local_deterministic_commit: true,
        confirm_no_model_network_or_fee: true,
        confirm_no_next_node_execution: true,
      },
    },
  )
}

export async function prepareSingleCaseQuestionsNodePreflight(
): Promise<SingleCaseQuestionsNodePreflight> {
  return request<SingleCaseQuestionsNodePreflight>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-questions-node/preflight',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function prepareSingleCaseQuestionsNodeExecution(
): Promise<SingleCaseQuestionsNodeExecutionPreview> {
  return request<SingleCaseQuestionsNodeExecutionPreview>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-questions-node/execute/prepare',
    { method: 'POST', authenticated: true, body: {} },
  )
}

export async function runSingleCaseQuestionsNode(
  preview: SingleCaseQuestionsNodeExecutionPreview,
): Promise<SingleCaseQuestionsNodeRunResult> {
  return request<SingleCaseQuestionsNodeRunResult>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-questions-node/execute/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        execution_token: preview.execution_confirmation.execution_token,
        execution_plan_sha256: preview.execution_plan_sha256,
        run_id: preview.run_id,
        case_id: preview.case_id,
        calibration_case_id: preview.calibration_case_id,
        source_checkpoint_artifact_id: preview.source_checkpoint_artifact_id,
        source_checkpoint_state_sha256: preview.source_checkpoint_state_sha256,
        source_checkpoint_envelope_sha256: preview.source_checkpoint_envelope_sha256,
        deterministic_selection_sha256: preview.deterministic_selection_sha256,
        payload_sha256: preview.payload_sha256,
        output_contract_sha256: preview.output_contract_sha256,
        plan_sha256: preview.plan_sha256,
        execution_envelope_sha256: preview.execution_envelope_sha256,
        component_manifest_sha256: preview.component_manifest_sha256,
        provider_binding_sha256: preview.provider_binding_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_reservation_yuan: preview.worst_case_reservation_yuan,
        confirm_exact_visible_two_field_payload: true,
        confirm_single_billable_model_call: true,
        confirm_deterministic_selection_and_finalization: true,
        confirm_eval_before_checkpoint_commit: true,
        confirm_no_automatic_retry_or_next_node: true,
      },
    },
  )
}

export async function prepareSingleCaseFirstAnswerPreflight(
): Promise<SingleCaseFirstAnswerPreflight> {
  return request<SingleCaseFirstAnswerPreflight>(
    '/api/provider-setup/eval/synthetic-six-step/single-case-first-answer/preflight',
    {
      method: 'POST',
      authenticated: true,
      body: {},
    },
  )
}

export async function runReviewerEvalWave(
  preview: ReviewerEvalPreview,
): Promise<ReviewerEvalWaveResult> {
  return request<ReviewerEvalWaveResult>(
    '/api/provider-setup/eval/review-resume-and-generate-defense-pack/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_exact_six_part_context_only: true,
        confirm_generator_history_and_prior_review_excluded: true,
        confirm_model_emits_semantic_candidates_only: true,
        confirm_deterministic_hard_gates_and_final_eligibility: true,
        confirm_defense_requires_exact_approved_review_binding: true,
        confirm_model_cannot_modify_resume_or_agent_state: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function runTargetedResumeEvalWave(
  preview: TargetedResumeEvalPreview,
): Promise<TargetedResumeEvalWaveResult> {
  return request<TargetedResumeEvalWaveResult>(
    '/api/provider-setup/eval/generate-targeted-resume/run',
    {
      method: 'POST',
      authenticated: true,
      body: {
        preview_token: preview.preview_token,
        plan_sha256: preview.plan_sha256,
        endpoint: preview.endpoint,
        model_snapshot: preview.model_snapshot,
        consent_id: preview.consent_id,
        privacy_policy_version: preview.privacy_policy_version,
        price_version: preview.price_version,
        worst_case_cost_yuan: preview.worst_case_cost_yuan,
        confirm_billable_tool_eval_wave: true,
        confirm_synthetic_cases_only: true,
        confirm_five_part_context_only: true,
        confirm_rejected_unconfirmed_and_locked_sets_excluded: true,
        confirm_model_emits_candidate_resume_operations_only: true,
        confirm_deterministic_source_decision_and_constraints: true,
        confirm_locked_user_decisions_and_agent_state_unchanged: true,
        confirm_protected_and_gap_actions_not_executed: true,
        confirm_no_scoring_context: true,
        confirm_no_automatic_retry: true,
      },
    },
  )
}

export async function getAgentSession(sessionId: string): Promise<AgentSession> {
  const response = await request<SessionResponse>(`/api/sessions/${sessionId}`, {
    method: 'GET',
    authenticated: true,
  })
  return response.session
}

export async function listSavedProjects(): Promise<SavedProjectSummary[]> {
  const response = await request<SavedProjectListResponse>('/api/saved-projects', {
    method: 'GET',
    authenticated: true,
  })
  return response.projects
}

export async function saveAgentProject(
  session: AgentSession,
  currentProject: SavedProjectSummary | null,
): Promise<SavedProjectSummary> {
  const response = await request<SavedProjectResponse>(
    `/api/sessions/${session.session_id}/save`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        expected_state_version: session.state_version,
        project_id: currentProject?.project_id,
        expected_save_version: currentProject?.save_version,
        recovery_limit_acknowledged: true,
      },
    },
  )
  return response.project
}

export async function openSavedProject(
  project: SavedProjectSummary,
): Promise<OpenSavedProjectResponse> {
  return request<OpenSavedProjectResponse>(
    `/api/saved-projects/${project.project_id}/open`,
    {
      method: 'POST',
      authenticated: true,
      body: { expected_save_version: project.save_version },
    },
  )
}

export async function deleteSavedProject(
  project: SavedProjectSummary,
): Promise<DeleteSavedProjectResponse> {
  return request<DeleteSavedProjectResponse>(
    `/api/saved-projects/${project.project_id}/delete`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        expected_save_version: project.save_version,
        confirm_delete: true,
      },
    },
  )
}

export async function parseSyntheticAgentFile(
  sessionId: string,
  file: File,
): Promise<FileImportPreview> {
  const credentials = requireLaunchCredentials()
  const response = await fetch(`${API_BASE}/api/sessions/${sessionId}/files/parse`, {
    method: 'POST',
    headers: {
      'content-type': 'application/octet-stream',
      'x-agent-session': credentials.session_token,
      'x-csrf-token': credentials.csrf_token,
      'x-agent-filename-b64': encodeFileName(file.name),
      'x-agent-synthetic-acknowledged': 'true',
    },
    body: await file.arrayBuffer(),
    credentials: 'omit',
    cache: 'no-store',
  })
  if (!response.ok) {
    throw await parseError(response)
  }
  return ((await response.json()) as FileImportResponse).preview
}

export async function confirmAgentFile(
  sessionId: string,
  preview: FileImportPreview,
): Promise<FileImportPreview> {
  const response = await request<FileImportResponse>(
    `/api/sessions/${sessionId}/files/${preview.import_id}/confirm`,
    {
      method: 'POST',
      authenticated: true,
      body: { content_sha256: preview.content_sha256 },
    },
  )
  return response.preview
}

export async function submitSyntheticMaterials(
  sessionId: string,
  jobDescription: string,
  resumeText: string,
): Promise<AgentSession> {
  const response = await request<SessionResponse>(`/api/sessions/${sessionId}/materials`, {
    method: 'POST',
    authenticated: true,
    body: {
      job_description: jobDescription,
      resume_text: resumeText,
      synthetic_acknowledged: true,
    },
  })
  return response.session
}

export async function confirmAllRequirements(session: AgentSession): Promise<AgentSession> {
  if (!session.requirements) {
    throw new AgentApiError('requirements_missing', '当前没有可确认的岗位要求。', 409)
  }
  const response = await request<SessionResponse>(
    `/api/sessions/${session.session_id}/requirements/confirm`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        requirement_version: session.requirements.version,
        accepted_requirement_ids: session.requirements.requirements.map(
          requirement => requirement.requirement_id,
        ),
      },
    },
  )
  return response.session
}

export async function startClarification(sessionId: string): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/clarification/start`,
    { method: 'POST', authenticated: true },
  )
  return response.session
}

export async function submitClarificationRound(
  sessionId: string,
  questionSetVersion: number,
  answers: ClarificationAnswerPayload[],
  skippedQuestionIds: string[],
): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/clarification/rounds`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        question_set_version: questionSetVersion,
        answers,
        skipped_question_ids: skippedQuestionIds,
      },
    },
  )
  return response.session
}

export async function reopenClarificationQuestion(
  sessionId: string,
  expectedStateVersion: number,
  questionId: string,
): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/clarification/questions/reopen`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        expected_state_version: expectedStateVersion,
        question_id: questionId,
      },
    },
  )
  return response.session
}

export async function submitReopenedClarificationAnswer(
  sessionId: string,
  expectedStateVersion: number,
  answer: ClarificationAnswerPayload,
): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/clarification/questions/reopened-answer`,
    {
      method: 'POST',
      authenticated: true,
      body: { expected_state_version: expectedStateVersion, answer },
    },
  )
  return response.session
}

export async function generateOptimizationPlan(sessionId: string): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/optimization-plan/generate`,
    { method: 'POST', authenticated: true },
  )
  return response.session
}

export async function submitOptimizationDecisions(
  sessionId: string,
  planVersion: number,
  decisions: OptimizationDecisionPayload[],
): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/optimization-plan/decisions`,
    {
      method: 'POST',
      authenticated: true,
      body: { plan_version: planVersion, decisions },
    },
  )
  return response.session
}

export async function lockOptimizationPlan(
  sessionId: string,
  planVersion: number,
): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/optimization-plan/lock`,
    {
      method: 'POST',
      authenticated: true,
      body: { plan_version: planVersion },
    },
  )
  return response.session
}

export async function generateTargetedResume(sessionId: string): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/resume/generate`,
    { method: 'POST', authenticated: true },
  )
  return response.session
}

export async function editResumeDraft(
  session: AgentSession,
  edits: Array<{ final_claim_id: string; edited_text: string }>,
): Promise<AgentSession> {
  const currentDraft = session.resume_drafts.find(
    draft => draft.draft_id === session.current_resume_draft_id,
  )
  if (!currentDraft) throw new AgentApiError('resume_draft_missing', '当前草稿不存在。', 409)
  const response = await request<SessionResponse>(
    `/api/sessions/${session.session_id}/resume/edit`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        expected_state_version: session.state_version,
        draft_id: currentDraft.draft_id,
        draft_version: currentDraft.version,
        edits,
      },
    },
  )
  return response.session
}

export async function runResumeReview(sessionId: string): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/review/run`,
    { method: 'POST', authenticated: true },
  )
  return response.session
}

export async function retryDefensePack(sessionId: string): Promise<AgentSession> {
  const response = await request<SessionResponse>(
    `/api/sessions/${sessionId}/review/defense-pack/retry`,
    { method: 'POST', authenticated: true },
  )
  return response.session
}

export async function confirmFinalText(
  session: AgentSession,
  confirmWithoutDefensePack = false,
): Promise<AgentSession> {
  const currentDraft = session.resume_drafts.find(
    draft => draft.draft_id === session.current_resume_draft_id,
  )
  const review = session.review_reports.at(-1)
  const defensePack = session.defense_packs.at(-1)
  if (!currentDraft || !review) {
    throw new AgentApiError('final_confirmation_missing', '最终确认所需快照不完整。', 409)
  }
  const response = await request<SessionResponse>(
    `/api/sessions/${session.session_id}/final-output/confirm`,
    {
      method: 'POST',
      authenticated: true,
      body: {
        expected_state_version: session.state_version,
        draft_id: currentDraft.draft_id,
        draft_version: currentDraft.version,
        review_id: review.review_id,
        defense_pack_id: defensePack?.defense_pack_id,
        confirm_without_defense_pack: confirmWithoutDefensePack,
        confirm_final_text: true,
      },
    },
  )
  return response.session
}

export async function exportResumePdf(
  session: AgentSession,
  mode: 'formal' | 'unreviewed',
  settings: PdfRenderSettings,
): Promise<{ blob: Blob; filename: string }> {
  const currentDraft = session.resume_drafts.find(
    draft => draft.draft_id === session.current_resume_draft_id,
  )
  if (!currentDraft) throw new AgentApiError('resume_draft_missing', '当前草稿不存在。', 409)
  const credentials = requireLaunchCredentials()
  const response = await fetch(`${API_BASE}/api/sessions/${session.session_id}/exports/pdf`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-agent-session': credentials.session_token,
      'x-csrf-token': credentials.csrf_token,
    },
    body: JSON.stringify({
      expected_state_version: session.state_version,
      draft_id: currentDraft.draft_id,
      draft_version: currentDraft.version,
      mode,
      acknowledge_unreviewed: mode === 'unreviewed',
      settings,
    }),
    credentials: 'omit',
    cache: 'no-store',
  })
  if (!response.ok) throw await parseError(response)
  return {
    blob: await response.blob(),
    filename: mode === 'formal'
      ? `agent-approved-resume-v${currentDraft.version}.pdf`
      : `UNREVIEWED-resume-draft-v${currentDraft.version}.pdf`,
  }
}
